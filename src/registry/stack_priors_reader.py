"""Runtime reader and stat-keyed cache for compiled stack priors (A3-12).

Separated from stack_priors_compiler so runtime consumers (including
src.config) do not import the 2,600-line compiler module.
"""

from __future__ import annotations

import logging
import pickle
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

_LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "orchestration" / "derived" / "stack_priors.yaml"
PRECEDENCE_SPEC = REPO_ROOT / "docs" / "reference" / "stack-truth-precedence.md"

STACK_PRIORS_VERSION = 4
REQUIRED_TOP_LEVEL_FIELDS = (
    "stack_priors_version",
    "contract",
    "compiled_at",
    "status",
    "coverage_scope",
    "precedence_spec",
    "source_artifacts",
    "roles",
    "known_global_gaps",
)
REQUIRED_ROLE_FIELDS = (
    "role",
    "deployment_status",
    "status",
    "model_id",
    "display_name",
    "serving",
    "priors",
    "acceleration",
    "model",
    "evidence",
    "known_gaps",
)
REQUIRED_SERVING_FIELDS = (
    "endpoint",
    "server_role",
    "binding",
    "ports",
    "slots",
    "tier",
    "effective_context_tokens",
    "binary",
    "binary_dir",
    "numa_policy",
    "shared_mmap",
    "launch",
)
REQUIRED_LAUNCH_FIELDS = (
    "entries",
    "primary_roles",
    "modes",
    "requirements",
    "runtime",
)
REQUIRED_PRIOR_FIELDS = (
    "throughput_tps",
    "quality_overall",
    "memory_cost",
)
POLICY_TAP_SAFE_NON_STREAM_MIN_MEM_GB = 64.0
POLICY_HIGH_COST_MIN_MEM_GB = 60.0


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} did not parse to a mapping")
    return loaded


def stack_priors_contract() -> dict[str, Any]:
    """Return the versioned consumer contract embedded in generated priors."""
    return {
        "schema": "epyc.stack_priors",
        "version": STACK_PRIORS_VERSION,
        "required_top_level_fields": list(REQUIRED_TOP_LEVEL_FIELDS),
        "required_role_fields": list(REQUIRED_ROLE_FIELDS),
        "required_serving_fields": list(REQUIRED_SERVING_FIELDS),
        "required_launch_fields": list(REQUIRED_LAUNCH_FIELDS),
        "required_prior_fields": list(REQUIRED_PRIOR_FIELDS),
        "fallback_policy": (
            "Consumers may use local fallback values only as explicit degraded "
            "mode when this generated contract is missing or invalid."
        ),
    }


def validate_stack_priors_contract(priors: dict[str, Any]) -> list[str]:
    """Validate the generated stack-priors consumer contract shape.

    This intentionally checks structure, not semantic freshness. Source hashes,
    retired live roles, and strict known-gap policy remain in stack_change_guard.
    """
    errors: list[str] = []
    if priors.get("stack_priors_version") != STACK_PRIORS_VERSION:
        errors.append(
            f"stack_priors_version must be {STACK_PRIORS_VERSION}, "
            f"got {priors.get('stack_priors_version')!r}"
        )

    for field in REQUIRED_TOP_LEVEL_FIELDS:
        if field not in priors:
            errors.append(f"missing top-level stack-prior field: {field}")

    contract = priors.get("contract")
    if not isinstance(contract, dict):
        errors.append("stack priors artifact has no mapping-valued contract section")
    elif contract.get("version") != STACK_PRIORS_VERSION:
        errors.append(
            f"stack-prior contract version must be {STACK_PRIORS_VERSION}, "
            f"got {contract.get('version')!r}"
        )

    roles = priors.get("roles")
    if not isinstance(roles, dict):
        errors.append("stack priors artifact has no mapping-valued roles section")
        return errors

    for role, record in sorted(roles.items()):
        if not isinstance(record, dict):
            errors.append(f"role {role!r} record is not a mapping")
            continue
        for field in REQUIRED_ROLE_FIELDS:
            if field not in record:
                errors.append(f"role {role!r} is missing contract field {field!r}")
        serving = record.get("serving")
        if not isinstance(serving, dict):
            errors.append(f"role {role!r} serving is not a mapping")
        else:
            for field in REQUIRED_SERVING_FIELDS:
                if field not in serving:
                    errors.append(f"role {role!r} serving is missing field {field!r}")
            launch = serving.get("launch")
            if not isinstance(launch, dict):
                errors.append(f"role {role!r} serving.launch is not a mapping")
            else:
                for field in REQUIRED_LAUNCH_FIELDS:
                    if field not in launch:
                        errors.append(f"role {role!r} serving.launch is missing field {field!r}")
        priors_block = record.get("priors")
        if not isinstance(priors_block, dict):
            errors.append(f"role {role!r} priors is not a mapping")
        else:
            for field in REQUIRED_PRIOR_FIELDS:
                if field not in priors_block:
                    errors.append(f"role {role!r} priors is missing field {field!r}")
        known_gaps = record.get("known_gaps")
        if not isinstance(known_gaps, list):
            errors.append(f"role {role!r} known_gaps must be a list")
    return errors


_ARTIFACT_CACHE: dict[Path, tuple[tuple[int, int, int], bytes]] = {}
_ARTIFACT_CACHE_LOCK = threading.Lock()
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def load_stack_priors_artifact(path: Path = DEFAULT_OUTPUT) -> dict[str, Any] | None:
    """Load a generated stack-priors artifact for runtime consumers.

    Compilation and validation paths should use the stricter helpers in this
    module. Runtime consumers use this fail-closed loader so a missing or
    malformed generated artifact falls back to their explicit degraded modes.

    The parse is cached on (inode, mtime_ns, size): the readers run per request
    and a cold parse costs ~0.3 s. Each call returns a fresh copy (a pickle
    round-trip, ~3x cheaper than copy.deepcopy), so callers may mutate it.
    """
    try:
        key_path = Path(path).resolve()
        st = key_path.stat()
        key = (st.st_ino, st.st_mtime_ns, st.st_size)
        with _ARTIFACT_CACHE_LOCK:
            cached = _ARTIFACT_CACHE.get(key_path)
            if cached is None or cached[0] != key:
                loaded = yaml.load(key_path.read_text(encoding="utf-8"), Loader=_YAML_LOADER) or {}
                if not isinstance(loaded, dict):
                    return None
                cached = _ARTIFACT_CACHE[key_path] = (key, pickle.dumps(loaded))
    except (OSError, yaml.YAMLError):
        return None
    return pickle.loads(cached[1])


def live_stack_role_records(path: Path = DEFAULT_OUTPUT) -> dict[str, dict[str, Any]]:
    """Return live stack-prior role records keyed by role name."""
    artifact = load_stack_priors_artifact(path)
    if artifact is None:
        return {}
    roles = artifact.get("roles")
    if not isinstance(roles, dict):
        return {}

    live: dict[str, dict[str, Any]] = {}
    for role, record in roles.items():
        if not isinstance(role, str):
            continue
        if not isinstance(record, dict) or record.get("deployment_status") != "live_stack":
            continue
        live[role] = record
    return live


def stack_prior_default_launched(record: dict[str, Any]) -> bool:
    """Whether a default ``start`` launches the role represented by this record.

    WARM roles remain ``live_stack`` (declared and routable once started), but do
    not count as expected after default start. Pre-flag artifacts fall back to tier.
    """
    serving = record.get("serving") if isinstance(record, dict) else None
    if not isinstance(serving, dict):
        return False
    flag = serving.get("default_launch")
    if isinstance(flag, bool):
        return flag
    return serving.get("tier") != "warm"


def live_stack_default_launch_role_records(
    path: Path = DEFAULT_OUTPUT,
) -> dict[str, dict[str, Any]]:
    """Return live stack-prior role records whose serving process starts by default."""
    return {
        role: record
        for role, record in live_stack_role_records(path).items()
        if stack_prior_default_launched(record)
    }


def launcher_tenant_role_records(path: Path = DEFAULT_OUTPUT) -> dict[str, dict[str, Any]]:
    """Return launcher-tenant stack-prior role records keyed by role name.

    gpu-serving-tie-in P2-6 (P0-1): TENANT roles named by ``launcher_only``
    launch-meta entries (``tenant_role`` key) compile with
    ``deployment_status: launcher_tenant``. They are deliberately EXCLUDED from
    ``live_stack_role_records`` so routing/lock/attestation consumers never see
    them; only an explicitly-requested launcher-only start resolves them (via
    ``orchestrator_stack._stack_prior_launch``). Empty today: no production
    launch-meta entry carries ``tenant_role``.
    """
    artifact = load_stack_priors_artifact(path)
    if artifact is None:
        return {}
    roles = artifact.get("roles")
    if not isinstance(roles, dict):
        return {}

    tenants: dict[str, dict[str, Any]] = {}
    for role, record in roles.items():
        if not isinstance(role, str):
            continue
        if not isinstance(record, dict) or record.get("deployment_status") != "launcher_tenant":
            continue
        tenants[role] = record
    return tenants


def canonical_stack_role_id(role_name: str) -> str | None:
    """Return the canonical role ID for a known stack role or alias."""
    from src.roles import Role

    role = Role.from_string(str(role_name))
    return role.value if role is not None else None


def live_stack_role_ids(
    path: Path = DEFAULT_OUTPUT,
    *,
    preferred_order: Sequence[str] = (),
) -> list[str]:
    """Return canonical live stack role IDs in a stable preferred order."""
    live_records = live_stack_role_records(path)
    if not live_records:
        return []

    live: list[str] = []
    for role_id, record in live_records.items():
        raw_role = record.get("role") if isinstance(record, dict) else None
        role_name = raw_role if isinstance(raw_role, str) and raw_role else role_id
        live.append(canonical_stack_role_id(role_name) or str(role_name))

    live = list(dict.fromkeys(live))
    if not live:
        return []

    live_set = set(live)
    ordered: list[str] = []
    seen: set[str] = set()
    for role in preferred_order:
        canonical = canonical_stack_role_id(str(role)) or str(role)
        if canonical in live_set and canonical not in seen:
            ordered.append(canonical)
            seen.add(canonical)
    ordered.extend(role for role in live if role not in seen)
    return ordered


def stack_prior_serving(record: dict[str, Any]) -> dict[str, Any]:
    """Return the mapping-valued ``serving`` block from a role record."""
    serving = record.get("serving")
    return serving if isinstance(serving, dict) else {}


def stack_prior_launch(record: dict[str, Any]) -> dict[str, Any]:
    """Return the mapping-valued ``serving.launch`` block from a role record."""
    launch = stack_prior_serving(record).get("launch")
    return launch if isinstance(launch, dict) else {}


def stack_prior_launch_entries(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Return mapping-valued launch entries from a stack-prior role record."""
    entries = stack_prior_launch(record).get("entries")
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def stack_prior_launch_modes(record: dict[str, Any]) -> set[str]:
    """Return string launch modes from a stack-prior role record."""
    modes = stack_prior_launch(record).get("modes")
    if not isinstance(modes, list):
        return set()
    return {mode for mode in modes if isinstance(mode, str)}


def stack_prior_uses_shared_worker_launch(record: dict[str, Any]) -> bool:
    """Return True when stack-prior launch metadata identifies shared worker use."""
    if "worker_pool" in stack_prior_launch_modes(record):
        return True
    for entry in stack_prior_launch_entries(record):
        if entry.get("mode") == "worker_pool":
            return True
        if entry.get("vision_type") == "worker":
            return True
    return False


def stack_prior_model_mem_gb(record: dict[str, Any]) -> float | None:
    """Return numeric model memory from a stack-prior role record, if present."""
    model = record.get("model")
    mem_gb = model.get("mem_gb") if isinstance(model, dict) else None
    if not isinstance(mem_gb, (int, float)):
        return None
    return float(mem_gb)


def stack_prior_gpu_device(record: dict[str, Any]) -> str | None:
    """Return the ROCm/CUDA device (e.g. ``ROCm0``) a role is pinned to, else None.

    Pure-GPU islands declare ``launch.runtime.flags.device``; CPU roles use
    ``none`` or omit it.
    """
    launch = stack_prior_launch(record)
    runtime = launch.get("runtime")
    flags = runtime.get("flags") if isinstance(runtime, dict) else None
    device = flags.get("device") if isinstance(flags, dict) else None
    if not isinstance(device, str):
        return None
    device = device.strip()
    if device.lower().startswith(("rocm", "cuda", "vulkan", "hip")) and device[-1:].isdigit():
        return device
    return None


def live_stack_gpu_islands(path: Path = DEFAULT_OUTPUT) -> dict[str, str]:
    """Map live stack role -> GPU device for roles served purely on a GPU."""
    islands: dict[str, str] = {}
    for role, record in live_stack_role_records(path).items():
        device = stack_prior_gpu_device(record)
        if device:
            islands[role] = device
    return islands


def live_stack_lock_role_sets(
    path: Path = DEFAULT_OUTPUT,
) -> tuple[frozenset[str], frozenset[str]] | None:
    """Derive exclusive/shared lock role sets from generated live stack priors."""
    roles = live_stack_role_records(path)
    if not roles:
        return None

    heavy: set[str] = set()
    light: set[str] = set()
    for role, record in roles.items():
        if stack_prior_uses_shared_worker_launch(record):
            light.add(role)
        else:
            heavy.add(role)

    if not heavy and not light:
        return None
    return frozenset(heavy), frozenset(light)


def live_stack_safe_non_stream_roles(
    path: Path = DEFAULT_OUTPUT,
    *,
    min_mem_gb: float,
) -> frozenset[str] | None:
    """Derive safe-mode non-stream roles from generated live stack-prior memory."""
    roles = live_stack_role_records(path)
    if not roles:
        return None

    threshold = max(0.0, float(min_mem_gb))
    derived: set[str] = set()
    saw_live_memory = False
    for role, record in roles.items():
        mem_gb = stack_prior_model_mem_gb(record)
        if mem_gb is None:
            continue
        saw_live_memory = True
        if mem_gb >= threshold:
            derived.add(role)

    if not saw_live_memory:
        return None
    return frozenset(derived)


def stack_prior_endpoint_port(serving: dict[str, Any]) -> int | None:
    """Return the endpoint port from a stack-prior serving block, if present."""
    endpoint = serving.get("endpoint")
    if not isinstance(endpoint, str):
        return None
    return urlparse(endpoint).port


def stack_prior_serving_ports(serving: dict[str, Any]) -> list[int]:
    """Return integer serving ports from a stack-prior serving block."""
    ports = serving.get("ports")
    if not isinstance(ports, list):
        return []
    return [port for port in ports if isinstance(port, int)]


def stack_prior_primary_port(serving: dict[str, Any]) -> int | None:
    """Return the endpoint port, falling back to the first declared serving port."""
    try:
        endpoint_port = stack_prior_endpoint_port(serving)
    except ValueError:
        endpoint_port = None
    if endpoint_port is not None:
        return endpoint_port
    for port in stack_prior_serving_ports(serving):
        return port
    return None


def stack_prior_serving_url_value(serving: dict[str, Any]) -> str | None:
    """Return the config-compatible URL value for a serving block."""
    ports = stack_prior_serving_ports(serving)
    if ports:
        urls = [f"http://localhost:{port}" for port in ports]
        if len(urls) > 1:
            urls[0] = f"full:{urls[0]}"
        return ",".join(urls)
    endpoint = serving.get("endpoint")
    return endpoint if isinstance(endpoint, str) and endpoint.startswith("http") else None


def live_stack_serving_url_values(path: Path = DEFAULT_OUTPUT) -> dict[str, str]:
    """Return config-compatible URL values keyed by live stack role."""
    urls: dict[str, str] = {}
    for role, record in live_stack_role_records(path).items():
        url = stack_prior_serving_url_value(stack_prior_serving(record))
        if url:
            urls[role] = url
    return urls


def live_stack_serving_slot_limits(path: Path = DEFAULT_OUTPUT) -> dict[str, int]:
    """Return per-serving-URL admission slot limits from live stack priors.

    2026-08-02 — PER PORT, NOT PER ROLE. This used to read the role-level
    `serving.slots` and fold it over every one of the role's ports with `max()`.
    Two consequences, both wrong once instances stopped being identical:

      * all three frontdoor endpoints got ONE limit, so a per-instance admission
        limit was not expressible at all — the 96-core full and the two 48-core
        halves were told to admit the same number of requests;
      * the number it folded was `serving.slots`, while the launcher emitted
        `runtime.cache.slots` for `-np`. Those two disagreed (2 vs 1 for
        frontdoor and architect_critic), so this module's stated purpose —
        "Aligned admission limits with llama-server slot counts (no idle slots)",
        src/api/admission.py — was false on the roles it mattered most for.

    Both are fixed by reading the per-instance `slots` now stamped on each launch
    ENTRY: it is the exact number the launcher passes to `-np` for that port, so
    `admission_limit == -np` holds instance by instance. The `max()` fold is kept
    ONLY for genuine collisions — two roles resolving to the same URL, e.g. an
    alias and its host — where the larger of two equal numbers is still that
    number, and a real disagreement should not silently under-admit the process.

    `serving.slots` remains the fallback for a record with no per-entry value
    (launcher-only tenants, or a role compiled before this field existed).
    """
    limits: dict[str, int] = {}

    def _bump(url: str, value: int) -> None:
        limits[url] = max(value, limits.get(url, 0))

    for record in live_stack_role_records(path).values():
        serving = stack_prior_serving(record)
        role_slots = serving.get("slots")
        role_slots = role_slots if isinstance(role_slots, int) and role_slots > 0 else None

        # `runtime.cache.slots_by_port` is the AUTHORITY, not the launch entries.
        # An alias is tagged onto only the first N of its host's instances but
        # serves the whole fleet (WP-13), so its entries do not cover every port
        # in `serving.ports` — reading entries alone left the untagged ports on
        # the role-level count and put `-np 4` halves behind a limit of 16, which
        # is the same per-role-fold defect in a new place. `slots_by_port` is
        # built over the inherited fleet and does cover them.
        runtime_cache = stack_prior_launch(record).get("runtime")
        runtime_cache = runtime_cache.get("cache") if isinstance(runtime_cache, dict) else None
        by_port = runtime_cache.get("slots_by_port") if isinstance(runtime_cache, dict) else None

        entry_ports: set[int] = set()
        if isinstance(by_port, dict):
            for raw_port, value in by_port.items():
                try:
                    port = int(raw_port)
                except (TypeError, ValueError):
                    continue
                if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                    continue
                entry_ports.add(port)
                _bump(f"http://localhost:{port}", value)

        for entry in stack_prior_launch_entries(record):
            port = entry.get("port")
            if not isinstance(port, int) or port in entry_ports:
                continue
            entry_slots = entry.get("slots")
            if not isinstance(entry_slots, int) or entry_slots <= 0:
                entry_slots = role_slots
            if entry_slots is None:
                continue
            entry_ports.add(port)
            _bump(f"http://localhost:{port}", entry_slots)

        if role_slots is None:
            continue
        # Ports the record declares but has no launch entry for, plus the
        # endpoint URL itself when it is not a localhost port form. Falls back to
        # the role-level count — this is the pre-2026-08-02 behaviour, retained
        # for exactly the rows that have nothing better.
        for port in stack_prior_serving_ports(serving):
            if port not in entry_ports:
                _bump(f"http://localhost:{port}", role_slots)
        endpoint = serving.get("endpoint")
        if isinstance(endpoint, str):
            endpoint_port = None
            try:
                endpoint_port = stack_prior_endpoint_port(serving)
            except ValueError:
                endpoint_port = None
            if endpoint_port is None or endpoint_port not in entry_ports:
                _bump(endpoint, role_slots)
            else:
                _bump(endpoint, limits.get(f"http://localhost:{endpoint_port}", role_slots))
    return limits


def _stack_prior_serves_llama_slots(serving: dict[str, Any]) -> bool:
    """Return True when a serving block identifies a llama-server slots API."""
    binary = serving.get("binary")
    if binary in {"llama.cpp", "ik-pr1744"}:
        return True
    launch = serving.get("launch")
    runtime = launch.get("runtime") if isinstance(launch, dict) else None
    binary_path = runtime.get("binary_path") if isinstance(runtime, dict) else None
    return isinstance(binary_path, str) and Path(binary_path).name == "llama-server"


def live_stack_slot_query_ports(
    path: Path = DEFAULT_OUTPUT,
    *,
    default_launch_only: bool = False,
) -> dict[str, list[int]]:
    """Return live llama-server slot-query ports keyed by canonical role."""
    ports_by_role: dict[str, set[int]] = {}
    records = (
        live_stack_default_launch_role_records(path)
        if default_launch_only
        else live_stack_role_records(path)
    )
    for role, record in records.items():
        serving = stack_prior_serving(record)
        if not _stack_prior_serves_llama_slots(serving):
            continue
        for entry in stack_prior_launch_entries(record):
            if entry.get("alias") is True:
                continue
            port = entry.get("port")
            if isinstance(port, int):
                ports_by_role.setdefault(role, set()).add(port)

    return {
        role: sorted(ports)
        for role, ports in sorted(ports_by_role.items())
        if ports
    }


def live_role_primary_ports(
    role_names: set[str] | frozenset[str],
    path: Path = DEFAULT_OUTPUT,
) -> dict[str, int]:
    """Return one primary serving port per requested live role."""
    ports: dict[str, int] = {}
    for role, record in live_stack_role_records(path).items():
        if role not in role_names:
            continue
        serving = stack_prior_serving(record)
        primary_port = stack_prior_primary_port(serving)
        if primary_port is not None:
            ports[role] = primary_port
    return ports


def live_warm_worker_slots(path: Path = DEFAULT_OUTPUT) -> dict[str, int]:
    """Return live warm worker roles and their stack-prior slot caps."""
    caps: dict[str, int] = {}
    for role, record in live_stack_role_records(path).items():
        if not role.startswith("worker_"):
            continue
        serving = stack_prior_serving(record)
        if serving.get("tier") != "warm":
            continue
        slots = serving.get("slots")
        caps[role] = slots if isinstance(slots, int) and slots > 0 else 1
    return caps


