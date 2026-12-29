"""Registry consistency validator (added 2026-05-09).

Catches the failure modes that cost ~2 hours of debugging on 2026-05-09:

1. **Cross-section conflicts**: a role appears in both `server_mode.roles.X`
   and top-level `roles.X` with disagreeing values for fields the launcher
   reads from one section but the runtime reads from the other (e.g.
   `acceleration.type`). Edits to one path silently no-op.

2. **GGUF/port inconsistency**: two roles share the same `model.full_path`
   (= same llama-server should host them) but declare different `port:`
   values. This was the frontdoor + coder_escalation duplicate that wasted
   36 GB of mlocked weights and ran two competing OMP teams.

3. **YAML duplicate keys at the same path**: PyYAML silently keeps the LAST
   declaration. Detect and reject.

5. **Drafter selection** (DRAFT-SEL-1, 2026-10-01): the drafter a server runs must
   be one its model's master `drafters` list declares, chosen by
   `stack_topology.yaml -> drafter_selection`; see `_check_drafter_selection`.

4. **`numa_ports` / `numa_instances` disagreeing with the declared NUMA
   topology** (added 2026-08-12, handoff P1-5). `server_mode.<role>.numa_ports`
   is the registry's copy of a fleet that `orchestration/stack_topology.yaml`
   (loaded as `scripts.server.stack_numa.NUMA_CONFIG`) owns. Two copies of one
   fleet is how months of NUMA drift went unnoticed: the registry-side copy is
   what `src/registry/model_descriptors.py`, `src/registry/stack_priors.py` and
   `scripts/autopilot/eval_tower.py` turn into backend URLs, so a stale copy
   points eval fan-out and capacity planning at ports nothing is listening on
   — silently, because every consumer just reads the list it was given.

   `scripts/server/stack_manifest.py:validate_declaration_parity()` already
   compares the two for roles the topology KNOWS (it iterates `NUMA_CONFIG`).
   It structurally cannot see the other direction: a registry role that
   declares a fleet the topology has never heard of is skipped by that loop
   entirely. That is the exact shape of the `vision_escalation` phantom fleet
   (ports 8187/8287/8387/8487, declared for a role with no `NUMA_CONFIG`
   entry). This check covers both directions on the file the launcher actually
   loads.

Wire-in (intended): orchestrator_stack.py:cmd_start calls `validate_all` on
the resolved registry path before any RegistryLoader instance, fails fast
on errors.

Wire-in (actual): `scripts/server/stack_commands.py:cmd_start` calls
`validate_or_raise(orchestration/model_registry.yaml)` — the COMPILED LEAN
registry, i.e. the artifact the orchestrator consumes — and returns 2 without
starting anything if it raises.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger(__name__)

# SEC-ART-1 (handoffs/active/model-artifact-integrity.md): every lineup role's GGUF is
# traceable to a pinned upstream revision and a recorded sha256. The three fields live on
# `roles.<role>.model` (they pass through registry_compiler.compile_lean unchanged).
# SEC-ART-1.1 (2026-10-24, lineup backfilled): missing fields on a lineup role are ERRORS by
# default. REGISTRY_ARTIFACT_PINS_STRICT=0 (or strict_artifact_pins=False) is the explicit opt-out
# (warning only); =1 / --strict-artifact-pins forces strict. The registry flag
# runtime_defaults.artifact_integrity.pins_strict does NOT relax this check: it governs only the
# launcher's fingerprint-ledger refusal (SEC-ART-2). MALFORMED values are always errors -- a wrong
# pin is worse than none.
ARTIFACT_PIN_FIELDS = ("hf_repo", "hf_revision", "sha256")
ARTIFACT_PINS_STRICT_ENV = "REGISTRY_ARTIFACT_PINS_STRICT"
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
_ARTIFACT_PIN_SHAPES = {
    "hf_repo": (_HF_REPO_RE, "<org>/<repo>"),
    "hf_revision": (_SHA40_RE, "40 lowercase hex (resolved commit sha, never a branch name)"),
    "sha256": (_SHA64_RE, "64 lowercase hex (file sha256 / HF LFS oid)"),
}


# Fields that, if declared in BOTH `server_mode.X` and `roles.X`,
# must agree across both (or only be declared in one).
# NOTE: `model` and `draft_model` are intentionally NOT here — server_mode
# uses short filename strings while roles uses structured dicts. They're
# different representations by design; comparing them produces noise.
# The model-path consistency check happens separately in
# `_check_gguf_port_consistency` which compares resolved GGUF paths.
_DUAL_DECLARED_CONFLICT_FIELDS = (
    "acceleration",
)


class RegistryValidationError(Exception):
    """Registry violates a consistency invariant."""


def _strict_yaml_load(path: Path) -> dict[str, Any]:
    """Load YAML and reject duplicate keys at the same mapping level.

    PyYAML's default safe_load silently keeps the last value for a duplicate
    key. We override the constructor to raise instead.
    """

    class _StrictLoader(yaml.SafeLoader):
        pass

    def _no_duplicate_keys(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise RegistryValidationError(
                    f"Duplicate key {key!r} at line {key_node.start_mark.line + 1} "
                    f"in {path} (first defined earlier in same mapping)"
                )
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    _StrictLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys
    )

    with path.open("r", encoding="utf-8") as f:
        return yaml.load(f, Loader=_StrictLoader)


def _check_cross_section_conflicts(registry: dict[str, Any]) -> list[str]:
    """Check that role-level fields don't disagree between server_mode and roles sections.

    The registry layout is:
        server_mode:
          <role_name>:    # launch config: port, slots, model, draft_model, acceleration, ...
          ...
        roles:
          <role_name>:    # model metadata: tier, description, model, acceleration, ...
          ...

    Both sections may declare overlapping fields. They MUST agree (or the field
    must only live in one section).
    """
    errors: list[str] = []
    server_mode = registry.get("server_mode") or {}
    top_roles = registry.get("roles") or {}

    # server_mode keys are role names directly (not nested under 'roles').
    # Filter to dict values only (other server_mode keys may be scalar config).
    server_roles = {k: v for k, v in server_mode.items() if isinstance(v, dict) and k in top_roles}

    for role in sorted(server_roles):
        s = server_roles[role]
        t = top_roles.get(role) or {}
        for field in _DUAL_DECLARED_CONFLICT_FIELDS:
            if field in s and field in t and s[field] != t[field]:
                # For acceleration we compare type (the most-load-bearing key);
                # avoids spurious conflicts on benchmark-date or notes fields.
                if field == "acceleration":
                    s_type = s[field].get("type") if isinstance(s[field], dict) else None
                    t_type = t[field].get("type") if isinstance(t[field], dict) else None
                    if s_type == t_type:
                        continue
                    errors.append(
                        f"role {role!r}: acceleration.type disagrees between "
                        f"server_mode.{role}.acceleration ({s_type!r}) and "
                        f"roles.{role}.acceleration ({t_type!r}). "
                        f"Pick one source of truth; remove the other section's "
                        f"acceleration block. Today's RegistryLoader reads roles.X."
                    )
                else:
                    errors.append(
                        f"role {role!r}: {field!r} disagrees between sections. "
                        f"server_mode.{role}.{field} = {s[field]!r:.80}; "
                        f"roles.{role}.{field} = {t[field]!r:.80}. "
                        f"Pick one section as authoritative."
                    )
    return errors


def _check_gguf_port_consistency(registry: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    by_model: dict[str, list[tuple[str, int]]] = defaultdict(list)

    # server_mode keys are role names directly. Filter to dict values.
    server_mode = registry.get("server_mode") or {}
    top_roles = registry.get("roles") or {}
    server_roles = {k: v for k, v in server_mode.items() if isinstance(v, dict)}

    for role, cfg in server_roles.items():
        if not isinstance(cfg, dict):
            continue
        port = cfg.get("port")
        if port is None:
            continue
        # Look up the model path: prefer server_mode.roles.X.model_path,
        # fall back to top-level roles.X.model.path or .full_path.
        model_path = cfg.get("model_path") or cfg.get("model")
        if not model_path or not isinstance(model_path, str):
            top = top_roles.get(role) or {}
            model_field = top.get("model")
            if isinstance(model_field, dict):
                model_path = model_field.get("path") or model_field.get("full_path")
        if model_path and isinstance(model_path, str):
            by_model[model_path].append((role, int(port)))

    for model_path, role_ports in by_model.items():
        ports = {p for _, p in role_ports}
        if len(ports) > 1:
            roles_list = ", ".join(f"{r}:{p}" for r, p in sorted(role_ports))
            errors.append(
                f"GGUF {model_path.split('/')[-1]!r} is declared with "
                f"multiple ports ({sorted(ports)}). Roles: {roles_list}. "
                f"Same-GGUF roles must share one llama-server (same port); "
                f"set one canonical port for the whole group."
            )
    return errors


def _load_numa_config() -> dict[str, Any]:
    """The declared NUMA topology, as the launcher sees it.

    Deliberately NOT a second YAML reader over `stack_topology.yaml`: this
    imports the same `NUMA_CONFIG` object every other consumer imports, so a
    change to how the topology is loaded (cpu-shape expansion, field
    validation, the `full_instance_idx` convention) cannot drift away from this
    guard. A local re-parse would be a fourth copy of the topology, which is
    the defect class this check exists to catch.

    Raises on failure. There is no fallback table and no `except: return {}` —
    a cross-check that silently degrades to "no topology, therefore no
    disagreement" passes hardest exactly when the topology is broken.
    """
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from scripts.server.stack_numa import NUMA_CONFIG  # noqa: PLC0415

    return NUMA_CONFIG


def _topology_fleet_ports(cfg: dict[str, Any]) -> list[int]:
    """The topology's `numa_ports` projection for ONE role.

    The registry's `numa_ports` is the launcher's instance list MINUS the full
    instance (a role with no `full_instance_idx` has no full instance to
    remove). Kept identical to `stack_manifest._launcher_declarations`, which
    computes the same projection for the parity guard — if the two ever compute
    it differently, one of them is wrong about what the registry means.
    """
    instances = cfg.get("instances") or []
    full_idx = cfg.get("full_instance_idx")
    return [
        instance[1]
        for idx, instance in enumerate(instances)
        if full_idx is None or idx != full_idx
    ]


def _bind_role_to_topology(
    role: str, cfg: dict[str, Any], numa_config: dict[str, Any]
) -> str | None:
    """Resolve a registry `server_mode` row to the topology role it governs.

    Mirrors `stack_manifest.master_server_row` / `stack_priors._server_for_role`
    in reverse, with the same precedence: a row governs the topology role of the
    same name, else the role named by its `model_role`, else a role listed in
    its `shared_with` aliases. `None` = the topology has never heard of this
    row (which is only a defect if the row declares a fleet).
    """
    if role in numa_config:
        return role
    model_role = cfg.get("model_role")
    if isinstance(model_role, str) and model_role in numa_config:
        return model_role
    shared_with = cfg.get("shared_with")
    if isinstance(shared_with, list):
        for alias in shared_with:
            if isinstance(alias, str) and alias in numa_config:
                return alias
    return None


def _check_numa_ports_vs_topology(
    registry: dict[str, Any], numa_config: dict[str, Any] | None = None
) -> list[str]:
    """Cross-check `server_mode.<role>.numa_ports` against the NUMA topology.

    `numa_config` is injectable so a test can drive a synthetic topology; the
    default is the live `NUMA_CONFIG` the launcher itself imports.
    """
    errors: list[str] = []

    if numa_config is None:
        try:
            numa_config = _load_numa_config()
        except Exception as exc:  # noqa: BLE001 — report, never skip
            return [
                f"numa_ports cross-check could not load the declared topology "
                f"({type(exc).__name__}: {exc}). The check is NOT optional: "
                f"treat an unloadable topology as a failed registry, not as a "
                f"registry with nothing to disagree with."
            ]

    if not numa_config:
        return [
            "numa_ports cross-check: the declared NUMA topology is EMPTY. "
            "An empty topology makes every registry fleet vacuously consistent; "
            "refusing instead."
        ]

    from src.registry.surface_derivation import validate_alias_numa

    try:
        validate_alias_numa(registry, numa_config)
    except ValueError as exc:
        errors.append(str(exc))

    server_mode = registry.get("server_mode") or {}
    server_roles = {k: v for k, v in server_mode.items() if isinstance(v, dict)}

    for role in sorted(server_roles):
        cfg = server_roles[role]
        declared_ports = cfg.get("numa_ports")
        declared_count = cfg.get("numa_instances")
        topo_role = _bind_role_to_topology(role, cfg, numa_config)

        if topo_role is None:
            if declared_ports is not None or declared_count is not None:
                errors.append(
                    f"role {role!r} declares numa_ports={declared_ports!r} / "
                    f"numa_instances={declared_count!r} but the NUMA topology "
                    f"(stack_topology.yaml numa_config) has NO entry for it, nor "
                    f"for its model_role/shared_with bindings. A fleet nothing "
                    f"launches is a phantom: either add the topology entry or "
                    f"delete the declaration."
                )
            continue

        topo_cfg = numa_config[topo_role]
        expected_ports = _topology_fleet_ports(topo_cfg)
        instance_ports = [instance[1] for instance in (topo_cfg.get("instances") or [])]
        where = (
            f"role {role!r}"
            if topo_role == role
            else f"role {role!r} (topology role {topo_role!r})"
        )

        if declared_ports is not None:
            if not isinstance(declared_ports, list) or not all(
                isinstance(p, int) and not isinstance(p, bool) for p in declared_ports
            ):
                errors.append(
                    f"{where}: numa_ports must be a list of ints, got "
                    f"{declared_ports!r}."
                )
            else:
                if len(set(declared_ports)) != len(declared_ports):
                    errors.append(
                        f"{where}: numa_ports {declared_ports!r} contains duplicate "
                        f"ports; one port is one llama-server instance."
                    )
                if sorted(declared_ports) != sorted(expected_ports):
                    errors.append(
                        f"{where}: numa_ports {sorted(declared_ports)!r} disagrees "
                        f"with the NUMA topology, which declares "
                        f"{sorted(expected_ports)!r} for {topo_role!r} "
                        f"(instances {instance_ports!r}, full_instance_idx="
                        f"{topo_cfg.get('full_instance_idx')!r}). "
                        f"stack_topology.yaml owns the fleet; the registry copy "
                        f"must be a projection of it, never an independent claim."
                    )
                if isinstance(declared_count, int) and not isinstance(declared_count, bool):
                    if declared_count != len(declared_ports):
                        errors.append(
                            f"{where}: numa_instances={declared_count} but "
                            f"numa_ports has {len(declared_ports)} entries "
                            f"({declared_ports!r}). numa_instances is the length "
                            f"of numa_ports, not a second opinion about it."
                        )
        elif declared_count is not None:
            if declared_count != len(expected_ports):
                errors.append(
                    f"{where}: numa_instances={declared_count!r} but the NUMA "
                    f"topology declares {len(expected_ports)} non-full "
                    f"instance(s) {expected_ports!r} for {topo_role!r}."
                )
        elif len(instance_ports) > 1:
            errors.append(
                f"{where}: the NUMA topology declares {len(instance_ports)} "
                f"instances {instance_ports!r} but the registry declares no "
                f"numa_ports. Consumers that fan out over numa_ports "
                f"(model_descriptors, stack_priors, eval_tower) then see ONE "
                f"backend and collapse to it silently — declare "
                f"numa_ports: {expected_ports!r}."
            )

        primary = cfg.get("port")
        if isinstance(primary, int) and not isinstance(primary, bool) and instance_ports:
            full_idx = topo_cfg.get("full_instance_idx")
            if full_idx is not None and 0 <= full_idx < len(instance_ports):
                if primary != instance_ports[full_idx]:
                    errors.append(
                        f"{where}: port {primary} is not the topology's full "
                        f"instance port {instance_ports[full_idx]} "
                        f"(full_instance_idx={full_idx}, instances "
                        f"{instance_ports!r}). The primary port must address the "
                        f"full-speed instance."
                    )
            elif primary not in instance_ports:
                errors.append(
                    f"{where}: port {primary} is not one of the topology's "
                    f"instance ports {instance_ports!r} for {topo_role!r}."
                )

    return errors


def _check_drafter_selection(
    registry: dict[str, Any], topology_path: Path | None = None
) -> list[str]:
    """DRAFT-SEL-1/2 over the COMPILED lean registry (the file cmd_start validates).

    * topology selects a drafter the model's `drafters` list does not contain -> error
    * a launching server whose model lists >1 drafter and has no selection -> error
    * the lean's projected drafter differs from what topology selects, or its spec
      fields differ from the master recipe (stale or hand-edited lean) -> error
    * conflicting legacy drafter fields across sections, aliases, `draft_max`/`k`,
      or `spec_overrides` -> error

    Hand-carried drafter fields are caught one hop earlier, in compile_lean, because
    after projection they are indistinguishable from the projection's own output.
    """
    from src.registry.drafter_selection import (
        DrafterSelectionError,
        check_legacy_drafter_conflicts,
        check_lean,
        load_drafter_selection,
    )

    try:
        selection = load_drafter_selection(topology_path)
    except DrafterSelectionError as exc:
        return [f"drafter_selection: {exc}"]
    errors = check_lean(registry, selection)
    errors.extend(check_legacy_drafter_conflicts(registry, topology_path=topology_path))
    return errors


def _collect_model_strings(cfg: dict[str, Any], role_cfg: dict[str, Any]) -> list[str]:
    """Extract model name/path strings from a server_mode or roles entry."""
    values: list[str] = []
    for raw in (cfg.get("model"), cfg.get("model_path")):
        if isinstance(raw, str):
            values.append(raw)
        elif isinstance(raw, dict):
            for key in ("name", "path", "full_path"):
                if isinstance(raw.get(key), str):
                    values.append(raw[key])
    role_model = role_cfg.get("model") if isinstance(role_cfg, dict) else None
    if isinstance(role_model, str):
        values.append(role_model)
    elif isinstance(role_model, dict):
        for key in ("name", "path", "full_path"):
            if isinstance(role_model.get(key), str):
                values.append(role_model[key])
    return values


def _is_rocm_device(device: Any) -> bool:
    return isinstance(device, str) and device.strip().lower().startswith("rocm")


def _is_zero_ngl(ngl: Any) -> bool:
    return ngl == 0 and not isinstance(ngl, bool) or (
        isinstance(ngl, str) and ngl.strip() == "0"
    )


def _check_gpu_only_roles(
    registry: dict[str, Any], numa_config: dict[str, Any] | None = None
) -> list[str]:
    """Verify GPU-only roles (``gpu_only: true`` or Qwen3.8-27B) never use a CPU-only surface."""
    errors: list[str] = []
    server_mode = registry.get("server_mode") or {}
    top_roles = registry.get("roles") or {}
    server_roles = {k: v for k, v in server_mode.items() if isinstance(v, dict)}

    profile_gpu_only_roles: set[str] = set()
    ckp = registry.get("champion_kernel_profiles") or {}
    profiles = ckp.get("profiles") if isinstance(ckp, dict) else None
    if isinstance(profiles, dict):
        for prof_name, prof_cfg in sorted(profiles.items()):
            if not isinstance(prof_cfg, dict):
                continue
            prof_roles = prof_cfg.get("roles")
            if not isinstance(prof_roles, dict):
                continue
            for r_name, r_cfg in sorted(prof_roles.items()):
                if not isinstance(r_cfg, dict):
                    continue
                r_models = [
                    str(v)
                    for v in (r_cfg.get("model"), r_cfg.get("model_path"))
                    if isinstance(v, str)
                ]
                is_27b = any("qwen3.8-27b" in m.lower() for m in r_models)
                if r_cfg.get("gpu_only") is True or is_27b:
                    profile_gpu_only_roles.add(r_name)
                    r_dev = r_cfg.get("device")
                    r_surface = r_cfg.get("surface")
                    r_flags = r_cfg.get("flags") if isinstance(r_cfg.get("flags"), dict) else {}
                    r_ngl = r_flags.get("ngl")
                    if not _is_rocm_device(r_dev):
                        errors.append(
                            f"champion_kernel_profiles.profiles.{prof_name}.roles.{r_name}: "
                            f"GPU-only role must declare a ROCm device (got {r_dev!r})."
                        )
                    if r_surface is not None and "cpu_" in str(r_surface).lower():
                        errors.append(
                            f"champion_kernel_profiles.profiles.{prof_name}.roles.{r_name}: "
                            f"GPU-only role cannot target CPU surface {r_surface!r}."
                        )
                    if r_ngl is not None and _is_zero_ngl(r_ngl):
                        errors.append(
                            f"champion_kernel_profiles.profiles.{prof_name}.roles.{r_name}: "
                            f"GPU-only role cannot set flags.ngl={r_ngl!r}."
                        )

    if numa_config is None:
        try:
            numa_config = _load_numa_config()
        except Exception:  # noqa: BLE001 — _check_numa_ports_vs_topology reports unloadable topology
            numa_config = {}

    for role, cfg in sorted(server_roles.items()):
        model_role = cfg.get("model_role")
        role_cfg: dict[str, Any] = {}
        if isinstance(model_role, str) and isinstance(top_roles.get(model_role), dict):
            role_cfg = top_roles[model_role]
        elif isinstance(top_roles.get(role), dict):
            role_cfg = top_roles[role]

        mem = role_cfg.get("memory") if isinstance(role_cfg.get("memory"), dict) else {}
        strict_gpu_mem = (
            mem.get("gpu_only_candidate") is True and mem.get("cpu_only_candidate") is False
        )
        explicit_gpu_only = (
            cfg.get("gpu_only") is True
            or role_cfg.get("gpu_only") is True
            or role in profile_gpu_only_roles
        )
        model_strings = _collect_model_strings(cfg, role_cfg)
        is_27b = any("qwen3.8-27b" in m.lower() for m in model_strings)

        if not (explicit_gpu_only or strict_gpu_mem or is_27b):
            continue

        raw_dev = cfg.get("device")
        raw_ngl = cfg.get("ngl")
        raw_surface = cfg.get("surface")
        if raw_dev is not None and not _is_rocm_device(raw_dev):
            errors.append(
                f"server_mode.{role}: GPU-only role cannot set device={raw_dev!r}; "
                "must use a ROCm device."
            )
            continue
        if raw_ngl is not None and _is_zero_ngl(raw_ngl):
            errors.append(
                f"server_mode.{role}: GPU-only role cannot set ngl={raw_ngl!r} "
                "(CPU-only launch surface is forbidden)."
            )
            continue
        if raw_surface is not None and "cpu_" in str(raw_surface).lower():
            errors.append(
                f"server_mode.{role}: GPU-only role cannot target CPU surface {raw_surface!r}."
            )
            continue

        alias_of = cfg.get("alias_of")
        if isinstance(alias_of, str) and alias_of:
            if alias_of not in server_roles:
                errors.append(
                    f"server_mode.{role}: GPU-only role alias_of={alias_of!r} is missing "
                    "from server_mode; cannot verify GPU launch surface."
                )
                continue
            effective_role = alias_of
            effective_cfg = server_roles[alias_of]
            where = f"server_mode.{role} (alias_of {alias_of!r})"
        else:
            effective_role = role
            effective_cfg = cfg
            where = f"server_mode.{role}"

        eff_dev = effective_cfg.get("device")
        eff_ngl = effective_cfg.get("ngl")
        eff_surface = effective_cfg.get("surface")
        if not _is_rocm_device(eff_dev):
            errors.append(
                f"{where}: GPU-only role (model_role={model_role!r}) must declare a "
                f"ROCm device (got device={eff_dev!r}); CPU-only launch surfaces are forbidden."
            )
        if eff_ngl is not None and _is_zero_ngl(eff_ngl):
            errors.append(
                f"{where}: GPU-only role cannot set ngl={eff_ngl!r} "
                "(CPU-only launch surface is forbidden)."
            )
        if eff_surface is not None and "cpu_" in str(eff_surface).lower():
            errors.append(
                f"{where}: GPU-only role cannot target CPU surface {eff_surface!r}."
            )

        if numa_config:
            topo_role = _bind_role_to_topology(effective_role, effective_cfg, numa_config)
            if topo_role is not None:
                topo_cfg = numa_config[topo_role]
                if not topo_cfg.get("gpu_host_lane"):
                    errors.append(
                        f"{where}: GPU-only role binds to CPU-only NUMA topology entry "
                        f"{topo_role!r} (gpu_host_lane is not true)."
                    )

    return errors


def artifact_pins_strict_from_env() -> bool:
    return os.environ.get(ARTIFACT_PINS_STRICT_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def validator_artifact_pins_strict() -> bool:
    """SEC-ART-1.1: strict unless REGISTRY_ARTIFACT_PINS_STRICT is an explicit off value (0/false/no/off).

    Deliberately ignores ``runtime_defaults.artifact_integrity.pins_strict`` (the launcher's ledger switch):
    a lineup role without hf_repo/hf_revision/sha256 is a registry defect whether or not the fingerprint
    ledger has been registered yet.
    """
    return os.environ.get(ARTIFACT_PINS_STRICT_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def check_artifact_pins(registry: dict[str, Any]) -> tuple[list[str], list[str]]:
    """SEC-ART-1 over the registry's `roles`. Returns (malformed, missing).

    Lineup roles = roles with a local GGUF (`model.path` ending `.gguf`). `malformed` lists a
    present-but-invalid hf_repo/hf_revision/sha256; `missing` lists absent ones (null counts as
    absent). Callers decide whether `missing` is a warning or an error.
    """
    malformed: list[str] = []
    missing: list[str] = []
    for role, cfg in sorted((registry.get("roles") or {}).items()):
        model = cfg.get("model") if isinstance(cfg, dict) else None
        if not isinstance(model, dict):
            continue
        path = model.get("path") or model.get("full_path")
        if not (isinstance(path, str) and path.endswith(".gguf")):
            continue
        absent = []
        for field in ARTIFACT_PIN_FIELDS:
            value = model.get(field)
            if value is None or value == "":
                absent.append(field)
                continue
            pattern, shape = _ARTIFACT_PIN_SHAPES[field]
            if not (isinstance(value, str) and pattern.match(value)):
                malformed.append(f"roles.{role}.model.{field}={value!r} is not {shape}")
        if absent:
            missing.append(f"roles.{role}.model lacks {', '.join(absent)} ({path.rsplit('/', 1)[-1]})")
        # SEC-ART-2: a split GGUF pins its non-first shards by basename.
        shards = model.get("shard_sha256")
        if shards is not None:
            if not isinstance(shards, dict):
                malformed.append(f"roles.{role}.model.shard_sha256 must be a mapping basename -> 64-hex sha256")
            else:
                for name, digest in shards.items():
                    if not (isinstance(digest, str) and _SHA64_RE.match(digest)):
                        malformed.append(f"roles.{role}.model.shard_sha256[{name!r}]={digest!r} is not 64 lowercase hex")
    return malformed, missing


def _has_gguf_model(cfg: dict[str, Any]) -> bool:
    model = cfg.get("model")
    path = model.get("path") if isinstance(model, dict) else model
    return isinstance(path, str) and path.endswith(".gguf")


def check_template_pins(registry: dict[str, Any]) -> tuple[list[str], list[str]]:
    """SEC-ART-4 over ``server_mode`` (the launched servers). Returns (malformed, missing).

    The pin is ``server_mode.<role>.chat_template.served_template_sha256`` (64 lowercase hex): the sha256 of
    the EFFECTIVE template (``chat_template_file`` bytes, else the GGUF's embedded template). The 12-hex
    ``served_template_sha256_12`` read by the effort-certification check must be its prefix. Shape errors
    are always errors; an absent pin on an alias-free GGUF-serving role is ``missing``.
    """
    malformed: list[str] = []
    missing: list[str] = []
    for role, cfg in sorted((registry.get("server_mode") or {}).items()):
        if not isinstance(cfg, dict) or not _has_gguf_model(cfg):
            continue
        block = cfg.get("chat_template")
        pin = block.get("served_template_sha256") if isinstance(block, dict) else None
        if pin is None:
            if not cfg.get("alias_of"):
                missing.append(f"server_mode.{role}.chat_template.served_template_sha256")
            continue
        if not (isinstance(pin, str) and _SHA64_RE.match(pin)):
            malformed.append(f"server_mode.{role}.chat_template.served_template_sha256={pin!r} is not 64 lowercase hex")
            continue
        short = block.get("served_template_sha256_12")
        if short is not None and str(short) != pin[:12]:
            malformed.append(
                f"server_mode.{role}.chat_template.served_template_sha256_12={short!r} != first 12 of the 64-hex pin"
            )
    return malformed, missing


def check_template_date_pins(registry: dict[str, Any]) -> tuple[list[str], list[str]]:
    """EV-DATE-PIN-1 over ``server_mode``. Returns (malformed, warnings).

    Warns on any served or eval role whose ``chat_template.template_reads_date`` is True (directly
    or inherited via ``alias_of``) without a non-empty ``chat_template_kwargs.date_string`` pin.
    A non-boolean ``template_reads_date`` value is reported in ``malformed`` (error).
    """
    from src.registry import artifact_integrity as _ai

    malformed: list[str] = []
    warnings: list[str] = []
    server_mode = registry.get("server_mode") or {}
    if not isinstance(server_mode, dict):
        return malformed, warnings

    reads_by_role: dict[str, bool] = {}
    for role, cfg in sorted(server_mode.items()):
        if not isinstance(cfg, dict):
            continue
        block = cfg.get("chat_template")
        if not isinstance(block, dict) or "template_reads_date" not in block:
            continue
        val = block.get("template_reads_date")
        if not isinstance(val, bool):
            malformed.append(
                f"server_mode.{role}.chat_template.template_reads_date={val!r} must be a boolean"
            )
            continue
        reads_by_role[role] = val

    for role, cfg in sorted(server_mode.items()):
        if not isinstance(cfg, dict):
            continue
        alias_of = cfg.get("alias_of") if isinstance(cfg.get("alias_of"), str) else None
        reads = reads_by_role.get(role)
        if reads is None and alias_of:
            reads = reads_by_role.get(alias_of)
        if reads is not True:
            continue
        pinned = _ai.date_pinned(registry, role) or (bool(alias_of) and _ai.date_pinned(registry, alias_of))
        if not pinned:
            host_note = f" (inherited from alias host {alias_of!r})" if alias_of and role not in reads_by_role else ""
            warnings.append(
                f"role {role!r}{host_note}: chat_template.template_reads_date is true but "
                f"server_mode.{role}.chat_template_kwargs.{_ai.DATE_PIN_KEY} is not pinned; "
                "llama-server fills wall-clock date inputs (eval inputs drift)"
            )
    return malformed, warnings


# ---------------------------------------------------------------------------
# zero_gemma runtime guard (orchestration/review_plane_knobs.yaml promoted_profile)
# ---------------------------------------------------------------------------
class ZeroGemmaViolationError(ValueError):
    """A non-embedder role resolves to a Gemma model while zero_gemma is on."""


_GEMMA_RE = re.compile(r"gemma", re.IGNORECASE)
_EMBEDDINGGEMMA_RE = re.compile(r"embeddinggemma(?:[-_]?2)?(?:[-_]?300m)?", re.IGNORECASE)
_REVIEW_PLANE_KNOBS_PATH = _REPO_ROOT / "orchestration" / "review_plane_knobs.yaml"


def is_gemma_model_ref(text: str | None) -> bool:
    """True if a model name/path/family string mentions Gemma (case-insensitive)."""
    return bool(text) and _GEMMA_RE.search(str(text)) is not None


def is_embedder_gemma_exempt(role: str, model_ref: str | None = None) -> bool:
    """Only embedder / embedder_gpu / embedder_* roles running embeddinggemma* are exempt."""
    r = (role or "").strip().lower()
    if not (r == "embedder" or r.startswith("embedder_")):
        return False
    if not model_ref:
        return True
    name = Path(str(model_ref)).name
    return _EMBEDDINGGEMMA_RE.search(name) is not None and "embeddinggemma" in name.lower()


def load_zero_gemma_policy(knobs_path: Path | None = None) -> bool:
    """Read zero_gemma from review_plane_knobs.yaml; fail closed (True) if absent/unreadable."""
    path = Path(knobs_path) if knobs_path else _REVIEW_PLANE_KNOBS_PATH
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        value = (doc.get("promoted_profile") or {}).get("zero_gemma", doc.get("zero_gemma", True))
    except (OSError, yaml.YAMLError, AttributeError):
        return True
    return bool(value)


def assert_zero_gemma_role(
    role: str,
    model_ref: str | None,
    *,
    zero_gemma_enabled: bool | None = None,
    knobs_path: Path | None = None,
) -> None:
    """Raise ZeroGemmaViolationError if a non-exempt role resolves to a Gemma model."""
    enabled = load_zero_gemma_policy(knobs_path) if zero_gemma_enabled is None else zero_gemma_enabled
    if enabled and is_gemma_model_ref(model_ref) and not is_embedder_gemma_exempt(role, model_ref):
        raise ZeroGemmaViolationError(
            f"zero_gemma violation: role {role!r} resolves to Gemma model {model_ref!r}"
        )


def check_zero_gemma_roles(
    roles: Mapping[str, Any],
    *,
    zero_gemma_enabled: bool | None = None,
    knobs_path: Path | None = None,
) -> list[str]:
    """Check {role: model_ref | {model_path/path/model_id/...}} entries; return error strings."""
    enabled = load_zero_gemma_policy(knobs_path) if zero_gemma_enabled is None else zero_gemma_enabled
    errors: list[str] = []
    if not enabled:
        return errors
    for role, cfg in (roles or {}).items():
        refs: list[str] = []
        if isinstance(cfg, str):
            refs = [cfg]
        elif isinstance(cfg, Mapping):
            for k in ("model_path", "path", "model_id", "model", "gguf", "name"):
                v = cfg.get(k)
                if isinstance(v, str):
                    refs.append(v)
        for ref in refs:
            try:
                assert_zero_gemma_role(str(role), ref, zero_gemma_enabled=True)
            except ZeroGemmaViolationError as exc:
                errors.append(str(exc))
    return errors


def _check_zero_gemma(registry: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for section in ("roles", "server_mode"):
        block = registry.get(section)
        if isinstance(block, dict):
            errs += [f"zero_gemma ({section}): {e}" for e in check_zero_gemma_roles(block)]
    return errs


def validate_all(
    registry_path: str | Path, *, strict_artifact_pins: bool | None = None
) -> list[str]:
    """Run all checks. Returns list of error strings. Empty list = OK.

    Caller should print the errors and exit non-zero if any returned.

    `strict_artifact_pins=None` means strict unless REGISTRY_ARTIFACT_PINS_STRICT is set to an off
    value (`validator_artifact_pins_strict`); strict makes missing pin fields errors, lax logs one
    aggregated warning (see `check_artifact_pins`).
    """
    path = Path(registry_path)
    if not path.exists():
        return [f"registry not found: {path}"]

    registry = _strict_yaml_load(path)  # may raise RegistryValidationError on dup keys

    errors: list[str] = []
    errors += _check_cross_section_conflicts(registry)
    errors += _check_gguf_port_consistency(registry)
    errors += _check_numa_ports_vs_topology(registry)
    errors += _check_drafter_selection(registry)
    errors += _check_gpu_only_roles(registry)
    errors += _check_zero_gemma(registry)
    from src.registry import artifact_integrity as _ai
    from src.registry.artifact_review import check_uploader_review

    strict = validator_artifact_pins_strict() if strict_artifact_pins is None else strict_artifact_pins
    malformed, missing = check_artifact_pins(registry)
    errors += [f"artifact pin: {m}" for m in malformed]
    if strict:
        errors += [f"artifact pin (strict): {m}" for m in missing]
    elif missing:
        log.warning(
            "SEC-ART-1: %d lineup role(s) lack hf_repo/hf_revision/sha256 pins "
            "(warning only because %s is off; strict is the default): %s",
            len(missing), ARTIFACT_PINS_STRICT_ENV, "; ".join(missing),
        )
    t_malformed, t_missing = check_template_pins(registry)
    errors += [f"template pin: {m}" for m in t_malformed]
    if _ai.strict_enabled(_ai.TEMPLATE_PINS_STRICT, registry):
        errors += [f"template pin (strict): {m}" for m in t_missing]
    elif t_missing:
        log.warning(
            "SEC-ART-4: %d launched role(s) lack served_template_sha256 (warning until backfill; "
            "%s=1 makes this fatal): %s",
            len(t_missing), _ai.TEMPLATE_PINS_STRICT[0], "; ".join(t_missing),
        )
    d_malformed, d_warnings = check_template_date_pins(registry)
    errors += [f"template date pin: {m}" for m in d_malformed]
    for w in d_warnings:
        log.warning("EV-DATE-PIN-1: %s", w)
    r_errors, r_warnings = check_uploader_review(registry, strict=strict)
    errors += [f"artifact review: {m}" for m in r_errors]
    for w in r_warnings:
        log.warning("SEC-ART-3: %s", w)
    return errors


def validate_or_raise(registry_path: str | Path) -> None:
    """Validate; on any error, raise RegistryValidationError with combined message."""
    errors = validate_all(registry_path)
    if errors:
        joined = "\n  - ".join(errors)
        raise RegistryValidationError(
            f"Registry validation failed for {registry_path}:\n  - {joined}"
        )


if __name__ == "__main__":
    # `sys` is imported at module scope (the topology cross-check needs it on
    # sys.path); the former local `import sys` here would shadow it.
    _args = [a for a in sys.argv[1:] if a != "--strict-artifact-pins"]
    target = _args[0] if _args else (
        str(_REPO_ROOT / "orchestration/model_registry.yaml")
    )
    logging.basicConfig(format="WARN: %(message)s")
    try:
        errors = validate_all(
            target, strict_artifact_pins=True if "--strict-artifact-pins" in sys.argv else None
        )
    except RegistryValidationError as exc:
        print(f"FAIL: {exc}")
        sys.exit(2)
    if errors:
        print(f"FAIL: {len(errors)} validation error(s) in {target}:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print(f"OK: {target}")
