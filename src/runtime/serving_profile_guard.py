"""Fail-closed serving-profile guard for epyc-orchestrator launchers and benchmarks.

Bridges this repo to ``epyc-inference-research/scripts/utils/serving_profile.py``
(the executable serving-profile contract) without importing it as a package:

* The research module is loaded by file path via ``importlib``. Override the
  location with ``EPYC_SERVING_PROFILE_PATH``. If it is absent (isolated
  checkout) or fails to import, every launch-contract guard still runs from the
  self-contained checks below; only catalog/registry profile resolution and the
  delegated helpers fall back to equivalent local implementations.

Guards (all raise :class:`ServingContractError` carrying a stable ``code``):

``GPU_ONLY_27B``                 27B model on CPU (``--device none|cpu``, ``-ngl 0``).
``VARIABLE_DRAFT_GRAPH_THRASH``  GPU/ROCm/hybrid ``draft-mtp`` with draft p_min > 0
                                 (CPU ``p_min`` such as 0.75 is legal).
``LEGACY_BIN_DIR``               ``llama.cpp/build/bin`` or ``build-hip/bin`` in argv/LD path.
``CONFIG_REGRESSION``            post-launch: tps below floor, missing required witness
                                 log, or a forbidden silent-disable log line.
``UNKNOWN_SLOT``                 region-lock slot cannot be derived.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
import re
import shlex
import sys
from types import ModuleType
from typing import Any, Sequence

ORCH_ROOT = Path(__file__).resolve().parents[2]
REGION_LOCK_BIN = str(ORCH_ROOT / "scripts" / "region-lock")
DEFAULT_SERVING_PROFILE_PATH = Path(
    "/mnt/raid0/llm/epyc-inference-research/scripts/utils/serving_profile.py"
)
SERVING_PROFILE_PATH_ENV = "EPYC_SERVING_PROFILE_PATH"
ALLOW_THRASH_ENV = "EPYC_ALLOW_VARIABLE_DRAFT_GRAPH_THRASH"
USE_REGION_LOCK_ENV = "EPYC_USE_REGION_LOCK"
REGION_LOCK_SLOTS = ("mi210-run", "node1-24t", "nodes23-48t", "fullbox-96t", "orch-light")

_LEGACY_BIN_RE = re.compile(r"(?:^|/)llama\.cpp/build(?:-hip)?/bin(?:/|$)")
_P_MIN_FLAGS = ("--draft-p-min", "--spec-draft-p-min")
_SPEC_TYPE_FLAGS = ("--spec-type", "--spec-draft-type")
_NGL_FLAGS = ("-ngl", "--n-gpu-layers", "--gpu-layers")
_DEVICE_FLAGS = ("--device", "-dev")
_MODEL_FLAGS = ("-m", "--model")
_GPU_DEVICE_RE = re.compile(r"rocm|hip|cuda|vulkan|gpu|mi210", re.IGNORECASE)
_CPU_DEVICES = ("", "none", "cpu")
_MODEL_27B_RE = re.compile(r"(?<![0-9])27b(?![a-z0-9])", re.IGNORECASE)

# Mirrors serving_profile._GLOBAL_FORBIDDEN_LOG_PATTERNS (used when it is absent).
GLOBAL_FORBIDDEN_LOG_PATTERNS = (
    "without LLAMA_LSA_CPU_MAP: disabled",
    "HIP graphs disabled",
    "HIP graph capture disabled",
    "falling back to CPU",
)


class ServingContractError(ValueError):
    """Fail-closed serving contract violation."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


# --------------------------------------------------------------------------- #
# Research module loading
# --------------------------------------------------------------------------- #
_MODULE_CACHE: dict[str, ModuleType | None] = {}


def load_serving_profile(path: str | os.PathLike[str] | None = None) -> ModuleType | None:
    """Load the research ``serving_profile`` module by path; ``None`` if unavailable."""
    resolved = str(path or os.environ.get(SERVING_PROFILE_PATH_ENV) or DEFAULT_SERVING_PROFILE_PATH)
    if resolved in _MODULE_CACHE:
        return _MODULE_CACHE[resolved]
    module: ModuleType | None = None
    if Path(resolved).is_file():
        name = f"_epyc_serving_profile_{abs(hash(resolved))}"
        try:
            spec = importlib.util.spec_from_file_location(name, resolved)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module  # dataclasses resolve cls.__module__ here
                try:
                    spec.loader.exec_module(module)
                except BaseException:
                    sys.modules.pop(name, None)
                    raise
        except Exception:
            module = None
    _MODULE_CACHE[resolved] = module
    return module


def _wrap_research_error(exc: Exception) -> ServingContractError:
    code = getattr(exc, "code", None)
    if isinstance(code, str):
        return ServingContractError(code, getattr(exc, "message", str(exc)))
    return ServingContractError("SERVING_PROFILE_ERROR", str(exc))


# --------------------------------------------------------------------------- #
# Launch contract
# --------------------------------------------------------------------------- #
def _tokens(cmd: Sequence[str] | str) -> list[str]:
    return shlex.split(cmd) if isinstance(cmd, str) else [str(t) for t in cmd]


def _flag_value(argv: list[str], names: Sequence[str]) -> str | None:
    """Last value of any of ``names`` (``--flag v`` or ``--flag=v``)."""
    found: str | None = None
    for i, tok in enumerate(argv):
        for name in names:
            if tok == name and i + 1 < len(argv):
                found = argv[i + 1]
            elif tok.startswith(name + "=") and name.startswith("--"):
                found = tok.split("=", 1)[1]
    return found


def _as_float(raw: str | None) -> float | None:
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None


def _is_gpu_device(device: str | None) -> bool:
    if device is None:
        return False
    names = [d.strip().lower() for d in device.split(",")]
    return any(n not in _CPU_DEVICES and _GPU_DEVICE_RE.search(n) for n in names)


def _is_cpu_device(device: str | None) -> bool:
    return device is not None and device.strip().lower() in _CPU_DEVICES


def _check_legacy_bin(argv: list[str], env: dict[str, str] | None) -> None:
    for tok in argv:
        if _LEGACY_BIN_RE.search(tok.replace("\\", "/")):
            raise ServingContractError(
                "LEGACY_BIN_DIR",
                f"Refusing frozen legacy llama.cpp build path in command: {tok!r}. "
                "Use a kernel store (kernels/production, kernels/builds) or a worktrees-cow build.",
            )
    for entry in (env or {}).get("LD_LIBRARY_PATH", "").split(":"):
        if entry and _LEGACY_BIN_RE.search(entry.replace("\\", "/")):
            raise ServingContractError(
                "LEGACY_BIN_DIR", f"LD_LIBRARY_PATH contains frozen legacy path {entry!r}."
            )


def _check_27b_gpu_only(
    argv: list[str], device: str | None, model_name: str | None, model_path: str | None
) -> None:
    model = model_path or _flag_value(argv, _MODEL_FLAGS) or ""
    label = " ".join(x for x in (model_name, os.path.basename(model)) if x)
    if not _MODEL_27B_RE.search(label):
        return
    ngl_raw = _flag_value(argv, _NGL_FLAGS)
    on_cpu = _is_cpu_device(device)
    if ngl_raw is not None and ngl_raw.strip() == "0":
        on_cpu = True
    if on_cpu:
        raise ServingContractError(
            "GPU_ONLY_27B",
            f"27B model {label!r} is MI210 GPU-only; refusing CPU launch "
            f"(device={device!r}, ngl={ngl_raw!r}).",
        )


def _check_gpu_mtp_p_min(argv: list[str], device: str | None, allow_thrash: bool) -> list[str]:
    spec_type = _flag_value(argv, _SPEC_TYPE_FLAGS) or ""
    if "draft-mtp" not in spec_type:
        return []
    draft_dev = _flag_value(argv, ("--device-draft", "-devd"))
    if not (_is_gpu_device(device) or _is_gpu_device(draft_dev)):
        return []
    values = [
        v for flag in _P_MIN_FLAGS for v in [_as_float(_flag_value(argv, (flag,)))] if v is not None
    ]
    p_min = max(values) if values else 0.0
    if p_min <= 0.0:
        return []
    msg = (
        f"GPU draft-mtp with draft p_min={p_min} (> 0) yields variable-length draft batches "
        "and HIP graph thrash (-53% throughput cliff); GPU MTP requires p_min=0.00."
    )
    if allow_thrash:
        return [f"DEGRADED(VARIABLE_DRAFT_GRAPH_THRASH): {msg}"]
    raise ServingContractError("VARIABLE_DRAFT_GRAPH_THRASH", msg)


def validate_server_launch_contract(
    role: str,
    cmd: Sequence[str] | str,
    env: dict[str, str] | None = None,
    *,
    device: str | None = None,
    model_name: str | None = None,
    model_path: str | None = None,
    allow_variable_draft_graph_thrash: bool = False,
    allow_degraded: bool = False,
    check_legacy_bin: bool = True,
) -> list[str]:
    """Fail closed on a llama-server launch that breaks the serving contract.

    ``device`` defaults to the ``--device``/``-dev`` value found in ``cmd``. Returns
    a list of ``DEGRADED(...)`` warnings for waived checks; raises
    :class:`ServingContractError` otherwise. ``allow_degraded`` waives the
    thrash check too (it is the blanket waiver); legacy-bin and GPU-only-27B are
    never waivable (``check_legacy_bin=False`` skips the legacy-path check for callers
    whose fixtures declare one; production launchers leave it on). ``EPYC_ALLOW_VARIABLE_DRAFT_GRAPH_THRASH=1`` is honoured as an
    operator waiver of the thrash check only.
    """
    argv = _tokens(cmd)
    env = env or {}
    if device is None:
        device = _flag_value(argv, _DEVICE_FLAGS)
    allow_thrash = (
        allow_variable_draft_graph_thrash
        or allow_degraded
        or os.environ.get(ALLOW_THRASH_ENV, "").strip() == "1"
    )
    try:
        if check_legacy_bin:
            _check_legacy_bin(argv, env)
        _check_27b_gpu_only(argv, device, model_name, model_path)
        return _check_gpu_mtp_p_min(argv, device, allow_thrash)
    except ServingContractError as exc:
        raise ServingContractError(exc.code, f"role={role!r}: {exc.message}") from None


# --------------------------------------------------------------------------- #
# Post-launch health
# --------------------------------------------------------------------------- #
@dataclass
class HealthSpec:
    """Duck-typed stand-in for ``serving_profile.LaunchSpec`` (health fields only)."""

    profile_id: str
    min_tps_floor: float = 0.0
    min_draft_acc_floor: float | None = None
    np: int = 1
    required_witness_logs: list[str] = field(default_factory=list)
    forbidden_witness_logs: list[str] = field(default_factory=list)


def _resolve_health_spec(profile_id_or_role: str, np: int) -> HealthSpec:
    """Best-effort resolution of floors/witnesses from catalog, then registry."""
    sp = load_serving_profile()
    base = HealthSpec(profile_id=profile_id_or_role, np=np)
    if sp is None:
        return base
    waive = {"allow_degraded": True, "allow_variable_draft_graph_thrash": True}
    for builder in (sp.build_launch_spec, sp.from_registry_role):
        try:
            spec = builder(profile_id_or_role, np=np, **waive)
        except Exception:  # unknown id / registry unreadable: try the next source
            continue
        return HealthSpec(
            profile_id=spec.profile_id,
            min_tps_floor=float(spec.min_tps_floor),
            min_draft_acc_floor=spec.min_draft_acc_floor,
            np=np,
            required_witness_logs=list(spec.required_witness_logs),
            forbidden_witness_logs=list(spec.forbidden_witness_logs),
        )
    return base


def _local_verify(
    spec: HealthSpec, measured_tps: float | None, log_text: str, draft_acc: float | None
) -> dict[str, Any]:
    violations: list[str] = []
    if measured_tps is not None and spec.min_tps_floor > 0.0 and measured_tps < spec.min_tps_floor:
        violations.append(
            f"THROUGHPUT_REGRESSION: measured_tps={measured_tps:.2f} < "
            f"min_tps_floor={spec.min_tps_floor:.2f} for {spec.profile_id} (np={spec.np})"
        )
    if (
        draft_acc is not None
        and spec.min_draft_acc_floor is not None
        and draft_acc < spec.min_draft_acc_floor
    ):
        violations.append(
            f"DRAFT_ACC_REGRESSION: draft_acc={draft_acc:.4f} < min_draft_acc_floor={spec.min_draft_acc_floor:.4f}"
        )
    if log_text.strip():
        violations += [
            f"MISSING_WITNESS_LOG: expected {p!r} in server log"
            for p in spec.required_witness_logs
            if p not in log_text
        ]
        forbidden = list(
            dict.fromkeys([*spec.forbidden_witness_logs, *GLOBAL_FORBIDDEN_LOG_PATTERNS])
        )
        violations += [
            f"SILENT_DISABLE_DETECTED: found {p!r} in server log"
            for p in forbidden
            if p in log_text
        ]
    return {
        "ok": not violations,
        "status": "OK" if not violations else "CONFIG_REGRESSION",
        "profile_id": spec.profile_id,
        "violations": violations,
        "measured_tps": measured_tps,
        "min_tps_floor": spec.min_tps_floor,
    }


def verify_post_launch_health(
    profile_id_or_role: str,
    *,
    measured_tps: float | None = None,
    log_text: str = "",
    draft_acc: float | None = None,
    np: int = 1,
    min_tps_floor: float | None = None,
    required_witness_logs: Sequence[str] | None = None,
    forbidden_witness_logs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify a launched server/benchmark against its profile; never raises on regression.

    Floors/witnesses come from the catalog or registry when the id resolves;
    explicit arguments override them. Beyond ``serving_profile.verify_run_health``
    this is stricter in two fail-closed ways: an *explicit* ``min_tps_floor`` with no
    ``measured_tps`` is a violation, and required witness logs with an empty
    ``log_text`` are violations (upstream skips both silently).
    Result dict: ``ok``, ``status``, ``profile_id``, ``violations``, ``measured_tps``,
    ``min_tps_floor``.
    """
    spec = _resolve_health_spec(profile_id_or_role, np)
    if min_tps_floor is not None:
        spec.min_tps_floor = float(min_tps_floor)
    if required_witness_logs is not None:
        spec.required_witness_logs = list(required_witness_logs)
    if forbidden_witness_logs is not None:
        spec.forbidden_witness_logs = list(forbidden_witness_logs)

    sp = load_serving_profile()
    if sp is not None:
        result = dict(
            sp.verify_run_health(
                spec, measured_tps=measured_tps, log_text=log_text, draft_acc=draft_acc
            )
        )
    else:
        result = _local_verify(spec, measured_tps, log_text, draft_acc)

    extra: list[str] = []
    if min_tps_floor is not None and spec.min_tps_floor > 0.0 and measured_tps is None:
        extra.append(
            f"MISSING_MEASUREMENT: no measured_tps to check against min_tps_floor={spec.min_tps_floor:.2f}"
        )
    if spec.required_witness_logs and not log_text.strip():
        extra.extend(
            f"MISSING_WITNESS_LOG: expected {p!r} but no server log was provided"
            for p in spec.required_witness_logs
        )
    if extra:
        result["violations"] = [*result["violations"], *extra]
        result["ok"] = False
        result["status"] = "CONFIG_REGRESSION"
    return result


def require_post_launch_health(profile_id_or_role: str, **kwargs: Any) -> dict[str, Any]:
    """Like :func:`verify_post_launch_health` but raises ``CONFIG_REGRESSION`` on violation."""
    result = verify_post_launch_health(profile_id_or_role, **kwargs)
    if not result["ok"]:
        raise ServingContractError("CONFIG_REGRESSION", "; ".join(result["violations"]))
    return result


# --------------------------------------------------------------------------- #
# Region lock
# --------------------------------------------------------------------------- #
def _local_slot(surface: str, numa_binding: str, threads: int | None) -> str:
    su, numa = surface.upper(), numa_binding.lower()
    if (
        "96T" in su
        or "INTERLEAVE_ALL" in su
        or "interleave=all" in numa
        or "0-95" in numa
        or threads == 96
    ):
        return "fullbox-96t"
    if any(k in su for k in ("MI210", "ROCM", "GPU", "HYBRID")):
        return "mi210-run"
    if "24T" in su or "cpunodebind=1" in numa or "24-47" in numa or threads == 24:
        return "node1-24t"
    if (
        "48T" in su
        or "cpunodebind=2,3" in numa
        or "interleave=2,3" in numa
        or "48-95" in numa
        or threads == 48
    ):
        return "nodes23-48t"
    raise ServingContractError(
        "UNKNOWN_SLOT",
        f"Cannot map surface={surface!r} numa_binding={numa_binding!r} to a region-lock slot.",
    )


def wrap_command_with_region_lock(
    cmd: Sequence[str],
    *,
    surface: str | None = None,
    numa_binding: str = "",
    threads: int | None = None,
    role: str | None = None,
    profile_id: str | None = None,
    worktree: str | None = None,
    pin: bool = True,
    slot: str | None = None,
) -> list[str]:
    """Wrap ``cmd`` in ``region-lock run --slot <S> [--pin] -- cmd``.

    The slot derives from ``surface``/``numa_binding``/``threads`` (or the catalog
    entry for ``profile_id``) via ``serving_profile.slot_for_profile``; pass ``slot``
    to pick one explicitly (e.g. ``orch-light``).
    """
    inner = [str(t) for t in cmd]
    sp = load_serving_profile()
    if slot is not None:
        if slot not in REGION_LOCK_SLOTS:
            raise ServingContractError(
                "UNKNOWN_SLOT", f"Unknown region-lock slot {slot!r}; known={REGION_LOCK_SLOTS}"
            )
        out = [REGION_LOCK_BIN, "run", "--slot", slot]
        if pin:
            out.append("--pin")
        if worktree:
            out += ["--worktree", worktree, "--worktree-mode", "exec"]
        return [*out, "--", *inner]

    if surface is None and profile_id and sp is not None:
        try:
            entry = next(
                c for c in sp.load_catalog()["configs"] if c.get("config_id") == profile_id
            )
            surface = str(entry.get("surface") or "")
            numa_binding = numa_binding or str(entry.get("numa_binding") or "")
        except Exception:
            surface = None
    if surface is None:
        raise ServingContractError(
            "UNKNOWN_SLOT",
            f"surface required to pick a region-lock slot (role={role!r}, profile_id={profile_id!r}).",
        )
    profile = {"surface": surface, "numa_binding": numa_binding, "flags": {"threads": threads}}
    if sp is None:
        slot_name = _local_slot(surface, numa_binding, threads)
        return wrap_command_with_region_lock(inner, slot=slot_name, worktree=worktree, pin=pin)
    try:
        return list(
            sp.build_region_lock_cmd(
                profile, inner, worktree=worktree, pin=pin, region_lock_bin=REGION_LOCK_BIN
            )
        )
    except Exception as exc:
        raise _wrap_research_error(exc) from None


def region_lock_requested(env: dict[str, str] | None = None) -> bool:
    """True when ``EPYC_USE_REGION_LOCK`` is truthy."""
    raw = (env if env is not None else os.environ).get(USE_REGION_LOCK_ENV, "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------- #
# Benchmark entrypoint helpers
# --------------------------------------------------------------------------- #
REGION_LOCK_WRAPPED_ENV = "EPYC_REGION_LOCK_WRAPPED"


def add_benchmark_guard_args(parser: Any) -> None:
    """Add the shared serving-guard flags to an ``argparse`` parser."""
    parser.add_argument(
        "--profile", default=None, help="serving profile id or registry role for floors/witnesses"
    )
    parser.add_argument(
        "--min-tps-floor", type=float, default=None, help="fail-closed minimum measured t/s"
    )
    parser.add_argument(
        "--require-witness-log",
        action="append",
        default=None,
        help="substring required in --witness-log-file",
    )
    parser.add_argument(
        "--witness-log-file", default=None, help="server log scanned for witness/forbidden lines"
    )
    parser.add_argument(
        "--server-cmd",
        default=None,
        help="declared llama-server command to contract-validate (never launched)",
    )
    parser.add_argument(
        "--region-lock-slot",
        choices=REGION_LOCK_SLOTS,
        default=None,
        help="re-exec under region-lock --slot S --pin",
    )


def region_lock_reexec_argv(
    slot: str | None, argv: Sequence[str], env: dict[str, str] | None = None
) -> list[str] | None:
    """Wrapped argv to re-exec under ``slot``; ``None`` if no slot or already wrapped."""
    if not slot or (env if env is not None else os.environ).get(REGION_LOCK_WRAPPED_ENV) == "1":
        return None
    return wrap_command_with_region_lock([sys.executable, *argv], slot=slot)


def maybe_reexec_under_region_lock(slot: str | None, argv: Sequence[str]) -> None:
    """Replace the process with the region-locked self when ``slot`` is set (no-op otherwise)."""
    wrapped = region_lock_reexec_argv(slot, argv)
    if wrapped is not None:
        os.environ[REGION_LOCK_WRAPPED_ENV] = "1"
        os.execv(wrapped[0], wrapped)


def evaluate_benchmark_guards(
    args: Any,
    *,
    default_profile: str,
    measured_tps: float | None,
) -> tuple[list[str], dict[str, Any] | None]:
    """Run the launch-contract and post-run health guards for a benchmark.

    Returns ``(violations, health_result)``. Guards only engage when their flag is set.
    """
    violations: list[str] = []
    health: dict[str, Any] | None = None
    profile = args.profile or default_profile
    if args.server_cmd:
        try:
            validate_server_launch_contract(profile, args.server_cmd)
        except ServingContractError as exc:
            violations.append(str(exc))
    if args.min_tps_floor is not None or args.require_witness_log or args.witness_log_file:
        log_text = ""
        if args.witness_log_file:
            try:
                log_text = Path(args.witness_log_file).read_text(errors="replace")
            except OSError as exc:
                violations.append(
                    f"MISSING_WITNESS_LOG: cannot read {args.witness_log_file!r}: {exc}"
                )
        health = verify_post_launch_health(
            profile,
            measured_tps=measured_tps,
            log_text=log_text,
            min_tps_floor=args.min_tps_floor,
            # Profile-resolved witness logs only make sense when a server log was supplied.
            required_witness_logs=(
                args.require_witness_log
                if args.witness_log_file
                else (args.require_witness_log or [])
            ),
        )
        violations.extend(health["violations"])
    return violations, health
