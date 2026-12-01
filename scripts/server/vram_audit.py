#!/usr/bin/env python3
"""GPU VRAM per-buffer log decomposition and budget auditor (SSU-F10).

Parses llama-server model-load logs emitted at verbosity >= 4 (``--verbosity 4`` /
``-lv 4`` / ``LLAMA_ARG_LOG_VERBOSITY=4``), extracting the four llama.cpp buffer
classes:

1. ``load_tensors:`` (model weight buffers)
2. ``llama_kv_cache:`` (KV cache buffers)
3. ``llama_memory_recurrent:`` (recurrent/SSM state buffers, RS)
4. ``sched_reserve:`` (compute/scheduler scratch buffers)

Host-side buffers (``*_Host``, ``CPU*``, ``BLAS``) are tracked separately so they
never inflate device VRAM totals. When a log file contains multiple server
starts, only the latest launch block is audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

GIB_PER_MIB = 1.0 / 1024.0
MIB_PER_GIB = 1024.0

_BUFFER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "load_tensors",
        re.compile(
            r"load_tensors:\s+(?P<dev>\S+)\s+model buffer size\s*=\s*(?P<mib>\d+(?:\.\d+)?)\s*MiB"
        ),
    ),
    (
        "llama_kv_cache",
        re.compile(
            r"llama_kv_cache:\s+(?P<dev>\S+)\s+KV buffer size\s*=\s*(?P<mib>\d+(?:\.\d+)?)\s*MiB"
        ),
    ),
    (
        "llama_memory_recurrent",
        re.compile(
            r"llama_memory_recurrent:\s+(?P<dev>\S+)\s+RS buffer size\s*=\s*(?P<mib>\d+(?:\.\d+)?)\s*MiB"
        ),
    ),
    (
        "sched_reserve",
        re.compile(
            r"sched_reserve:\s+(?P<dev>\S+)\s+compute buffer size\s*=\s*(?P<mib>\d+(?:\.\d+)?)\s*MiB"
        ),
    ),
)

_LAUNCH_START_RE = re.compile(
    r"(?:common_params_print_info:\s+verbosity\s*=|srv\s+load_model:\s+loading model\b|^=== launch\b)",
    re.MULTILINE,
)
_CTX_CONSTRUCT_RE = re.compile(r"llama_context:\s+constructing llama_context")
_HOST_BUFFER_PREFIXES = ("cpu", "blas")


def _is_host_buffer(device_name: str) -> bool:
    low = device_name.strip().lower()
    return low.endswith("_host") or low.startswith(_HOST_BUFFER_PREFIXES)


def _latest_launch_slice(log_text: str) -> str:
    """Return the substring starting at the latest server startup marker, if any."""
    matches = list(_LAUNCH_START_RE.finditer(log_text))
    if not matches:
        return log_text
    # A single server startup prints both verbosity and srv load_model lines;
    # prefer verbosity/launch-banner boundaries when present so we don't split
    # mid-startup.
    verbosity_matches = [
        m
        for m in matches
        if "common_params_print_info" in m.group(0) or m.group(0).startswith("=== launch")
    ]
    anchor = verbosity_matches[-1] if verbosity_matches else matches[-1]
    return log_text[anchor.start() :]


@dataclass(frozen=True)
class GpuVramBreakdown:
    """Per-buffer-class GPU VRAM decomposition parsed from a llama-server log."""

    load_tensors_mib: float = 0.0
    llama_kv_cache_mib: float = 0.0
    llama_memory_recurrent_mib: float = 0.0
    sched_reserve_mib: float = 0.0
    host_buffers_mib: dict[str, float] = field(default_factory=dict)
    gpu_buffers_by_class: dict[str, dict[str, float]] = field(default_factory=dict)
    devices: tuple[str, ...] = ()
    present_classes: tuple[str, ...] = ()
    verbosity_seen: int | None = None

    @property
    def total_gpu_mib(self) -> float:
        return round(
            self.load_tensors_mib
            + self.llama_kv_cache_mib
            + self.llama_memory_recurrent_mib
            + self.sched_reserve_mib,
            2,
        )

    @property
    def total_gpu_gib(self) -> float:
        return round(self.total_gpu_mib * GIB_PER_MIB, 4)

    @property
    def non_kv_gpu_mib(self) -> float:
        return round(
            self.load_tensors_mib + self.llama_memory_recurrent_mib + self.sched_reserve_mib,
            2,
        )

    @property
    def non_kv_gpu_gib(self) -> float:
        return round(self.non_kv_gpu_mib * GIB_PER_MIB, 4)

    @property
    def kv_gpu_gib(self) -> float:
        return round(self.llama_kv_cache_mib * GIB_PER_MIB, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "load_tensors_mib": self.load_tensors_mib,
            "llama_kv_cache_mib": self.llama_kv_cache_mib,
            "llama_memory_recurrent_mib": self.llama_memory_recurrent_mib,
            "sched_reserve_mib": self.sched_reserve_mib,
            "total_gpu_mib": self.total_gpu_mib,
            "total_gpu_gib": self.total_gpu_gib,
            "non_kv_gpu_gib": self.non_kv_gpu_gib,
            "kv_gpu_gib": self.kv_gpu_gib,
            "devices": list(self.devices),
            "present_classes": list(self.present_classes),
            "host_buffers_mib": dict(self.host_buffers_mib),
            "gpu_buffers_by_class": {k: dict(v) for k, v in self.gpu_buffers_by_class.items()},
            "verbosity_seen": self.verbosity_seen,
        }


@dataclass(frozen=True)
class VramBudgetCheck:
    """Result of checking a parsed GPU VRAM breakdown against a declared budget."""

    ok: bool
    status: str  # "ok" | "over_budget" | "under_budget_discrepancy" | "missing_breakdown"
    role: str | None
    declared_budget_gib: float
    measured_gpu_gib: float
    delta_gib: float
    tolerance_gib: float
    within_tolerance: bool
    over_budget: bool
    breakdown: GpuVramBreakdown
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "role": self.role,
            "declared_budget_gib": self.declared_budget_gib,
            "measured_gpu_gib": self.measured_gpu_gib,
            "delta_gib": self.delta_gib,
            "tolerance_gib": self.tolerance_gib,
            "within_tolerance": self.within_tolerance,
            "over_budget": self.over_budget,
            "summary": self.summary,
            "breakdown": self.breakdown.to_dict(),
        }


def parse_gpu_vram_breakdown(log_text: str) -> GpuVramBreakdown:
    """Parse GPU per-buffer VRAM allocations from llama-server log text.

    Extracts ``load_tensors:``, ``llama_kv_cache:``, ``llama_memory_recurrent:``,
    and ``sched_reserve:`` MiB totals across all GPU devices in the latest launch
    segment. If ``llama_context: constructing llama_context`` markers are present,
    repeated ``sched_reserve:`` lines inside the same context keep the latest
    reservation for that context rather than double-counting re-reserves.
    """
    if not isinstance(log_text, str) or not log_text.strip():
        return GpuVramBreakdown()

    segment = _latest_launch_slice(log_text)
    verbosity_match = re.search(r"common_params_print_info:\s+verbosity\s*=\s*(\d+)", segment)
    verbosity_seen = int(verbosity_match.group(1)) if verbosity_match else None

    class_totals: dict[str, float] = {name: 0.0 for name, _ in _BUFFER_PATTERNS}
    gpu_by_class: dict[str, dict[str, float]] = {name: {} for name, _ in _BUFFER_PATTERNS}
    host_buffers: dict[str, float] = {}
    devices_seen: set[str] = set()
    present_classes: set[str] = set()

    has_ctx_markers = bool(_CTX_CONSTRUCT_RE.search(segment))
    ctx_idx = 0
    # Per (ctx_idx, dev) latest sched_reserve MiB when context markers exist.
    sched_per_ctx: dict[tuple[int, str], float] = {}

    for line in segment.splitlines():
        if has_ctx_markers and _CTX_CONSTRUCT_RE.search(line):
            ctx_idx += 1
        for cls_name, pattern in _BUFFER_PATTERNS:
            m = pattern.search(line)
            if not m:
                continue
            dev = m.group("dev")
            mib = float(m.group("mib"))
            if _is_host_buffer(dev):
                host_key = f"{cls_name}:{dev}"
                host_buffers[host_key] = round(host_buffers.get(host_key, 0.0) + mib, 2)
                continue
            present_classes.add(cls_name)
            devices_seen.add(dev)
            if cls_name == "sched_reserve" and has_ctx_markers:
                sched_per_ctx[(ctx_idx, dev)] = mib
            else:
                gpu_by_class[cls_name][dev] = round(gpu_by_class[cls_name].get(dev, 0.0) + mib, 2)
                class_totals[cls_name] = round(class_totals[cls_name] + mib, 2)

    if has_ctx_markers and sched_per_ctx:
        for (_cidx, dev), mib in sched_per_ctx.items():
            gpu_by_class["sched_reserve"][dev] = round(
                gpu_by_class["sched_reserve"].get(dev, 0.0) + mib, 2
            )
            class_totals["sched_reserve"] = round(class_totals["sched_reserve"] + mib, 2)

    ordered_classes = tuple(name for name, _ in _BUFFER_PATTERNS if name in present_classes)
    non_empty_by_class = {k: v for k, v in gpu_by_class.items() if v}

    return GpuVramBreakdown(
        load_tensors_mib=class_totals["load_tensors"],
        llama_kv_cache_mib=class_totals["llama_kv_cache"],
        llama_memory_recurrent_mib=class_totals["llama_memory_recurrent"],
        sched_reserve_mib=class_totals["sched_reserve"],
        host_buffers_mib=host_buffers,
        gpu_buffers_by_class=non_empty_by_class,
        devices=tuple(sorted(devices_seen)),
        present_classes=ordered_classes,
        verbosity_seen=verbosity_seen,
    )


def check_vram_budget(
    breakdown: GpuVramBreakdown,
    declared_budget_gib: float,
    *,
    tolerance_gib: float = 1.0,
    role: str | None = None,
    require_complete: bool = True,
) -> VramBudgetCheck:
    """Compare a parsed ``GpuVramBreakdown`` against a role's declared VRAM budget."""
    if declared_budget_gib <= 0:
        raise ValueError(f"declared_budget_gib must be positive, got {declared_budget_gib!r}")
    if tolerance_gib < 0:
        raise ValueError(f"tolerance_gib must be non-negative, got {tolerance_gib!r}")

    required = {"load_tensors", "llama_kv_cache", "sched_reserve"}
    missing = sorted(required - set(breakdown.present_classes))
    if breakdown.total_gpu_mib <= 0 or (require_complete and missing):
        v_note = (
            f" (verbosity={breakdown.verbosity_seen})"
            if breakdown.verbosity_seen is not None
            else ""
        )
        return VramBudgetCheck(
            ok=False,
            status="missing_breakdown",
            role=role,
            declared_budget_gib=round(float(declared_budget_gib), 4),
            measured_gpu_gib=breakdown.total_gpu_gib,
            delta_gib=round(breakdown.total_gpu_gib - float(declared_budget_gib), 4),
            tolerance_gib=float(tolerance_gib),
            within_tolerance=False,
            over_budget=False,
            breakdown=breakdown,
            summary=(
                f"GPU VRAM buffer breakdown missing or incomplete{v_note}: "
                f"missing={missing or ['all_gpu_buffers']}; ensure --verbosity >= 4"
            ),
        )

    measured = breakdown.total_gpu_gib
    declared = round(float(declared_budget_gib), 4)
    delta = round(measured - declared, 4)
    over_budget = measured > declared + tolerance_gib
    within_tolerance = abs(delta) <= tolerance_gib

    if over_budget:
        status = "over_budget"
        ok = False
        summary = (
            f"VRAM overrun{f' for {role}' if role else ''}: "
            f"measured={measured:.3f} GiB > declared={declared:.3f} GiB "
            f"(+{delta:.3f} GiB, tolerance=+/-{tolerance_gib:.2f} GiB)"
        )
    elif not within_tolerance:
        status = "under_budget_discrepancy"
        ok = False
        summary = (
            f"VRAM discrepancy{f' for {role}' if role else ''}: "
            f"measured={measured:.3f} GiB vs declared={declared:.3f} GiB "
            f"({delta:+.3f} GiB exceeds tolerance +/-{tolerance_gib:.2f} GiB)"
        )
    else:
        status = "ok"
        ok = True
        summary = (
            f"VRAM within budget{f' for {role}' if role else ''}: "
            f"measured={measured:.3f} GiB vs declared={declared:.3f} GiB ({delta:+.3f} GiB)"
        )

    return VramBudgetCheck(
        ok=ok,
        status=status,
        role=role,
        declared_budget_gib=declared,
        measured_gpu_gib=measured,
        delta_gib=delta,
        tolerance_gib=float(tolerance_gib),
        within_tolerance=within_tolerance,
        over_budget=over_budget,
        breakdown=breakdown,
        summary=summary,
    )


def declared_role_vram_budget_gib(
    role: str,
    *,
    stack_priors_path: Path | None = None,
) -> float | None:
    """Resolve a role's declared VRAM budget in GiB from compiled priors or registry."""
    from src.scheduling.device_model import (
        DEFAULT_STACK_PRIORS_PATH,
        declared_vram_gib,
        load_priors,
    )

    priors = load_priors(stack_priors_path or DEFAULT_STACK_PRIORS_PATH)
    rv = declared_vram_gib(role, priors=priors if stack_priors_path is not None else None)
    return rv.gib


def audit_role_log(
    role: str,
    log_text: str,
    *,
    declared_budget_gib: float | None = None,
    tolerance_gib: float = 1.0,
    require_complete: bool = True,
) -> VramBudgetCheck:
    """Parse ``log_text`` and audit against ``declared_budget_gib`` (or role's declared budget)."""
    budget = (
        float(declared_budget_gib)
        if declared_budget_gib is not None
        else declared_role_vram_budget_gib(role)
    )
    if budget is None:
        raise ValueError(f"no declared VRAM budget found for role {role!r}")
    breakdown = parse_gpu_vram_breakdown(log_text)
    return check_vram_budget(
        breakdown,
        budget,
        tolerance_gib=tolerance_gib,
        role=role,
        require_complete=require_complete,
    )
