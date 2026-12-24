"""Unified routing effort controller (ultra_fast | fast | balanced | quality | max).

``quality`` is the default and is an exact no-op versus pre-controller behavior.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

VALID_ROUTING_EFFORTS = ("ultra_fast", "fast", "balanced", "quality", "max")


@dataclass(frozen=True)
class EffortProfile:
    name: str
    allow_architect_pre_route: bool
    architect_pre_route_min_prob: float
    allow_architect_delegation: bool
    post_frontdoor_threshold_delta: float
    post_frontdoor_arch_threshold_delta: float
    post_specialist_threshold_delta: float
    ds41f_effort_scale: float
    allow_architect_fallback: bool = True


_PROFILES = {
    "ultra_fast": EffortProfile("ultra_fast", False, 0.85, False, 0.28, 0.0, 0.20, 0.50, False),
    "fast": EffortProfile("fast", False, 0.85, False, 0.28, 0.0, 0.20, 0.50, True),
    "balanced": EffortProfile("balanced", True, 0.55, False, 0.16, 0.0, 0.10, 0.75),
    "quality": EffortProfile("quality", True, 0.0, True, 0.0, 0.0, 0.0, 1.0),
    "max": EffortProfile("max", True, 0.0, True, -0.07, -0.14, -0.08, 1.25),
}

def architect_escalation_allowed(routing_effort: str | None) -> bool:
    """Post-frontdoor/post-specialist fallback gate: False only under ``ultra_fast``."""
    return resolve_effort_profile(routing_effort).allow_architect_fallback


_LOCK = threading.Lock()
_RUNTIME_EFFORT: str | None = None


def get_runtime_routing_effort() -> str | None:
    with _LOCK:
        return _RUNTIME_EFFORT


def set_runtime_routing_effort(level: str | None) -> str | None:
    global _RUNTIME_EFFORT
    norm = None if level is None else str(level).strip().lower()
    if norm == "":
        norm = None
    if norm is not None and norm not in VALID_ROUTING_EFFORTS:
        raise ValueError(f"invalid routing_effort {level!r}; expected one of {VALID_ROUTING_EFFORTS}")
    with _LOCK:
        _RUNTIME_EFFORT = norm
    return norm


def _norm(value: object) -> str | None:
    v = str(value).strip().lower() if value is not None else ""
    return v if v in VALID_ROUTING_EFFORTS else None


def resolve_routing_effort(request_effort: str | None = None) -> str:
    return (
        _norm(request_effort)
        or _norm(get_runtime_routing_effort())
        or _norm(os.environ.get("ORCHESTRATOR_ROUTING_EFFORT", "quality"))
        or "quality"
    )


def resolve_effort_profile(request_effort: str | None = None) -> EffortProfile:
    return _PROFILES[resolve_routing_effort(request_effort)]


def apply_threshold_delta(base: float, delta: float, lo: float = 0.05, hi: float = 0.99) -> float:
    if not delta:
        return base
    return max(lo, min(hi, base + delta))


def scale_reasoning_effort(base: int, scale: float) -> int:
    if scale == 1.0:
        return base
    return max(5, min(100, round(base * scale)))
