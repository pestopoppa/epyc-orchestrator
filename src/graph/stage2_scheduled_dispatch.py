"""HS-19d Stage 2 scheduled dispatch: gate -> plan -> size -> select -> aggregate. Default OFF."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable

ENV_FLAG = "ORCHESTRATOR_HS19D_STAGE2_DISPATCH"
FULL_STAGES = ("gate", "plan", "size", "select", "aggregate")
B_STAGES = ("size", "select", "aggregate")


def is_stage2_dispatch_enabled() -> bool:
    return os.environ.get(ENV_FLAG, "0").strip() == "1"


@dataclass
class Stage2DispatchReceipt:
    front_door: str
    enabled: bool
    stages: list[str] = field(default_factory=list)
    decision: str = "direct"
    fallback_reason: str | None = None
    wave_size: int = 0
    deferred: int = 0
    assignments: list[tuple[str, str]] = field(default_factory=list)
    result: Any = None


def _default_gate(_req: str) -> bool:
    return True


def _default_plan(req: str) -> list[str]:
    return [req]


def _default_select(_subtask: str) -> str:
    return "worker"


def _default_aggregate(results: list[Any]) -> Any:
    return "\n".join(str(r) for r in results)


def dispatch(
    request: str | None = None,
    *,
    subtasks: list[str] | None = None,
    front_door: str = "A",
    free_slots: int = 1,
    reserve: int = 1,
    max_wave: int = 4,
    gate: Callable[[str], bool] = _default_gate,
    planner: Callable[[str], list[str]] = _default_plan,
    selector: Callable[[str], str] = _default_select,
    worker: Callable[[str, str], Any] | None = None,
    aggregator: Callable[[list[Any]], Any] = _default_aggregate,
) -> Stage2DispatchReceipt:
    if front_door not in ("A", "B"):
        raise ValueError("front_door must be 'A' or 'B'")
    rec = Stage2DispatchReceipt(front_door=front_door, enabled=is_stage2_dispatch_enabled())
    if not rec.enabled:
        rec.fallback_reason = "flag_off"
        return rec
    if front_door == "A":
        rec.stages.append("gate")
        if not gate(request or ""):
            rec.fallback_reason = "gate_declined"
            return rec
        rec.stages.append("plan")
        subtasks = planner(request or "")
    subtasks = list(subtasks or [])
    rec.stages.append("size")
    cap = max(0, min(max_wave, free_slots - max(reserve, 1)))
    if cap == 0 or not subtasks:
        rec.fallback_reason = "no_capacity" if subtasks else "empty_plan"
        return rec
    wave = subtasks[:cap]
    rec.wave_size, rec.deferred = len(wave), len(subtasks) - len(wave)
    rec.stages.append("select")
    rec.assignments = [(s, selector(s)) for s in wave]
    rec.stages.append("aggregate")
    results = [worker(s, r) if worker else f"{r}:{s}" for s, r in rec.assignments]
    rec.result = aggregator(results)
    rec.decision = "dispatch"
    return rec
