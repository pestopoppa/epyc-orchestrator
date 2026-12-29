"""Offline Aragog ablation over a frozen routing WAL projection.

Run with `python -m src.routing.aragog_ablation WAL.jsonl`. The first line holds
`role_ladder` (weakest first), `static_latency_ms` (per-role prior) and
`fixed_roles` (one preselected role per stage). Each subsequent line holds
`arrival_ms`, ordered `calls` (role -> {p_success, flops, service_ms}), and
`outcomes` (rows with roles and final score in [0, 1]). Outcomes must cover
every assignment selected by replay. Additional paired outcomes support the audit.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

ARMS = (
    "hw_router",
    "jsq",
    "per_workflow_fixed",
    "per_input_flops",
    "per_input_plus",
    "per_input_plus_plus",
)
LOAD_SCALES = {"light": 10.0, "contended": 0.1}


@dataclass(frozen=True)
class CallOption:
    p_success: float
    flops: float
    service_ms: float

    def __post_init__(self) -> None:
        if not 0 <= self.p_success <= 1 or any(
            not math.isfinite(value) or value <= 0 for value in (self.flops, self.service_ms)
        ):
            raise ValueError("invalid call probability, FLOPs, or service time")


@dataclass(frozen=True)
class WorkflowTrace:
    arrival_ms: float
    calls: tuple[Mapping[str, CallOption], ...]
    outcomes: Mapping[tuple[str, ...], float]

    def __post_init__(self) -> None:
        if not math.isfinite(self.arrival_ms) or self.arrival_ms < 0:
            raise ValueError("arrival_ms must be finite and nonnegative")
        if not self.calls or any(not call for call in self.calls):
            raise ValueError("each workflow needs at least one call with role options")
        for roles, score in self.outcomes.items():
            if len(roles) != len(self.calls) or any(
                role not in call for role, call in zip(roles, self.calls, strict=True)
            ):
                raise ValueError("outcome assignment must match the workflow's call options")
            if not 0 <= score <= 1:
                raise ValueError("workflow scores must be in [0, 1]")


def audit_role_ladder(
    traces: Sequence[WorkflowTrace], role_ladder: Sequence[str]
) -> dict[str, int | float | bool | None]:
    """Compare observed adjacent upgrades at one call, holding all other roles fixed."""
    if len(set(role_ladder)) != len(role_ladder):
        raise ValueError("role_ladder must contain unique roles")
    upgrades = dict(zip(role_ladder[:-1], role_ladder[1:], strict=True))
    comparisons = 0
    drops = []
    for trace in traces:
        if len(trace.calls) < 2:
            continue
        for roles, score in trace.outcomes.items():
            for stage, role in enumerate(roles):
                stronger = upgrades.get(role)
                if stronger is None:
                    continue
                upgraded_score = trace.outcomes.get((*roles[:stage], stronger, *roles[stage + 1 :]))
                if upgraded_score is not None:
                    comparisons += 1
                    if upgraded_score < score:
                        drops.append(score - upgraded_score)
    rate = len(drops) / comparisons if comparisons else None
    mean_drop_pp = 100 * mean(drops) if drops else (0.0 if comparisons else None)
    return {
        "comparisons": comparisons,
        "violations": len(drops),
        "violation_rate": rate,
        "mean_drop_pp": mean_drop_pp,
        "license_monotone_pruning": (
            rate is not None
            and rate <= 0.05
            and mean_drop_pp is not None
            and (mean_drop_pp <= 2 or math.isclose(mean_drop_pp, 2, abs_tol=1e-12))
        ),
    }


def _replay(
    traces: Sequence[WorkflowTrace],
    eligible: Sequence[Sequence[tuple[str, ...]]],
    arm: str,
    arrival_scale: float,
    static_latency_ms: Mapping[str, float],
    fixed_roles: Sequence[str],
) -> dict:
    """Replay sequential workflows on independent single-slot FIFO role queues."""
    events = [(trace.arrival_ms * arrival_scale, i, 0) for i, trace in enumerate(traces)]
    heapq.heapify(events)
    queues = {role: deque() for role in static_latency_ms}
    assignments: list[list[str]] = [[] for _ in traces]
    arrival_plans: dict[int, tuple[str, ...]] = {}
    latencies = []
    scores = []
    counts: Counter[str] = Counter()
    while events:
        now, i, stage = heapq.heappop(events)
        trace = traces[i]
        if stage == len(trace.calls):
            roles = tuple(assignments[i])
            if roles not in trace.outcomes:
                raise ValueError(f"{arm}: WAL workflow {i} has no outcome for {roles}")
            latencies.append(now - trace.arrival_ms * arrival_scale)
            scores.append(trace.outcomes[roles])
            continue

        for queue in queues.values():
            while queue and queue[0] <= now:
                queue.popleft()
        options = trace.calls[stage]
        candidates = eligible[i][stage]

        def finish_ms(role: str, option: CallOption) -> float:
            queue = queues[role]
            return (queue[-1] if queue else now) + option.service_ms

        if arm == "hw_router":
            role = min(candidates, key=lambda r: (static_latency_ms[r], r))
        elif arm == "jsq":
            role = min(candidates, key=lambda r: (len(queues[r]), static_latency_ms[r], r))
        elif arm == "per_workflow_fixed":
            role = fixed_roles[stage]
        elif arm == "per_input_flops":
            role = min(candidates, key=lambda r: (options[r].flops, r))
        elif arm == "per_input_plus":
            if stage == 0:
                arrival_plans[i] = tuple(
                    min(stage_roles, key=lambda r: (finish_ms(r, call[r]), r))
                    for stage_roles, call in zip(eligible[i], trace.calls, strict=True)
                )
            role = arrival_plans[i][stage]
        else:
            role = min(candidates, key=lambda r: (finish_ms(r, options[r]), r))

        finish = finish_ms(role, options[role])
        queues[role].append(finish)
        assignments[i].append(role)
        counts[role] += 1
        heapq.heappush(events, (finish, i, stage + 1))

    return {
        "workflows": len(scores),
        "mean_workflow_score": mean(scores),
        "mean_workflow_latency_ms": mean(latencies),
        "role_calls": dict(counts),
    }


def compare_wal(
    traces: Sequence[WorkflowTrace],
    *,
    role_ladder: Sequence[str],
    static_latency_ms: Mapping[str, float],
    fixed_roles: Sequence[str],
    epsilon: float = 0.02,
) -> dict:
    """Return a receipt using paired mean final-score differences in percentage points."""
    if not traces or not 0 <= epsilon <= 1:
        raise ValueError("replay needs workflows and an epsilon in [0, 1]")
    if set(static_latency_ms) != set(role_ladder) or any(
        not math.isfinite(value) or value <= 0 for value in static_latency_ms.values()
    ):
        raise ValueError(
            "static_latency_ms must give a positive finite prior for every ladder role"
        )
    eligible = []
    for trace in traces:
        if len(fixed_roles) != len(trace.calls):
            raise ValueError("fixed_roles must define one role per workflow stage")
        workflow_roles = []
        for fixed, call in zip(fixed_roles, trace.calls, strict=True):
            if fixed not in call or not call.keys() <= static_latency_ms.keys():
                raise ValueError("call options must use ladder roles and include the fixed role")
            threshold = max(option.p_success for option in call.values()) - epsilon
            workflow_roles.append(
                tuple(role for role, option in call.items() if option.p_success >= threshold)
            )
        eligible.append(workflow_roles)

    loads = {}
    for load, scale in LOAD_SCALES.items():
        results = {
            arm: _replay(traces, eligible, arm, scale, static_latency_ms, fixed_roles)
            for arm in ARMS
        }
        delta_pp = 100 * (
            results["per_input_plus_plus"]["mean_workflow_score"]
            - results["hw_router"]["mean_workflow_score"]
        )
        loads[load] = {
            "arrival_scale": scale,
            "arms": results,
            "per_call_minus_static_score_pp": delta_pp,
        }
    freeze = all(
        abs(gap) <= 1 or math.isclose(abs(gap), 1, abs_tol=1e-12)
        for gap in (load["per_call_minus_static_score_pp"] for load in loads.values())
    )
    return {
        "schema": "aragog_ablation.v1",
        "epsilon": epsilon,
        "loads": loads,
        "stop_rule": {"max_absolute_score_gap_pp": 1, "freeze_per_call_adaptation": freeze},
        "monotonicity": audit_role_ladder(traces, role_ladder),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wal", type=Path, help="frozen routing WAL projection in JSONL")
    args = parser.parse_args()
    with args.wal.open(encoding="utf-8") as wal:
        config = json.loads(next(wal, "{}"))
        traces = []
        for line in wal:
            row = json.loads(line)
            outcomes = {tuple(outcome["roles"]): outcome["score"] for outcome in row["outcomes"]}
            if len(outcomes) != len(row["outcomes"]):
                raise ValueError("duplicate workflow outcome assignment")
            traces.append(
                WorkflowTrace(
                    row["arrival_ms"],
                    tuple(
                        {role: CallOption(**option) for role, option in call.items()}
                        for call in row["calls"]
                    ),
                    outcomes,
                )
            )
    print(json.dumps(compare_wal(traces, **config), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
