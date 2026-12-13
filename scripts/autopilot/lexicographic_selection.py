"""Correctness-first selection and deterministic offline trial replay."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

ENV_SELECTION_MODE = "AUTOPILOT_SELECTION_MODE"
ENV_QUALITY_EPS = "AUTOPILOT_LEX_QUALITY_EPS"
ENV_MAX_ERROR_RATE = "AUTOPILOT_LEX_MAX_ERROR_RATE"


def selection_mode(environ: Mapping[str, str] | None = None) -> str:
    return (os.environ if environ is None else environ).get(ENV_SELECTION_MODE, "pareto")


def is_lexicographic_mode(environ: Mapping[str, str] | None = None) -> bool:
    return selection_mode(environ) == "lexicographic"


@dataclass
class LexicographicCandidate:
    trial_id: int
    quality: float
    speed: float
    cost: float
    reliability: float
    error_rate: float = 0.0
    breaker_trips: int = 0
    safety_passed: bool = True
    quality_rescue_per_8074_s: float | None = None
    tokens_per_solved_task: float | None = None


@dataclass
class LexicographicDecision:
    accepted: bool
    reason: str
    tier_decided: str
    quality_delta: float
    speed_delta: float
    cost_delta: float


def _reliable(candidate: LexicographicCandidate, max_error_rate: float, minimum: float) -> bool:
    return (
        candidate.safety_passed
        and candidate.breaker_trips == 0
        and candidate.error_rate <= max_error_rate
        and candidate.reliability >= minimum
    )


def compare_lexicographic(
    candidate: LexicographicCandidate,
    incumbent: LexicographicCandidate,
    *,
    quality_eps: float = 0.005,
    max_error_rate: float = 0.02,
    min_reliability: float = 0.95,
) -> LexicographicDecision:
    dq = candidate.quality - incumbent.quality
    ds = candidate.speed - incumbent.speed
    dc = candidate.cost - incumbent.cost

    def decision(accepted: bool, reason: str, tier: str) -> LexicographicDecision:
        return LexicographicDecision(accepted, reason, tier, dq, ds, dc)

    if not _reliable(candidate, max_error_rate, min_reliability):
        return decision(False, "candidate fails safety or reliability gate", "reliability")
    if not _reliable(incumbent, max_error_rate, min_reliability):
        return decision(True, "incumbent fails safety or reliability gate", "reliability")
    if dq < -quality_eps:
        return decision(False, "quality regression exceeds tolerance", "quality")
    if dq > quality_eps:
        return decision(True, "quality gain exceeds tolerance", "quality")

    candidate_efficiency = []
    incumbent_efficiency = []
    if (
        candidate.quality_rescue_per_8074_s is not None
        and incumbent.quality_rescue_per_8074_s is not None
    ):
        candidate_efficiency.append(candidate.quality_rescue_per_8074_s)
        incumbent_efficiency.append(incumbent.quality_rescue_per_8074_s)
    candidate_efficiency.append(candidate.speed)
    incumbent_efficiency.append(incumbent.speed)
    if (
        candidate.tokens_per_solved_task is not None
        and incumbent.tokens_per_solved_task is not None
    ):
        candidate_efficiency.append(-candidate.tokens_per_solved_task)
        incumbent_efficiency.append(-incumbent.tokens_per_solved_task)
    candidate_efficiency.append(-candidate.cost)
    incumbent_efficiency.append(-incumbent.cost)
    if candidate_efficiency == incumbent_efficiency:
        return decision(False, "efficiency is equal", "equal")
    accepted = candidate_efficiency > incumbent_efficiency
    return decision(
        accepted,
        "efficiency improved" if accepted else "efficiency declined",
        "efficiency_tiebreak",
    )


def replay_trials_lexicographic(
    trials: Sequence[Mapping[str, Any]], *, quality_eps: float = 0.005
) -> dict[str, Any]:
    """Replay input order; baseline maximizes the unweighted sum q + speed - cost + reliability.

    The first trial seeds the scalar policy and, if safe, the lexicographic policy.
    Each subsequent policy compares with its own
    incumbent; flipped IDs indicate differing accept decisions at that trial.
    Rows must provide the four measured axes and trial_id.
    """
    result: dict[str, Any] = dict(
        n_trials=len(trials),
        lex_accepts=0,
        scalar_accepts=0,
        quality_regressions_blocked=0,
        flipped_trial_ids=[],
        final_incumbent_id=None,
    )
    lex = scalar = None
    for row in trials:
        values = {
            name: row[name] for name in LexicographicCandidate.__dataclass_fields__ if name in row
        }
        candidate = LexicographicCandidate(**values)
        if scalar is None:
            scalar = candidate
            if _reliable(candidate, 0.02, 0.95):
                lex = candidate
            continue
        d = compare_lexicographic(candidate, lex or candidate, quality_eps=quality_eps)
        lex_accept = d.accepted if lex is not None else _reliable(candidate, 0.02, 0.95)
        scalar_accept = (
            candidate.quality + candidate.speed - candidate.cost + candidate.reliability
            > scalar.quality + scalar.speed - scalar.cost + scalar.reliability
        )
        result["lex_accepts"] += int(lex_accept)
        result["scalar_accepts"] += int(scalar_accept)
        if d.tier_decided == "quality" and not d.accepted and scalar_accept:
            result["quality_regressions_blocked"] += 1
        if lex_accept != scalar_accept:
            result["flipped_trial_ids"].append(candidate.trial_id)
        if lex_accept:
            lex = candidate
        if scalar_accept:
            scalar = candidate
    result["final_incumbent_id"] = lex.trial_id if lex else None
    return result
