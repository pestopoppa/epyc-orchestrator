"""Correctness-first selection and deterministic offline trial replay."""

from __future__ import annotations

import math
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
    se_candidate: float | None = None,
    se_incumbent: float | None = None,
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
        if se_candidate is not None or se_incumbent is not None:
            keep = ras_1se_keep_decision(
                dq, se_candidate=se_candidate or 0.0, se_incumbent=se_incumbent or 0.0
            )
            if not keep["keep"]:
                return decision(False, "quality gain within 1 standard error", "quality_1se")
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


# ---------------------------------------------------------------------------
# RAS (Recursive Autonomous Science) composite keep rule, opt-in helpers.
# ---------------------------------------------------------------------------

RAS_SCORE_CAP = 1.2


def ras_1se_keep_decision(
    gain: float,
    *,
    se_candidate: float = 0.0,
    se_incumbent: float = 0.0,
    se_paired: float | None = None,
    k: float = 1.0,
) -> dict[str, Any]:
    """Keep only if gain > k * SE (paired SE if given, else pooled sqrt(a^2+b^2))."""
    se = (
        abs(se_paired)
        if se_paired is not None
        else math.sqrt(se_candidate**2 + se_incumbent**2)
    )
    keep = gain > k * se and gain > 0.0
    return {"keep": keep, "gain": gain, "se": se, "threshold": k * se}


def ras_capped_composite(
    c: float, D: float, L: float, *, cap: float = RAS_SCORE_CAP
) -> float:
    """S_c = min{cap, c, D, L}: no gate can compensate for a failing one."""
    return min(cap, c, D, L)


def check_shuffled_target_memorization(
    real_score: float,
    shuffled_scores: Sequence[float],
    *,
    max_ratio: float = 0.5,
    min_shuffles: int = 4,
) -> dict[str, Any]:
    """Flag when the mean shuffled-target score is suspiciously close to the real score."""
    if len(shuffled_scores) < min_shuffles:
        return {"flagged": True, "reason": "insufficient_shuffles", "ratio": None}
    mean_s = sum(shuffled_scores) / len(shuffled_scores)
    if real_score <= 0:
        ratio = math.inf if mean_s > 0 else 0.0
    else:
        ratio = mean_s / real_score
    flagged = ratio > max_ratio
    return {
        "flagged": flagged,
        "reason": "memorization_suspected" if flagged else "ok",
        "ratio": ratio,
    }


def run_ras_preflight_checklist(config: Mapping[str, Any]) -> dict[str, Any]:
    """Verify seed/split/se/gate invariants before promotion."""
    problems: list[str] = []
    if config.get("seed") is None:
        problems.append("missing_seed")
    train, held = config.get("train_ids"), config.get("heldout_ids")
    if train is None or held is None:
        problems.append("missing_split")
    elif set(train) & set(held):
        problems.append("split_leakage")
    elif not held:
        problems.append("empty_heldout")
    if config.get("se") is None and config.get("se_paired") is None:
        problems.append("missing_se")
    gates = config.get("gates")
    if not gates:
        problems.append("missing_gates")
    elif any(v is None for v in gates.values()):
        problems.append("unmeasured_gate")
    if int(config.get("n_runs", 0) or 0) < 2:
        problems.append("insufficient_runs")
    return {"ok": not problems, "problems": problems}
