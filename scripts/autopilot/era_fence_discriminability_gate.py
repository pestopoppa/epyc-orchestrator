"""Offline P0.2/P2 era fence and paired quality gate for P3 receipts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from math import isfinite
from statistics import variance
from typing import Literal

RateAxis = Literal["goodput_qph", "task_rate", "tok_per_s"]
ComparisonAxis = Literal["goodput_qph", "task_rate", "tok_per_s", "quality"]


@dataclass(frozen=True)
class TrialRecord:
    """Recorded trial metrics with scores in the common paired item order."""

    instrument_era: str
    quality: float
    goodput_qph: float
    per_item_scores: Sequence[float]


@dataclass(frozen=True)
class OperatorEraBridgeWaiver:
    """Caller-supplied operator approval scoped to an ordered era pair and axis."""

    incumbent_era: str
    candidate_era: str
    axis: RateAxis
    approval_ref: str


@dataclass(frozen=True)
class EraFenceDiscriminabilityVerdict:
    verdict: Literal["ERA_FENCE_MISMATCH", "INDISTINGUISHABLE", "CANDIDATE_LOSS", "PASS"]
    reason: str
    axis: ComparisonAxis
    incumbent_era: str
    candidate_era: str
    min_discriminable_n: int
    variance_ceiling: float
    seed: int
    resamples: int
    waiver_ref: str | None = None
    n: int | None = None
    mean_delta: float | None = None
    ci95: tuple[float, float] | None = None
    paired_variance: float | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), allow_nan=False, sort_keys=True)


def evaluate_era_fence_discriminability(
    incumbent: TrialRecord,
    candidate: TrialRecord,
    *,
    min_discriminable_n: int,
    variance_ceiling: float,
    axis: ComparisonAxis = "goodput_qph",
    operator_era_bridge_waiver: OperatorEraBridgeWaiver | None = None,
    seed: int = 0,
    resamples: int = 10_000,
) -> EraFenceDiscriminabilityVerdict:
    """Fence rate axes by era, then test candidate minus incumbent item scores.

    The caller supplies operator-authorized waiver evidence and aligned item
    scores. Effective n is the count of complete pairs. The ceiling applies to
    the sample variance of their differences.
    """
    if axis not in ("goodput_qph", "task_rate", "tok_per_s", "quality"):
        raise ValueError(f"unsupported comparison axis: {axis}")
    if min_discriminable_n < 1 or resamples < 1:
        raise ValueError("min_discriminable_n and resamples must be positive")
    if not isfinite(variance_ceiling) or variance_ceiling < 0:
        raise ValueError("variance_ceiling must be finite and nonnegative")

    before, after = incumbent.instrument_era, candidate.instrument_era
    receipt = EraFenceDiscriminabilityVerdict(
        "ERA_FENCE_MISMATCH",
        "rate_axis_era_mismatch",
        axis,
        before,
        after,
        min_discriminable_n,
        variance_ceiling,
        seed,
        resamples,
    )
    if axis != "quality":
        if not before.strip() or not after.strip():
            return replace(receipt, reason="missing_instrument_era")
        if before != after:
            waiver = operator_era_bridge_waiver
            if (
                waiver is None
                or (waiver.incumbent_era, waiver.candidate_era, waiver.axis)
                != (before, after, axis)
                or not waiver.approval_ref.strip()
            ):
                return receipt
            receipt = replace(receipt, waiver_ref=waiver.approval_ref)

    receipt = replace(receipt, verdict="INDISTINGUISHABLE")
    n = len(candidate.per_item_scores)
    if n != len(incumbent.per_item_scores):
        return replace(receipt, reason="unaligned_item_scores")
    receipt = replace(receipt, n=n)
    if n < min_discriminable_n or n < 2:
        return replace(receipt, reason="insufficient_paired_items")

    deltas = [
        score - reference
        for score, reference in zip(
            candidate.per_item_scores, incumbent.per_item_scores, strict=True
        )
    ]
    if not all(map(isfinite, deltas)):
        return replace(receipt, reason="nonfinite_paired_scores")
    paired_variance = variance(deltas)
    if not isfinite(paired_variance):
        return replace(receipt, reason="nonfinite_paired_variance")
    receipt = replace(receipt, paired_variance=paired_variance)
    if paired_variance > variance_ceiling:
        return replace(receipt, reason="variance_above_ceiling")

    from scripts.benchmark.repl_emb_stats import paired_bootstrap

    summary = paired_bootstrap(
        candidate.per_item_scores, incumbent.per_item_scores, resamples=resamples, seed=seed
    )
    lo, hi = summary["ci_lo"], summary["ci_hi"]
    receipt = replace(receipt, ci95=(lo, hi), mean_delta=summary["mean_diff"])
    if lo > 0:
        return replace(receipt, verdict="PASS", reason="positive_paired_ci")
    if hi < 0:
        return replace(receipt, verdict="CANDIDATE_LOSS", reason="negative_paired_ci")
    return replace(receipt, reason="paired_ci_includes_zero")
