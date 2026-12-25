"""Offline UTM-M9 memory A/B evaluation against the mandatory control."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal


class MissingNoMemoryControlError(ValueError):
    """The run has no explicit, scored no_memory control for a required bucket."""


@dataclass(frozen=True)
class ContextBucketResult:
    mean_delta: float
    ci95: tuple[float, float]
    wins: int
    losses: int
    ties: int


@dataclass(frozen=True)
class MemoryABVerdict:
    verdict: Literal["PROMOTE", "REJECT_LOSES_TO_NO_MEMORY"]
    buckets: dict[str, ContextBucketResult]


def evaluate_memory_ab(
    arms: Mapping[str, Mapping[str, Sequence[float]]],
    candidate: str,
    *,
    non_inferiority_margin: float = 0.0,
    seed: int = 0,
    resamples: int = 10_000,
) -> MemoryABVerdict:
    """Compare scores paired by position in a common item order per bucket.

    Supply the same buckets in both arms, including 128k. The margin is the
    largest tolerated loss in score units. Every bucket's lower CI bound must
    be at least the negative margin.
    """
    from scripts.benchmark.repl_emb_stats import paired_bootstrap

    control = arms.get("no_memory")
    if not control or any(len(scores) == 0 for scores in control.values()):
        raise MissingNoMemoryControlError("no_memory must contain scored control buckets")
    if candidate == "no_memory" or candidate not in arms:
        raise ValueError("candidate must name a separate scored arm")
    candidate_buckets = arms[candidate]
    missing = (candidate_buckets.keys() | {"128k"}) - control.keys()
    if missing:
        raise MissingNoMemoryControlError(f"no_memory lacks buckets: {sorted(missing)}")
    if candidate_buckets.keys() != control.keys():
        raise ValueError("candidate must cover every no_memory bucket, including 128k")
    if not isfinite(non_inferiority_margin) or non_inferiority_margin < 0:
        raise ValueError("non_inferiority_margin must be finite and nonnegative")

    buckets = {}
    for bucket, scores in sorted(candidate_buckets.items()):
        baseline = control[bucket]
        summary = paired_bootstrap(scores, baseline, resamples=resamples, seed=seed)
        pairs = list(zip(scores, baseline, strict=True))
        wins = sum(score > reference for score, reference in pairs)
        losses = sum(score < reference for score, reference in pairs)
        buckets[bucket] = ContextBucketResult(
            mean_delta=summary["mean_diff"],
            ci95=(summary["ci_lo"], summary["ci_hi"]),
            wins=wins,
            losses=losses,
            ties=len(pairs) - wins - losses,
        )

    promote = all(result.ci95[0] >= -non_inferiority_margin for result in buckets.values())
    return MemoryABVerdict("PROMOTE" if promote else "REJECT_LOSES_TO_NO_MEMORY", buckets)
