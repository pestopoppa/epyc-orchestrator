"""Offline split-conformal localization from precomputed step scores.

Scores must be fixed without using calibration/test labels. Coverage is marginal over
exchangeable trajectories, not conditional on position or guaranteed for each sample.
Filtration call counts simulate on-demand access to the already available scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean, median
from typing import Sequence

AUTO_ROLLBACK_ENABLED = False


@dataclass(frozen=True)
class ScoredTrajectory:
    trajectory_id: str
    scores: Sequence[float]
    error_step: int

    def __post_init__(self):
        if not self.trajectory_id or not self.scores:
            raise ValueError("trajectory ID and scores are required")
        if not 0 <= self.error_step < len(self.scores):
            raise ValueError("error step out of range")
        if any(not math.isfinite(s) for s in self.scores):
            raise ValueError("scores must be finite")


def conformal_quantile(values: Sequence[float], alpha: float) -> float:
    """Upper nonconformity order statistic; infinity when rank exceeds n."""
    if not values or not 0 < alpha < 1:
        raise ValueError("nonempty calibration and 0 < alpha < 1 required")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("calibration values must be finite")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return sorted(values)[rank - 1] if rank <= len(values) else math.inf


def evaluate(
    calibration: Sequence[ScoredTrajectory], test: Sequence[ScoredTrajectory], alpha: float = 0.2
) -> dict:
    cal_ids = [t.trajectory_id for t in calibration]
    test_ids = [t.trajectory_id for t in test]
    if len(set(cal_ids)) != len(cal_ids) or len(set(test_ids)) != len(test_ids):
        raise ValueError("duplicate trajectory IDs within split")
    if set(cal_ids) & set(test_ids):
        raise ValueError("calibration and test trajectory IDs overlap")
    nonconformities = {name: [] for name in ("vanilla", "left", "right", "two_way")}
    for t in calibration:
        prefix = max(t.scores[: t.error_step + 1])
        suffix = max(t.scores[t.error_step :])
        for name, score in (
            ("vanilla", t.scores[t.error_step]),
            ("left", prefix),
            ("right", suffix),
            ("two_way", min(prefix, suffix)),
        ):
            nonconformities[name].append(-score)
    thresholds = {
        name: -conformal_quantile(values, alpha) for name, values in nonconformities.items()
    }
    threshold = thresholds["vanilla"]
    q = -threshold
    methods = {m: [] for m in ("top1", "vanilla", "left", "right", "two_way")}
    for t in test:
        n = len(t.scores)
        top = max(range(n), key=lambda i: t.scores[i])
        eligible = [i for i, score in enumerate(t.scores) if score >= threshold]

        def scan_left(tau):
            return next((i for i in range(n) if t.scores[i] >= tau), n)

        def scan_right(tau):
            return next((i for i in range(n - 1, -1, -1) if t.scores[i] >= tau), -1)

        left = scan_left(thresholds["left"])
        right = scan_right(thresholds["right"])
        joint_left = scan_left(thresholds["two_way"])
        joint_right = scan_right(thresholds["two_way"])
        # Two-way scans share cached scores, including when scans exhaust the trace.
        spans = {
            "top1": (top, top, n),
            "vanilla": (eligible[0] if eligible else n, eligible[-1] if eligible else -1, n),
            "left": (left, n - 1, min(left + 1, n)),
            "right": (0, right, min(n - right, n)),
            "two_way": (joint_left, joint_right, min(n, joint_left + 1 + n - joint_right)),
        }
        for name, (lo, hi, calls) in spans.items():
            abstain = lo > hi
            width = 0 if abstain else hi - lo + 1
            methods[name].append(
                {
                    "trajectory_id": t.trajectory_id,
                    "span": None if abstain else [lo, hi],
                    "covered": not abstain and lo <= t.error_step <= hi,
                    "width": width,
                    "span_fraction": width / n,
                    "scorer_calls": calls,
                    "top1_hit": top == t.error_step,
                    **(
                        {"set_cardinality": len(eligible), "set_fraction": len(eligible) / n}
                        if name == "vanilla"
                        else {}
                    ),
                    "invalid": False,
                    "abstained": abstain,
                }
            )
    summaries = {}
    for name, rows in methods.items():
        summaries[name] = {
            "n": len(rows),
            "coverage": mean(r["covered"] for r in rows) if rows else None,
            "median_span_fraction": median(r["span_fraction"] for r in rows) if rows else None,
            "mean_scorer_calls": mean(r["scorer_calls"] for r in rows) if rows else None,
            "top1_accuracy": mean(r["top1_hit"] for r in rows) if rows else None,
            "invalid_count": sum(r["invalid"] for r in rows),
            "abstention_count": sum(r["abstained"] for r in rows),
            "trajectories": rows,
        }
    return {
        "alpha": alpha,
        "n_cal": len(calibration),
        "n_test": len(test),
        "nonconformity_quantile": q if math.isfinite(q) else None,
        "score_threshold": threshold if math.isfinite(threshold) else None,
        "threshold_is_negative_infinity": not math.isfinite(threshold),
        "thresholds": {k: v if math.isfinite(v) else None for k, v in thresholds.items()},
        "methods": summaries,
    }
