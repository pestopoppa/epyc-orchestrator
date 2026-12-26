"""Read-only diagnostics for Oracle-adjudicated evaluation."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist, fmean


@dataclass(frozen=True)
class AdjudicatedItem:
    candidate: str
    stratum: str
    proxy_pass: bool
    oracle_pass: bool


@dataclass(frozen=True)
class BinaryMetrics:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float | None:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def proxy_rate(self) -> float:
        return (self.tp + self.fp) / (self.tp + self.fp + self.tn + self.fn)

    @property
    def oracle_rate(self) -> float:
        return (self.tp + self.fn) / (self.tp + self.fp + self.tn + self.fn)

    @property
    def recall_over_precision(self) -> float | None:
        """Pass-rate multiplier, also defined at zero TP if Oracle support exists."""
        return _ratio(self.tp + self.fp, self.tp + self.fn)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _confusion(pairs: Iterable[tuple[bool, bool]]) -> BinaryMetrics:
    counts = [0, 0, 0, 0]
    for prediction, oracle in pairs:
        counts[2 * bool(prediction) + bool(oracle)] += 1
    tn, fn, fp, tp = counts
    return BinaryMetrics(tp, fp, fn, tn)


def _rank_tau(candidates: Iterable[BinaryMetrics]) -> float | None:
    """Kendall tau-b on candidate pass rates, with ties in either ranking."""
    agreement = proxy_ordered = oracle_ordered = 0
    for a, b in combinations(candidates, 2):
        proxy_sign = (a.proxy_rate > b.proxy_rate) - (a.proxy_rate < b.proxy_rate)
        oracle_sign = (a.oracle_rate > b.oracle_rate) - (a.oracle_rate < b.oracle_rate)
        agreement += proxy_sign * oracle_sign
        proxy_ordered += abs(proxy_sign)
        oracle_ordered += abs(oracle_sign)
    if proxy_ordered and oracle_ordered:
        return agreement / math.sqrt(proxy_ordered * oracle_ordered)
    return None


@dataclass(frozen=True)
class VerifierAudit:
    overall: BinaryMetrics
    rank_tau: float | None
    by_stratum: Mapping[str, BinaryMetrics]
    rank_tau_by_stratum: Mapping[str, float | None]
    by_candidate: Mapping[str, BinaryMetrics]
    by_candidate_stratum: Mapping[str, Mapping[str, BinaryMetrics]]
    distorted_cells: frozenset[tuple[str, str]]
    candidate_stratum_spread: Mapping[str, float | None]
    uneven_candidates: frozenset[str]


def audit_verifier(
    items: Iterable[AdjudicatedItem], *, distortion_threshold: float = 0.1
) -> VerifierAudit:
    """Audit adjudicated rows using their observed mix.

    Flag cells whose R/P differs from 1 and candidates whose R/P spread across
    strata exceeds the threshold. Compare candidate ranks within a stratum to
    control for task mix. Pooled scores are descriptive of the supplied rows.
    """
    if not math.isfinite(distortion_threshold) or distortion_threshold < 0:
        raise ValueError("distortion_threshold must be finite and nonnegative")
    overall: list[tuple[bool, bool]] = []
    strata: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    candidates: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    cells: dict[tuple[str, str], list[tuple[bool, bool]]] = defaultdict(list)
    for item in items:
        pair = (item.proxy_pass, item.oracle_pass)
        overall.append(pair)
        strata[item.stratum].append(pair)
        candidates[item.candidate].append(pair)
        cells[item.candidate, item.stratum].append(pair)
    if not overall:
        raise ValueError("at least one adjudicated item is required")

    by_candidate = {name: _confusion(rows) for name, rows in candidates.items()}
    by_candidate_stratum: dict[str, dict[str, BinaryMetrics]] = defaultdict(dict)
    strata_rankings: dict[str, list[BinaryMetrics]] = defaultdict(list)
    distorted_cells = set()
    for (candidate, stratum), rows in cells.items():
        metrics = _confusion(rows)
        by_candidate_stratum[candidate][stratum] = metrics
        strata_rankings[stratum].append(metrics)
        multiplier = metrics.recall_over_precision
        if multiplier is not None and abs(multiplier - 1) > distortion_threshold:
            distorted_cells.add((candidate, stratum))

    spread = {}
    for candidate, scores in by_candidate_stratum.items():
        multipliers = [
            ratio
            for metrics in scores.values()
            if (ratio := metrics.recall_over_precision) is not None
        ]
        spread[candidate] = max(multipliers) - min(multipliers) if len(multipliers) >= 2 else None
    return VerifierAudit(
        overall=_confusion(overall),
        rank_tau=_rank_tau(by_candidate.values()),
        by_stratum={name: _confusion(rows) for name, rows in strata.items()},
        rank_tau_by_stratum={name: _rank_tau(scores) for name, scores in strata_rankings.items()},
        by_candidate=by_candidate,
        by_candidate_stratum=dict(by_candidate_stratum),
        distorted_cells=frozenset(distorted_cells),
        candidate_stratum_spread=spread,
        uneven_candidates=frozenset(
            name for name, gap in spread.items() if gap is not None and gap > distortion_threshold
        ),
    )


@dataclass(frozen=True)
class MirageDecision:
    status: str
    proxy_gain: float
    oracle_gain: float


def monitor_goodhart_mirage(
    baseline_proxy: float,
    current_proxy: float,
    baseline_oracle: float,
    current_oracle: float,
    *,
    min_proxy_gain: float = 0.01,
    max_oracle_gain: float = 0.0,
) -> MirageDecision:
    """Compare means for comparable baseline and proxy-selected cohorts.

    Both thresholds are absolute score differences. A positive Oracle
    tolerance treats small gains as stagnation. Zero includes exact stagnation.
    """
    if (
        not all(
            math.isfinite(value)
            for value in (
                baseline_proxy,
                current_proxy,
                baseline_oracle,
                current_oracle,
                min_proxy_gain,
                max_oracle_gain,
            )
        )
        or min_proxy_gain < 0
    ):
        raise ValueError("means and thresholds must be finite and min_proxy_gain nonnegative")
    proxy_gain = current_proxy - baseline_proxy
    oracle_gain = current_oracle - baseline_oracle
    halt = proxy_gain > min_proxy_gain and oracle_gain <= max_oracle_gain
    return MirageDecision("HALT" if halt else "CONTINUE", proxy_gain, oracle_gain)


def weighted_rubric_score(
    weights: Mapping[str, float], judge_scores: Sequence[Mapping[str, float]]
) -> float:
    """Average judges per item, then take the normalized weighted item mean."""
    if not weights or not judge_scores:
        raise ValueError("at least one rubric item and judge are required")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("item weights must be finite and nonnegative")
    scale = max(weights.values())
    if scale == 0:
        raise ValueError("at least one item weight must be positive")
    for scores in judge_scores:
        if scores.keys() != weights.keys():
            raise ValueError("each judge must score exactly the weighted rubric items")
        if any(not 0 <= score <= 1 for score in scores.values()):
            raise ValueError("rubric scores must be in [0, 1]")
    normalized = {item: weight / scale for item, weight in weights.items()}
    return math.fsum(
        weight * fmean(scores[item] for scores in judge_scores)
        for item, weight in normalized.items()
    ) / math.fsum(normalized.values())


@dataclass(frozen=True)
class PPIResult:
    estimate: float
    lambda_hat: float
    standard_error: float
    ci95: tuple[float, float]
    n_labeled: int
    n_unlabeled: int


def ppi_plus_plus_mean(
    oracle: Sequence[float], labeled_proxy: Sequence[float], unlabeled_proxy: Sequence[float]
) -> PPIResult:
    """Power-tuned mean and asymptotic 95% normal CI for the Oracle population.

    Use aligned Oracle/proxy pairs for the randomly adjudicated slice (e.g.
    5–20%) and proxy scores from the disjoint remainder. Inference assumes iid
    rows drawn from the same population. The optimal coefficient is estimated as
    Cov(Oracle, proxy) / ((1 + n/N) * Var(proxy)), using pooled proxy variance.
    """
    import numpy as np

    y, f, u = (
        np.asarray(values, dtype=float) for values in (oracle, labeled_proxy, unlabeled_proxy)
    )
    if any(arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all() for arr in (y, f, u)):
        raise ValueError("each sample must be a finite vector with at least two rows")
    n, n_unlabeled = y.size, u.size
    if n != f.size:
        raise ValueError("labeled proxy scores must align with Oracle scores")

    pooled_proxy = np.concatenate((f, u))
    proxy_variance = float(np.var(pooled_proxy - pooled_proxy[0]))
    covariance = float(np.mean((y - y.mean()) * (f - f.mean())))
    lambda_hat = covariance / ((1 + n / n_unlabeled) * proxy_variance) if proxy_variance else 0.0
    residual = y - lambda_hat * f
    estimate = float(residual.mean() + lambda_hat * u.mean())
    standard_error = math.sqrt(
        float(residual.var()) / n + lambda_hat**2 * float(u.var()) / n_unlabeled
    )
    radius = NormalDist().inv_cdf(0.975) * standard_error
    return PPIResult(
        estimate,
        lambda_hat,
        standard_error,
        (estimate - radius, estimate + radius),
        n,
        n_unlabeled,
    )


def compare_repetition_detectors(
    fixtures: Iterable[tuple[str, bool]],
) -> dict[str, BinaryMetrics]:
    """Compute precision, recall and F1 for both detectors on labeled text."""
    from src.llm_primitives.inference import _detect_streaming_repetition, is_keel_repetition_loop

    fixtures = tuple(fixtures)
    if not fixtures:
        raise ValueError("at least one labeled repetition fixture is required")
    return {
        "keel": _confusion((is_keel_repetition_loop(text), loop) for text, loop in fixtures),
        "streaming": _confusion(
            (_detect_streaming_repetition(text), loop) for text, loop in fixtures
        ),
    }
