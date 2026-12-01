"""Clean-room, stdlib-only statistics for EPYC eval / calibration reports.

This module consolidates metric functions that had been copy-pasted (and had
begun to drift) across the orchestrator's analysis, graph-router, eval-tower,
and maintenance scripts. Everything here is pure ``math`` — **no numpy, no
sklearn, no pandas**, and (by rule) **no import from ``scripts/``**: this module
lives under ``src`` and is imported *by* scripts, never the other way around.

Consolidated prior copies (all now delegate here):

* ``wilson_interval`` replaces
  - ``scripts/analysis/reviewer_calibration_report.py::wilson_interval``
  - ``scripts/graph_router/extract_journal_soft_labels.py::_wilson_lower`` /
    ``_wilson_upper``
  (a third copy lives in the epyc-inference-research repo and is out of scope
  for this orchestrator-only consolidation).

* ``expected_calibration_error`` replaces
  - ``scripts/analysis/reviewer_calibration_report.py::ece``
  - ``orchestration/repl_memory/replay/engine.py::_expected_calibration_error``
  - ``scripts/maintenance/analyze_verifier_shadow.py::_ece``
  - ``scripts/graph_router/{train_verifier_head,mc_dropout_eval,
    train_frontdoor_verifier}.py::_ece``

* ``roc_auc`` replaces
  - ``scripts/analysis/reviewer_calibration_report.py::roc_auc``
  - ``scripts/maintenance/analyze_verifier_shadow.py::_roc_auc``
  - ``scripts/graph_router/{train_verifier_head,mc_dropout_eval,
    train_frontdoor_verifier}.py::_roc_auc``
  (``evaluate_offline_reward_verifier_model_families.py`` imports ``_roc_auc``
  from ``train_verifier_head`` and so inherits this consolidation transitively).

* ``compute_calibration_metrics`` replaces
  - ``scripts/autopilot/eval_tower.py::compute_calibration_metrics`` and its
    local rank/cohort helpers.

Deliberately **not** consolidated here:

* **McNemar** — the canonical exact paired-McNemar test already lives at
  ``scripts/autopilot/paired_stats.py::mcnemar_from_vectors``; it stays there.
* **Brier score** — each call site keeps its own one-line Brier; it was never
  the source of drift and is out of scope for this module.
* ``src/llm_primitives/stats.py::StatsMixin`` — that is an unrelated
  call-logging mixin; these are free functions and do not touch it.

External reference: ``roc_auc`` uses the tie-averaged Mann-Whitney U estimator,
which matches ``sklearn.metrics.roc_auc_score``. The intake-802 source
``llm_decode_bench.py`` was read for behavioral reference only — it is
UNLICENSED and no code was copied from it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

# Two-sided 95% normal quantile. This is the value the intake-802 source and the
# paired-significance methodology note (research/deep-dives/
# 2026-07-11-paired-significance-eval-methodology.md) standardize on. The prior
# copies used the rounded 1.96; callers that must reproduce a historical number
# bit-for-bit pass ``z=1.96`` explicitly (the delegating wrappers do exactly
# that), so this sharper default only affects new call sites.
DEFAULT_WILSON_Z = 1.959964

# The six per-role EV-4 calibration metrics, in report order.
CALIBRATION_METRIC_KEYS = (
    "ece",
    "auroc",
    "top1_accuracy",
    "bottom1_accuracy",
    "spearman_rho",
    "mae",
)


def wilson_interval(
    correct: int,
    total: int,
    z: float = DEFAULT_WILSON_Z,
) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion.

    Args:
        correct: number of successes.
        total: number of trials.
        z: normal quantile (default two-sided 95%). Pass ``1.96`` to reproduce
            the rounded constant the pre-consolidation copies used.

    Returns:
        ``(lower, upper)`` bounds clamped to ``[0.0, 1.0]``. For
        ``total <= 0`` the maximally-uninformative ``(0.0, 1.0)`` is returned —
        this matches every prior copy's degenerate-input behavior (the
        reviewer-report interval and the soft-label ``_wilson_lower``/
        ``_wilson_upper`` both returned 0.0 / 1.0 on an empty denominator).
    """
    if total <= 0:
        return (0.0, 1.0)
    p = correct / total
    denom = 1.0 + z * z / total
    centre = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return (max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom))


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[float],
    n_bins: int = 10,
) -> float | None:
    """Expected Calibration Error over equal-width probability bins.

    ``ECE = sum_bins (bin_fraction * |mean_accuracy - mean_confidence|)``.

    Bins are the equal-width intervals ``[i/n_bins, (i+1)/n_bins)`` for
    ``i < n_bins - 1``; the final bin is closed on the right (``<=``) so a
    confidence of exactly ``1.0`` lands in it. This is the identical binning
    used by all prior copies (the reviewer report, the replay engine, and the
    numpy graph-router / shadow variants).

    Args:
        probs: predicted probabilities / confidences in ``[0, 1]``.
        labels: ground-truth outcomes (``0``/``1`` or float in ``[0, 1]``).
        n_bins: number of equal-width bins (default 10).

    Returns:
        The ECE as a float, or ``None`` when ``probs`` is empty (calibration
        undefined). Callers that need the historical "0.0 on empty" convention
        wrap this and coalesce ``None`` -> ``0.0``.
    """
    probs = [float(p) for p in probs]
    labels = [float(y) for y in labels]
    n = len(probs)
    if n == 0:
        return None
    if len(labels) != n:
        raise ValueError(f"probs/labels length mismatch: {n} != {len(labels)}")

    total = 0.0
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i < n_bins - 1:
            idx = [k for k in range(n) if lo <= probs[k] < hi]
        else:
            idx = [k for k in range(n) if lo <= probs[k] <= hi]
        m = len(idx)
        if m:
            bin_conf = sum(probs[k] for k in idx) / m
            bin_acc = sum(labels[k] for k in idx) / m
            total += (m / n) * abs(bin_acc - bin_conf)
    return total


def roc_auc(
    scores: Sequence[float],
    labels: Sequence[float],
) -> float | None:
    """Rank-based ROC-AUC (Mann-Whitney U) with tie averaging.

    The positive class is ``label >= 0.5``. Tied scores share the mean of the
    ranks they span, which makes this equal to ``sklearn.metrics.roc_auc_score``
    and to the reviewer-report ``roc_auc``. (The pre-consolidation numpy
    ``argsort(argsort(...))`` variants did **not** average ties; on the
    continuous score distributions those scripts feed this function the two
    agree exactly, and on genuine ties the tie-averaged value here is the
    order-independent, correct one.)

    Args:
        scores: predictor scores (higher = more likely positive).
        labels: ground-truth outcomes; positive iff ``>= 0.5``.

    Returns:
        The AUC as a float, or ``None`` when one class is absent (AUC
        undefined). Callers that need the historical ``float('nan')`` convention
        wrap this and coalesce ``None`` -> ``nan``.
    """
    scores = [float(s) for s in scores]
    labels = [float(y) for y in labels]
    n = len(scores)
    if len(labels) != n:
        raise ValueError(f"scores/labels length mismatch: {n} != {len(labels)}")
    if n == 0:
        return None
    # SCORE-20: reject non-finite scores/labels and out-of-range non-binary
    # labels cleanly instead of letting NaN/multiclass values fall into a class
    # bucket or emit a bogus rank statistic.
    if not all(math.isfinite(s) for s in scores):
        return None
    if not all(math.isfinite(y) and 0.0 <= y <= 1.0 for y in labels):
        return None

    pos = sum(1 for y in labels if y >= 0.5)
    neg = n - pos
    if pos == 0 or neg == 0:
        return None

    # Average ranks (1-based); tied scores share the mean rank of their block.
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based mean rank for the tie block
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    rank_pos = sum(ranks[k] for k in range(n) if labels[k] >= 0.5)
    return (rank_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """1-based tie-averaged ranks (same convention as ``roc_auc``)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return None
    return cov / math.sqrt(var_x * var_y)


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman rank correlation (tie-averaged).

    None when undefined: fewer than 2 paired points, a length mismatch, or a
    constant vector on either axis (rank variance is 0).
    """
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson(_average_ranks(xs), _average_ranks(ys))


def _cohort_accuracy(
    confidences: Sequence[float],
    labels: Sequence[float],
    *,
    pick_max: bool,
) -> float | None:
    """Accuracy of the max- (or min-) confidence cohort.

    Ties are averaged: when several items share the extreme confidence the
    metric is the mean label over that whole cohort, so with distinct
    confidences this reduces to exactly the single top-1 / bottom-1 item.
    """
    if not confidences:
        return None
    target = max(confidences) if pick_max else min(confidences)
    cohort = [lab for conf, lab in zip(confidences, labels) if conf == target]
    if not cohort:
        return None
    return sum(cohort) / len(cohort)


def compute_calibration_metrics(
    confidences: Sequence[float],
    labels: Sequence[float],
) -> dict[str, float | None]:
    """EV-4 calibration metrics from paired confidence/correctness vectors.

    Returns every key in ``CALIBRATION_METRIC_KEYS`` plus ``n``. Metrics return
    ``None`` where undefined: empty input, single-class / too few distinct
    confidences for AUROC, or a constant vector for Spearman.
    """
    conf = [float(c) for c in confidences]
    lab = [float(y) for y in labels]
    if len(conf) != len(lab):
        raise ValueError(
            f"confidences/labels length mismatch: {len(conf)} != {len(lab)}"
        )
    n = len(conf)
    ece = expected_calibration_error(conf, lab, n_bins=10) if n else None
    # SCORE-20: align AUROC class-presence guard with roc_auc()'s `y >= 0.5`
    # binary rule (not banker's round(), where round(0.5) == 0), reject
    # non-finite / out-of-[0, 1] labels cleanly, and allow >= 2 distinct
    # confidences (constant confidence remains undefined).
    auroc: float | None = None
    if (
        n
        and all(math.isfinite(c) for c in conf)
        and all(math.isfinite(y) and 0.0 <= y <= 1.0 for y in lab)
        and len({round(c, 6) for c in conf}) >= 2
    ):
        pos_count = sum(1 for y in lab if y >= 0.5)
        if 0 < pos_count < n:
            auroc = roc_auc(conf, lab)
    mae = (sum(abs(c - y) for c, y in zip(conf, lab)) / n) if n else None
    return {
        "n": n,
        "ece": ece,
        "auroc": auroc,
        "top1_accuracy": _cohort_accuracy(conf, lab, pick_max=True),
        "bottom1_accuracy": _cohort_accuracy(conf, lab, pick_max=False),
        "spearman_rho": _spearman_rho(conf, lab),
        "mae": mae,
    }


# --------------------------------------------------------------------------- #
# Exact one-sided Fisher & stratified hypergeometric convolution (EV-TYPED-OUTCOME,
# intake-2791 / nanoeval pattern).
#
# Clean-room stdlib implementation using exact integer combinatorics (`math.comb`
# and `fractions.Fraction`) for small/medium tables so boundary decisions such as
# 3/3 vs 0/3 (exact p = 1/20 = 0.05 <= 0.05) never suffer float rounding drift,
# and overflow-safe normalized float64 convolution when the exact DP state space
# exceeds `_EXACT_STRATIFIED_MAX_OPS`.
# --------------------------------------------------------------------------- #

_EXACT_STRATIFIED_MAX_OPS = 500_000


def _validate_arm_counts(
    baseline_passed: int,
    baseline_scored: int,
    candidate_passed: int,
    candidate_scored: int,
) -> tuple[int, int, int, int]:
    """Validate non-negative integer counts for a 2x2 arm comparison."""
    vals = (baseline_passed, baseline_scored, candidate_passed, candidate_scored)
    for name, val in zip(
        ("baseline_passed", "baseline_scored", "candidate_passed", "candidate_scored"),
        vals,
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    if baseline_passed > baseline_scored:
        raise ValueError(
            f"baseline_passed ({baseline_passed}) exceeds baseline_scored ({baseline_scored})"
        )
    if candidate_passed > candidate_scored:
        raise ValueError(
            f"candidate_passed ({candidate_passed}) exceeds candidate_scored ({candidate_scored})"
        )
    return vals


def exact_prob_le_alpha(
    p_value: float,
    alpha: float,
    exact_fraction: tuple[int, int] | None = None,
) -> bool:
    """Compare a probability against ``alpha`` without binary-float boundary drift.

    When ``exact_fraction = (numerator, denominator)`` is available, compares
    ``Fraction(numerator, denominator) <= Fraction(str(alpha))`` so clean decimal
    thresholds (e.g., ``1/20 <= 0.05`` or ``1/100 <= 0.01``) evaluate exactly.
    """
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    if exact_fraction is not None:
        num, den = exact_fraction
        if den <= 0:
            raise ValueError(f"exact_fraction denominator must be positive, got {den!r}")
        return Fraction(num, den) <= Fraction(str(alpha))
    return p_value <= alpha


def fisher_minimum_p_floor(baseline_scored: int, candidate_scored: int) -> float:
    """Smallest achievable one-sided Fisher p-value for given arm sizes.

    Achieved when one arm passes all attempts and the other passes none:
    ``1 / comb(baseline_scored + candidate_scored, candidate_scored)``.
    Returns ``1.0`` when either arm has zero scored attempts.
    """
    if isinstance(baseline_scored, bool) or not isinstance(baseline_scored, int) or baseline_scored < 0:
        raise ValueError(f"baseline_scored must be a non-negative integer, got {baseline_scored!r}")
    if (
        isinstance(candidate_scored, bool)
        or not isinstance(candidate_scored, int)
        or candidate_scored < 0
    ):
        raise ValueError(
            f"candidate_scored must be a non-negative integer, got {candidate_scored!r}"
        )
    if baseline_scored == 0 or candidate_scored == 0:
        return 1.0
    return float(Fraction(1, math.comb(baseline_scored + candidate_scored, candidate_scored)))


def hypergeometric_pmf_weights(
    baseline_passed: int,
    baseline_scored: int,
    candidate_passed: int,
    candidate_scored: int,
) -> tuple[int, list[int], int]:
    """Exact integer hypergeometric PMF numerators and denominator for candidate passes.

    Conditioning on row totals ``(baseline_scored, candidate_scored)`` and column
    total ``P = baseline_passed + candidate_passed``, returns
    ``(x_min, weights, total_denom)`` where ``weights[k] / total_denom`` is
    ``P(X = x_min + k)`` under the null hypothesis of equal pass rates.
    """
    p0, n0, p1, n1 = _validate_arm_counts(
        baseline_passed, baseline_scored, candidate_passed, candidate_scored
    )
    total_n = n0 + n1
    total_passed = p0 + p1
    total_failed = total_n - total_passed
    x_min = max(0, n1 - total_failed)
    x_max = min(n1, total_passed)
    total_denom = math.comb(total_n, n1)
    weights = [
        math.comb(total_passed, x) * math.comb(total_failed, n1 - x)
        for x in range(x_min, x_max + 1)
    ]
    return x_min, weights, total_denom


def fisher_exact_one_sided(
    baseline_passed: int,
    baseline_scored: int,
    candidate_passed: int,
    candidate_scored: int,
) -> dict[str, Any]:
    """Exact one-sided 2x2 Fisher test comparing candidate vs baseline scored counts.

    Under H0 (equal pass probability across arms), candidate passes ``X`` follow
    ``Hypergeometric(N = n0 + n1, K = p0 + p1, n = n1)``:
      * ``p_worse``  = ``P(X <= candidate_passed)`` (regression tail)
      * ``p_better`` = ``P(X >= candidate_passed)`` (improvement tail)
      * ``p_exact``  = ``P(X == candidate_passed)``
      * ``p_floor``  = minimum achievable one-sided p-value for ``(n0, n1)``

    Exact reduced rational ``(numerator, denominator)`` tuples are also returned
    as ``p_worse_exact`` and ``p_better_exact`` for drift-free threshold checks.
    """
    p0, n0, p1, n1 = _validate_arm_counts(
        baseline_passed, baseline_scored, candidate_passed, candidate_scored
    )
    if n0 == 0 or n1 == 0:
        return {
            "p_worse": 1.0,
            "p_better": 1.0,
            "p_exact": 1.0,
            "p_floor": 1.0,
            "p_worse_exact": (1, 1),
            "p_better_exact": (1, 1),
        }
    x_min, weights, total_denom = hypergeometric_pmf_weights(p0, n0, p1, n1)
    worse_num = sum(w for idx, w in enumerate(weights) if x_min + idx <= p1)
    better_num = sum(w for idx, w in enumerate(weights) if x_min + idx >= p1)
    exact_num = weights[p1 - x_min]
    worse_frac = Fraction(min(worse_num, total_denom), total_denom)
    better_frac = Fraction(min(better_num, total_denom), total_denom)
    exact_frac = Fraction(exact_num, total_denom)
    return {
        "p_worse": min(1.0, float(worse_frac)),
        "p_better": min(1.0, float(better_frac)),
        "p_exact": min(1.0, float(exact_frac)),
        "p_floor": fisher_minimum_p_floor(n0, n1),
        "p_worse_exact": (worse_frac.numerator, worse_frac.denominator),
        "p_better_exact": (better_frac.numerator, better_frac.denominator),
    }


def stratified_exact_one_sided(
    strata: Sequence[tuple[int, int, int, int]],
    *,
    max_exact_ops: int = _EXACT_STRATIFIED_MAX_OPS,
) -> dict[str, Any]:
    """Exact stratified one-sided test across 2x2 strata (exact CMH convolution).

    Each stratum is ``(baseline_passed, baseline_scored, candidate_passed,
    candidate_scored)``. Under H0 (candidate and baseline have identical pass
    probability within each stratum, while baseline difficulty may vary
    arbitrarily across strata), the per-stratum candidate pass counts ``X_t``
    are conditionally independent hypergeometric variables and their sum
    ``S = sum_t X_t`` has an exact null distribution given by discrete
    convolution of the per-stratum hypergeometric PMFs.

    Strata with zero scored attempts on either arm carry no cross-arm
    information and are skipped (counted in ``strata_skipped``). Degenerate
    unanimous strata (all passed or all failed on both arms) have a point-mass
    PMF and leave tail probabilities strictly invariant.

    Returns exact one-sided tails ``p_worse = P(S <= s_obs)`` and
    ``p_better = P(S >= s_obs)`` plus support bounds and expected count under H0.
    """
    validated: list[tuple[int, int, int, int]] = []
    skipped = 0
    for item in strata:
        if len(item) != 4:
            raise ValueError(f"each stratum must be a 4-tuple (p0, n0, p1, n1), got {item!r}")
        p0, n0, p1, n1 = _validate_arm_counts(item[0], item[1], item[2], item[3])
        if n0 == 0 or n1 == 0:
            skipped += 1
            continue
        validated.append((p0, n0, p1, n1))

    if not validated:
        return {
            "p_worse": 1.0,
            "p_better": 1.0,
            "p_worse_exact": (1, 1),
            "p_better_exact": (1, 1),
            "observed_candidate_passed": 0,
            "expected_candidate_passed": 0.0,
            "support_min": 0,
            "support_max": 0,
            "strata_used": 0,
            "strata_informative": 0,
            "strata_skipped": skipped,
            "exact_arithmetic": True,
        }

    # Precompute per-stratum hypergeometric tables and estimate DP cost.
    tables: list[tuple[int, list[int], int]] = []
    observed = 0
    expected = 0.0
    informative = 0
    est_ops = 0
    running_width = 1
    for p0, n0, p1, n1 in validated:
        observed += p1
        expected += (n1 * (p0 + p1)) / (n0 + n1)
        x_min, weights, total_denom = hypergeometric_pmf_weights(p0, n0, p1, n1)
        tables.append((x_min, weights, total_denom))
        w_len = len(weights)
        if w_len > 1:
            informative += 1
            est_ops += running_width * w_len
            running_width += w_len - 1

    use_exact = est_ops <= max_exact_ops
    offset = 0
    if use_exact:
        dist_int: list[int] = [1]
        denom_int = 1
        for x_min, weights, total_denom in tables:
            offset += x_min
            if len(weights) == 1:
                continue
            nxt_int = [0] * (len(dist_int) + len(weights) - 1)
            for i, a in enumerate(dist_int):
                if a:
                    for j, b in enumerate(weights):
                        if b:
                            nxt_int[i + j] += a * b
            dist_int = nxt_int
            denom_int *= total_denom
        support_max = offset + len(dist_int) - 1
        worse_num = sum(w for idx, w in enumerate(dist_int) if offset + idx <= observed)
        better_num = sum(w for idx, w in enumerate(dist_int) if offset + idx >= observed)
        worse_frac = Fraction(min(worse_num, denom_int), denom_int)
        better_frac = Fraction(min(better_num, denom_int), denom_int)
        return {
            "p_worse": min(1.0, float(worse_frac)),
            "p_better": min(1.0, float(better_frac)),
            "p_worse_exact": (worse_frac.numerator, worse_frac.denominator),
            "p_better_exact": (better_frac.numerator, better_frac.denominator),
            "observed_candidate_passed": observed,
            "expected_candidate_passed": expected,
            "support_min": offset,
            "support_max": support_max,
            "strata_used": len(validated),
            "strata_informative": informative,
            "strata_skipped": skipped,
            "exact_arithmetic": True,
        }

    dist_flt: list[float] = [1.0]
    for x_min, weights, total_denom in tables:
        offset += x_min
        if len(weights) == 1:
            continue
        probs = [float(Fraction(w, total_denom)) for w in weights]
        nxt_flt = [0.0] * (len(dist_flt) + len(probs) - 1)
        for i, a in enumerate(dist_flt):
            if a:
                for j, b in enumerate(probs):
                    if b:
                        nxt_flt[i + j] += a * b
        total_mass = sum(nxt_flt)
        if total_mass > 0.0:
            nxt_flt = [v / total_mass for v in nxt_flt]
        dist_flt = nxt_flt
    support_max = offset + len(dist_flt) - 1
    p_worse = min(1.0, sum(p for idx, p in enumerate(dist_flt) if offset + idx <= observed))
    p_better = min(1.0, sum(p for idx, p in enumerate(dist_flt) if offset + idx >= observed))
    return {
        "p_worse": p_worse,
        "p_better": p_better,
        "p_worse_exact": None,
        "p_better_exact": None,
        "observed_candidate_passed": observed,
        "expected_candidate_passed": expected,
        "support_min": offset,
        "support_max": support_max,
        "strata_used": len(validated),
        "strata_informative": informative,
        "strata_skipped": skipped,
        "exact_arithmetic": False,
    }
