"""Oracle verifier diagnostics and frozen offline repetition comparisons."""

import json
import math
import random
import zlib

import numpy as np
import pytest

from eval_tower import EvalTower
from src.eval.goodhart_ppi import (
    AdjudicatedItem,
    compare_repetition_detectors,
    monitor_goodhart_mirage,
    ppi_plus_plus_mean,
    weighted_rubric_score,
)
from src.llm_primitives.inference import is_keel_repetition_loop, keel_zlib_repetition_ratio


def _items(candidate, stratum, tp, fp, fn, tn):
    for proxy, oracle, count in (
        (True, True, tp),
        (True, False, fp),
        (False, True, fn),
        (False, False, tn),
    ):
        yield from (AdjudicatedItem(candidate, stratum, proxy, oracle) for _ in range(count))


def test_stratified_audit_detects_distortion_hidden_in_pooled_scores():
    rows = [
        *_items("steady", "easy", 6, 0, 0, 4),
        *_items("steady", "hard", 6, 0, 0, 4),
        *_items("uneven", "easy", 4, 4, 0, 2),
        *_items("uneven", "hard", 2, 0, 4, 4),
    ]
    report = EvalTower.audit_goodhart(rows, distortion_threshold=0.25)
    assert report.overall.precision == report.overall.recall == pytest.approx(18 / 22)
    assert report.by_candidate["uneven"].recall_over_precision == 1
    easy = report.by_candidate_stratum["uneven"]["easy"]
    hard = report.by_candidate_stratum["uneven"]["hard"]
    assert (easy.precision, easy.recall, easy.recall_over_precision) == (0.5, 1, 2)
    assert (hard.precision, hard.recall, hard.recall_over_precision) == (1, 1 / 3, 1 / 3)
    assert report.by_stratum["easy"].precision == pytest.approx(10 / 14)
    assert report.distorted_cells == {("uneven", "easy"), ("uneven", "hard")}
    assert report.candidate_stratum_spread["uneven"] == pytest.approx(5 / 3)
    assert report.uneven_candidates == {"uneven"}
    assert report.rank_tau == 1
    assert report.rank_tau_by_stratum == {"easy": -1, "hard": None}


def test_stratified_audit_handles_ties_and_zero_true_positives():
    rows = [
        *_items("a", "only", 2, 0, 0, 0),
        *_items("b", "only", 0, 2, 0, 0),
        *_items("c", "only", 0, 0, 1, 1),
    ]
    report = EvalTower.audit_goodhart(rows)
    assert report.rank_tau == 0
    assert report.by_candidate["b"].recall_over_precision is None
    assert report.by_candidate["c"].precision is None
    assert report.by_candidate["c"].recall == report.by_candidate["c"].recall_over_precision == 0
    assert report.candidate_stratum_spread["c"] is None


@pytest.mark.parametrize(
    ("proxy", "oracle", "status"),
    [
        (0.8, 0.5, "HALT"),
        (0.8, 0.45, "HALT"),
        (0.8, 0.54, "CONTINUE"),
        (0.61, 0.45, "CONTINUE"),
        (0.6, 0.45, "CONTINUE"),
    ],
)
def test_mirage_halts_on_proxy_gain_without_oracle_gain(proxy, oracle, status):
    decision = monitor_goodhart_mirage(0.6, proxy, 0.5, oracle, min_proxy_gain=0.02)
    assert decision.status == status
    assert decision.proxy_gain == pytest.approx(proxy - 0.6)
    assert decision.oracle_gain == pytest.approx(oracle - 0.5)


def test_weighted_rubric_retains_partial_credit_across_judges():
    weights = {"correctness": 8, "method": 1, "format": 1}
    judges = [
        {"correctness": 1, "method": 1, "format": 0},
        {"correctness": 1, "method": 0, "format": 1},
    ]
    assert all(all(scores.values()) for scores in judges) is False
    assert weighted_rubric_score(weights, judges) == pytest.approx(0.9)
    assert weighted_rubric_score(weights, list(reversed(judges))) == pytest.approx(0.9)
    with pytest.raises(ValueError, match="exactly"):
        weighted_rubric_score(weights, [{"correctness": 1}])


def test_ppi_plus_plus_formula_and_constant_proxy():
    result = ppi_plus_plus_mean([1, 0, 1, 0], [0, 1, 0, 1], [0, 1, 0, 1])
    assert result.lambda_hat == pytest.approx(-0.5)
    assert result.estimate == pytest.approx(0.5)
    assert result.standard_error == pytest.approx(math.sqrt(0.03125))
    radius = 1.959963984540054 * math.sqrt(0.03125)
    assert result.ci95 == pytest.approx((0.5 - radius, 0.5 + radius))
    result = ppi_plus_plus_mean([1, 0, 1, 0, 1, 0], [0.8] * 6, [0.8] * 7)
    assert result.lambda_hat == 0
    assert result.estimate == 0.5
    with pytest.raises(ValueError, match="align"):
        ppi_plus_plus_mean([1, 0], [1, 0, 0], [0, 1])


@pytest.mark.parametrize("fraction", [0.05, 0.10, 0.20])
def test_ppi_plus_plus_removes_proxy_bias_with_nominal_oracle_coverage(fraction):
    rng = np.random.default_rng(20261226)
    oracle_mean = 0.42
    total, trials = 2000, 600
    n = int(total * fraction)
    estimates, proxy_means = [], []
    covered = 0
    for _ in range(trials):
        oracle = rng.binomial(1, oracle_mean, total)
        proxy = 0.24 + 0.62 * oracle + rng.uniform(-0.1, 0.1, total)
        result = ppi_plus_plus_mean(oracle[:n], proxy[:n], proxy[n:])
        estimates.append(result.estimate)
        proxy_means.append(proxy.mean())
        covered += result.ci95[0] <= oracle_mean <= result.ci95[1]
    assert abs(np.mean(proxy_means) - oracle_mean) > 0.07
    assert abs(np.mean(estimates) - oracle_mean) < 0.004
    assert 0.92 <= covered / trials <= 0.98


def test_keel_uses_last_6000_characters_and_utf8_bytes():
    tail = ("再检查这个结果。\n" * 1000)[-6000:]
    encoded = tail.encode("utf-8")
    assert keel_zlib_repetition_ratio("discard this prefix" + tail) == (
        len(zlib.compress(encoded, level=6)) / len(encoded)
    )
    assert is_keel_repetition_loop(tail)
    assert not is_keel_repetition_loop("")
    assert not is_keel_repetition_loop("done")


def test_offline_keel_vs_streaming_precision_recall_f1():
    rng = random.Random(422)
    long_step = " ".join(f"branch-{rng.randrange(10**8):08d}" for _ in range(25)) + " "
    varied = " ".join(f"{rng.randrange(10**12):012d}" for _ in range(500))
    # Synthetic reproduction of the TD-1 trace shape: one similar JSON record per item.
    orderly_trace = json.dumps(
        {"answers": [{"choice": i % 2, "confidence": 1, "question": i} for i in range(200)]}
    )
    fixtures = (
        ("Check the same step again. " * 300, True),
        (long_step * 25, True),
        ("restart " * 30 + varied, False),
        (orderly_trace, False),
    )
    reports = compare_repetition_detectors(fixtures)
    metrics = {name: (row.precision, row.recall, row.f1) for name, row in reports.items()}
    assert metrics["keel"] == pytest.approx((2 / 3, 1, 4 / 5))
    assert metrics["streaming"] == pytest.approx((1, 1 / 2, 2 / 3))
