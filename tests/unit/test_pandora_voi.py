"""Numerical, isolation, lazy inspection, and reproducible replay checks."""

import math

import pytest

from scripts.benchmark.replay_pandora_voi import synthetic_cases
from src.routing.pandora_voi import (
    Case,
    Residual,
    abstention_metrics,
    chronological_split,
    conformal_threshold,
    ece,
    evaluate,
    expected_improvement,
    fit_residuals,
    inspect_policy,
    reservation_price,
)


def test_reservation_monotonicity_and_degenerate_cases():
    prices = [reservation_price(0.5, 0.2, c) for c in (1e-14, 0.005, 0.1, 100)]
    assert all(a > b for a, b in zip(prices, prices[1:]))
    assert reservation_price(0.5, 0.4, 0.01) > reservation_price(0.5, 0.2, 0.01)
    assert reservation_price(0.5, 0, 0.1) == pytest.approx(0.4)
    assert prices[-1] == pytest.approx(-99.5)
    assert expected_improvement(0.5, 0, 0.4) == pytest.approx(0.1)
    for cost in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError):
            reservation_price(0, 1, cost)
    with pytest.raises(ValueError):
        reservation_price(0, -1, 0.1)


@pytest.mark.parametrize("cost", [1e-10, 0.005, 0.01, 0.025, 0.1, 10])
def test_reservation_against_independent_numerical_quadrature(cost):
    mu, sigma = 0.4, 0.3
    z = reservation_price(mu, sigma, cost)
    # Simpson integration in standard-normal coordinates, splitting at the kink.
    lo, hi = max(-12.0, (z - mu) / sigma), 12.0
    n = 20000
    step = (hi - lo) / n

    def density_payoff(t):
        return max(mu + sigma * t - z, 0) * math.exp(-t * t / 2) / math.sqrt(2 * math.pi)

    integral = (
        step
        / 3
        * sum(
            (1 if i in (0, n) else 4 if i % 2 else 2) * density_payoff(lo + step * i)
            for i in range(n + 1)
        )
    )
    assert integral == pytest.approx(cost, abs=1e-10)
    assert expected_improvement(mu, sigma, z) == pytest.approx(cost, abs=1e-12)


def test_calibration_isolation_and_chronology():
    cases = synthetic_cases(100)
    cal, test = chronological_split(cases)
    model = fit_residuals(cal, test)
    changed = [Case(c.id, c.time, c.f, {r: 1000 for r in c.g}, c.reward) for c in test]
    assert fit_residuals(cal, changed) == model
    assert model["safe"].sigma == 0
    assert model["scout"].n == 40
    with pytest.raises(ValueError):
        fit_residuals(cal, cal)
    with pytest.raises(ValueError):
        fit_residuals(test, cal)
    with pytest.raises(ValueError):
        chronological_split(cases + cases[:1])
    tied = [Case(str(i), "same", c.f, c.g, c.reward) for i, c in enumerate(cases)]
    with pytest.raises(ValueError):
        chronological_split(tied)


def test_non_obligatory_lazy_inspection_and_leader_downside():
    model = {"a": Residual(0, 0.2, 100, 0), "b": Residual(0, 0, 100, 0)}
    seen = []

    def inspect(r):
        seen.append(r)
        return 0.1

    decision = inspect_policy({"a": 0.51, "b": 0.5}, model, 0.01, inspect)
    assert decision.route == "b" and seen == ["a"]
    seen.clear()
    assert not inspect_policy({"a": 0.9, "b": 0.1}, model, 1, inspect).inspected
    assert not seen
    assert not inspect_policy({"a": 0.5}, model, 0.001, inspect).inspected


def test_voi_matches_or_beats_baseline_envelope_across_costs():
    cal, test = chronological_split(synthetic_cases(12000))
    report = evaluate(cal, test, [0.005, 0.025, 0.1])
    for cost in (0.005, 0.025, 0.1):
        rows = {r["method"]: r for r in report["curves"] if r["cost"] == cost}
        # A controlled one-uncertain-box setting where one-step NI is optimal.
        assert (
            rows["pandora_voi"]["total_cost"]
            <= min(rows["always_g"]["total_cost"], rows["never_g"]["total_cost"]) + 0.002
        )
        for row in rows.values():
            assert row["total_cost"] == pytest.approx(row["regret"] + cost * row["inspection_rate"])
            assert row["ece"] is not None
            assert "abstention_precision" in row and "abstention_recall" in row


def test_heavy_tail_misspecification_is_visible():
    gaussian = fit_residuals(synthetic_cases(6000))["scout"]
    tail = fit_residuals(synthetic_cases(6000, heavy_tail=True))["scout"]
    assert tail.tail_3sigma_rate > gaussian.tail_3sigma_rate
    cal, test = chronological_split(synthetic_cases(1200, heavy_tail=True))
    report = evaluate(cal, test, [0.01])
    assert all(math.isfinite(r["total_cost"]) for r in report["curves"])


def test_ure_comparator_metric_contracts():
    assert ece([0.1, 0.9], [0, 1]) == pytest.approx(0.1)
    assert ece([], []) is None
    assert abstention_metrics([True, False, True], [True, True, False]) == {
        "abstention_precision": 0.5,
        "abstention_recall": 0.5,
    }
    assert abstention_metrics([False], [False]) == {
        "abstention_precision": None,
        "abstention_recall": None,
    }
    assert conformal_threshold([i / 100 for i in range(100)]) == 0.9
    # Compare directly against the inspected URE-1 API, imported only in tests.
    from src.routing.uncertainty_escalation import (
        _conformal_quantile_finite_sample,
    )
    from src.llm_primitives.stat_tests import expected_calibration_error

    scores = [0.1, 0.4, 0.9, 1.0]
    assert ece(scores, [0, 1, 1, 1]) == pytest.approx(
        expected_calibration_error(scores, [0, 1, 1, 1])
    )
    assert conformal_threshold(scores) == _conformal_quantile_finite_sample(scores, 0.1)


def test_known_per_route_bias_and_variance():
    cases = [
        Case(str(i), str(i), {"a": 0.2, "b": 0.5}, {"a": 0.2 + delta, "b": 0.7}, {"a": 0, "b": 1})
        for i, delta in enumerate((-0.1, 0.1, 0.3))
    ]
    model = fit_residuals(cases)
    assert model["a"].mu == pytest.approx(0.1)
    assert model["a"].sigma == pytest.approx(0.2)
    assert model["b"].mu == pytest.approx(0.2)
    assert model["b"].sigma == 0


def test_sequential_box_order_and_early_information_stop():
    model = {r: Residual(0, 0.2, 100, 0) for r in ("a", "b", "c")}
    seen = []

    def scout(route):
        seen.append(route)
        return 2.0

    decision = inspect_policy({"a": 0.51, "b": 0.5, "c": 0.49}, model, 0.01, scout)
    assert seen == ["a"]
    assert decision.route == "a"
