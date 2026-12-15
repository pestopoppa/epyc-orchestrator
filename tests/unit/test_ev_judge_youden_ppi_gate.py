import numpy as np
import pytest

from scripts.benchmark.ev_judge_youden_ppi_gate import (
    intervals,
    ppi_estimate,
    simulate,
    youden_diagnostic,
)


def test_j_bounds_and_intervals():
    for counts, expected in [((10, 0, 10, 0), 1), ((0, 10, 0, 10), -1), ((5, 5, 5, 5), 0)]:
        result = youden_diagnostic(*counts)
        assert result["youden_j"] == expected
        for interval in result["sensitivity_ci"].values():
            assert 0 <= interval[0] <= result["sensitivity"] <= interval[1] <= 1
    assert intervals(0, 10)["clopper_pearson"][0] == 0
    assert intervals(10, 10)["clopper_pearson"][1] == 1


@pytest.mark.parametrize("counts", [(-1, 1, 1, 1), (0, 1, 1, 0), (1, 0, 0, 1)])
def test_invalid_counts(counts):
    with pytest.raises(ValueError):
        youden_diagnostic(*counts)


def test_fail_closed_and_retry_inflation():
    assert youden_diagnostic(50, 50, 50, 50)["gate"] == "UNSAFE_FOR_RETRY_GATE"
    assert youden_diagnostic(60, 40, 60, 40)["gate"] == "UNSAFE_FOR_RETRY_GATE"
    result = youden_diagnostic(80, 35, 65, 20)
    rates = [row["judge_pass_rate"] for row in result["retry_curve"].values()]
    assert rates == sorted(rates)
    assert rates[-1] > rates[0]


@pytest.mark.parametrize("k", [1, 3, 10])
def test_ppi_recovery_and_coverage(k):
    rng = np.random.default_rng(42 + k)
    covered = 0
    for _ in range(80):
        ty, tz = simulate(rng, 250, k)
        gy, gz = simulate(rng, 500, k)
        _, pz = simulate(rng, 3000, k)
        result = ppi_estimate(pz, gy, gz, ty, tz)
        # Exact selected-attempt truth for independent Bernoulli attempts.
        q = 0.55 * 0.8 + 0.45 * 0.35
        truth = (0.55 * 0.8 / q) * (1 - (1 - q) ** k) + 0.55 * 0.2 / (1 - q) * (1 - q) ** k
        covered += result["ci95"][0] <= truth <= result["ci95"][1]
        assert abs(result["estimate"] - truth) < 0.15
    assert covered >= 76


def test_invalid_ppi_input():
    with pytest.raises(ValueError):
        ppi_estimate([1], [1, 0], [1], [1, 0], [1, 0])
