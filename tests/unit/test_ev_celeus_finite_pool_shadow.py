import importlib.util
import math
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[2] / "scripts/benchmark/ev_celeus_finite_pool_shadow.py"
SPEC = importlib.util.spec_from_file_location("celeus_shadow", PATH)
shadow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shadow)


def test_floor_and_probability_denominator_parity():
    q = shadow.acquisition_probabilities([0, 0, 3, 0], 0.4)
    assert min(q) == pytest.approx(0.1)
    assert sum(q) == pytest.approx(1)
    result = shadow.replay([0, 1, 0, 1], [0.1, 0.4, 0.9, 0.6], target_width=0)
    remaining = list(range(4))
    revealed = {}
    scores = [0.1, 0.4, 0.9, 0.6]
    labels = [0, 1, 0, 1]
    for step in result["trajectory"]:
        probabilities = shadow.acquisition_probabilities(
            [abs(scores[i] - 0.5) for i in remaining], 0.4
        )
        q = probabilities[remaining.index(step["index"])] / sum(probabilities)
        assert step["probability"] == pytest.approx(q)
        assert q >= step["floor"] - 1e-15
        base = (sum(revealed.values()) + sum(scores[i] for i in remaining)) / 4
        i = step["index"]
        assert step["signal"] == pytest.approx(base + (labels[i] - scores[i]) / (4 * q))
        revealed[i] = labels[i]
        remaining.remove(i)


@pytest.mark.parametrize("labels", [[0] * 8, [1] * 8, [1] + [0] * 7])
@pytest.mark.parametrize("seed", range(20))
def test_anytime_stress_coverage(labels, seed):
    result = shadow.replay(labels, [0.5] * 8, seed=seed, grid_size=10, target_width=0)
    assert all(
        step["interval"][0] <= result["true_mean"] <= step["interval"][1]
        for step in result["trajectory"]
    )


def test_cell_enclosure_preserves_between_grid_candidate():
    # Here point 0.5 is rejected but a nearby continuum remains accepted.
    history = [0.8] * 80
    interval, failed = shadow.enclosure(history, 10, 0.05, 0.4)
    assert not failed
    scale = 3.5
    for k in range(1001):
        theta = k / 1000
        plus = sum(math.log1p(0.5 * (s - theta) / scale) for s in history)
        minus = sum(math.log1p(0.5 * (theta - s) / scale) for s in history)
        if max(plus, minus) <= math.log(40):
            assert interval[0] <= theta <= interval[1]


def test_empty_intersection_fails_closed():
    assert shadow.enclosure([], 10, 0.05, 0.4, (0.8, 0.2)) == ((0.0, 1.0), True)
    assert shadow.enclosure([1.0] * 10000, 10, 0.05, 0.4, (0.0, 0.01)) == ((0.0, 1.0), True)


def test_complete_cost_accounting():
    cost = shadow.cost_accounting(
        10, 4, surrogate_unit=0.1, ci_unit=0.25, retry_unit=2, oracle_unit=3, retries=2
    )
    assert cost["components"] == {"surrogate": 1, "ci": 1, "retries": 4, "oracle": 12}
    assert cost["full_budget_savings_percent"] == pytest.approx(40)


def test_frozen_cj16_reference_replay():
    result = shadow.cj16_replay()
    assert result["fixture"]["sha256"] == shadow.FIXTURE_SHA256
    assert result["fixture"]["split"] == "calibration_reference"
    assert result["n"] == 18
    assert all(
        step["interval"][0] <= result["true_mean"] <= step["interval"][1]
        for step in result["trajectory"]
    )
    assert result["cost"]["components"]["surrogate"] > 0


@pytest.mark.parametrize("beta", [0, -1, 1.1])
def test_invalid_floor_rejected(beta):
    with pytest.raises(ValueError):
        shadow.acquisition_probabilities([1, 0], beta)
