import json
from pathlib import Path

import pytest

from scripts.benchmark.eval_conformal_error_span import fixture_cases, stress
from src.trace.attribution.adapter import to_l2_trace
from src.trace.attribution.conformal_span import (
    AUTO_ROLLBACK_ENABLED,
    ScoredTrajectory,
    conformal_quantile,
    evaluate,
)
from src.trace.attribution.whowhen_pro import load_cases


def test_overlap_and_quantile():
    row = ScoredTrajectory("same", [0.2, 0.8], 1)
    with pytest.raises(ValueError, match="overlap"):
        evaluate([row], [row])
    assert conformal_quantile(list(range(10)), 0.2) == 8
    assert conformal_quantile([1], 0.2) == float("inf")


@pytest.mark.parametrize(
    "regime", ["left_dense", "right_dense", "middle_dense", "noisy_uninformative"]
)
def test_exchangeable_coverage_and_spans(regime):
    rows = stress(regime)
    result = evaluate(rows[:200], rows[200:])
    assert result["n_cal"] == 200 and result["n_test"] == 300
    for name in ("left", "right", "two_way"):
        assert result["thresholds"][name] >= result["thresholds"]["vanilla"]
    methods = result["methods"]
    for vanilla, joint in zip(
        methods["vanilla"]["trajectories"], methods["two_way"]["trajectories"]
    ):
        assert joint["width"] <= vanilla["width"]
        if joint["span"] is not None:
            assert vanilla["span"][0] <= joint["span"][0] <= joint["span"][1] <= vanilla["span"][1]
        assert vanilla["set_cardinality"] <= vanilla["width"]
        assert vanilla["set_fraction"] == vanilla["set_cardinality"] / 30
    assert methods["two_way"]["median_span_fraction"] < methods["vanilla"]["median_span_fraction"]
    if regime != "noisy_uninformative":
        assert 0.5 <= methods["top1"]["top1_accuracy"] <= 0.65
    for name in ("vanilla", "left", "right", "two_way"):
        method = result["methods"][name]
        assert method["coverage"] >= 1 - result["alpha"]
        for row in method["trajectories"]:
            if row["span"] is not None:
                left, right = row["span"]
                assert 0 <= left <= right < 30
                assert row["width"] == right - left + 1
    assert not AUTO_ROLLBACK_ENABLED


@pytest.mark.parametrize("regime,method", [("left_dense", "right"), ("right_dense", "left")])
def test_directional_filtration_saves_calls(regime, method):
    rows = stress(regime)
    result = evaluate(rows[:200], rows[200:])["methods"]
    assert result[method]["mean_scorer_calls"] < result["vanilla"]["mean_scorer_calls"]


def test_whowhen_adapter():
    path = Path(__file__).resolve().parents[1] / "fixtures/attribution/whowhen_pro_tiny.jsonl"
    cases = list(load_cases(path))
    scored, _ = fixture_cases(path)
    assert cases and scored
    assert to_l2_trace(cases[0].trajectory).steps
    assert scored[0].error_step < len(scored[0].scores)


def test_exact_thresholds_and_scans():
    cal = [ScoredTrajectory(f"cal-{i}", [0.9, 0.1, 0.8], 1) for i in range(4)]
    test = [ScoredTrajectory("test", [0.2, 0.9, 0.1, 0.8, 0.3], 2)]
    result = evaluate(cal, test)
    assert result["thresholds"] == {"vanilla": 0.1, "left": 0.9, "right": 0.8, "two_way": 0.8}
    expected = {
        "vanilla": ([0, 4], 5),
        "left": ([1, 4], 2),
        "right": ([0, 3], 2),
        "two_way": ([1, 3], 4),
    }
    for name, (span, calls) in expected.items():
        row = result["methods"][name]["trajectories"][0]
        assert (row["span"], row["scorer_calls"]) == (span, calls)


@pytest.mark.parametrize("scores", [[0.0, 0.0], [1.0, 0.0]])
def test_empty_and_infinite_thresholds(scores):
    cal = [ScoredTrajectory(f"cal-{i}", [1.0, 1.0], 0) for i in range(4)]
    test = [ScoredTrajectory("test", scores, 0)]
    result = evaluate(cal, test)
    for name in ("vanilla", "left", "right", "two_way"):
        assert result["methods"][name]["trajectories"][0]["scorer_calls"] <= 2
    if scores == [0.0, 0.0]:
        assert all(
            result["methods"][m]["trajectories"][0]["abstained"]
            for m in ("vanilla", "left", "right", "two_way")
        )
    result = evaluate(cal[:1], test)
    assert all(value is None for value in result["thresholds"].values())
    for name in ("vanilla", "left", "right", "two_way"):
        assert result["methods"][name]["coverage"] == 1


@pytest.mark.parametrize(
    "regime", ["left_dense", "right_dense", "middle_dense", "noisy_uninformative"]
)
def test_exact_exchangeable_rank_coverage(regime):
    # Exhaust every held-out position: each is equally likely under a random
    # permutation of this finite population, without empirical sampling error.
    population = stress(regime)[:10]
    hits = dict.fromkeys(("vanilla", "left", "right", "two_way"), 0)
    for i, row in enumerate(population):
        result = evaluate(population[:i] + population[i + 1 :], [row])
        for name in hits:
            hits[name] += result["methods"][name]["trajectories"][0]["covered"]
    assert all(count / len(population) >= 0.8 for count in hits.values())


def test_offline_receipt(tmp_path, monkeypatch, capsys):
    from scripts.benchmark.eval_conformal_error_span import main

    output = tmp_path / "receipt.json"
    monkeypatch.setattr("sys.argv", ["eval_conformal_error_span.py", "--output", str(output)])
    main()
    capsys.readouterr()
    receipt = json.loads(output.read_text())
    assert receipt["inference_enabled"] is False
    assert receipt["automatic_rollback_enabled"] is False
    assert receipt["fixture_audit"]["promotion_eligible"] is False
    assert receipt["fixture_audit"]["result"]["n_test"] > 0
    assert set(receipt["stress_suite"]["regimes"]) == {
        "left_dense",
        "right_dense",
        "middle_dense",
        "noisy_uninformative",
    }
    assert receipt["promotion_verdict"] is True
