"""Per-suite comparisons across a serving-speed era boundary."""

import pytest

from safety_gate import EvalResult, SafetyGate, gate_evidence_from, verdict_from_evidence


@pytest.mark.parametrize(
    ("active", "resident", "quality", "advisory"),
    [
        ("E23", "E16", 1.851, True),
        ("E23", "E23", 1.851, False),
        (None, "E16", 1.851, False),
        ("E23", "E16", 1.2, False),
        ("E23", "E16", 1.356, True),
    ],
)
def test_speed_era_suite_comparison(tmp_path, active, resident, quality, advisory):
    gate = SafetyGate(baseline_path=tmp_path / "absent.yaml", autopilot_speed_era=active)
    gate.baseline.autopilot_speed_era = resident
    gate.baseline.baselines_by_tier = {2: 1.356}
    gate.baseline.per_suite_quality_by_tier = {2: {"coder": 3.0, "debugbench": 3.0}}
    gate.baseline.per_suite_counts_by_tier = {2: {"coder": 50, "debugbench": 50}}
    gate.baseline.frontdoor_speed = 10.0
    result = EvalResult(
        tier=2, quality=quality, speed=10.0, cost=0.1, reliability=0.99,
        per_suite_quality={"coder": 1.0, "debugbench": 1.5},
        per_suite_counts={"coder": 50, "debugbench": 50},
        routing_distribution={"worker": 1.0},
    )
    verdict = gate.check(result)
    pure = verdict_from_evidence(result, gate_evidence_from(gate, result))
    assert (pure.passed, pure.violations, pure.warnings, pure.categories) == (
        verdict.passed, verdict.violations, verdict.warnings, verdict.categories
    )
    if advisory:
        assert verdict.passed
        assert "per_suite_rebaseline_required" in verdict.categories
        assert "per_suite_regression" not in verdict.categories
        for suite, delta in (("coder", "-2.000"), ("debugbench", "-1.500")):
            assert any(suite in warning and delta in warning for warning in verdict.warnings)
            assert any("speed_rebaseline_required" in warning and suite in warning
                       for warning in verdict.warnings)
    else:
        assert not verdict.passed
        assert "per_suite_regression" in verdict.categories
        assert "per_suite_rebaseline_required" not in verdict.categories


def test_promotion_refreshes_suites_and_rearms_gate(tmp_path, monkeypatch):
    import safety_gate as sg
    from scripts.autopilot.pareto_archive import ParetoArchive

    monkeypatch.setattr(sg, "_pareto_archive_for_safety_guard", lambda: ParetoArchive())
    gate = SafetyGate(baseline_path=tmp_path / "absent.yaml", autopilot_speed_era="E23")
    gate.baseline.autopilot_speed_era = "E16"
    gate.baseline.baselines_by_tier = {1: 1.356}
    gate.baseline.per_suite_quality_by_tier = {1: {"coder": 3.0}}
    gate.baseline.per_suite_counts_by_tier = {1: {"coder": 50}}
    monkeypatch.setattr(gate, "_baseline_eligible", lambda result: (True, "test", {}))
    monkeypatch.setattr(gate, "_archive_best_quality", lambda tier: None)
    result = EvalResult(
        tier=1, quality=1.851, speed=42.0, cost=0.1, reliability=0.99,
        per_suite_quality={"coder": 2.0}, per_suite_counts={"coder": 50},
        routing_distribution={"worker": 1.0},
    )
    assert gate.update_baseline(result, source_trial_id=5).updated
    assert gate.baseline.autopilot_speed_era == "E23"
    assert gate.baseline.per_suite_quality_by_tier[1]["coder"] == 2.0
    result.per_suite_quality = {"coder": 1.0}
    verdict = gate.check(result)
    assert not verdict.passed
    assert "per_suite_regression" in verdict.categories
