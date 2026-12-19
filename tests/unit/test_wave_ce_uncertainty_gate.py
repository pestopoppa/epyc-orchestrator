"""Length ceiling for uncertainty-based escalation."""

from dataclasses import asdict

import pytest

from src.routing.uncertainty_gate import (
    evaluate_uncertainty_voi,
    summarize_completion_probabilities,
)


def make_summary(count):
    row = {"top_logprobs": [{"logprob": -0.7}, {"logprob": -0.8}]}
    return summarize_completion_probabilities([row] * count)


@pytest.fixture(autouse=True)
def default_gate_env(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MODE", "shadow")
    monkeypatch.delenv("ORCHESTRATOR_UNCERTAINTY_GATE_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_UNCERTAINTY_GATE_LP_LOW", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_UNCERTAINTY_GATE_LP_SPAN", raising=False)


def test_long_output_preserves_summary():
    summary = make_summary(201)
    decision = evaluate_uncertainty_voi(summary)
    assert (decision.action, decision.reason) == ("accept", "long_output_skip")
    assert (decision.voi_margin, decision.estimated_gain, decision.effective_cost) == (0, 0, 0)
    assert decision.summary == asdict(summary)


@pytest.mark.parametrize("count", [1, 200])
def test_at_or_below_default_ceiling_evaluates_voi(count):
    decision = evaluate_uncertainty_voi(make_summary(count))
    assert (decision.action, decision.reason) == ("consult_architect", "positive_voi")
    assert decision.summary["uncertainty_signal"] == "mean_logprob"


@pytest.mark.parametrize("ceiling", ["0", "-1"])
def test_nonpositive_ceiling_disables_limit(monkeypatch, ceiling):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MAX_TOKENS", ceiling)
    assert evaluate_uncertainty_voi(make_summary(201)).reason == "positive_voi"


def test_custom_ceiling(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MAX_TOKENS", "100")
    assert evaluate_uncertainty_voi(make_summary(100)).reason == "positive_voi"
    assert evaluate_uncertainty_voi(make_summary(101)).reason == "long_output_skip"


def test_off_mode_keeps_existing_evaluation(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MODE", "off")
    assert evaluate_uncertainty_voi(make_summary(201)).reason == "positive_voi"


def test_invalid_ceiling_uses_default(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MAX_TOKENS", "invalid")
    assert evaluate_uncertainty_voi(make_summary(201)).reason == "long_output_skip"
