"""Routing v2 semantics, bounded state, second opinions, and trial discovery."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.autopilot import config_applicator as ca
from scripts.autopilot import seed_operator_strategies as seeds
from scripts.autopilot.species.structural_lab import StructuralLab
from src.features import Features, get_features, set_features
from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate


@pytest.fixture(autouse=True)
def routing_defaults(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", raising=False)
    monkeypatch.delenv("EPYC_DECISION_GATE_TIEBREAK_CONF", raising=False)
    set_features(Features())
    yield
    set_features(None)


def answer(choice="simple_worker", probability=0.52):
    return SimpleNamespace(
        failures=(),
        decisions=[
            SimpleNamespace(
                question_id="route_tier",
                value=choice,
                probabilities={choice: probability},
                confidence=probability,
            )
        ],
    )


@pytest.mark.parametrize("limit", [0, 1, 5, 6, 100, 1200, 1500])
def test_head_tail_window(limit):
    text = "SETUP" + "x" * 10000 + "QUESTION"
    window = gate._head_tail_window(text, limit)
    assert len(window) <= limit
    if limit >= 100:
        assert window.startswith("SETUP")
        assert window.endswith("QUESTION")
        assert "\n...\n" in window
    assert gate._head_tail_window("short", 100) == "short"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("override", [None, "0", "1"])
def test_question_selection(monkeypatch, enabled, override):
    set_features(Features(decision_model_routing_v2=enabled))
    if override is not None:
        monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", override)
    expected = enabled if override is None else override == "1"
    questions = gate._routing_gate_questions()
    assert questions is (
        gate._ROUTING_GATE_QUESTIONS_V2 if expected else gate._ROUTING_GATE_QUESTIONS
    )
    assert questions[0].options == (
        "simple_worker",
        "hard_code_math",
        "architect_consult",
        "uncertain",
    )


def test_default_and_feature_env(monkeypatch):
    assert not Features().decision_model_routing_v2
    assert gate._routing_gate_questions() is gate._ROUTING_GATE_QUESTIONS
    for value, expected in (("0", False), ("1", True)):
        monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", value)
        assert get_features().decision_model_routing_v2 is expected


def test_missing_feature_defaults_to_v1(monkeypatch):
    import src.features as feature_module

    monkeypatch.setattr(feature_module, "features", lambda: SimpleNamespace())
    assert gate._routing_gate_questions() is gate._ROUTING_GATE_QUESTIONS


@pytest.mark.parametrize("with_priors", [False, True])
@pytest.mark.parametrize("filler", ["x", '"\\\n', "物理"])
def test_state_preserves_trailing_question(monkeypatch, with_priors, filler):
    run = Mock(return_value=answer(probability=0.9))
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    priors = (
        {
            "top_role": "architect_general",
            "confidence": 0.9,
            "neighbors": [{"role": "architect_general", "q": 0.9, "similarity": 0.8}] * 5,
        }
        if with_priors
        else None
    )
    trailing = "Derive the final result subject to all constraints?"
    result = gate.run_pre_routing_gate(
        "SETUP " + filler * 5000 + trailing, filler * 500, memrl_priors=priors
    )
    assert result["decision_model_used"]
    state = run.call_args.kwargs["state"]
    assert len(state) <= 1500
    payload = json.loads(state)
    assert payload["request"].startswith("SETUP ")
    assert payload["request"].endswith(trailing)
    if with_priors:
        assert payload["memrl_priors"] == priors


@pytest.mark.parametrize(
    "enabled,override,probability,expected_calls",
    [
        (True, None, 0.52, 2),
        (True, None, 0.50, 2),
        (True, None, 0.72, 1),
        (True, None, 0.8, 1),
        (False, None, 0.52, 1),
        (True, "0.51", 0.52, 1),
        (True, "0.80", 0.75, 2),
        (True, "0.1", 0.50, 1),
        (True, "1.0", 0.96, 1),
        (True, "bad", 0.52, 2),
        (True, "nan", 0.52, 2),
    ],
)
def test_borderline_second_opinion(monkeypatch, enabled, override, probability, expected_calls):
    set_features(Features(decision_model_routing_v2=enabled))
    if override is not None:
        monkeypatch.setenv("EPYC_DECISION_GATE_TIEBREAK_CONF", override)
    run = Mock(side_effect=[answer(probability=probability), answer("architect_consult", 0.9)])
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate("question")
    assert run.call_count == expected_calls
    assert result["decision_model_decisions"] == expected_calls
    assert result["decision_model_gate"]["role"] == (
        "architect_general" if expected_calls == 2 else "frontdoor"
    )
    if expected_calls == 2:
        assert run.call_args.kwargs["role"] == "routing_decider_domain"


@pytest.mark.parametrize("error", [OSError("offline"), TimeoutError("slow"), answer("invalid")])
def test_borderline_failure_preserves_knowline(monkeypatch, error):
    set_features(Features(decision_model_routing_v2=True))
    run = Mock(side_effect=[answer(), error])
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate("question")
    assert run.call_count == 2
    assert result["decision_model_used"]
    assert result["decision_model_decisions"] == 1
    assert result["decision_model_gate"]["role"] == "frontdoor"
    assert result["decision_model_gate"]["tiebreak_fallback"] == "knowline_preserved"


def test_autopilot_distillation_surface():
    flag = "decision_model_routing_v2"
    assert flag in ca.HOT_SWAP_FEATURES
    assert flag in {row["name"] for row in StructuralLab().flag_schema()}
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts/autopilot/operator_seed_strategies.yaml"
    )
    rows = seeds.load_seed_rows(path)
    assert any(flag in row.bind_identifiers and row.bind_status == "live" for row in rows)
    assert seeds.audit_identifiers(rows)["ok"]
