"""Wave CH-1: tiebreak for complex simple_worker verdicts under one-hot probs."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate

QUANT = r"Derive $x^2$ and compute $\frac{a}{b}$ for the system."


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", "1")
    for k in (
        "ORCHESTRATOR_DM_THINKING_TIER",
        "ORCHESTRATOR_DM_SIMPLE_COMPLEX_TIEBREAK",
        "ORCHESTRATOR_DM_COMPLEX_SIMPLE_CONCISE",
    ):
        monkeypatch.delenv(k, raising=False)


def _dec(route, tier="none"):
    return [
        SimpleNamespace(question_id="route_tier", value=route, probabilities={route: 1.0}, confidence=1.0),
        SimpleNamespace(question_id="thinking_tier", value=tier, probabilities={tier: 1.0}, confidence=1.0),
    ]


def _run(monkeypatch, replies, prompt, **kw):
    run = MagicMock(
        side_effect=[SimpleNamespace(failures=(), decisions=r) for r in replies]
    )
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    return gate.run_pre_routing_gate(prompt, **kw), run


def test_simple_qa_single_call(monkeypatch):
    res, run = _run(
        monkeypatch, [_dec("simple_worker")] * 2, "What is the capital of France?", difficulty_band="easy"
    )
    assert run.call_count == 1
    assert res["decision_model_gate"]["thinking_tier"] == "none"


@pytest.mark.parametrize("kw,prompt", [({}, QUANT), ({"difficulty_band": "medium"}, "Tell me about it")])
def test_complex_triggers_elephant_architect(monkeypatch, kw, prompt):
    res, run = _run(monkeypatch, [_dec("simple_worker"), _dec("architect_consult", "deep")], prompt, **kw)
    assert run.call_count == 2
    assert res["decision_model_gate"]["role"] == "architect_general"


def test_elephant_simple_upgrades_to_concise(monkeypatch):
    res, run = _run(monkeypatch, [_dec("simple_worker"), _dec("simple_worker")], QUANT)
    g = res["decision_model_gate"]
    assert run.call_count == 2
    assert g["role"] == "frontdoor"
    assert g["thinking_tier"] == "concise"
    assert g["catalogues"][-1]["thinking_tier"] == "concise"


def test_tiebreak_disabled(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_SIMPLE_COMPLEX_TIEBREAK", "0")
    res, run = _run(monkeypatch, [_dec("simple_worker")] * 2, QUANT, difficulty_band="hard")
    assert run.call_count == 1
    assert res["decision_model_gate"]["thinking_tier"] == "none"


def test_concise_disabled(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_COMPLEX_SIMPLE_CONCISE", "0")
    res, _ = _run(monkeypatch, [_dec("simple_worker")] * 2, QUANT)
    assert res["decision_model_gate"]["thinking_tier"] == "none"


def test_elephant_failure_preserves_knowline_concise(monkeypatch):
    run = MagicMock(
        side_effect=[SimpleNamespace(failures=(), decisions=_dec("simple_worker")), RuntimeError("x")]
    )
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    res = gate.run_pre_routing_gate(QUANT)
    g = res["decision_model_gate"]
    assert g["tiebreak_fallback"] == "knowline_preserved"
    assert g["role"] == "frontdoor"
    assert g["thinking_tier"] == "concise"


def test_cue_with_mcq():
    assert gate._needs_simple_worker_tiebreak("Calculate the result.\nA) 1\nB) 2")
    assert not gate._needs_simple_worker_tiebreak("Translate 'cat' to French")
