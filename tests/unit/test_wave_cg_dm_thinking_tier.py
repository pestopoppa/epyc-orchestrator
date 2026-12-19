"""Wave CG: thinking_tier enum on the V2 routing gate + RoutingResult propagation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes.chat_utils import RoutingResult
from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", "1")
    monkeypatch.delenv("ORCHESTRATOR_DM_THINKING_TIER", raising=False)


def _dec(qid, value):
    return SimpleNamespace(question_id=qid, value=value, probabilities={value: 0.9}, confidence=0.9)


def _run(monkeypatch, decisions):
    run = MagicMock(return_value=SimpleNamespace(failures=(), decisions=decisions))
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    return gate.run_pre_routing_gate("question"), run


def test_v2_sends_two_questions_and_parses_both(monkeypatch):
    res, run = _run(monkeypatch, [_dec("route_tier", "architect_consult"), _dec("thinking_tier", "deep")])
    assert [q.id for q in run.call_args.kwargs["questions"]] == ["route_tier", "thinking_tier"]
    g = res["decision_model_gate"]
    assert g["thinking_tier"] == "deep"
    assert g["catalogues"][0]["thinking_tier"] == "deep"
    assert g["catalogues"][0]["route_tier"] == "architect_consult"


def test_legacy_single_response_derives_default(monkeypatch):
    res, _ = _run(monkeypatch, [_dec("route_tier", "hard_code_math")])
    assert res["decision_model_gate"]["thinking_tier"] == "concise"


def test_invalid_thinking_tier_falls_back(monkeypatch):
    res, _ = _run(monkeypatch, [_dec("route_tier", "simple_worker"), _dec("thinking_tier", "bogus")])
    assert res["decision_model_gate"] is None


def test_flag_off_sends_one_question(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_THINKING_TIER", "0")
    res, run = _run(monkeypatch, [_dec("route_tier", "simple_worker")])
    assert [q.id for q in run.call_args.kwargs["questions"]] == ["route_tier"]
    assert res["decision_model_gate"]["thinking_tier"] == "none"


def test_routing_result_defaults():
    r = RoutingResult(task_id="t", task_ir={}, use_mock=True)
    assert (r.dm_route_tier, r.dm_complexity, r.thinking_tier) == ("", "", "")
    r2 = RoutingResult(task_id="t", task_ir={}, use_mock=True, dm_route_tier="x", thinking_tier="deep")
    assert r2.thinking_tier == "deep"


def test_tiebreak_last_catalogue_wins(monkeypatch):
    from src.api.models import ChatRequest
    from src.api.routes.chat_pipeline import routing

    cats = [
        {"route_tier": "knowline", "complexity": "easy"},
        {"route_tier": "architect_consult", "complexity": "hard"},
    ]

    def fake_select(request, state, task_ir, use_mock, priors, classify, **kw):
        kw["decision_model_telemetry"]["decision_model_gate"] = {"catalogues": cats}
        return ["frontdoor"], "deterministic", "", []

    monkeypatch.setattr(routing, "select_initial_route", fake_select)
    feats = MagicMock()
    feats.repl_thinking_budget = False
    monkeypatch.setattr(routing, "features", lambda: feats)
    res = routing._route_request(ChatRequest(prompt="hi"), MagicMock())
    assert (res.dm_route_tier, res.dm_complexity) == ("architect_consult", "hard")
