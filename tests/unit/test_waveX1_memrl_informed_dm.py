"""Wave X.1 empirical routing evidence and SkillBank preservation (no inference)."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as routing
from src.features import Features, set_features
from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate


@pytest.fixture(autouse=True)
def reset_features(monkeypatch):
    set_features(Features(decision_model_pre_routing=True, skillbank=True))
    monkeypatch.setattr(routing, "_needs_long_context", lambda *a: (False, "fits"))
    yield
    set_features(None)


def router_fixture():
    return SimpleNamespace(
        route_with_skills=Mock(
            return_value=(["coder_escalation"], "learned", "Use dimensional analysis", ["physics"])
        ),
        route=Mock(return_value=(["coder_escalation"], "learned")),
        last_decision_meta={
            "action_topk": ["coder_escalation:repl", "frontdoor"],
            "q_topk": [0.94, 0.21],
            "similarity_topk": [0.89, 0.85],
            "q_robust_confidence": 0.92,
        },
    )


def select(router, **kwargs):
    return routing.select_initial_route(
        ChatRequest(prompt="Solve the hard physics problem", real_mode=True, **kwargs),
        SimpleNamespace(hybrid_router=router),
        {"objective": "physics"},
        False,
        {"coder_escalation": 0.7},
        classify_and_route=lambda *a, **k: ("frontdoor", "rules"),
    )


@pytest.mark.parametrize("used", [True, False])
def test_gate_gets_empirical_priors_and_keeps_skills(monkeypatch, used):
    router = router_fixture()
    run = Mock(
        return_value={
            "decision_model_used": used,
            "decision_model_gate": {"role": "architect_general"},
        }
    )
    monkeypatch.setattr(gate, "run_pre_routing_gate", run)
    result = select(router)
    assert result == (
        ["architect_general"] if used else ["coder_escalation"],
        "decision_model_pre_routing" if used else "learned",
        "Use dimensional analysis",
        ["physics"],
    )
    assert run.call_args.kwargs["memrl_priors"] == {
        "top_role": "coder_escalation",
        "strategy": "learned",
        "confidence": 0.92,
        "neighbors": [
            {"role": "coder_escalation", "q": 0.94, "similarity": 0.89},
            {"role": "frontdoor", "q": 0.21, "similarity": 0.85},
        ],
    }
    router.route_with_skills.assert_called_once_with({"objective": "physics"})
    router.route.assert_not_called()


def test_skillbank_off_reuses_plain_route_and_heuristics(monkeypatch):
    set_features(Features(decision_model_pre_routing=True, skillbank=False))
    router = router_fixture()
    monkeypatch.setattr(
        gate, "run_pre_routing_gate", Mock(return_value={"decision_model_used": False})
    )
    assert select(router) == (["coder_escalation"], "learned", "", [])
    router.route.assert_called_once_with({"objective": "physics"}, priors={"coder_escalation": 0.7})
    router.route_with_skills.assert_not_called()


def test_memory_off_skips_lookup(monkeypatch):
    router = router_fixture()
    monkeypatch.setattr(routing, "episodic_lookups_enabled", lambda request: False)
    run = Mock(return_value={"decision_model_used": False})
    monkeypatch.setattr(gate, "run_pre_routing_gate", run)
    assert select(router) == (["frontdoor"], "rules", "", [])
    assert run.call_args.kwargs["memrl_priors"] == {}
    router.route.assert_not_called()
    router.route_with_skills.assert_not_called()


def test_lookup_error_does_not_block_gate(monkeypatch):
    router = router_fixture()
    router.route_with_skills.side_effect = OSError("offline")
    run = Mock(
        return_value={"decision_model_used": True, "decision_model_gate": {"role": "frontdoor"}}
    )
    monkeypatch.setattr(gate, "run_pre_routing_gate", run)
    assert select(router) == (["frontdoor"], "decision_model_pre_routing", "", [])
    assert run.call_args.kwargs["memrl_priors"] == {}


def test_metadata_error_keeps_cached_skills_and_route(monkeypatch):
    router = router_fixture()
    router.last_decision_meta = None
    monkeypatch.setattr(
        gate, "run_pre_routing_gate", Mock(return_value={"decision_model_used": False})
    )
    assert select(router)[2:] == ("Use dimensional analysis", ["physics"])
    router.route_with_skills.assert_called_once()


def native_answer(choice):
    return SimpleNamespace(
        failures=(), decisions=[SimpleNamespace(question_id="route_tier", value=choice)]
    )


@pytest.mark.parametrize("text", ["x" * 5000, '\\"\n' * 3000, "物理" * 3000])
def test_bounded_valid_priors_payload_reaches_both_sidecars(monkeypatch, text):
    run = Mock(side_effect=[native_answer("architect_consult"), native_answer("hard_code_math")])
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    priors = {
        "top_role": "coder_escalation",
        "strategy": "learned",
        "confidence": 0.92,
        "neighbors": [{"role": "coder_escalation", "q": 0.94, "similarity": 0.89, "p_win": 0.9}]
        * 20,
        "unexpected": "x" * 10000,
    }
    meta = gate.run_pre_routing_gate(text, text, memrl_priors=priors)
    assert meta["decision_model_used"]
    assert meta["memrl_priors_supplied"] is True
    assert meta["memrl_top_role"] == "coder_escalation"
    assert run.call_count == 2
    for call in run.call_args_list:
        state = call.kwargs["state"]
        assert len(state) <= 1500
        evidence = json.loads(state)["memrl_priors"]
        assert evidence["top_role"] == "coder_escalation"
        assert len(evidence["neighbors"]) == 5
        assert evidence["neighbors"][0]["q"] == 0.94
        assert "unexpected" not in evidence


@pytest.mark.parametrize("kwargs", [{}, {"memrl_priors": None}, {"memrl_priors": {}}])
def test_legacy_two_argument_payload_unchanged(monkeypatch, kwargs):
    run = Mock(return_value=native_answer("simple_worker"))
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate("question", "context", **kwargs)
    assert run.call_args.kwargs["state"] == json.dumps(
        {"request": "question", "context": "context"}
    )
    assert result["decision_model_used"]
    assert result["memrl_priors_supplied"] is False
    assert "memrl_top_role" not in result


def test_busy_telemetry_and_lock_preserved():
    assert gate._ROUTING_GATE_LOCK.acquire(blocking=False)
    try:
        result = gate.run_pre_routing_gate("q", memrl_priors={"top_role": "coder_escalation"})
        assert result["decision_model_fallback_reason"] == "busy"
        assert result["memrl_priors_supplied"]
        assert result["memrl_top_role"] == "coder_escalation"
    finally:
        gate._ROUTING_GATE_LOCK.release()


def test_nonfinite_evidence_is_omitted():
    assert gate._compact_memrl_priors(
        {
            "confidence": float("nan"),
            "neighbors": [{"role": "frontdoor", "q": float("inf"), "similarity": 0.6}],
        }
    ) == {"neighbors": [{"role": "frontdoor", "similarity": 0.6}]}


def test_escaped_evidence_cannot_overflow_state(monkeypatch):
    run = Mock(return_value=native_answer("hard_code_math"))
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate(
        "q",
        memrl_priors={
            "top_role": "coder_escalation",
            "strategy": "\x00" * 100,
            "neighbors": [{"role": "\x00" * 100, "q": 0.9}] * 10,
        },
    )
    assert result["decision_model_used"]
    state = run.call_args.kwargs["state"]
    assert len(state) <= 1500
    assert json.loads(state)["memrl_priors"]["top_role"] == "coder_escalation"
