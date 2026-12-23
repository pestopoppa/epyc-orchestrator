import time
"""Wave AW-3: long-doc anti-coder guard + delegation deadline-margin report preservation."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.models import ChatRequest
from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_pipeline import routing_decision as routing

PROSE = "The committee met on Tuesday and discussed the budget at length. "
LONG = PROSE * 250  # ~16k chars


@pytest.fixture
def route(monkeypatch):
    monkeypatch.setattr(
        routing, "features", lambda: SimpleNamespace(decision_model_pre_routing=True)
    )
    monkeypatch.setattr(routing, "pandora_enabled", lambda: False)
    monkeypatch.setattr(routing, "LONG_CONTEXT_CONFIG", {"enabled": False})
    monkeypatch.setattr(routing, "bounded_direct_tool_request", lambda request: False)
    monkeypatch.setattr(routing, "cheap_routing_scores", lambda *args: {})
    monkeypatch.setattr(
        "src.typed_decisions.predispatch_classifier.run_pre_routing_gate",
        lambda *args, **kwargs: {
            "decision_model_used": True,
            "decision_model_gate": {"role": "coder_escalation"},
        },
    )
    monkeypatch.setattr(
        "src.registry.stack_priors.live_stack_role_ids",
        lambda: {"frontdoor", "coder_escalation", "architect_general"},
    )
    monkeypatch.delenv("ORCHESTRATOR_LONG_DOC_FRONTDOOR_GUARD", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_LONG_DOC_MIN_CHARS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", raising=False)

    def select(prompt, context=""):
        request = ChatRequest(prompt=prompt, context=context)
        return routing.select_initial_route(
            request, SimpleNamespace(hybrid_router=None), {}, False, {}
        )

    return select


def test_long_prose_demoted_to_frontdoor(route):
    out = route("Answer the question.", LONG)
    assert out[0] == ["frontdoor"]
    assert out[1] == "decision_model_pre_routing:long_doc_frontdoor"


@pytest.mark.parametrize("marker", ["```python\nx = 1\n```\n", "\ndef foo():\n    return 1\n"])
def test_long_doc_with_code_stays_coder(route, marker):
    out = route("Answer the question.", LONG + marker)
    assert out[0] == ["coder_escalation"]
    assert out[1] == "decision_model_pre_routing"


def test_short_prose_uses_non_code_demotion(route):
    assert route("Answer the question.", PROSE * 10)[:2] == (
        ["frontdoor"],
        "decision_model_pre_routing:frontdoor_non_code_demotion",
    )


def test_prose_guards_can_be_disabled_independently(route, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", "0")
    assert route("Q", LONG)[:2] == (
        ["frontdoor"],
        "decision_model_pre_routing:long_doc_frontdoor",
    )
    monkeypatch.setenv("ORCHESTRATOR_LONG_DOC_FRONTDOOR_GUARD", "0")
    assert route("Q", LONG)[0] == ["coder_escalation"]


def test_helper_requires_live_frontdoor():
    assert not routing._should_keep_long_doc_on_frontdoor("Q", LONG, {"coder_escalation"})


# ── Delegation ──

CLEAN = "Clean specialist answer: 42."


def test_min_synth_and_clean_report_helpers(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_MIN_SYNTHESIS_REMAINING_S", raising=False)
    ds41f = next(iter(delegation.DS41F_ROLES))
    assert delegation._min_synthesis_remaining_s(ds41f) == 120.0
    assert delegation._min_synthesis_remaining_s("architect_general_nonds") in (30.0, 120.0)
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_MIN_SYNTHESIS_REMAINING_S", "7")
    assert delegation._min_synthesis_remaining_s(ds41f) == 7.0
    assert delegation._latest_clean_report(["a", "[ERROR: x]", "[Delegation timeout y", ""]) == "a"
    assert delegation._latest_clean_report(["[ERROR: x]"]) is None


def _run_delegation(monkeypatch, min_synth):
    calls = []
    invest = (
        '{"mode":"investigate","brief":"b","delegate_to":"coder_escalation",'
        '"delegate_mode":"react"}'
    )

    def fake_decision(prompt, question, primitives, role, registry, **kw):
        calls.append(kw.get("synthesis"))
        if kw.get("synthesis"):
            return ('{"mode":"direct","answer":"SYNTH"}', 1, 0, None)
        return (invest, 0, 0, None)

    monkeypatch.setattr(delegation, "_run_architect_decision", fake_decision)
    monkeypatch.setattr(delegation, "_min_synthesis_remaining_s", lambda role: min_synth)
    cached = SimpleNamespace(
        report=CLEAN, full_report=CLEAN, report_handle=None, age_seconds=0.0
    )
    cache = MagicMock()
    cache.make_key.return_value = "k"
    cache.get.return_value = cached
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    prims = MagicMock()
    prims.get_request_deadline_s.return_value = (
        time.perf_counter() + 60.0 if min_synth > 1000.0 else None
    )
    prims.total_tokens_generated = 0
    state = SimpleNamespace(tool_registry=None)
    out, stats = delegation._architect_delegated_answer(
        "What is 6*7?", "", prims, state, max_loops=2, force_response_on_cap=True
    )
    return out, stats, calls


def test_low_margin_preserves_clean_report(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_FAST_SYNTHESIS_FALLBACK", "0")
    out, stats, calls = _run_delegation(monkeypatch, 1e9)
    assert out == CLEAN
    assert stats["break_reason"] == "deadline_margin_preserve_report"
    assert True not in calls  # no synthesis architect call


def test_ample_margin_proceeds_to_synthesis(monkeypatch):
    out, stats, calls = _run_delegation(monkeypatch, 0.0)
    assert True in calls
    assert stats["break_reason"] != "deadline_margin_preserve_report"
    assert out == "SYNTH"
