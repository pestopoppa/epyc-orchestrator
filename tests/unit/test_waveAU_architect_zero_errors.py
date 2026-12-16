"""Wave AU-1: closed-book fast lane, off-:8070 repair failover, <answer> rescue, think cap."""

import inspect


from src.api.routes import chat
from src.api.routes.chat_delegation_decision import (
    _extract_boxed_or_final_answer,
    resolve_architect_decision,
)
from src.api.routes.chat_pipeline import direct_stage as ds
from tests.unit.test_waveAT_ds41f_bounded_stream import PROBES, _probe

PROSE = "Let x be the side length and expand the quadratic carefully. " * 6
ADM = "[ERROR: [ERROR: admission] Backend queue full for http://localhost:8070]"


def _prims(*calls, backends=None):
    from unittest.mock import MagicMock as M

    p = M()
    p.llm_call = M(side_effect=list(calls))
    p._backends = backends
    return p


def test_answer_tag_rescue_zero_llm():
    p = _prims()
    t = PROSE + " <answer>ASC 606-10-25-15</answer>"
    assert _extract_boxed_or_final_answer(t) == "ASC 606-10-25-15"
    d = resolve_architect_decision(t, primitives=p, architect_role="architect_general")
    assert d["mode"] == "direct" and d["answer"] == "ASC 606-10-25-15"
    p.llm_call.assert_not_called()


def test_empty_answer_tag_not_rescued():
    assert _extract_boxed_or_final_answer("<answer>  </answer>") is None


def test_inband_error_string_fails_over_in_new_order():
    good = '{"mode": "direct", "answer": "forty-two"}'
    p = _prims(ADM, "[ERROR: request timed out]", good, backends={
        "frontdoor": object(), "coder_escalation": object(), "architect_general": object()})
    d = resolve_architect_decision(
        PROSE + " the result is forty-two", primitives=p, architect_role="architect_general"
    )
    roles = [c.kwargs["role"] for c in p.llm_call.call_args_list]
    assert roles == ["coder_escalation", "frontdoor", "architect_general"]
    assert d["mode"] == "direct" and d["answer"] == "forty-two"


def test_unclosed_think_cap_3072(monkeypatch):
    from src.api.routes import chat_delegation as delegation

    monkeypatch.setattr(delegation, "_valid_delegate_roles", lambda: {"coder_escalation"})
    r = _probe(monkeypatch, {"under": "r" * 3000, "over": "r" * 3100})
    assert r == {"under": False, "over": True}
    assert PROBES  # imported fixture data still valid


def test_direct_stage_closed_book_fast_lane_source():
    src = inspect.getsource(ds._execute_direct_with_budget)
    assert "decision_model_pre_routing:closed_book_factual" in src
    assert "ORCHESTRATOR_DS41F_CLOSED_BOOK_MAX_TOKENS" in src and "1536" in src
    assert "reasoning_effort=15 if _closed_book_fast" in src


def test_chat_skips_delegated_for_closed_book():
    src = inspect.getsource(chat)
    assert "decision_model_pre_routing:closed_book_factual" in src
    assert "and not _architect_direct_fast" in src
