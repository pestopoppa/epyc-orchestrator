"""Wave AQ: architect decision rescue, repair failover, truncated-proof handoff."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_decision import (
    _extract_boxed_or_final_answer,
    resolve_architect_decision,
)
from src.exceptions import AdmissionDenied

PROSE = "Let x be the side length and expand the quadratic carefully. " * 6  # > 200 chars


def _prims(*calls, backends=None):
    p = MagicMock()
    p.llm_call = MagicMock(side_effect=list(calls))
    p._backends = backends
    return p


@pytest.mark.parametrize(
    "text,expected",
    [
        (r"so \boxed{\frac{2}{5}}", r"\frac{2}{5}"),
        (r"\boxed{1} then finally \boxed{ {a}+{b} }", "{a}+{b}"),
        ("Work...\nFinal Answer: 42", "42"),
        ("Therefore, the final answer is **7**.", "7"),
        (r"\boxed{}", None),
        ("Final Answer: " + "x" * 130, None),
        ("no marker here", None),
    ],
)
def test_extract(text, expected):
    assert _extract_boxed_or_final_answer(text) == expected


@pytest.mark.parametrize(
    "text,ans",
    [(PROSE + r" \boxed{\frac{2}{5}}", r"\frac{2}{5}"), (PROSE + "\nFinal Answer: 42", "42")],
)
def test_rescue_zero_llm_calls(text, ans):
    p = _prims()
    d = resolve_architect_decision(text, primitives=p, architect_role="architect_general")
    assert d["mode"] == "direct" and d["answer"] == ans
    p.llm_call.assert_not_called()


def test_frontdoor_admission_denied_fails_over_to_coder_escalation():
    good = '{"mode": "direct", "answer": "forty-two"}'
    p = _prims(
        AdmissionDenied("Backend queue full for http://localhost:8070"),
        good,
        backends={
            "frontdoor": object(),
            "coder_escalation": object(),
            "architect_general": object(),
        },
    )
    d = resolve_architect_decision(
        PROSE + " the result is forty-two", primitives=p, architect_role="architect_general"
    )
    assert p.llm_call.call_count == 2
    assert p.llm_call.call_args_list[0].kwargs["role"] == "frontdoor"
    assert p.llm_call.call_args_list[1].kwargs["role"] == "coder_escalation"
    assert d["mode"] == "direct" and d["answer"] == "forty-two"


# ---- truncated-proof handoff ------------------------------------------------


@pytest.fixture
def harness(monkeypatch):
    prim = MagicMock()
    prim.total_tokens_generated = 0
    prim.deadline = None
    prim.get_request_deadline_s.return_value = None
    prim.get_request_priority.return_value = "interactive"
    prim.get_request_workload_class.return_value = "chat"
    prim._early_stop_check = None
    prim._backends = None

    @contextmanager
    def ctx(**kw):
        yield

    prim.request_context.side_effect = ctx
    prim.llm_call.return_value = "[ERROR: repair unavailable]"
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    spec = MagicMock(return_value=("verified 41", 0, [], [], False, False, {}, []))
    monkeypatch.setattr(delegation, "_run_specialist_loop", spec)
    monkeypatch.setattr(delegation, "_compress_report_for_loop", lambda r, *a, **k: (r, None))
    monkeypatch.setattr(
        delegation, "_valid_delegate_roles", lambda: {"coder_escalation", "worker_general"}
    )
    return prim, spec


def _run(prim, response):
    delegation._run_architect_decision = lambda *a, **k: (response, 1, 0, None)
    return delegation._architect_delegated_answer(
        "Prove it", "", prim, SimpleNamespace(tool_registry=None), max_loops=1
    )


@pytest.fixture(autouse=True)
def _restore_run(monkeypatch):
    monkeypatch.setattr(delegation, "_run_architect_decision", delegation._run_architect_decision)


def test_truncated_derivation_hands_off(harness):
    prim, spec = harness
    _run(prim, PROSE)
    spec.assert_called()
    assert "coder_escalation" in str(spec.call_args)


def test_handoff_disabled_returns_error(harness, monkeypatch):
    prim, spec = harness
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_TRUNCATED_HANDOFF", "0")
    answer, _ = _run(prim, PROSE)
    assert answer.startswith("[ERROR:")
    spec.assert_not_called()


def test_short_response_returns_error(harness):
    prim, spec = harness
    answer, _ = _run(prim, "x" * 150 + " " + "still reasoning without conclusion")
    assert answer.startswith("[ERROR:")
    spec.assert_not_called()


def test_d_wrapped_truncated_derivation_hands_off(harness):
    prim, spec = harness
    _run(prim, "D|" + PROSE)
    spec.assert_called()
    assert "coder_escalation" in str(spec.call_args)
    assert "D|" not in str(spec.call_args)
