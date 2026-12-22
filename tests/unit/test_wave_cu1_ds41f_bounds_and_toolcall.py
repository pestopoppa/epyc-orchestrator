"""Wave CU-1: bounded architect cascades, closed-book fast path, tool-call leak guards."""

import sys
import time
import types
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest

from src.api.models import ChatRequest
from src.api.routes import chat_delegation
from src.api.routes.chat_pipeline import delegation_stage
from src.api.routes.chat_pipeline.direct_stage import (
    _execute_direct,
    _is_raw_tool_call_leak,
)
from src.api.routes.chat_utils import RoutingResult
from src.prompt_builders.code_utils import is_raw_tool_call_leak, translate_openai_tool_calls

LEAK = '<tool_call>\n{"tool_name": "run_python_code", "code": "print(1)"}\n</tool_call>'


@pytest.mark.parametrize(
    "payload,needle",
    [
        ('{"tool_name": "run_python_code", "code": "print(1)", "stdin_data": ""}', "print(1)"),
        ('{"name": "run_python_code", "code": "print(2)"}', "print(2)"),
    ],
)
def test_translate_tool_name_and_flat_args(payload, needle):
    out = translate_openai_tool_calls(f"<tool_call>\n{payload}\n</tool_call>")
    assert out is not None
    assert 'CALL("run_python_code"' in out
    assert needle in out
    compile(out, "<t>", "exec")


@pytest.mark.parametrize(
    "text,expected",
    [
        (LEAK, True),
        ("<function=foo><parameter=x>1</parameter></function>", True),
        ('{"tool_name": "x", "code": "1"}', True),
        ('{"name": "x", "arguments": {}}', True),
        ("Use the <tool_call> tag to call tools.", False),
        ("print('hello')\nx = 1", False),
        ("The answer is 42.", False),
        ("[ERROR: x]", False),
        ("", False),
        (None, False),
    ],
)
def test_is_raw_tool_call_leak(text, expected):
    assert is_raw_tool_call_leak(text) is expected
    assert _is_raw_tool_call_leak(text) is expected


def test_latest_clean_report_skips_leak():
    assert chat_delegation._latest_clean_report(["good report", LEAK]) == "good report"
    assert chat_delegation._latest_clean_report([LEAK]) is None


def test_delegation_stage_returns_none_on_leak(monkeypatch):
    monkeypatch.setattr(delegation_stage, "_architect_delegated_answer", lambda **kw: (LEAK, {}))
    request = ChatRequest(prompt="q", real_mode=True)
    routing = RoutingResult(
        task_id="t", task_ir={}, use_mock=False,
        routing_decision=["architect_general"], routing_strategy="deterministic",
    )
    out = delegation_stage._execute_delegated(
        request, routing, MagicMock(), MagicMock(), time.perf_counter(),
        "architect_general", "delegated",
    )
    assert out is None


@dataclass
class _Gate:
    mode: str = "enforce"
    should_escalate: bool = True
    p_escalate: float = 0.9


def _run_ps(monkeypatch, prim, p, prompt="Hello", spend=0, meta=None, strategy="deterministic"):
    gates = types.ModuleType("src.typed_decisions.transition_gates")
    gates.post_frontdoor_gate_mode = lambda: "off"
    gates.evaluate_post_frontdoor_gate = lambda **kw: None
    gates.post_specialist_gate_mode = lambda: "enforce"
    gates.post_specialist_max_busy = lambda: 3
    gates.evaluate_post_specialist_gate = lambda **kw: _Gate(p_escalate=p)
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: 0)
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "0")
    calls = []

    def llm(prompt_, **kw):
        calls.append(kw)
        if len(calls) == 1:
            prim.total_tokens_generated += spend
            return "primary answer"
        return "upgraded answer"

    prim.llm_call.side_effect = llm
    prim.get_last_inference_meta.return_value = meta
    routing = RoutingResult(
        task_id="cu1", task_ir={}, use_mock=False,
        routing_decision=["coder_escalation"], routing_strategy=strategy,
    )
    with (
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
        patch("src.api.routes.chat_pipeline.direct_stage._enrich_escalation_prompt_with_brief",
              side_effect=lambda pr, p_, *a, **k: p_),
    ):
        _execute_direct(ChatRequest(prompt=prompt, real_mode=True), routing, prim,
                        MagicMock(), time.perf_counter(), "coder_escalation")
    return calls, routing.uncertainty_gate["dm_post_specialist"]


def test_post_specialist_high_spend_low_p_skips(monkeypatch, mock_llm_primitives):
    calls, tel = _run_ps(monkeypatch, mock_llm_primitives, 0.7, spend=3000)
    assert len(calls) == 1
    assert tel["skipped_reason"] == "high_prior_spend_low_p"
    assert tel["prior_specialist_tokens"] >= 2200
    assert not tel.get("escalation_applied")


def test_post_specialist_high_spend_high_p_tight(monkeypatch, mock_llm_primitives):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_SPEC_HIGH_TOK_P_MIN", "0.82")
    calls, tel = _run_ps(monkeypatch, mock_llm_primitives, 0.9, spend=3000)
    assert len(calls) == 2 and calls[1]["role"] == "architect_general"
    assert calls[1]["n_tokens"] == 1536
    assert tel["escalation_applied"] is True


def test_post_specialist_normal_budget(monkeypatch, mock_llm_primitives):
    calls, tel = _run_ps(monkeypatch, mock_llm_primitives, 0.9, spend=0)
    assert calls[1]["n_tokens"] == 2048
    assert tel["escalation_applied"] is True


def test_post_specialist_keeps_primary_on_length(monkeypatch, mock_llm_primitives):
    calls, tel = _run_ps(monkeypatch, mock_llm_primitives, 0.9,
                         meta={"completion_reason": "length"})
    assert tel["escalation_truncated_kept_primary"] is True
    assert not tel.get("escalation_applied")


def test_post_specialist_closed_book_fast(monkeypatch, mock_llm_primitives):
    calls, tel = _run_ps(monkeypatch, mock_llm_primitives, 0.7, spend=3000,
                         strategy="decision_model_pre_routing:closed_book_factual")
    assert tel["closed_book_fast"] is True
    assert calls[1]["n_tokens"] == 768
    assert tel["escalation_applied"] is True


def test_closed_book_budget_env_default(monkeypatch):
    from src.env_parsing import env_int

    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_DIRECT_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_DS41F_CLOSED_BOOK_MAX_TOKENS", raising=False)
    assert env_int("ORCHESTRATOR_ARCHITECT_DIRECT_MAX_TOKENS", 3072) == 3072
    assert env_int("ORCHESTRATOR_DS41F_CLOSED_BOOK_MAX_TOKENS", 768) == 768
