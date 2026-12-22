"""Wave CW-1: _aturn>0 GPU offload for architect decisions + tighter post-specialist gates."""

import sys
import time
from dataclasses import dataclass
import types
from unittest.mock import MagicMock, patch

import pytest

from src.api.models import ChatRequest
from src.api.routes import chat_delegation
from src.api.routes.chat_delegation import _run_architect_decision
from src.api.routes.chat_pipeline.direct_stage import _execute_direct
from src.api.routes.chat_utils import RoutingResult

CODE = "```python\nprint(6*7)\n```"


@pytest.fixture(autouse=True)
def _gpu_up(monkeypatch):
    monkeypatch.setattr(chat_delegation, "_gpu_fast_synthesis_available", lambda *a, **k: True)
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_ATURN_CRITIC_OFFLOAD", raising=False)


def _prim(critic=None, code=CODE):
    calls = []

    def llm(prompt, **kw):
        calls.append(kw)
        if len(calls) == 1:
            return code
        if kw["role"] == "architect_critic" and critic is not None:
            if isinstance(critic, Exception):
                raise critic
            return critic
        return "D|42"

    prim = MagicMock()
    prim.llm_call.side_effect = llm
    prim.get_request_deadline_s.return_value = None
    prim._early_stop_check = None
    return prim, calls


def _run(prim, tel):
    return _run_architect_decision(
        "ARCH PROMPT", "q?", prim, "architect_general", None, telemetry=tel
    )


def test_offload_clean_output_to_critic():
    prim, calls = _prim(critic="D|42")
    tel: dict = {}
    out = _run(prim, tel)
    assert out[0] == "D|42"
    assert calls[1]["role"] == "architect_critic"
    assert tel["aturn_critic_offload"] is True
    assert tel["aturn_critic_offload_turns"] == 1
    assert calls[1]["n_tokens"] < 2560


def test_error_output_stays_on_cpu():
    prim, calls = _prim(code="```python\nraise ValueError('x')\n```")
    _run(prim, {})
    assert all(c["role"] == "architect_general" for c in calls)


def test_env_disable(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_ATURN_CRITIC_OFFLOAD", "0")
    prim, calls = _prim(critic="D|42")
    tel: dict = {}
    _run(prim, tel)
    assert calls[1]["role"] == "architect_general"
    assert "aturn_critic_offload" not in tel


@pytest.mark.parametrize("critic", [ConnectionError("down"), "[ERROR: boom]"])
def test_fail_open_fallback(critic):
    prim, calls = _prim(critic=critic)
    out = _run(prim, {})
    assert out[0] == "D|42"
    assert [c["role"] for c in calls[1:]] == ["architect_critic", "architect_general"]


def test_helper_gates():
    f = chat_delegation._should_offload_aturn_to_critic
    assert f("architect_general", 1, "42", 100.0)
    assert not f("architect_general", 0, "42", 100.0)
    assert not f("architect_general", 1, "  ", 100.0)
    assert not f("architect_general", 1, "Traceback (most recent call last)", 100.0)
    assert not f("coder_escalation", 1, "42", 100.0)


# --- dm_post_specialist gates ---
@dataclass
class _Gate:
    p_escalate: float = 0.9
    mode: str = "enforce"
    should_escalate: bool = True


def _ps(monkeypatch, prim, p, busy, spend=0, strategy="deterministic", max_busy=3):
    gates = types.ModuleType("src.typed_decisions.transition_gates")
    gates.post_frontdoor_gate_mode = lambda: "off"
    gates.evaluate_post_frontdoor_gate = lambda **kw: None
    gates.post_specialist_gate_mode = lambda: "enforce"
    gates.post_specialist_max_busy = lambda: max_busy
    gates.evaluate_post_specialist_gate = lambda **kw: _Gate(p_escalate=p)
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: busy)
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "0")
    calls = []

    def llm(prompt_, **kw):
        calls.append(kw)
        if len(calls) == 1:
            prim.total_tokens_generated += spend
            return "primary answer"
        return "upgraded answer"

    prim.llm_call.side_effect = llm
    prim.get_last_inference_meta.return_value = None
    routing = RoutingResult(
        task_id="cw1", task_ir={}, use_mock=False,
        routing_decision=["coder_escalation"], routing_strategy=strategy,
    )
    with (
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
        patch("src.api.routes.chat_pipeline.direct_stage._enrich_escalation_prompt_with_brief",
              side_effect=lambda pr, p_, *a, **k: p_),
    ):
        _execute_direct(ChatRequest(prompt="Hello", real_mode=True), routing, prim,
                        MagicMock(), time.perf_counter(), "coder_escalation")
    return calls, routing.uncertainty_gate["dm_post_specialist"]


def test_high_spend_skipped_by_default(monkeypatch, mock_llm_primitives):
    calls, tel = _ps(monkeypatch, mock_llm_primitives, 0.97, busy=0, spend=3000)
    assert len(calls) == 1
    assert tel["skipped_reason"] == "high_prior_spend_low_p"


def test_non_cb_busy_two_skips(monkeypatch, mock_llm_primitives):
    calls, tel = _ps(monkeypatch, mock_llm_primitives, 0.9, busy=2)
    assert len(calls) == 1
    assert tel["arch_busy_cap"] == 2
    assert not tel.get("escalated_to")


def test_non_cb_free_slot_escalates(monkeypatch, mock_llm_primitives):
    calls, tel = _ps(monkeypatch, mock_llm_primitives, 0.9, busy=1)
    assert len(calls) == 2


def test_closed_book_fast_allowed_at_busy_two(monkeypatch, mock_llm_primitives):
    calls, tel = _ps(monkeypatch, mock_llm_primitives, 0.7, busy=2,
                     strategy="decision_model_pre_routing:closed_book_factual")
    assert tel["arch_busy_cap"] == 3
    assert tel["closed_book_fast"] is True
    assert len(calls) == 2
