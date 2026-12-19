"""Wave V: natural architect delegation and DS41F thinking headroom."""

import importlib
import time
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.models import ChatRequest, ChatResponse
from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_pipeline import delegation_stage, direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.backends import repl_thinking_budget as rtb
from src.llm_primitives import LLMPrimitives

chat = importlib.import_module("src.api.routes.chat")


@pytest.fixture(autouse=True)
def mock_environment(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "1")
    monkeypatch.delenv("ORCHESTRATOR_DS41F_ARCHITECT_EFFORT", raising=False)


@pytest.fixture
def routing():
    return RoutingResult(
        task_id="wave-v",
        task_ir={"task_type": "chat", "objective": "Check evidence"},
        use_mock=False,
        routing_decision=["architect_general"],
        routing_strategy="rules",
    )


@pytest.fixture
def state():
    return SimpleNamespace(progress_logger=None, tool_registry=None, increment_request=MagicMock())


@pytest.mark.parametrize(
    "force_mode,allow_delegation,feature,scoped,expected",
    [
        (None, None, True, False, True),
        (None, True, False, False, True),
        (None, False, True, False, False),
        (None, None, False, False, False),
        ("direct", None, True, False, False),
        ("repl", None, True, False, False),
        ("react", None, True, False, False),
        ("edit", None, True, False, False),
        (None, None, True, True, False),
        ("delegated", None, False, False, True),
    ],
)
async def test_dispatch_respects_natural_and_explicit_modes(
    routing, state, monkeypatch, tmp_path, force_mode, allow_delegation, feature, scoped, expected
):
    request = ChatRequest(
        prompt="Check evidence",
        real_mode=True,
        mock_mode=False,
        force_mode=force_mode,
        allow_delegation=allow_delegation,
        task_root=str(tmp_path) if scoped else None,
    )
    prim = LLMPrimitives(mock_mode=True)
    answer = ChatResponse(
        answer="fallback", turns=1, elapsed_seconds=0.01, mode="direct", mock_mode=False
    )
    cfg = SimpleNamespace(
        script_interception=False, predispatch_risk_classifier=False, architect_delegation=feature
    )
    monkeypatch.setattr(chat, "features", lambda: cfg)
    monkeypatch.setattr(delegation_stage, "features", lambda: cfg)
    investigate = MagicMock(return_value=("delegated evidence", {}))
    monkeypatch.setattr(delegation_stage, "_architect_delegated_answer", investigate)
    dispatch = MagicMock(wraps=delegation_stage._execute_delegated)
    monkeypatch.setattr(chat, "_execute_delegated", dispatch)
    select = MagicMock(return_value="direct")
    monkeypatch.setattr(chat, "_select_mode", select)
    monkeypatch.setattr(chat, "_route_request", lambda *a: routing)
    monkeypatch.setattr(chat, "_preprocess", lambda *a: None)
    monkeypatch.setattr(chat, "_init_primitives", lambda *a: prim)
    monkeypatch.setattr(chat, "_plan_review_gate", lambda *a: None)
    monkeypatch.setattr(chat, "_execute_vision", AsyncMock(return_value=None))
    monkeypatch.setattr(chat, "_execute_proactive", AsyncMock(return_value=None))
    monkeypatch.setattr(chat, "_run_cheap_first_gate", AsyncMock(return_value=None))
    with ExitStack() as stack:
        for name in ("_execute_direct", "_execute_repl", "_execute_react", "_execute_edit"):
            stack.enter_context(patch.object(chat, name, return_value=answer))
        response = await chat._handle_chat(request, state)
    assert investigate.called is expected
    assert response.answer == ("delegated evidence" if expected else "fallback")
    if force_mode in ("direct", "repl", "react", "edit") or scoped:
        dispatch.assert_not_called()
    if force_mode is None:
        select.assert_called_once()


@pytest.mark.parametrize("mcq", [False, True])
@pytest.mark.parametrize("cap", [None, 300, 8192])
@pytest.mark.parametrize("retry", [False, True])
def test_direct_ds41f_controls_stops_budget_and_orphan(
    routing, state, monkeypatch, mcq, cap, retry
):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_MCQ_TYPED_FINAL", "off")
    request = ChatRequest(
        prompt="Choose a value\nA) 42\nB) 41" if mcq else "Explain the evidence",
        real_mode=True,
        mock_mode=False,
        force_role="architect_general",
        max_tokens=cap,
        stop_sequences=["\n\n\n", "custom-stop"],
    )
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *a, **k: False,
    )
    monkeypatch.setattr(direct_stage, "_quality_escalate", lambda a, p, prim, role, **k: (a, role))
    prim = LLMPrimitives(mock_mode=True)
    seen = []

    def generate(*args, **kwargs):
        seen.append((rtb.current_thinking_controls(), kwargs))
        if retry and len(seen) == 1:
            raise ValueError("temporary failure")
        return "D|wrong reasoning\n\n\nMore reasoning</think>42"

    monkeypatch.setattr(prim, "llm_call", generate)
    response = direct_stage._execute_direct(
        request, routing, prim, state, time.perf_counter(), "architect_general"
    )
    assert response.answer == "42"
    assert len(seen) == (2 if retry else 1)
    for controls, kwargs in seen:
        assert controls["enable_thinking"] is True
        assert type(controls["reasoning_effort"]) is int
        assert controls["reasoning_effort"] == 40
        assert "\n\n\n" not in kwargs["stop_sequences"]
        assert "custom-stop" in kwargs["stop_sequences"]
        floor = 3072 if mcq else 4096
        assert kwargs["n_tokens"] == (min(floor, cap) if cap is not None else floor)
    assert rtb.current_thinking_controls() == {}


@pytest.fixture
def prim(monkeypatch):
    primitives = MagicMock()
    primitives.total_tokens_generated = 0
    primitives.get_request_deadline_s.return_value = None
    primitives._early_stop_check = None
    env = MagicMock()
    env._tool_invocations = 0
    env.execute.return_value = SimpleNamespace(is_final=False, output="42", error=None)
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=env))
    return primitives, env


@pytest.mark.parametrize("directive", ["D|42", "I|brief:verify arithmetic|to:worker_math"])
def test_orphan_reasoning_cannot_override_python_or_directive(prim, directive, monkeypatch):
    primitives, env = prim
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_ARCHITECT_DECISION_N_TOKENS", "128")
    primitives.llm_call.side_effect = [
        "D|wrong</think>```python\nimport sympy as sp\nprint(sp.Integer(6) * 7)\n```",
        f"D|wrong</think>{directive}",
    ]
    response, turns, _, failure = delegation._run_architect_decision(
        "Compute and verify", "Calculate 6 * 7", primitives, "architect_general", None
    )
    assert (response, turns, failure) == (directive, 2, None)
    env.execute.assert_called_once_with("import sympy as sp\nprint(sp.Integer(6) * 7)")
    for call in primitives.llm_call.call_args_list:
        assert call.kwargs["n_tokens"] >= 1536
        assert "\n\n\n" not in call.kwargs.get("stop_sequences", [])


@pytest.mark.parametrize("forced", [False, True])
def test_orphan_investigation_and_synthesis_end_to_end(prim, state, monkeypatch, forced):
    primitives, _ = prim
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    specialist = MagicMock(return_value=("Verified 42", 0, [], [], False, False, {}, []))
    monkeypatch.setattr(delegation, "_run_specialist_loop", specialist)
    monkeypatch.setattr(
        delegation, "_compress_report_for_loop", lambda report, *a, **k: (report, None)
    )
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_FORCED_SYNTHESIS_N_TOKENS", "128")
    primitives.llm_call.side_effect = [
        "D|wrong</think>I|brief:verify arithmetic|to:worker_math",
        "I|brief:wrong|to:worker_general</think>42" if forced else "D|wrong</think>D|42",
    ]
    answer, _ = delegation._architect_delegated_answer(
        "Calculate 6 * 7", "", primitives, state, max_loops=0 if forced else 2
    )
    assert answer == "42"
    assert specialist.called is (not forced)
    assert all(call.kwargs["n_tokens"] >= 1024 for call in primitives.llm_call.call_args_list)


def test_empty_ds41f_answer_does_not_restore_reasoning(prim):
    primitives, env = prim
    primitives.llm_call.return_value = "D|wrong reasoning</think>"
    response, _, _, _, _ = delegation._run_architect_decision(
        "Verify", "Question", primitives, "architect_general", None
    )
    # WAVE-BS-1: empty post-think output retries, then fails Phase-A; never "".
    assert response is None
    env.execute.assert_not_called()


def test_other_direct_roles_keep_mcq_cap_and_stops(routing, state, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_MCQ_TYPED_FINAL", "off")
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *a, **k: False,
    )
    monkeypatch.setattr(direct_stage, "_quality_escalate", lambda a, p, prim, role, **k: (a, role))
    primitives = LLMPrimitives(mock_mode=True)
    generate = MagicMock(return_value="42")
    monkeypatch.setattr(primitives, "llm_call", generate)
    request = ChatRequest(prompt="Choose\nA) 42\nB) 41", force_role="worker_general")
    response = direct_stage._execute_direct(
        request, routing, primitives, state, time.perf_counter(), "worker_general"
    )
    assert response.answer == "42"
    assert generate.call_args.kwargs["n_tokens"] == 2048
    assert "\n\n\n" not in generate.call_args.kwargs["stop_sequences"]
    assert rtb.current_thinking_controls() == {}
