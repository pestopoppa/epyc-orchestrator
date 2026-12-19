"""Direct reasoning budgets, consultation recovery, and initial analysis coverage."""

import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.backends import repl_thinking_budget as budget
from src.proactive_delegation import consultation_cascade as cascade


@pytest.mark.parametrize("role", sorted(budget.SPECIALIST_THINK_ROLES))
@pytest.mark.parametrize("cap", [128, 512, 4096, 32768])
@pytest.mark.parametrize("asked", [None, -1, 0, 20, 99999])
def test_specialist_headroom_with_explicit_caller(monkeypatch, role, cap, asked):
    monkeypatch.setattr(budget, "headroom_enabled", lambda: True)
    payload = {"max_tokens": cap, "chat_template_kwargs": {"enable_thinking": True}}
    if asked is not None:
        payload.update({key: asked for key in budget._BUDGET_KEYS})
    request = SimpleNamespace(chat_template_kwargs={"enable_thinking": True})
    with budget.thinking_controls_scope(enable_thinking=True):
        budget.clamp_payload_thinking_budget(payload, role_name=role)
        budget.apply_role_thinking_defaults(payload, role, request)
    room = max(1, cap - max(budget.answer_floor_tokens(), cap // 4))
    values = [payload[key] for key in budget._BUDGET_KEYS if key in payload]
    assert values and all(0 < value <= room for value in values)
    if role.startswith("architect") and cap >= budget.DS41F_GUARD_MIN_MAX_TOKENS:
        assert min(values) >= min(room, budget.DS41F_MIN_THINKING_BUDGET)


def test_thinking_off_is_preserved(monkeypatch):
    monkeypatch.setattr(budget, "headroom_enabled", lambda: True)
    payload = {
        "max_tokens": 4096,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_budget_tokens": 0,
    }
    budget.clamp_payload_thinking_budget(payload, role_name="architect_general")
    budget.apply_role_thinking_defaults(payload, "architect_general", SimpleNamespace())
    assert payload["reasoning_budget_tokens"] == 0


@pytest.mark.parametrize("tier1_fails", [False, True])
@pytest.mark.parametrize("tier2_fails", [False, True])
def test_escalation_keeps_complete_prompt(tier1_fails, tier2_fails):
    prompt = "Long context\n\nQuestion: Which strategy?\nA) first\n\nB) second"
    calls = []

    def call(text, **kwargs):
        calls.append((text, kwargs))
        role = kwargs["role"]
        if role == "frontdoor":
            if tier1_fails:
                raise RuntimeError("unavailable")
            return "{}"
        if role == "coder_escalation":
            if tier2_fails:
                raise RuntimeError("unavailable")
            return "hidden reasoning</think>I am uncertain"
        return "hidden reasoning</think>B"

    result = cascade.run_tier2_first_consultation(call, prompt)
    assert result.answer == "B"
    assert result.resolved_by == "architect_general"
    assert prompt in calls[-1][0]
    assert calls[-1][1]["reasoning_budget_tokens"] == 2560
    assert calls[-1][1]["max_tokens"] == 3072


def test_tier2_orphan_thinking_removed():
    outputs = iter(["{}", "private</think>Solved"])
    result = cascade.run_tier2_first_consultation(lambda *a, **k: next(outputs), "Question: Why?")
    assert result.answer == "Solved"
    assert result.resolved_by == "coder_escalation"


def test_tier3_failure_preserves_specialist_producer():
    def call(prompt, **kwargs):
        if kwargs["role"] == "architect_general":
            raise RuntimeError("unavailable")
        return "{}" if kwargs["role"] == "frontdoor" else "I am uncertain"

    result = cascade.run_tier2_first_consultation(call, "Question: Why?")
    assert result.answer == "I am uncertain"
    assert result.resolved_by == "coder_escalation"


def test_tier3_budget_override(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_CASCADE_TIER3_REASONING_BUDGET_TOKENS", "1800")
    calls = []

    def call(prompt, **kwargs):
        calls.append(kwargs)
        return "{}" if len(calls) == 1 else ""

    cascade.run_tier2_first_consultation(call, "Question: Why?")
    assert calls[-1]["reasoning_budget_tokens"] == 1800


@pytest.mark.parametrize(
    "outcome", ["", "   ", RuntimeError("unavailable"), "Core constraints: choose one"]
)
def test_seed_fail_open_and_full_prompt(monkeypatch, outcome):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "1")
    prompt = "Question: Which?\nA) first\nB) second"
    calls = []

    def call(text, **kwargs):
        calls.append(kwargs)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    result = cascade.prepend_initial_analysis(call, prompt)
    assert result.endswith(prompt)
    assert calls[0]["role"] == "frontdoor"
    assert calls[0]["max_tokens"] == 220
    assert calls[0]["enable_thinking"] is False
    assert ("[Initial Analysis]" in result) == bool(isinstance(outcome, str) and outcome.strip())


def _direct(
    monkeypatch,
    primitives,
    state,
    *,
    strategy="test",
    prompt="Reason through the constraints",
    cap=None,
):
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda _: (False, None))
    monkeypatch.setattr(direct_stage, "_quality_escalate", lambda a, p, pr, r, **kw: (a, r))
    monkeypatch.setattr(direct_stage, "score_completed_task", lambda *a, **k: None)
    routing = RoutingResult(
        task_id="direct-test",
        task_ir={},
        use_mock=False,
        routing_decision=["architect_general"],
        routing_strategy=strategy,
    )
    request = ChatRequest(
        prompt=prompt,
        real_mode=True,
        force_role="architect_general",
        max_tokens=cap,
        stop_sequences=["END"],
    )
    return direct_stage._execute_direct(
        request, routing, primitives, state, time.perf_counter(), "architect_general"
    )


@pytest.mark.parametrize(
    "configured,cap,expected", [(None, None, 3072), ("4096", None, 4096), (None, 1000, 1000)]
)
def test_architect_mcq_controls(
    monkeypatch, mock_llm_primitives, mock_app_state, configured, cap, expected
):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "0")
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_CASCADE", "0")
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_MCQ_MAX_TOKENS", raising=False)
    if configured:
        monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_MCQ_MAX_TOKENS", configured)
    seen = []

    def call(prompt, **kwargs):
        seen.append((kwargs, budget.current_thinking_controls()))
        return "B"

    mock_llm_primitives.llm_call.side_effect = call
    _direct(
        monkeypatch, mock_llm_primitives, mock_app_state, prompt="Which?\nA) one\nB) two", cap=cap
    )
    assert seen[0][0]["n_tokens"] == expected
    assert seen[0][1]["reasoning_budget_tokens"] == max(256, expected - 512)


@pytest.mark.parametrize("mode", ["enabled", "disabled", "closed_book", "cascade", "seed_failure"])
def test_seed_direct_lane_and_cascade_telemetry(
    monkeypatch, mock_llm_primitives, mock_app_state, mode
):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "0" if mode == "disabled" else "1")
    monkeypatch.setattr(
        cascade, "should_use_consultation_cascade", lambda *a, **k: mode == "cascade"
    )
    calls = []

    def call(prompt, **kwargs):
        calls.append((prompt, kwargs, budget.current_thinking_controls()))
        if kwargs["role"] == "frontdoor":
            if mode == "seed_failure":
                raise RuntimeError("unavailable")
            return "{}" if mode == "cascade" else "Core constraints: choose one"
        return "Solved"

    mock_llm_primitives.llm_call.side_effect = call
    strategy = "decision_model_pre_routing:closed_book_factual" if mode == "closed_book" else "test"
    with patch("src.features.features", return_value=SimpleNamespace(escalation_compression=True)):
        result = _direct(monkeypatch, mock_llm_primitives, mock_app_state, strategy=strategy)
    assert result.answer == "Solved"
    for _, kwargs, _ in calls:
        assert kwargs["skip_suffix"] is True
        assert "END" in kwargs["stop_sequences"]
    assert ("[Initial Analysis]" in calls[-1][0]) == (mode == "enabled")
    assert "Reason through the constraints" in calls[-1][0] or mode == "cascade"
    if mode == "cascade":
        assert result.routed_to == "coder_escalation"
        meta = mock_app_state.progress_logger.log_task_completed.call_args.kwargs["completion_meta"]
        assert meta["producer_role"] == meta["final_answer_role"] == result.routed_to
        assert meta["delegation_lineage"] == result.role_history
    elif mode in {"enabled", "seed_failure"}:
        assert calls[0][1]["n_tokens"] == 220
        assert calls[0][2]["enable_thinking"] is False
    else:
        assert len(calls) == 1


@pytest.mark.parametrize("key", budget._BUDGET_KEYS)
def test_legacy_alias_reaches_canonical_wire_budget(monkeypatch, key):
    monkeypatch.setattr(budget, "headroom_enabled", lambda: True)
    payload = {"max_tokens": 4096, key: 4096}
    budget.apply_role_thinking_defaults(payload, "coder_escalation", SimpleNamespace())
    assert payload[key] == 3072
    assert payload["reasoning_budget_tokens"] == 3072
