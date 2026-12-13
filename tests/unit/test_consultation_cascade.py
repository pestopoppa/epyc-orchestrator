"""Tests for the structured consultation cascade."""

import pytest

from src.proactive_delegation.consultation_cascade import (
    run_tier2_first_consultation,
    should_use_consultation_cascade,
    split_context_and_question,
)


def test_tier2_solution_and_anchor_backfill():
    calls = []

    def call(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return "bad json" if len(calls) == 1 else "Solved"

    result = run_tier2_first_consultation(
        call, "Failure cs43-2-champ-qwentts with --membind=2,3\n\nQuestion: Fix it?"
    )
    assert result.answer == "Solved"
    assert result.resolved_by == "coder_escalation"
    assert result.role_history == ["frontdoor", "coder_escalation"]
    assert not result.escalated_to_tier3
    assert result.backfilled_anchors_count >= 2
    assert "cs43-2-champ-qwentts" in calls[1][0]
    assert "--membind=2,3" in calls[1][0]


@pytest.mark.parametrize("answer", ["", "I am uncertain"])
def test_escalation(answer):
    calls = []

    def call(prompt, **kwargs):
        calls.append(kwargs)
        return ["{}", answer, "Architect answer"][len(calls) - 1]

    result = run_tier2_first_consultation(call, "Context\n\nQuestion: Why?")
    assert result.answer == "Architect answer"
    assert result.resolved_by == "architect_general"
    assert result.escalated_to_tier3
    assert result.role_history == ["frontdoor", "coder_escalation", "architect_general"]
    assert calls[-1]["reasoning_budget_tokens"] == 160
    assert calls[-1]["enable_thinking"] is True


def test_gate(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_CASCADE_MIN_CHARS", "4")
    monkeypatch.delenv("ORCHESTRATOR_CONSULT_CASCADE", raising=False)

    def gate(role, prompt, real=True, compression=True):
        return should_use_consultation_cascade(
            role, prompt, real_mode=real, escalation_compression=compression
        )

    assert gate("architect_general", "1234")
    assert not gate("architect_general", "123")
    assert not gate("frontdoor", "1234")
    assert not gate("architect_general", "1234", real=False)
    assert not gate("architect_general", "1234", compression=False)
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_CASCADE", "0")
    assert not gate("architect_general", "1234")


def test_tier1_failure_falls_back():
    calls = []

    def call(prompt, **kwargs):
        calls.append((prompt, kwargs))
        if len(calls) == 1:
            raise RuntimeError("failed")
        return "fallback"

    result = run_tier2_first_consultation(call, "original prompt")
    assert result.answer == "fallback"
    assert result.role_history == ["frontdoor", "architect_general"]
    assert calls[1][0] == "original prompt"
    assert calls[1][1]["role"] == "architect_general"


def test_split():
    assert split_context_and_question("context\n\nQuestion: What?") == ("context", "What?")
    assert split_context_and_question("context\n\nWhat?") == ("context", "What?")
    assert split_context_and_question("") == ("", "")


def test_direct_stage_routes_cascade(monkeypatch, mock_llm_primitives, mock_app_state):
    import time
    from unittest.mock import patch

    from src.api.models import ChatRequest
    from src.api.routes.chat_pipeline.direct_stage import _execute_direct
    from src.api.routes.chat_utils import RoutingResult
    from src.features import Features

    request = ChatRequest(prompt="long question", real_mode=True, force_role="architect_general")
    routing = RoutingResult(
        task_id="cascade-test",
        task_ir={},
        use_mock=False,
        routing_decision=["architect_general"],
        routing_strategy="test",
    )
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_CASCADE_MIN_CHARS", "1")
    monkeypatch.delenv("ORCHESTRATOR_CONSULT_CASCADE", raising=False)
    mock_llm_primitives.llm_call.side_effect = ["{}", "Solved"]
    with (
        patch("src.features.features", return_value=Features(escalation_compression=True)),
        patch(
            "src.api.routes.chat_pipeline.direct_stage._quality_escalate",
            side_effect=lambda answer, prompt, primitives, role, **kwargs: (answer, role),
        ),
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
    ):
        result = _execute_direct(
            request,
            routing,
            mock_llm_primitives,
            mock_app_state,
            time.perf_counter(),
            "architect_general",
        )
    assert result.answer == "Solved"
    assert result.routed_to == "coder_escalation"
    assert result.role_history == ["frontdoor", "coder_escalation"]
    assert result.routing_strategy == "tier2_first_consultation_cascade"
