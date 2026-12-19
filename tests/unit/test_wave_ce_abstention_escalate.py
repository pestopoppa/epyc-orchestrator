"""Direct response abstention escalation and fail-open behavior."""

import time
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.direct_stage import _execute_direct, _needs_abstention_escalation
from src.api.routes.chat_utils import RoutingResult
from src.roles import Role


@pytest.mark.parametrize(
    ("answer", "prompt", "flag", "force_role", "deadline", "upgrade", "expected", "calls"),
    [
        ("[Attempt 1: hidden]", "Answer this", "1", None, None, "Resolved", "Resolved", 2),
        (
            "<answer>I don't know</answer>",
            "Answer this",
            "1",
            None,
            None,
            "Resolved",
            "Resolved",
            2,
        ),
        (
            "I don't know",
            "Say I don't know if unsure",
            "1",
            None,
            None,
            "Resolved",
            "I don't know",
            1,
        ),
        ("I don't know", "Answer this", "0", None, None, "Resolved", "I don't know", 1),
        ("I don't know", "Answer this", "1", "frontdoor", None, "Resolved", "I don't know", 1),
        ("I don't know", "Answer this", "1", None, 10, "Resolved", "I don't know", 1),
        ("I don't know", "Answer this", "1", None, None, RuntimeError("failed"), "I don't know", 2),
        ("I don't know", "Answer this", "1", None, None, "[ERROR: failed]", "I don't know", 2),
        ("I don't know", "Answer this", "1", None, None, "I need to research", "I don't know", 2),
    ],
)
def test_abstention_escalation(
    monkeypatch,
    mock_llm_primitives,
    mock_app_state,
    answer,
    prompt,
    flag,
    force_role,
    deadline,
    upgrade,
    expected,
    calls,
):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_ABSTENTION_ESCALATE", flag)
    primitives = mock_llm_primitives
    primitives.server_urls = {"architect_critic": "http://critic"}
    primitives.get_request_deadline_s.return_value = (
        None if deadline is None else time.perf_counter() + deadline
    )
    primitives.get_last_inference_meta.return_value = {}
    primitives.llm_call.side_effect = [answer, upgrade]
    request = ChatRequest(prompt=prompt, real_mode=True, force_role=force_role)
    routing = RoutingResult(
        task_id="abstention",
        task_ir={},
        use_mock=False,
        routing_decision=["frontdoor"],
        routing_strategy="deterministic",
    )
    with (
        patch(
            "src.api.routes.chat_pipeline.direct_stage._should_formalize",
            return_value=(False, None),
        ),
        patch(
            "src.api.routes.chat_pipeline.direct_stage._quality_escalate",
            side_effect=lambda a, p, pr, r, **kw: (a, r),
        ) as quality,
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
        patch(
            "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
            return_value=False,
        ),
        patch(
            "src.api.routes.chat_pipeline.direct_stage.uncertainty_gate_mode", return_value="off"
        ),
    ):
        response = _execute_direct(
            request, routing, primitives, mock_app_state, time.perf_counter(), "frontdoor"
        )
    assert response.answer == expected
    assert primitives.llm_call.call_count == calls
    assert quality.call_args.args[3] == (
        Role.ARCHITECT_CRITIC if expected == "Resolved" else "frontdoor"
    )
    if calls == 2:
        kwargs = primitives.llm_call.call_args.kwargs
        assert kwargs["role"] == "architect_critic"
        assert kwargs["n_tokens"] <= 2048
        assert kwargs["skip_suffix"] is True
        assert "stop_sequences" in kwargs


@pytest.mark.parametrize(
    ("answer", "prompt", "expected"),
    [
        ("", "", False),
        ("[ERROR: I don't know]", "", False),
        (" [attempt 12: leak]", "unanswerable", True),
        ("I do not know", "", True),
        ("I don't know " + "x" * 1000, "", False),
        ("I don't know", "If the passage does not contain it", False),
    ],
)
def test_needs_abstention_escalation(answer, prompt, expected):
    assert _needs_abstention_escalation(answer, prompt) is expected
