"""Direct-stage recovery from length-limited code output."""

import time
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.direct_stage import _execute_direct, _needs_length_continuation
from src.api.routes.chat_utils import RoutingResult


@pytest.mark.parametrize(
    ("reason", "flag", "deadline", "continuation", "expected_calls", "expected"),
    [
        ("length", "1", None, "    return x\n```", 2, "```python\n    return x\n```"),
        ("stop", "1", None, "unused", 1, "```python\n    return x"),
        ("length", "0", None, "unused", 1, "```python\n    return x"),
        ("length", "1", 10, "unused", 1, "```python\n    return x"),
        ("length", "1", None, RuntimeError("failed"), 2, "```python\n    return x"),
        ("length", "1", None, "[ERROR: failed]", 2, "```python\n    return x"),
    ],
)
def test_direct_continuation(
    monkeypatch,
    mock_llm_primitives,
    mock_app_state,
    reason,
    flag,
    deadline,
    continuation,
    expected_calls,
    expected,
):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", flag)
    primitives = mock_llm_primitives
    primitives.get_last_inference_meta.return_value = {"completion_reason": reason}
    primitives.get_request_deadline_s.return_value = (
        None if deadline is None else time.perf_counter() + deadline
    )
    primitives.llm_call.side_effect = ["```python\n    return x", continuation]
    request = ChatRequest(prompt="Write a Python function", real_mode=True)
    routing = RoutingResult(
        task_id="continuation",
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
        ),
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
    assert primitives.llm_call.call_count == expected_calls
    if expected_calls == 2:
        assert primitives.llm_call.call_args.kwargs["n_tokens"] == 1024
        assert "Cut-off tail:\n```python\n    return x" in primitives.llm_call.call_args.args[0]


@pytest.mark.parametrize(
    ("answer", "code", "reason", "expected"),
    [
        ("", True, "length", False),
        ("[ERROR: failed]", True, "length", False),
        ("```python\npass", False, "length", True),
        ("value = incomplet", True, "length", True),
        ("return result", True, "length", False),
        ("return result +", True, "length", True),
        ("pass", True, "length", False),
        ("}", True, "length", False),
        ("plain text", False, "length", False),
        ("```python", True, "stop", False),
    ],
)
def test_needs_length_continuation(answer, code, reason, expected):
    assert (
        _needs_length_continuation(answer, is_code_task=code, completion_reason=reason) is expected
    )
