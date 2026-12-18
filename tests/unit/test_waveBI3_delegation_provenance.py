"""Offline regression coverage for delegation failure provenance and budgets."""

from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_pipeline.delegation_stage import _delegation_diagnostics


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            TimeoutError("region admission timeout secret=abc"),
            "TimeoutError; admission_queue_timeout",
        ),
        ("[ERROR: queue timed out secret=abc]", "InBandError; admission_queue_timeout"),
    ],
)
def test_phase_a_reports_safe_failure(monkeypatch, failure, expected):
    repl = MagicMock()
    repl._tool_invocations = 0
    monkeypatch.setattr(delegation, "REPLEnvironment", lambda **kwargs: repl)
    primitives = MagicMock()
    primitives.get_request_deadline_s.return_value = None
    if isinstance(failure, Exception):
        primitives.llm_call.side_effect = failure
    else:
        primitives.llm_call.return_value = failure
    result = delegation._run_architect_decision(
        "prompt", "question", primitives, "architect_general", None
    )
    assert result[0] is None
    assert result[4] == expected
    answer = delegation._delegation_error(result[3], result[4], 1.2)
    assert answer.startswith("[ERROR: Architect delegation failed:")
    assert "secret" not in answer
    diag = _delegation_diagnostics(
        "architect_general", [], [], {"break_reason": result[3], "failure_detail": result[4]}
    )
    assert diag["failure_detail"] == expected


def test_deadline_clamps_queue_budget(monkeypatch):
    monkeypatch.setattr(delegation.time, "perf_counter", lambda: 100.0)
    primitives = MagicMock()
    primitives.get_request_deadline_s.return_value = 103.0
    primitives.get_max_queue_wait_ms.return_value = 180000
    delegation._delegation_deadline_context(primitives, 110.0)
    kwargs = primitives.request_context.call_args.kwargs
    assert kwargs["deadline_s"] == 103.0
    assert kwargs["max_queue_wait_ms"] == 3000


def test_expired_phase_a_never_calls_model(monkeypatch):
    repl = MagicMock()
    repl._tool_invocations = 0
    monkeypatch.setattr(delegation, "REPLEnvironment", lambda **kwargs: repl)
    monkeypatch.setattr(delegation.time, "perf_counter", lambda: 100.0)
    primitives = MagicMock()
    primitives.get_request_deadline_s.return_value = 100.0
    result = delegation._run_architect_decision(
        "prompt", "question", primitives, "architect_general", None
    )
    assert result[4] == "DeadlineExhausted; timeout"
    primitives.llm_call.assert_not_called()
