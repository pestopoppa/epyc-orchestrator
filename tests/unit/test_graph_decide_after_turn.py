"""Unit tests for unified decision_gates.decide_after_turn (A2-10)."""

from __future__ import annotations

from unittest.mock import Mock

from pydantic_graph import GraphRunContext

from src.graph.decision_gates import TurnAction, decide_after_turn
from src.graph.state import GraphConfig, TaskDeps, TaskState
from src.roles import Role


def _make_ctx(*, max_retries: int = 2, max_escalations: int = 2) -> GraphRunContext[TaskState, TaskDeps]:
    state = TaskState(prompt="test task", current_role=Role.FRONTDOOR)
    deps = TaskDeps(config=GraphConfig(max_retries=max_retries, max_escalations=max_escalations))
    return GraphRunContext(state=state, deps=deps)


def test_decide_after_turn_final_ends_ok():
    ctx = _make_ctx()
    res = decide_after_turn(
        ctx,
        "42",
        None,
        True,
        {},
        escalate_to=Role.CODER_ESCALATION,
    )
    assert res.action == TurnAction.END_OK
    assert res.answer == "42"


def test_decide_after_turn_infra_failure_short_circuits():
    ctx = _make_ctx()
    res = decide_after_turn(
        ctx,
        "",
        "[ERROR: placement timeout]",
        False,
        {"_infra_failure": True},
        escalate_to=Role.CODER_ESCALATION,
    )
    assert res.action == TurnAction.END_FAIL
    assert res.answer == "[ERROR: placement timeout]"
    assert ctx.state.consecutive_failures == 0
    assert ctx.state.escalation_count == 0


def test_decide_after_turn_escalation_logs_pre_reset_failure_count():
    """A2-10: escalation log must report actual pre-reset failure count, never 0."""
    ctx = _make_ctx(max_retries=2, max_escalations=2)
    ctx.state.consecutive_failures = 1  # this error will be failure #2

    log_esc = Mock()
    res = decide_after_turn(
        ctx,
        "",
        "SyntaxError: invalid syntax",
        False,
        {},
        escalate_to=Role.CODER_ESCALATION,
        hooks={
            "_should_think_harder": lambda _ctx, _cat: False,
            "_should_escalate": lambda _ctx, _cat, _next: True,
            "_record_failure": lambda *_args, **_kwargs: None,
            "_log_escalation": log_esc,
        },
    )
    assert res.action == TurnAction.ESCALATE
    assert res.escalate_role == Role.CODER_ESCALATION
    assert ctx.state.consecutive_failures == 0
    assert ctx.state.escalation_count == 1
    log_esc.assert_called_once()
    logged_reason = log_esc.call_args[0][3]
    assert "after 2 failures" in logged_reason, f"expected pre-reset count 2, got: {logged_reason!r}"


def test_decide_after_turn_terminal_role_fails_without_escalating():
    ctx = _make_ctx(max_retries=1)
    ctx.state.current_role = Role.ARCHITECT_GENERAL
    ctx.state.consecutive_failures = 1
    res = decide_after_turn(
        ctx,
        "",
        "ValueError: bad",
        False,
        {},
        escalate_to=None,
        terminal=True,
        hooks={
            "_should_think_harder": lambda _ctx, _cat: False,
            "_should_retry": lambda _ctx, _cat: False,
            "_record_failure": lambda *_args, **_kwargs: None,
            "_add_evidence": lambda *_args, **_kwargs: None,
        },
    )
    assert res.action == TurnAction.END_FAIL
    assert "Terminal role" in res.answer
