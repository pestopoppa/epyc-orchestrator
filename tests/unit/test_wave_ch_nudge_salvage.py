"""Wave CH-4: bounded final-answer salvage before failing on repeated REPL nudges."""

from __future__ import annotations

import time
from unittest.mock import Mock

import pytest
from pydantic_graph import GraphRunContext

from src.graph.decision_gates import TurnAction, decide_after_turn
from src.graph.state import GraphConfig, TaskDeps, TaskState
from src.roles import Role


def _ctx(primitives):
    state = TaskState(prompt="write solution", current_role=Role.CODER_ESCALATION)
    deps = TaskDeps(config=GraphConfig(max_retries=2, max_escalations=2), primitives=primitives)
    return GraphRunContext(state=state, deps=deps)


def _run(ctx, *, escalate_to=None, allow=False, hooks=None):
    ctx.state.consecutive_nudges = 2
    return decide_after_turn(
        ctx, "wrote solution.py", None, False, {"_nudge": "no progress"},
        escalate_to=escalate_to, allow_nudge_escalation=allow, terminal=True, hooks=hooks,
    )


def _prims(ret="def f(): pass", deadline=None):
    p = Mock()
    p.llm_call = Mock(return_value=ret)
    p.get_request_deadline_s = Mock(return_value=deadline)
    return p


def test_salvage_success(monkeypatch):
    import contextlib

    monkeypatch.delenv("ORCHESTRATOR_REPL_NUDGE_SALVAGE", raising=False)
    from src.backends import repl_thinking_budget as rtb

    scope_kwargs: list[dict] = []

    @contextlib.contextmanager
    def fake_scope(**kw):
        scope_kwargs.append(kw)
        yield

    monkeypatch.setattr(rtb, "thinking_controls_scope", fake_scope)
    p = _prims("  def f(): pass  ")
    res = _run(_ctx(p))
    assert res.action == TurnAction.END_OK
    assert res.answer == "def f(): pass"
    assert scope_kwargs == [{"enable_thinking": False}]
    assert p.llm_call.call_args.kwargs["n_tokens"] == 2048


def test_salvage_disabled(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_NUDGE_SALVAGE", "0")
    p = _prims()
    assert _run(_ctx(p)).action == TurnAction.END_FAIL
    p.llm_call.assert_not_called()


@pytest.mark.parametrize("ret", ["[ERROR: boom]", "", "[FAILED: x]", RuntimeError("x")])
def test_salvage_bad_result_falls_back(monkeypatch, ret):
    monkeypatch.delenv("ORCHESTRATOR_REPL_NUDGE_SALVAGE", raising=False)
    p = _prims()
    if isinstance(ret, Exception):
        p.llm_call = Mock(side_effect=ret)
    else:
        p.llm_call = Mock(return_value=ret)
    assert _run(_ctx(p)).action == TurnAction.END_FAIL


def test_salvage_skipped_near_deadline(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_NUDGE_SALVAGE", raising=False)
    p = _prims(deadline=time.perf_counter() + 5.0)
    assert _run(_ctx(p)).action == TurnAction.END_FAIL
    p.llm_call.assert_not_called()


def test_no_primitives_fails(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_NUDGE_SALVAGE", raising=False)
    assert _run(_ctx(None)).action == TurnAction.END_FAIL


def test_escalation_precedes_salvage(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_NUDGE_SALVAGE", raising=False)
    p = _prims()
    res = _run(_ctx(p), escalate_to=Role.ARCHITECT_GENERAL, allow=True,
               hooks={"_should_escalate": lambda *a, **k: True, "_log_escalation": Mock()})
    assert res.action == TurnAction.ESCALATE
    p.llm_call.assert_not_called()


def test_salvage_fires_with_empty_output_via_code_and_tool_outputs(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_NUDGE_SALVAGE", raising=False)
    p = _prims("final answer")
    ctx = _ctx(p)
    ctx.state.last_output = ""
    ctx.state.last_code = "x = search('CODEMARK')"
    ctx.deps.repl = Mock(artifacts={}, _tool_outputs=["TOOLMARK result"])
    res = _run(ctx)
    assert res.action == TurnAction.END_OK
    sent = p.llm_call.call_args.args[0]
    assert "CODEMARK" in sent and "TOOLMARK" in sent


def test_salvage_fires_on_prompt_alone(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_NUDGE_SALVAGE", raising=False)
    p = _prims("answer")
    ctx = _ctx(p)
    ctx.state.last_output = ""
    ctx.state.last_code = ""
    res = _run(ctx)
    assert res.action == TurnAction.END_OK
    assert "write solution" in p.llm_call.call_args.args[0]
