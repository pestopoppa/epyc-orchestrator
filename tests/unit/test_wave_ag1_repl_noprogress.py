"""Wave AG-1: repeated nudges, discarded helper returns, and actionable feedback."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic_graph import GraphRunContext

from src.escalation import ErrorCategory
from src.features import Features, reset_features, set_features
from src.graph import decision_gates as gates
from src.graph import helpers
from src.graph.state import GraphConfig, TaskDeps, TaskState
from src.repl_environment import KERNEL_EGRESS_CHANNELS, REPLConfig, REPLEnvironment
from src.roles import Role


@pytest.fixture(autouse=True)
def clean_features():
    reset_features()
    yield
    reset_features()


def nudge_context(**config):
    return GraphRunContext(
        state=TaskState(prompt="test", current_role=Role.FRONTDOOR),
        deps=TaskDeps(config=GraphConfig(**config)),
    )


def decide_nudge(ctx, **kwargs):
    return gates.decide_after_turn(
        ctx,
        "",
        None,
        False,
        {"_nudge": "Invalid markdown format: emit Python"},
        escalate_to=Role.CODER_ESCALATION,
        allow_nudge_escalation=kwargs.pop("allow", True),
        **kwargs,
    )


@pytest.mark.parametrize("max_retries", [2, 5])
def test_three_format_nudges_escalate(max_retries):
    ctx = nudge_context(max_retries=max_retries)
    assert ErrorCategory.FORMAT in ctx.deps.config.no_escalate_categories
    assert decide_nudge(ctx).action == gates.TurnAction.RETRY
    assert decide_nudge(ctx).action == gates.TurnAction.RETRY
    result = decide_nudge(ctx)
    assert result.action == gates.TurnAction.ESCALATE
    assert result.escalate_role == Role.CODER_ESCALATION
    assert ctx.state.escalation_count == 1
    assert ctx.state.consecutive_failures == ctx.state.consecutive_nudges == 0
    assert ctx.state.role_history[-1] == str(Role.CODER_ESCALATION)


def test_nudge_opt_out_still_fails_without_escalating():
    ctx = nudge_context()
    ctx.state.consecutive_nudges = 2
    assert decide_nudge(ctx, allow=False).action == gates.TurnAction.END_FAIL
    assert ctx.state.escalation_count == 0


@pytest.mark.parametrize("guard", ["regeneration", "harness", "maximum", "cycle", "ev"])
def test_nudge_escalation_respects_admission_guards(monkeypatch, guard):
    ctx = nudge_context(max_regenerations=4)
    ctx.state.consecutive_nudges = 2
    if guard == "regeneration":
        ctx.state.total_repl_failures = 4
    elif guard == "harness":
        set_features(Features(harness_failure_ratio_guard=True))
        ctx.state.turns = 4
        ctx.state.harness_repl_failures = 3
    elif guard == "maximum":
        ctx.state.escalation_count = ctx.deps.config.max_escalations
    elif guard == "cycle":
        ctx.state.role_history = ["frontdoor", "coder_escalation"] * 3
    else:
        gate = Mock(return_value=False)
        monkeypatch.setattr(gates, "_check_ev_depth_escalation_gate", gate)
    previous_count = ctx.state.escalation_count
    assert decide_nudge(ctx).action == gates.TurnAction.END_FAIL
    assert ctx.state.escalation_count == previous_count
    if guard == "ev":
        gate.assert_called_once_with(ctx, Role.CODER_ESCALATION)


HELPERS = (
    "CALL",
    "TOOL",
    "peek",
    "grep",
    "list_dir",
    "find_files",
    "file_info",
    "web_search",
    "web_fetch",
    "recall",
    "run_shell",
)


@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize("value", ["traceback\nfile content", {"answer": 42}, None])
def test_bare_helper_returns_are_rendered_once(helper, value):
    env = REPLEnvironment("context", config=REPLConfig(opt_in_final_expr_render=False))
    call = Mock(return_value=value)
    env._globals[helper] = call
    result = env.execute(f"prefix = 7\n{helper}()", render_final_expr=False)
    assert result.error is None
    assert not result.is_final
    assert result.output == ("" if value is None else str(value))
    assert env._globals["prefix"] == 7
    call.assert_called_once_with()


@pytest.mark.parametrize("code", ["1 + 1", "other()", "value = peek()", "obj.peek()"])
def test_non_helper_expressions_and_assignments_remain_silent(code):
    env = REPLEnvironment("context")
    env._globals.update(
        other=lambda: "ordinary",
        peek=lambda: "saved",
        obj=SimpleNamespace(peek=lambda: "attribute"),
    )
    result = env.execute(code, render_final_expr=False)
    assert result.error is None
    assert result.output == ""


@pytest.mark.parametrize("name", ["FINAL", "FINAL_VAR"])
def test_final_functions_are_not_helper_rendered(name):
    env = REPLEnvironment("context")
    # A non-None sentinel detects accidental inclusion in the helper allowlist.
    env._globals[name] = lambda: "must not render"
    assert env._exec_cell(f"{name}()", render_final_expr=False) == ""


def test_helper_return_redacted_and_bounded_on_stdout():
    set_features(Features(credential_redaction=True))
    env = REPLEnvironment("context")
    secret = "AKIA" + "A" * 16
    env._globals["CALL"] = lambda: secret + "\n" + "é" * 20000
    result = env.execute("CALL()", render_final_expr=False)
    assert result.error is None
    assert secret not in result.output
    assert "[REDACTED:aws_access_key]" in result.output
    assert "channel 'stdout'" in result.output
    spec = KERNEL_EGRESS_CHANNELS["stdout"]
    assert len(result.output) <= spec.max_chars
    assert len(result.output.encode()) <= spec.max_bytes


@pytest.fixture
def turn_runner(monkeypatch):
    """Use a real REPL and scripted LLM turns, with unrelated orchestration stubbed."""
    repl = REPLEnvironment("context", config=REPLConfig(timeout_seconds=5))
    state = TaskState(prompt="test", escalation_prompt="skip prompt build")
    ctx = SimpleNamespace(
        state=state,
        deps=SimpleNamespace(repl=repl, primitives=SimpleNamespace(llm_call=Mock())),
    )
    set_features(
        Features(
            state_history_snapshots=False,
            generalized_interrupts=False,
            session_token_budget=False,
            tool_output_compression=False,
            batch_edit_mode=False,
            interleaved_edit_rider=False,
        )
    )

    async def nothing(*args, **kwargs):
        return None

    for name in (
        "_maybe_compact_context",
        "_maybe_refresh_session_summary",
        "_maybe_batch_edit_turn",
    ):
        monkeypatch.setattr(helpers, name, nothing)
    for name in (
        "_init_session_log",
        "_auto_seed_tasks_from_task_ir",
        "_bep_turn_trace",
        "_persist_solution_file",
        "_update_workspace_from_turn",
        "_tap_write_repl_exec",
        "_tap_write_repl_result",
        "_record_session_turn",
    ):
        monkeypatch.setattr(helpers, name, Mock(return_value=None))
    monkeypatch.setattr(helpers, "_use_inline_calls_in_tests", lambda: True)
    monkeypatch.setattr(helpers, "_answer_force_due", lambda *a, **k: False)
    monkeypatch.setattr(helpers, "_repl_loop_guard_enabled", lambda: False)
    monkeypatch.setattr(helpers, "_clear_stale_tool_outputs", lambda *a, **k: 0)
    for name in (
        "_auto_gather_context",
        "_check_anti_pattern",
        "_session_log_prompt_block",
        "_budget_pressure_warnings",
    ):
        monkeypatch.setattr(helpers, name, lambda *a, **k: "")

    async def run(code, *, raw=False):
        async def llm(*args, **kwargs):
            return (code if raw else f"```python\n{code}\n```"), {}

        monkeypatch.setattr(helpers, "_call_llm_capturing_meta", llm)
        return await helpers._execute_turn(ctx, Role.FRONTDOOR)

    return repl, run


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    "helper,counter", [("CALL", "_tool_invocations"), ("peek", "_exploration_calls")]
)
async def test_silent_tool_assignment_nudges_to_print_current_turn(
    turn_runner, deferred, helper, counter
):
    repl, run = turn_runner
    repl._deferred_tool_results = deferred
    repl._tool_invocations = repl._exploration_calls = 9

    def call():
        setattr(repl, counter, getattr(repl, counter) + 1)
        return "data to inspect"

    repl._globals[helper] = call
    output, error, final, artifacts = await run(f"data = {helper}()")
    assert output == "" and error is None and not final
    assert repl._globals["data"] == "data to inspect"
    nudge = artifacts["_nudge"]
    assert "1 tool/helper" in nudge
    assert "print(...)" in nudge and "before calling FINAL" in nudge
    assert 'FINAL("B")' not in nudge
    # Historical calls must not misclassify a later ordinary silent assignment.
    _, _, _, next_artifacts = await run("x = 1")
    assert "tool/helper" not in next_artifacts["_nudge"]


async def test_no_code_nudge_requires_executable_python(turn_runner):
    _, run = turn_runner
    set_features(Features(repl_plan_narration_nudge=True))

    _, error, final, artifacts = await run("I will read the file first.", raw=True)
    assert error is None and not final
    nudge = artifacts["_nudge"]
    assert "Do NOT emit ```bash or comment-only blocks" in nudge
    assert "executable ```python block" in nudge
    assert "peek()/grep()/CALL(...)" in nudge and "FINAL(answer)" in nudge
