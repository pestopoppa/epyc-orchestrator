"""Wave W: clean REPL answers and report-only sentinel telemetry."""

from __future__ import annotations

import logging

import pytest

from scripts.autopilot.eval_tower import EvalTower, QuestionResult
from scripts.benchmark.seeding_scoring import score_answer_or_error
from src.features import reset_features
from src.flag_env import reset_cache
from src.registry.tool_registry import ToolCategory, ToolOutput, ToolPermissions, ToolRegistry
from src.repl_environment import REPLConfig, REPLEnvironment
from src.repl_environment.tool_broker import bridged_tools
from src.repl_environment.types import FinalSignal
from src.security.tool_output_envelope import strip_tool_output_envelope, wrap_tool_output


@pytest.fixture(autouse=True)
def flags(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "flags.json"))
    monkeypatch.setenv("ORCHESTRATOR_REPLAY_RECORDING", "0")
    monkeypatch.setenv("ORCHESTRATOR_TOOL_AUDIT_LOG", str(tmp_path / "tool_audit.jsonl"))
    monkeypatch.setenv("ORCHESTRATOR_TOOL_OUTPUT_ENVELOPE", "1")
    monkeypatch.setenv("ORCHESTRATOR_STRUCTURED_TOOL_OUTPUT", "1")
    monkeypatch.setenv("ORCHESTRATOR_REPL_CHILD_LANE", "0")
    reset_features()
    reset_cache()
    yield
    reset_features()
    reset_cache()


@pytest.mark.parametrize(
    "ok,status",
    [(True, "success"), (False, "error"), (True, "pending_approval"), (False, "success")],
)
def test_tool_unwrap_preserves_status(monkeypatch, ok, status):
    env = REPLEnvironment(context="ctx", tool_registry=ToolRegistry())
    result = ToolOutput(
        ok=ok, status=status, output={"value": 42}, requires_approval=status == "pending_approval"
    )
    monkeypatch.setattr(env, "_invoke_tool", lambda *_a, **_kw: result)
    expected = result.output if ok and status == "success" else result.to_machine()
    assert env._globals["TOOL"]("test") == expected
    # The contained lane bridges the very same adapter, with no second unwrap path.
    assert bridged_tools(env)["TOOL"]("test") == expected
    assert env._invoke_tool("test") is result


def test_legacy_tool_value_unchanged(monkeypatch):
    env = REPLEnvironment(context="ctx", tool_registry=ToolRegistry())
    payload = {"legacy": [1, 2]}
    monkeypatch.setattr(env, "_invoke_tool", lambda *_a, **_kw: payload)
    assert env._globals["TOOL"]("test") is payload


@pytest.mark.parametrize("child", [False, True])
@pytest.mark.parametrize(
    "completion",
    [
        'FINAL(TOOL("get_eval_secret", name="alpha"))',
        'FINAL(CALL("get_eval_secret", name="alpha"))',
        'artifacts["secret"] = TOOL("get_eval_secret", name="alpha"); FINAL_VAR("secret")',
    ],
)
def test_secret_final_clean_and_scoreable(monkeypatch, child, completion):
    monkeypatch.setenv("ORCHESTRATOR_REPL_CHILD_LANE", str(int(child)))
    monkeypatch.setenv("ORCHESTRATOR_REPL_CHILD_CGROUP", "off")
    reset_features()
    secret = "EVS-alpha-waveW-42"
    registry = ToolRegistry()

    @registry.register_handler(
        name="get_eval_secret",
        description="Test secret",
        category=ToolCategory.DATA,
        parameters={"name": {"type": "string", "required": True}},
    )
    def get_eval_secret(name):
        assert name == "alpha"
        return secret

    registry.set_role_permissions("frontdoor", ToolPermissions(allowed_tools=["get_eval_secret"]))
    env = REPLEnvironment(
        context="ctx",
        role="frontdoor",
        tool_registry=registry,
        config=REPLConfig(timeout_seconds=15),
    )
    try:
        raw = env._invoke_tool("get_eval_secret", name="alpha")
        assert isinstance(raw, ToolOutput)
        assert "<untrusted_tool_output" in raw.output  # model-facing framing survives
        env._invoked_tools.clear()
        result = env.execute(completion)
        assert result.error is None, result.error
        assert result.is_final and result.final_answer == secret
        assert "ToolOutput(" not in result.final_answer
        assert "<untrusted_tool_output" not in result.final_answer
        assert score_answer_or_error(result.final_answer, secret, "substring", {}) == (True, None)
        assert [r.tool_name for r in env._invoked_tools] == ["get_eval_secret"]
    finally:
        env.close_child_lane()


@pytest.mark.parametrize("via_var", [False, True])
@pytest.mark.parametrize(
    "ok,status", [(True, "success"), (False, "error"), (True, "pending_approval")]
)
def test_final_defensively_unwraps_raw_tooloutput(via_var, ok, status):
    env = REPLEnvironment(context="ctx")
    raw = ToolOutput(
        ok=ok,
        status=status,
        output=wrap_tool_output("EVS-defensive", surface="tool", source="test", enabled=True),
    )
    with pytest.raises(FinalSignal) as caught:
        if via_var:
            env.artifacts["raw"] = raw
            env._final_var("raw")
        else:
            env._final(raw)
    answer = str(caught.value)
    assert "ToolOutput(" not in answer
    assert "<untrusted_tool_output" not in answer
    assert "EVS-defensive" in answer
    if ok and status == "success":
        assert answer == "EVS-defensive"
    else:
        assert f"'status': '{status}'" in answer


def test_final_envelope_stripping_is_exact_and_preserves_payload():
    body = "first\nEVS-42\nlast\n"
    wrapped = wrap_tool_output(body, surface="http", source='odd"source', enabled=True)
    assert strip_tool_output_envelope("Answer: " + wrapped + " done") == "Answer: " + body + " done"
    assert (
        strip_tool_output_envelope(wrapped.replace('trust="untrusted"', 'trust="trusted"')) != body
    )
    ordinary = "<untrusted_tool_output>literal example</untrusted_tool_output>"
    assert strip_tool_output_envelope(ordinary) == ordinary
    forged = wrap_tool_output(ordinary, surface="tool", source="test", enabled=True)
    assert "&lt;untrusted_tool_output&gt;" in strip_tool_output_envelope(forged)
    assert "&lt;/untrusted_tool_output&gt;" in strip_tool_output_envelope(forged)
    assert wrap_tool_output(body, surface="tool", source="test", enabled=False) is body


@pytest.mark.parametrize("core", [False, True])
def test_partition_preserves_sentinel_summary_without_scalar_credit(caplog, core):
    def row(qid, partition, correct, used=0, called=None, error=""):
        return QuestionResult(
            question_id=qid,
            suite="math" if partition == "core" else "tool_use",
            prompt="test",
            expected="42",
            correct=correct,
            tools_used=used,
            tools_called=called or [],
            error=error,
            eval_partition=partition,
            tokens_generated=20,
            elapsed_s=1.0,
            eval_wall_s=3.0,
        )

    rows = ([row("core", "core", True)] if core else []) + [
        row("pass", "tool_sentinel", True, called=["get_eval_secret"]),
        row("wrong", "tool_sentinel", False, used=1, error="failure after invocation"),
        row("unused", "tool_sentinel", False),
    ]
    with caplog.at_level(logging.INFO, logger="autopilot.eval"):
        result = EvalTower()._aggregate_decision_partitions(
            rows, tier=1, excluded_partitions={"tool_sentinel"}
        )
    assert result.n_questions == int(core)
    assert result.quality == (3.0 if core else 0.0)
    assert "tool_use" not in result.per_suite_quality
    assert result.tool_use_rate == 0.0  # existing decision-only metric contract
    assert len(result.question_results) == len(rows)
    assert result.details["tool_sentinel_summary"] == {
        "n": 3,
        "passed": 1,
        "pass_rate": 1 / 3,
        "tool_invoked": 2,
        "tool_use_rate": 2 / 3,
    }
    assert result.details["tool_use_trajectory_divergence"]["total_tool_use_rows"] == 3
    assert "Tool sentinels [observe-only]: passed=1/3" in caplog.text
    assert "tool_invoked=2/3 tool_use_rate=0.6667" in caplog.text


def test_empty_sentinel_rates_are_unmeasured():
    summary = EvalTower()._aggregate([], tier=1).details["tool_sentinel_summary"]
    assert summary == {
        "n": 0,
        "passed": 0,
        "pass_rate": None,
        "tool_invoked": 0,
        "tool_use_rate": None,
    }
