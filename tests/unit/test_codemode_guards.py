"""Unit tests for CODEMODE-GUARDS (intake-2789).

Tests:
- Default-OFF flag invariance (100% byte-identical behavior when disabled)
- Per-cell per-tool call cap enforcement, per-tool isolation, and reset between cells
- Structured non-retryable ``call_limit`` error payload without re-dispatching
- Middle (head+tail) truncation on char/token limits with original char/token count & span marker
- Autopilot hot-swap/numeric surface and ``runtime_flags.spec.yaml`` registration
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.features import Features, _REGISTRY_BY_NAME, get_features, reset_features, set_features
from src.repl_environment import REPLConfig, REPLEnvironment
from src.repl_environment.codemode_guards import (
    ENV_OUTPUT_MAX_CHARS,
    ENV_OUTPUT_MAX_TOKENS,
    ENV_PER_TOOL_CALL_CAP,
    CodemodeCallLimitError,
    estimate_tokens,
    truncate_middle_output,
)
from src.tool_registry import SideEffect, Tool, ToolCategory, ToolPermissions, ToolRegistry


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch):
    for key in (
        "ORCHESTRATOR_CODEMODE_GUARDS",
        "ORCHESTRATOR_FEATURE_CODEMODE_GUARDS",
        ENV_PER_TOOL_CALL_CAP,
        ENV_OUTPUT_MAX_CHARS,
        ENV_OUTPUT_MAX_TOKENS,
    ):
        monkeypatch.delenv(key, raising=False)
    reset_features()
    yield
    reset_features()


def _enable_guards() -> None:
    set_features(get_features(override={"codemode_guards": True}))


def _make_registry_with_echo() -> tuple[ToolRegistry, dict[str, int]]:
    calls = {"echo": 0, "other": 0}
    reg = ToolRegistry()

    def echo(msg: str) -> str:
        calls["echo"] += 1
        return f"echo:{msg}"

    def other(val: int) -> int:
        calls["other"] += 1
        return val + 1

    reg.register_tool(
        Tool(
            name="echo",
            description="Echo a message",
            category=ToolCategory.DATA,
            parameters={"msg": {"type": "string", "required": True}},
            handler=echo,
            side_effects=[SideEffect.READ_ONLY.value],
        )
    )
    reg.register_tool(
        Tool(
            name="other",
            description="Increment an integer",
            category=ToolCategory.MATH,
            parameters={"val": {"type": "integer", "required": True}},
            handler=other,
            side_effects=[SideEffect.READ_ONLY.value],
        )
    )
    reg.set_role_permissions(
        "worker_general",
        ToolPermissions(allowed_categories=[ToolCategory.DATA, ToolCategory.MATH]),
    )
    return reg, calls


# ── Flag & autopilot / spec registration ──────────────────────────────────────


def test_flag_defaults_off_and_registered_on_autopilot_and_spec():
    from scripts.autopilot.config_applicator import ENV_PARAMS, HOT_SWAP_FEATURES, classify_params
    from scripts.autopilot.species.numeric_swarm import SURFACES
    from src.runtime_flag_spec import load_spec, spec_coverage

    assert Features().codemode_guards is False
    spec = _REGISTRY_BY_NAME["codemode_guards"]
    assert spec.default_test is False
    assert spec.default_prod is False

    # Autopilot hot-swap + numeric surface
    assert "codemode_guards" in HOT_SWAP_FEATURES
    assert classify_params({"codemode_guards": True})["hot_swap"] == {"codemode_guards": True}
    assert ENV_PARAMS["codemode"]["per_tool_call_cap"] == ENV_PER_TOOL_CALL_CAP
    assert ENV_PARAMS["codemode"]["output_max_chars"] == ENV_OUTPUT_MAX_CHARS
    assert ENV_PARAMS["codemode"]["output_max_tokens"] == ENV_OUTPUT_MAX_TOKENS

    bound_names = {p.name for p in SURFACES["codemode_bounds"]}
    assert "codemode.per_tool_call_cap" in bound_names
    assert "codemode.output_max_chars" in bound_names

    # Spec sync
    missing, unknown = spec_coverage()
    assert not missing
    assert not unknown
    assert "codemode_guards" in load_spec().flags


# ── Flag-OFF invariance ───────────────────────────────────────────────────────


def test_flag_off_is_byte_identical_for_calls_and_oversized_output(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(ENV_PER_TOOL_CALL_CAP, "2")
    monkeypatch.setenv(ENV_OUTPUT_MAX_CHARS, "120")

    reg1, calls1 = _make_registry_with_echo()
    env1 = REPLEnvironment(
        context="alpha beta gamma " * 40,
        config=REPLConfig(output_cap=200, spill_dir=str(tmp_path / "spill1")),
        tool_registry=reg1,
        task_id="off-1",
    )
    res1 = env1.execute(
        "out = [TOOL('echo', msg=str(i)) for i in range(6)]\n"
        "print('HEAD_' + ('M' * 400) + '_TAIL')"
    )
    assert res1.error is None
    assert res1.error_detail is None
    assert calls1["echo"] == 6
    assert "truncated middle" not in res1.output

    # Compare against an explicit codemode_guards=False override to verify byte-identity
    set_features(get_features(override={"codemode_guards": False}))
    reg2, calls2 = _make_registry_with_echo()
    env2 = REPLEnvironment(
        context="alpha beta gamma " * 40,
        config=REPLConfig(output_cap=200, spill_dir=str(tmp_path / "spill1")),
        tool_registry=reg2,
        task_id="off-1",
    )
    res2 = env2.execute(
        "out = [TOOL('echo', msg=str(i)) for i in range(6)]\n"
        "print('HEAD_' + ('M' * 400) + '_TAIL')"
    )
    assert res1.output == res2.output
    assert res1.error == res2.error
    assert res1.error_detail == res2.error_detail
    assert calls1 == calls2


# ── Per-cell per-tool call cap ────────────────────────────────────────────────


def test_per_cell_tool_cap_enforced_and_structured_error_returned(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(ENV_PER_TOOL_CALL_CAP, "3")
    _enable_guards()
    reg, calls = _make_registry_with_echo()
    env = REPLEnvironment(
        context="hello world",
        config=REPLConfig(spill_dir=str(tmp_path / "spill")),
        tool_registry=reg,
        task_id="cap-1",
    )

    res = env.execute("for i in range(6):\n    TOOL('echo', msg=str(i))")
    assert res.is_final is False
    # Dispatched only up to cap=3; 4th call blocked before underlying handler ran
    assert calls["echo"] == 3
    assert res.error is not None
    assert res.error_detail is not None
    assert res.error_detail == {
        "ok": False,
        "error_type": "call_limit",
        "retryable": False,
        "tool_name": "echo",
        "cap": 3,
        "observed_count": 4,
        "message": "Per-cell call cap exceeded for tool 'echo': 4 > 3",
    }
    parsed = json.loads(res.error.split(": ", 1)[1])
    assert parsed["error_type"] == "call_limit"
    assert parsed["retryable"] is False
    assert parsed["tool_name"] == "echo"
    assert parsed["cap"] == 3
    assert parsed["observed_count"] == 4


def test_per_cell_tool_cap_swallowed_exception_never_redispatches(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(ENV_PER_TOOL_CALL_CAP, "2")
    _enable_guards()
    reg, calls = _make_registry_with_echo()
    env = REPLEnvironment(
        context="hello",
        config=REPLConfig(spill_dir=str(tmp_path / "spill")),
        tool_registry=reg,
        task_id="cap-swallow",
    )

    res = env.execute(
        "caught = []\n"
        "for i in range(8):\n"
        "    try:\n"
        "        CALL('echo', msg=str(i))\n"
        "    except Exception as exc:\n"
        "        caught.append(str(exc))\n"
        "print(len(caught), caught[0])\n"
    )
    assert res.error is None
    assert calls["echo"] == 2
    assert "6 " in res.output
    assert '"error_type": "call_limit"' in res.output
    assert '"retryable": false' in res.output


def test_per_cell_tool_cap_isolated_across_tools_and_resets_between_cells(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv(ENV_PER_TOOL_CALL_CAP, "2")
    _enable_guards()
    reg, calls = _make_registry_with_echo()
    env = REPLEnvironment(
        context="0123456789" * 20,
        config=REPLConfig(spill_dir=str(tmp_path / "spill")),
        tool_registry=reg,
        task_id="cap-reset",
    )

    # Cell 1: 2 calls to echo + 2 calls to other + 2 calls to builtin peek -> all allowed
    res1 = env.execute(
        "a = [TOOL('echo', msg=str(i)) for i in range(2)]\n"
        "b = [TOOL('other', val=i) for i in range(2)]\n"
        "c = [peek(5) for _ in range(2)]\n"
        "print(len(a), len(b), len(c))"
    )
    assert res1.error is None
    assert "2 2 2" in res1.output
    assert calls == {"echo": 2, "other": 2}

    # Cell 2: counter resets at cell boundary, so 2 more calls to echo succeed
    res2 = env.execute("print(TOOL('echo', msg='a'), TOOL('echo', msg='b'))")
    assert res2.error is None
    assert "echo:a echo:b" in res2.output
    assert calls["echo"] == 4

    # Cell 3: hitting call_limit on builtin peek raises CodemodeCallLimitError for 'peek'
    res3 = env.execute("for _ in range(4):\n    peek(3)")
    assert res3.error_detail is not None
    assert res3.error_detail["error_type"] == "call_limit"
    assert res3.error_detail["retryable"] is False
    assert res3.error_detail["tool_name"] == "peek"
    assert res3.error_detail["cap"] == 2
    assert res3.error_detail["observed_count"] == 3


def test_read_session_file_counts_once_per_call(tmp_path: Path, monkeypatch):
    """read_file() delegates internally to _invoke_tool('read_file'); count once, not twice."""
    monkeypatch.setenv(ENV_PER_TOOL_CALL_CAP, "2")
    _enable_guards()
    sample = tmp_path / "note.txt"
    sample.write_text("hello")
    reg = ToolRegistry()
    dispatch_count = {"read_file": 0}

    def read_file_handler(path: str) -> dict:
        dispatch_count["read_file"] += 1
        return {"success": True, "content": Path(path).read_text()}

    reg.register_tool(
        Tool(
            name="read_file",
            description="Read file",
            category=ToolCategory.FILE,
            parameters={"path": {"type": "string", "required": True}},
            handler=read_file_handler,
            side_effects=[SideEffect.READ_ONLY.value],
        )
    )
    reg.set_role_permissions("worker_general", ToolPermissions(allowed_categories=[ToolCategory.FILE]))

    env = REPLEnvironment(
        context="",
        config=REPLConfig(spill_dir=str(tmp_path / "spill")),
        tool_registry=reg,
        task_id="rf-1",
    )
    env._session_read_artifacts[str(sample.resolve())] = ("sha", 5, 1, 0, 0)

    res = env.execute(f"r1 = read_file({str(sample)!r})\nr2 = read_file({str(sample)!r})\nprint(r1, r2)")
    assert res.error is None
    assert dispatch_count["read_file"] == 2


# ── Middle (head+tail) truncation ─────────────────────────────────────────────


def test_middle_truncation_helper_preserves_head_tail_and_records_tokens():
    text = "HEAD_ANCHOR:" + ("x" * 1000) + ":TAIL_ANCHOR"
    orig_chars = len(text)
    orig_tokens = estimate_tokens(text)

    truncated, did_truncate = truncate_middle_output(text, max_chars=280)
    assert did_truncate is True
    assert len(truncated) <= 280
    assert truncated.startswith("HEAD_ANCHOR:")
    assert truncated.endswith(":TAIL_ANCHOR")
    assert f"original {orig_chars} chars (~{orig_tokens} tokens)" in truncated

    m = re.search(r"span (\d+):(\d+)\)", truncated)
    assert m is not None
    span_start, span_end = int(m.group(1)), int(m.group(2))
    assert span_start > 0 and span_end < orig_chars
    assert f"{span_end - span_start} chars" in truncated

    # Determinism
    truncated2, _ = truncate_middle_output(text, max_chars=280)
    assert truncated == truncated2


def test_cell_output_middle_truncation_by_chars_and_tokens(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(ENV_OUTPUT_MAX_CHARS, "320")
    _enable_guards()
    env = REPLEnvironment(
        context="",
        config=REPLConfig(spill_dir=str(tmp_path / "spill")),
        task_id="trunc-1",
    )

    body = "BEGIN_MARKER_" + ("ABCD" * 300) + "_END_MARKER"
    res = env.execute(f"print({body!r}, end='')")
    assert res.error is None
    assert len(res.output) <= 320
    assert res.output.startswith("BEGIN_MARKER_")
    assert res.output.endswith("_END_MARKER")
    assert f"original {len(body)} chars (~{estimate_tokens(body)} tokens)" in res.output

    # Token cap tighter than char cap
    monkeypatch.setenv(ENV_OUTPUT_MAX_CHARS, "4000")
    monkeypatch.setenv(ENV_OUTPUT_MAX_TOKENS, "70")  # 70 * 4 = 280 chars
    res_tok = env.execute(f"print({body!r}, end='')")
    assert res_tok.error is None
    assert len(res_tok.output) <= 280
    assert res_tok.output.startswith("BEGIN_MARKER_")
    assert res_tok.output.endswith("_END_MARKER")
    assert f"(~{estimate_tokens(body)} tokens)" in res_tok.output


def test_call_limit_error_is_explicitly_non_retryable():
    err = CodemodeCallLimitError("web_search", 5, 6)
    payload = err.to_dict()
    assert payload["error_type"] == "call_limit"
    assert payload["retryable"] is False
    assert payload["tool_name"] == "web_search"
    assert payload["cap"] == 5
    assert payload["observed_count"] == 6
