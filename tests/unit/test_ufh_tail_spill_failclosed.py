"""UFH tail retention, durable refusal, and monotonic delegation regressions."""

from __future__ import annotations

import errno
import sqlite3
import stat
import subprocess

import pytest

from src.session.side_effect_journal import (
    ActionState,
    SideEffectJournal,
    SideEffectJournalError,
    UncertainSideEffectError,
)
from src.tool_output import compress
from src.tool_policy import (
    PolicyLayer,
    PolicyWideningError,
    narrow_for_child,
    resolve_policy_chain,
)


@pytest.mark.parametrize("text", ["", "small\r\n\x00é", "x" * 600])
def test_within_budget_is_untouched_without_spill(tmp_path, text):
    result = compress.bound_tool_output(text, len(text), spill_dir=tmp_path)
    assert result.text is text
    assert result.spill_path is None
    assert result.original_bytes == result.retained_bytes == len(text.encode())
    assert not list(tmp_path.iterdir())


def test_full_unmodified_spill_tail_and_total_bound(tmp_path):
    # Braces in a configured path must not be interpreted as format placeholders.
    spill_dir = tmp_path / "{spill}"
    spill_dir.mkdir()
    text = "stdout\r\n\x00" + "é🌍\n" * 2000 + "[STDERR]\nFINAL FAILURE\n"
    result = compress.bound_tool_output(text, 800, spill_dir=spill_dir)
    assert len(result.text) == 800
    marker, tail = result.text.split("\n", 1)
    assert tail and text.endswith(tail)
    assert result.text.endswith("FINAL FAILURE\n")
    assert result.spill_path.read_bytes() == text.encode()
    assert stat.S_IMODE(result.spill_path.stat().st_mode) == 0o600
    assert str(result.spill_path) in marker
    assert f"original_bytes={len(text.encode())}" in marker
    assert f"retained_bytes={result.retained_bytes:020d}" in marker
    assert f"omitted_bytes={result.omitted_bytes:020d}" in marker
    assert result.retained_bytes == len(tail.encode())
    assert result.original_bytes == result.retained_bytes + result.omitted_bytes


@pytest.mark.parametrize("budget", [-1, 0, 10])
def test_impossible_budget_refuses_without_leaving_spill(tmp_path, budget):
    with pytest.raises(ValueError):
        compress.bound_tool_output("x" * 1000, budget, spill_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_spill_fsync_failure_does_not_return_lost_output(tmp_path, monkeypatch):
    def fail(_fd):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(compress.os, "fsync", fail)
    with pytest.raises(OSError, match="disk full"):
        compress.bound_tool_output("x" * 2000, 800, spill_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_git_diff_limiter_spills_original_and_keeps_final_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(compress.tempfile, "tempdir", str(tmp_path))
    text = "diff --git a/a b/a\nindex abc\n@@ -1 +1 @@\n" + "+changed\n" * 1000 + "+FINAL\n"
    result = compress.compress_tool_output_with_metadata(text, "git diff")
    assert len(result.text) <= 4000
    assert result.text.endswith("+FINAL\n")
    [spill] = list(tmp_path.iterdir())
    assert spill.read_bytes() == text.encode()
    assert str(spill) in result.text
    assert result.compressed_chars == len(result.text)


def test_shell_limiter_preserves_full_stdout_stderr(tmp_path, monkeypatch):
    from src import tool_output_compressor_mcp as mcp

    monkeypatch.setattr(compress.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(mcp, "MAX_RAW_OUTPUT_CHARS", 800)
    stdout, stderr = "start\r\n" + "x" * 2000, "last error\n"
    monkeypatch.setattr(
        mcp.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 2, stdout, stderr),
    )
    result = mcp.run_bash_compressed("git status")
    assert len(result) <= 800
    assert result.endswith(stderr)
    [spill] = list(tmp_path.iterdir())
    assert spill.read_bytes() == f"[exit code 2]\n{stdout}\n[STDERR]\n{stderr}".encode()
    assert str(spill) in result


def _inject_storage_failure(monkeypatch, *, sql, occurrence=1, error=None, rollback_fails=False):
    real_connect = sqlite3.connect
    failure = error if error is not None else sqlite3.OperationalError("disk full")
    seen = 0

    class FaultConnection(sqlite3.Connection):
        def execute(self, statement, *args, **kwargs):
            nonlocal seen
            if statement.strip().startswith(sql):
                seen += 1
                if seen == occurrence:
                    raise failure
            if rollback_fails and statement == "ROLLBACK":
                raise sqlite3.OperationalError("rollback also failed")
            return super().execute(statement, *args, **kwargs)

    def connect(*args, **kwargs):
        return real_connect(*args, **kwargs, factory=FaultConnection)

    monkeypatch.setattr(sqlite3, "connect", connect)
    return failure


@pytest.mark.parametrize("sql", ["BEGIN", "INSERT", "COMMIT"])
@pytest.mark.parametrize("occurrence", [1, 2])
@pytest.mark.parametrize(
    "error",
    [
        PermissionError("denied"),
        OSError(errno.ENOSPC, "disk full"),
        sqlite3.OperationalError("readonly database"),
    ],
)
def test_pre_dispatch_failures_never_call_tool(tmp_path, monkeypatch, sql, occurrence, error):
    journal = SideEffectJournal(tmp_path / "journal.db")
    _inject_storage_failure(
        monkeypatch, sql=sql, occurrence=occurrence, error=error, rollback_fails=True
    )
    calls = []
    with pytest.raises(SideEffectJournalError, match="refusing execution") as raised:
        journal.execute_action(session_id="s", tool="write", args={}, fn=lambda: calls.append(1))
    assert raised.value.__cause__ is error
    assert calls == []


@pytest.mark.parametrize("terminal", ["confirm", "fail", "exception"])
def test_post_dispatch_write_failure_never_reports_success_or_replays(
    tmp_path, monkeypatch, terminal
):
    journal = SideEffectJournal(tmp_path / "journal.db")
    failure = _inject_storage_failure(monkeypatch, sql="COMMIT", occurrence=3)
    calls = []

    def dispatch():
        calls.append(1)
        if terminal == "exception":
            raise ValueError("tool failed")
        return "[ERROR tool failed]" if terminal == "fail" else "ok"

    with pytest.raises(SideEffectJournalError) as raised:
        journal.execute_action(session_id="s", tool="write", args={}, action_id="a", fn=dispatch)
    assert raised.value.__cause__ is failure
    assert journal.get_latest("a").state == ActionState.DISPATCHED
    with pytest.raises(UncertainSideEffectError):
        journal.execute_action(session_id="s", tool="write", args={}, action_id="a", fn=dispatch)
    assert calls == [1]


@pytest.mark.parametrize(
    "operation",
    [
        "prepare",
        "mark_dispatched",
        "confirm",
        "fail",
        "mark_uncertain",
        "resolve_uncertain",
        "abort_prepared",
    ],
)
@pytest.mark.parametrize("sql", ["INSERT", "COMMIT"])
def test_every_journal_transition_refuses_failed_persistence(tmp_path, monkeypatch, operation, sql):
    journal = SideEffectJournal(tmp_path / "journal.db")
    if operation != "prepare":
        journal.prepare(session_id="s", tool="write", action_id="a")
    if operation in {"confirm", "fail", "mark_uncertain", "resolve_uncertain"}:
        journal.mark_dispatched("a")
    if operation == "resolve_uncertain":
        journal.mark_uncertain("a")
    history = journal.get_history("a")
    failure = _inject_storage_failure(monkeypatch, sql=sql)
    with pytest.raises(SideEffectJournalError) as raised:
        if operation == "prepare":
            journal.prepare(session_id="s", tool="write", action_id="a")
        elif operation == "resolve_uncertain":
            journal.resolve_uncertain("a", decision="retry")
        else:
            getattr(journal, operation)("a")
    assert raised.value.__cause__ is failure
    assert journal.get_history("a") == history


def test_journal_open_and_initialization_failure_are_clear_refusals(tmp_path, monkeypatch):
    journal = SideEffectJournal(tmp_path / "journal.db")

    def denied(*args, **kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr(sqlite3, "connect", denied)
    calls = []
    with pytest.raises(SideEffectJournalError, match="refusing execution"):
        journal.execute_action(session_id="s", tool="write", args={}, fn=lambda: calls.append(1))
    with pytest.raises(SideEffectJournalError, match="refusing execution"):
        SideEffectJournal(tmp_path / "other.db")
    assert calls == []


def test_unknown_allow_group_cannot_silently_inherit_all():
    policy = PolicyLayer(name="typo", allow=frozenset({"group:typo"}))
    assert resolve_policy_chain([policy], frozenset({"read"})) == frozenset()


def test_child_inherits_denials_caps_and_can_only_tighten(tmp_path):
    tools = frozenset({"read", "write", "shell"})
    parent = PolicyLayer(
        name="parent",
        allow=tools,
        deny=frozenset({"shell"}),
        deny_actions=frozenset({"publish"}),
        deny_paths=frozenset({str(tmp_path / "private")}),
        budget_caps={"calls": 8, "bytes": 1000},
    )
    child = narrow_for_child(
        parent,
        PolicyLayer(
            name="child",
            allow=frozenset({"read"}),
            deny_actions=frozenset({"delete"}),
            deny_paths=frozenset({str(tmp_path / "other")}),
            budget_caps={"calls": 2},
        ),
        tools,
    )
    grandchild = narrow_for_child(child, PolicyLayer(name="grandchild"), tools)
    assert resolve_policy_chain([grandchild], tools) == frozenset({"read"})
    assert grandchild.deny >= parent.deny
    assert not grandchild.allows_action("publish")
    assert not grandchild.allows_action("delete")
    assert grandchild.allows_action("inspect")
    assert not grandchild.allows_path(tmp_path / "private" / "file")
    assert not grandchild.allows_path(tmp_path / "other")
    assert grandchild.allows_path(tmp_path / "private-sibling")
    assert dict(grandchild.budget_caps) == {"calls": 2, "bytes": 1000}
    with pytest.raises(TypeError):
        grandchild.budget_caps["calls"] = 100


@pytest.mark.parametrize(
    "allow", [frozenset({"write_file"}), frozenset({"group:all"}), frozenset({"group:write"})]
)
def test_child_explicit_tool_widening_refused_even_when_also_denied(allow):
    tools = frozenset({"read_file", "write_file", "run_shell"})
    parent = PolicyLayer(
        name="parent", allow=frozenset({"read_file"}), deny=frozenset({"write_file"})
    )
    with pytest.raises(PolicyWideningError, match="widens allowed tools"):
        narrow_for_child(parent, PolicyLayer(name="child", allow=allow, deny=allow), tools)
    assert resolve_policy_chain([parent], tools) == frozenset({"read_file"})


def test_child_budget_widening_refused_and_input_cannot_mutate_parent():
    caps = {"calls": 2}
    parent = PolicyLayer(name="parent", budget_caps=caps)
    caps["calls"] = 100
    with pytest.raises(PolicyWideningError, match="calls"):
        narrow_for_child(parent, PolicyLayer(name="child", budget_caps={"calls": 3}), frozenset())
    for invalid in (-1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            PolicyLayer(name="invalid", budget_caps={"calls": invalid})


def test_empty_child_result_stays_closed_on_further_delegation():
    tools = frozenset({"read"})
    parent = PolicyLayer(name="parent", deny=frozenset({"group:all"}))
    child = narrow_for_child(parent, PolicyLayer(name="child"), tools)
    assert resolve_policy_chain([child], tools | {"new_tool"}) == frozenset()
    with pytest.raises(PolicyWideningError):
        narrow_for_child(child, PolicyLayer(name="grandchild", allow=tools), tools)


def test_mcp_middleware_cannot_discard_raw_spill_pointer_or_tail(tmp_path, monkeypatch):
    import asyncio

    from src import tool_output_compressor_mcp as mcp

    monkeypatch.setattr(compress.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(mcp, "MAX_RAW_OUTPUT_CHARS", 1600)
    monkeypatch.setattr(mcp, "MAX_RETURN_CHARS", 800)
    monkeypatch.setattr(mcp, "_write_telemetry", lambda _record: None)
    monkeypatch.setattr(mcp, "_session_records", lambda *_args: [])
    text = "x" * 3000 + "\nFINAL ERROR\n"
    monkeypatch.setattr(
        mcp.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, text, ""),
    )

    def must_not_compress(*args):
        pytest.fail("semantic compression must not drop an existing spill pointer")

    monkeypatch.setattr(mcp, "_compress_output", must_not_compress)
    result = asyncio.run(mcp.mcp.call_tool("run_bash_compressed", {"command": "git diff"}))
    output = result.content[0].text
    assert len(output) <= 800
    assert output.endswith("\nFINAL ERROR\n")
    assert result.meta["tool_compression"]["compressor_strategy"] == "tail_spill"
    [spill] = list(tmp_path.iterdir())
    assert spill.read_bytes() == text.encode()
    assert str(spill) in output


def test_repl_journal_failure_aborts_without_fallback_dispatch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.features import reset_features
    from src.repl_environment.context import _ContextMixin

    journal = SideEffectJournal(tmp_path / "journal.db")

    class Env(_ContextMixin):
        def __init__(self):
            self.session_id = "s"
            self._side_effect_journal = journal
            self.tool_registry = SimpleNamespace(
                _tools={"write": SimpleNamespace(side_effects=["modifies_files"])}
            )
            self._tool_invocations = 0
            self.calls = []

        def _dispatch_tool(self, name, **kwargs):
            self.calls.append(name)
            return "ok"

    monkeypatch.setenv("ORCHESTRATOR_SIDE_EFFECT_JOURNAL", "1")
    reset_features()
    _inject_storage_failure(monkeypatch, sql="INSERT", error=PermissionError("denied"))
    env = Env()
    try:
        with pytest.raises(SideEffectJournalError):
            env._invoke_tool("write", path="a.txt")
        assert env.calls == []
    finally:
        reset_features()


def test_reconciliation_does_not_swallow_probe_journal_failure(tmp_path):
    journal = SideEffectJournal(tmp_path / "journal.db")
    journal.prepare(session_id="s", tool="write", action_id="a", reconciliation_policy="probe")
    journal.mark_dispatched("a")
    error = SideEffectJournalError("probe journal write failed")

    def probe(_entry):
        raise error

    with pytest.raises(SideEffectJournalError) as raised:
        journal.resume_gate("s", probes={"write": probe})
    assert raised.value is error
    assert journal.get_latest("a").state == ActionState.UNCERTAIN
