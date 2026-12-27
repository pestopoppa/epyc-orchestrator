import os
import signal
import time
from pathlib import Path

import pytest

from src.repl_environment.contained_lane import (
    ContainedPythonLane,
    ContainmentLimits,
    probe_cgroup_delegation,
)


def test_warm_state_persists():
    with ContainedPythonLane() as lane:
        assert lane.execute("answer = 40")["ok"]
        assert lane.execute("print(answer + 2)")["output"] == "42\n"


def test_restore_needs_explicit_lease():
    with ContainedPythonLane() as lane, pytest.raises(PermissionError):
        lane.restore_state({"answer": 42})

    decisions = iter((False, True))
    with ContainedPythonLane(acquire_lease=lambda: next(decisions)) as lane:
        with pytest.raises(PermissionError):
            lane.restore_state({"answer": 0})
        assert lane.execute("print('answer' in globals())")["output"] == "False\n"
        lane.restore_state({"answer": 42})
        assert lane.execute("print(answer)")["output"] == "42\n"


def test_timeout_hard_kills_and_reaps():
    with ContainedPythonLane(ContainmentLimits(wall_seconds=0.1)) as lane:
        pid = int(lane.execute("import os; print(os.getpid())")["output"])
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            lane.execute("while True: pass")
        assert time.monotonic() - started < 0.3
        assert lane._process.returncode == -signal.SIGKILL
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)


def test_explicit_kill_reaps_and_close_is_idempotent():
    with ContainedPythonLane() as lane:
        pid = int(lane.execute("import os; print(os.getpid())")["output"])
        lane.kill()
        lane.close()
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)


def test_output_cap_is_shared_and_state_stays_warm():
    with ContainedPythonLane(ContainmentLimits(max_output_chars=8)) as lane:
        assert lane.execute("import sys; print('é🙂'); print('x' * 1000, file=sys.stderr)") == {
            "ok": True,
            "output": "é🙂\nxxxxx",
            "truncated": True,
            "error": None,
            "final": None,
        }
        assert lane.execute("print('warm')")["output"] == "warm\n"


@pytest.mark.parametrize("writable", [True, False])
def test_cgroup_delegation_is_read_only(tmp_path, monkeypatch, writable):
    directory = tmp_path / "request"
    directory.mkdir()
    (directory / "cgroup.controllers").write_text("cpu memory pids\n")
    control = directory / "cgroup.subtree_control"
    control.write_text("")
    read_text = Path.read_text

    def fake_read(path, *args, **kwargs):
        if path == Path("/proc/self/cgroup"):
            return "0::/request\n"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read)
    monkeypatch.setattr(os, "access", lambda path, mode: writable)
    status = probe_cgroup_delegation(tmp_path)
    assert status.memory_delegated is writable
    assert status.pids_delegated is writable
    assert status.memory_limit_backend == "RLIMIT_AS"
    assert control.read_text() == ""


# ---- REPLEnvironment end-to-end (use_contained_lane=True) ----
from src.repl_environment.environment import REPLEnvironment  # noqa: E402


def _env(**kw):
    return REPLEnvironment(context="ctx", use_contained_lane=True, **kw)


def test_env_warm_state_and_final():
    env = _env()
    try:
        assert env.execute("x = 40").error is None
        assert env.execute("print(x + 2)").output.strip() == "42"
        r = env.execute("FINAL(x + 2)")
        assert r.is_final and r.final_answer == "42"
        env.execute("y = 7")
        r = env.execute("FINAL_VAR('y')")
        assert r.is_final and r.final_answer == "7"
    finally:
        env.close()


def test_env_fail_closed_never_inline(monkeypatch):
    def boom(self):
        raise OSError("no spawn")

    monkeypatch.setattr(ContainedPythonLane, "_start", boom)
    env = _env()
    called = []
    monkeypatch.setattr(env, "_exec_with_alarm", lambda *a, **k: called.append(1))
    r = env.execute("print('inline')")
    assert r.error and "contained lane failed" in r.error and not called
    assert "inline" not in r.output


def test_env_bounded_exception():
    env = _env()
    try:
        r = env.execute("raise ValueError('A' * 5000)")
        assert r.error and len(r.error) < 600
        assert r.error_detail["truncated"] and len(r.error_detail["message"]) <= 200
        assert env.execute("print(1)").output.strip() == "1"
    finally:
        env.close()


def test_env_timeout_kills_and_reaps():
    env = _env(containment_limits=ContainmentLimits(wall_seconds=0.2))
    assert env.execute("x = 1").error is None
    pid = env._contained_lane._process.pid
    r = env.execute("while True: pass")
    assert r.error and "timed out" in r.error
    time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert env._contained_lane is None
    env.close()


def test_env_output_cap_and_lease_restore():
    env = _env(
        containment_limits=ContainmentLimits(max_output_chars=50),
        containment_lease=lambda: True,
    )
    try:
        r = env.execute("print('z' * 1000)")
        assert "truncated" in r.output and len(r.output) < 120
        env.restore_contained_state({"k": 5})
        assert env.execute("print(k)").output.strip() == "5"
    finally:
        env.close()
    denied = _env()
    try:
        with pytest.raises(PermissionError):
            denied.restore_contained_state({"k": 1})
    finally:
        denied.close()


def test_env_default_is_inline(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_CONTAINED_LANE", raising=False)
    env = REPLEnvironment(context="ctx")
    assert env._use_contained_lane is False
    assert env.execute("print(1+1)").output.strip() == "2"
    assert env._contained_lane is None
    monkeypatch.setenv("ORCHESTRATOR_REPL_CONTAINED_LANE", "yes")
    assert REPLEnvironment(context="c")._use_contained_lane is True
