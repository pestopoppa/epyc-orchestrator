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
