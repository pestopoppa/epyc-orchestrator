"""Bucket A2: live-host assertions for the REPL child lane, tool CPU pin and neutraliser."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.repl_environment import exec_sandbox, tool_pin
from src.repl_environment.environment import REPLEnvironment
from src.repl_environment.types import REPLConfig
from src.security import control_token_neutraliser as ctn

_CAPS = exec_sandbox.capabilities()
needs_kernel = pytest.mark.skipif(
    not (_CAPS["landlock"] and _CAPS["netdeny"]), reason="host cannot enforce Landlock+seccomp"
)


@needs_kernel
def test_child_lane_process_is_confined(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_CHILD_LANE", "1")
    env = REPLEnvironment(context="alpha", config=REPLConfig(timeout_seconds=20))
    try:
        result = env.execute("print(peek(5))")
        assert result.error is None and result.output.strip() == "alpha"
        lane = env._child_lane
        proc = Path("/proc") / str(lane._proc.pid)
        status = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
        assert status["Seccomp"].strip() == "2"
        assert status["NoNewPrivs"].strip() == "1"
        limits = (proc / "limits").read_text().splitlines()
        soft = {line[:25].strip(): line[25:].split()[0] for line in limits[1:]}
        assert soft["Max address space"] == str(lane.cfg.as_mb * 1024 * 1024)
        assert soft["Max core file size"] == "0"
    finally:
        env.close_child_lane()


def _child_affinity(**kwargs) -> set[int]:
    code = "import os; print(*sorted(os.sched_getaffinity(0)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, **kwargs)
    return {int(x) for x in out.stdout.split()}


def test_tool_pin_moves_a_real_child(monkeypatch):
    original = os.sched_getaffinity(0)
    target = min(original)
    monkeypatch.setattr(tool_pin, "tool_pin_enabled", lambda: True)
    monkeypatch.setenv("ORCHESTRATOR_TOOLS_CPU_SET", str(target))
    assert _child_affinity(**tool_pin.popen_kwargs()) == {target}
    assert os.sched_getaffinity(0) == original


def test_tool_pin_outside_the_cpuset_does_not_kill_the_child(monkeypatch):
    monkeypatch.setattr(tool_pin, "tool_pin_enabled", lambda: True)
    monkeypatch.setenv("ORCHESTRATOR_TOOLS_CPU_SET", "100000")
    assert _child_affinity(**tool_pin.popen_kwargs()) == os.sched_getaffinity(0)


def test_tool_pin_overlap_warns_without_raising(monkeypatch):
    monkeypatch.setattr(tool_pin, "tool_pin_enabled", lambda: True)
    monkeypatch.delenv("ORCHESTRATOR_TOOLS_CPU_SET", raising=False)
    numa = {"architect_general": {"instances": [("0-39,48-63,72-95", 80)]}}
    assert tool_pin.check_tool_cpu_overlap(numa) == {"architect_general[0]": [84, 85, 86, 87]}


def test_neutraliser_enabled_defaults_to_warn(monkeypatch):
    monkeypatch.setattr(ctn, "is_enabled", lambda: True)
    monkeypatch.delenv(ctn.ENV_MODE, raising=False)
    result = ctn.neutralise_content("a <|im_start|> b", boundary="user_input")
    assert result.mode == "warn" and result.detected and not result.neutralised
    assert result.text == "a <|im_start|> b"
