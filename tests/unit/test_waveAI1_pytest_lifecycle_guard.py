"""Lifecycle guards must refuse before reaching any live host operation."""

from argparse import Namespace
from unittest.mock import Mock

import pytest

from scripts.autopilot import config_applicator as ca
from scripts.server import orchestrator_stack as stack
from scripts.server import stack_commands


def test_reload_api_refuses_before_subprocess(monkeypatch):
    run = Mock(side_effect=AssertionError("must not execute"))
    monkeypatch.setattr(ca.subprocess, "run", run)
    monkeypatch.setattr(ca, "_ORIGINAL_SUBPROCESS_RUN", run)
    with pytest.raises(RuntimeError, match="refusing to run orchestrator_stack reload from pytest"):
        ca._reload_api_via_stack(None, "http://unused")
    run.assert_not_called()


@pytest.mark.parametrize("command", ["cmd_reload", "cmd_stop"])
def test_stack_refuses_before_dispatch(monkeypatch, command):
    dispatch = Mock(side_effect=AssertionError("must not dispatch"))
    monkeypatch.setattr(stack_commands, command, dispatch)
    with pytest.raises(RuntimeError, match="refusing to stop/reload"):
        getattr(stack, command)(Namespace(components=["orchestrator"]))
    dispatch.assert_not_called()


@pytest.mark.parametrize("target", ["kill", "Popen", "kill_process"])
def test_explicit_lifecycle_mock_allows_dispatch(monkeypatch, target):
    if target == "kill":
        monkeypatch.setattr(stack.os, target, Mock())
    elif target == "Popen":
        monkeypatch.setattr(stack.subprocess, target, Mock())
    else:
        monkeypatch.setattr(stack, target, Mock())
    dispatch = Mock(return_value=0)
    monkeypatch.setattr(stack_commands, "cmd_reload", dispatch)
    args = Namespace(components=["orchestrator"])
    assert stack.cmd_reload(args) == 0
    dispatch.assert_called_once_with(args)


def test_mocked_run_allows_api_reload(monkeypatch):
    run = Mock()
    monkeypatch.setattr(ca.subprocess, "run", run)
    monkeypatch.setattr(ca, "_stack_reload_python", lambda: "python")
    monkeypatch.setattr(ca.time, "sleep", lambda _: None)
    monkeypatch.setattr(ca, "health_check", lambda _: True)
    assert ca._reload_api_via_stack(None, "http://unused")["status"] == "ok"
    run.assert_called_once()


def test_restart_api_refuses_unmocked_signal():
    with pytest.raises(RuntimeError, match="refusing to signal"):
        ca.restart_api()


def test_role_reload_refuses_unmocked_subprocess():
    with pytest.raises(RuntimeError, match="refusing to run orchestrator_stack reload"):
        ca._reload_role_via_stack(role="frontdoor", env_overrides=None, env_unset=[])


def test_kill_refuses_before_process_tree(monkeypatch):
    kill_tree = Mock(side_effect=AssertionError("must not kill"))
    monkeypatch.setattr(stack._stack_processes, "kill_process_tree", kill_tree)
    with pytest.raises(RuntimeError, match="refusing to kill"):
        stack.kill_process(999999)
    kill_tree.assert_not_called()


def test_reload_api_refuses_original_subprocess_run():
    with pytest.raises(RuntimeError, match="refusing to run orchestrator_stack reload from pytest"):
        ca._reload_api_via_stack(None, "http://unused")


def test_mocked_kill_allows_process_tree_path(monkeypatch):
    kill_tree = Mock(return_value=True)
    monkeypatch.setattr(stack.os, "kill", Mock())
    monkeypatch.setattr(stack._stack_processes, "kill_process_tree", kill_tree)
    assert stack.kill_process(999999)
    kill_tree.assert_called_once_with(999999, timeout=5)


def test_mocked_popen_cannot_bypass_real_kill_guard(monkeypatch):
    monkeypatch.setattr(stack.subprocess, "Popen", Mock())
    with pytest.raises(RuntimeError, match="refusing to kill"):
        stack.kill_process(999999)
