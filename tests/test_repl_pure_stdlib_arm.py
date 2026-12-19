"""HARNESS-REPL-PURE-STDLIB-ARM-1 (Part 1): default-OFF flag, surface filter, codemode_ab arm. No network."""

from __future__ import annotations

import os

from scripts.benchmark.codemode_ab import arms
from src.features import Features, reset_features
from src.repl_environment import tool_surface as ts

CORE = ["FINAL", "FINAL_VAR", "list_tools", "call_tool", "llm_call", "peek"]
TOOLS = [{"name": n} for n in [*sorted(ts.PURE_STDLIB_HIDDEN_WRAPPERS), *CORE, "web_fetch"]]


def _names(x):
    return {t["name"] for t in x}


def test_default_off():
    assert Features().repl_pure_stdlib_arm is False
    assert ts.is_pure_stdlib_arm_enabled() is False


def test_off_is_noop():
    assert ts.filter_pure_stdlib_surface(TOOLS) is TOOLS
    assert ts.filter_pure_stdlib_surface(TOOLS, enabled=False) is TOOLS


def test_on_hides_wrappers_keeps_core():
    out = _names(ts.filter_pure_stdlib_surface(TOOLS, enabled=True))
    assert not out & ts.PURE_STDLIB_HIDDEN_WRAPPERS
    assert set(CORE) <= out and "web_fetch" in out
    assert not ts.PURE_STDLIB_HIDDEN_WRAPPERS & ts.PURE_STDLIB_PRESERVED


def test_env_enables(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_PURE_STDLIB_ARM", "1")
    reset_features()
    try:
        assert ts.is_pure_stdlib_arm_enabled() is True
    finally:
        monkeypatch.delenv("ORCHESTRATOR_REPL_PURE_STDLIB_ARM")
        reset_features()


def test_filter_does_not_touch_registry_or_sandbox():
    before = list(TOOLS)
    ts.filter_pure_stdlib_surface(TOOLS, enabled=True)
    assert TOOLS == before  # visibility only; no unsandboxed mode, permission checks not involved
    assert not hasattr(ts, "UNSANDBOXED")


def test_arm_registered_and_env():
    assert "pure_stdlib" in arms.ARMS and "pure_stdlib" in arms.REPL_ARMS
    assert arms.ARM_ENV["pure_stdlib"] == {"ORCHESTRATOR_REPL_PURE_STDLIB_ARM": "1"}
    assert "ORCHESTRATOR_REPL_PURE_STDLIB_ARM" in arms._ALL_FLAGS


def test_no_leak_to_other_arms():
    k = "ORCHESTRATOR_REPL_PURE_STDLIB_ARM"
    with arms.arm_env("pure_stdlib"):
        assert os.environ[k] == "1"
    assert k not in os.environ
    for a in arms.ARMS:
        if a != "pure_stdlib":
            with arms.arm_env(a):
                assert k not in os.environ



class _Registry:
    def __init__(self, tools):
        self._tools = tools

    def list_tools(self, role=None, context=None):
        return [dict(t) for t in self._tools]


def _host_list_tools(deferred=False):
    from src.repl_environment.context import _ContextMixin

    host = type("Host", (), {})()
    host.tool_registry = _Registry(TOOLS)
    host.role = "frontdoor"
    host.tool_context = None
    return _ContextMixin._list_tools(host, deferred=deferred)


def test_list_tools_off_returns_wrappers(monkeypatch):
    from src.features import features as _f

    monkeypatch.setattr(_f(), "repl_pure_stdlib_arm", False, raising=False)
    names = _names(_host_list_tools())
    assert ts.PURE_STDLIB_HIDDEN_WRAPPERS <= names  # flag off: wrappers visible, unchanged


def test_list_tools_on_hides_wrappers_keeps_core_and_deferred_unfiltered(monkeypatch):
    from src.features import features as _f

    monkeypatch.setattr(_f(), "repl_pure_stdlib_arm", True, raising=False)
    try:
        names = _names(_host_list_tools())
        assert not names & ts.PURE_STDLIB_HIDDEN_WRAPPERS
        assert set(CORE) <= names and "web_fetch" in names
        # deferred=True is never filtered by the arm: full list comes back
        assert _names(_host_list_tools(deferred=True)) == {t["name"] for t in TOOLS}
    finally:
        reset_features()
