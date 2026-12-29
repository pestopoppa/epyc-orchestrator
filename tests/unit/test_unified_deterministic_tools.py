"""Unified deterministic tools: ToolRegistry registration, hint, role loop, direct_stage seam."""

import importlib
from types import SimpleNamespace

import pytest

from src.api.routes import worker_fast_symbolic as wfs
from src.api.routes.chat_pipeline import direct_stage
from src.tool_registry import ToolRegistry
from src.tools import register_all_tools
from src.tools.worker_fast_tools import (
    build_deterministic_tool_prompt_hint,
    register_deterministic_tools,
)

NAMES = {
    "math_eval", "symbolic_solve", "symbolic_transform", "python_math",
    "text_stats_regex", "datetime_calc", "json_query",
}
ROLES = ("frontdoor", "coder_escalation", "architect_general", "architect_critic", "worker_fast")


@pytest.fixture
def reg():
    r = ToolRegistry()
    register_all_tools(r)
    return r


def test_registered_read_only_all_roles(reg):
    for n in NAMES:
        t = reg._tools[n]
        assert t.destructive is False
        assert t.side_effects == ["read_only"]
        for role in ROLES:
            assert reg.can_use_tool(role, n), (role, n)
    assert register_deterministic_tools(reg) == 0  # idempotent


def test_real_sandboxed_invoke(reg):
    out = reg.invoke("text_stats_regex", "frontdoor", text="banana", char="a")
    assert "3" in str(out)


def test_hint_empty_and_matching():
    assert build_deterministic_tool_prompt_hint("Tell me about your day") == ""
    h = build_deterministic_tool_prompt_hint("Solve the equation 2*x + 3 = 11 for x")
    assert "symbolic_solve" in h and "datetime_calc" not in h
    d = build_deterministic_tool_prompt_hint("What weekday is 2024-03-01? how many days between 2024-01-01 and 2024-03-01")
    assert "datetime_calc" in d and "math_eval" not in d
    t = build_deterministic_tool_prompt_hint("How many words are in this text?")
    assert "text_stats_regex" in t
    j = build_deterministic_tool_prompt_hint("Count items", '{"a": 1} json')
    assert "json_query" in j


def test_feature_flag(monkeypatch):
    import src.features as f

    monkeypatch.delenv("ORCHESTRATOR_FEATURE_DIRECT_DETERMINISTIC_TOOLS", raising=False)
    assert f.features().direct_deterministic_tools is False
    monkeypatch.setenv("ORCHESTRATOR_FEATURE_DIRECT_DETERMINISTIC_TOOLS", "1")
    importlib.reload(f)
    try:
        assert f.features().direct_deterministic_tools is True
    finally:
        monkeypatch.delenv("ORCHESTRATOR_FEATURE_DIRECT_DETERMINISTIC_TOOLS", raising=False)
        importlib.reload(f)


class Prim:
    def __init__(self, responses, urls=None):
        self.responses, self.calls = list(responses), []
        if urls is not None:
            self.server_urls = urls

    def chat_completion_call(self, messages, **kw):
        self.calls.append(kw)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def get_last_inference_meta(self):
        return {"completion_reason": "stop"}


REQ = SimpleNamespace(prompt="Count the letter a in banana: how many a are in banana?", context="")
TC = {"tool_calls": [{"id": "1", "function": {"name": "text_stats_regex", "arguments": '{"text": "banana", "char": "a"}'}}]}


@pytest.mark.parametrize("role", ["frontdoor", "coder_escalation"])
def test_role_loop_success(role, monkeypatch):
    monkeypatch.setattr(wfs, "verify_dm_fast_worker_draft", lambda *a: (True, ""))
    p = Prim([TC, {"content": "There are 3 a's.", "finish_reason": "stop"}], {role: "http://x"})
    res = wfs.run_role_deterministic_tools(REQ, p, "s", role=role, max_tokens=256)
    assert res and res["role"] == role and res["tool_calls_used"] == 1
    assert all(c["role"] == role for c in p.calls)
    assert all(
        {t["function"]["name"] for t in c["tools"]} <= NAMES for c in p.calls
    )


@pytest.mark.parametrize(
    "responses",
    [
        [RuntimeError("http")],
        [{"tool_calls": [{"function": {"name": "text_stats_regex", "arguments": "{bad"}}]}],
        [{"tool_calls": [{"function": {"name": "nope", "arguments": "{}"}}]}],
        [TC, {"content": "  "}],
        [None],
    ],
)
def test_role_loop_fail_open(responses):
    assert wfs.run_role_deterministic_tools(REQ, Prim(responses), "s", role="frontdoor", max_tokens=64) is None


def test_worker_fast_delegates(monkeypatch):
    seen = {}
    monkeypatch.setattr(wfs, "run_role_deterministic_tools", lambda *a, **k: seen.update(k) or {"ok": 1})
    assert wfs.run_worker_fast_deterministic_tools(REQ, None, "s") == {"ok": 1}
    assert seen["role"] == "worker_fast"


def _seam(monkeypatch, flag, helper_result):
    import src.features as f

    monkeypatch.setattr(f, "features", lambda: SimpleNamespace(direct_deterministic_tools=flag))
    calls = []
    monkeypatch.setattr(
        wfs, "run_role_deterministic_tools",
        lambda *a, **k: calls.append(k) or helper_result,
    )
    routing = SimpleNamespace(routing_strategy="r", uncertainty_gate=None)
    out = direct_stage._try_direct_deterministic_tools(REQ, object(), routing, "frontdoor", 128)
    return out, calls, routing


def test_direct_stage_seam(monkeypatch):
    out, calls, routing = _seam(monkeypatch, True, {"answer": "3", "tool_calls_used": 1})
    assert out == "3" and calls[0]["role"] == "frontdoor"
    assert routing.uncertainty_gate["direct_deterministic_tools"]["accepted"] is True
    out, calls, _ = _seam(monkeypatch, True, None)
    assert out is None and calls
    out, calls, _ = _seam(monkeypatch, False, {"answer": "3"})
    assert out is None and not calls


def test_8083_roles_excluded_from_direct_det_but_keep_registry():
    from src.api.routes.chat_pipeline.direct_stage import _DIRECT_DET_ROLES

    assert "coder_escalation" not in _DIRECT_DET_ROLES
    assert "architect_critic" not in _DIRECT_DET_ROLES
    assert "architect_general" not in _DIRECT_DET_ROLES
    assert {"frontdoor", "worker_general", "worker_math",
            "worker_explore", "worker_coder"} == set(_DIRECT_DET_ROLES)
    # read-only ToolRegistry access is a separate path and still covers :8083 roles
    assert "coder_escalation" in ROLES and "architect_critic" in ROLES
