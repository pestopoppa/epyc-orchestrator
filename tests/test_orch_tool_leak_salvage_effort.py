"""ORCH-TOOL-LEAK-SALVAGE-AND-EFFORT-ROUTE-1."""

from __future__ import annotations

import types

import pytest

from src.backends import repl_thinking_budget as rtb
from src.backends import tool_leak_salvage as tls
from src.backends.llama_server import LlamaServerBackend
from src.backends.tool_parse_retry import ToolCallParseFailed
from src.model_server import InferenceRequest, InferenceResult

TOOLS = [{"type": "function", "function": {"name": "read_file"}}]
LEAK = "<function=read_file><parameter=path>/a.py</parameter></function>"


def res(output="", calls=None, reasoning=None, reason="stop"):
    return InferenceResult(
        role="r", output=output, tokens_generated=1, generation_speed=1.0, elapsed_time=0.1,
        success=True, tool_calls=calls or [], reasoning_content=reasoning, completion_reason=reason,
    )


def req(choice="required"):
    return InferenceRequest(role="r", prompt="p", chat_payload={"messages": [], "tools": TOOLS, "tool_choice": choice})


def run(attempts, request=None):
    seq = list(attempts)
    calls = []

    def attempt(r):
        calls.append(r)
        return seq.pop(0)

    cfg = types.SimpleNamespace(name="r")
    try:
        return LlamaServerBackend._with_tool_parse_retry(None, cfg, request or req(), attempt), calls
    except ToolCallParseFailed as e:
        return e, calls


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (tls.ENV_ENABLE, tls.ENV_MAX_RETRIES, rtb.ENV_NON_DS41F_EFFORT):
        monkeypatch.delenv(k, raising=False)
    tls.reset_counters()


def test_classify_leaked_xml_clean_and_malformed():
    f = tls.classify(LEAK, [], allowed_tools={"read_file"})
    assert f.kind == tls.LEAKED_XML and f.salvageable
    assert f.salvage[0]["function"]["name"] == "read_file"
    bad = tls.classify("<function=read_file><parameter=path>x", [], allowed_tools={"read_file"})
    assert bad.kind == tls.LEAKED_XML and not bad.salvageable
    unknown = tls.classify(LEAK, [], allowed_tools={"other"})
    assert not unknown.salvageable


def test_classify_think_buried():
    f = tls.classify(f"<think>{LEAK}</think>", [])
    assert f.kind == tls.THINK_BURIED and f.salvageable
    f2 = tls.classify("", [], reasoning=LEAK)
    assert f2.kind == tls.THINK_BURIED
    assert tls.classify(f"<think>{LEAK}</think>ok", []) is None


def test_classify_silent_stop():
    assert tls.classify("", [], is_tool_required=True).kind == tls.SILENT_STOP
    assert tls.classify("sorry", [], is_tool_required=True).detail == "prose_only"
    assert tls.classify("sorry", [], is_tool_required=False) is None
    assert tls.classify("", [], is_tool_required=True, finish_reason="length") is None
    assert tls.classify("", [{"id": "1"}], is_tool_required=True) is None


def test_default_off_single_attempt_untouched():
    out, calls = run([res(LEAK)])
    assert out.tool_calls == [] and len(calls) == 1


def test_clean_salvage_zero_roundtrip(monkeypatch):
    monkeypatch.setenv(tls.ENV_ENABLE, "1")
    out, calls = run([res(LEAK)])
    assert len(calls) == 1 and out.tool_calls[0]["function"]["name"] == "read_file"
    assert out.output == ""
    assert tls.counters()["leaked_xml_tool_call.salvaged"] == 1


def test_silent_stop_retries_then_ok(monkeypatch):
    monkeypatch.setenv(tls.ENV_ENABLE, "1")
    good = res(calls=[{"id": "1", "function": {"name": "read_file", "arguments": "{}"}}])
    out, calls = run([res(""), good])
    assert out is good and len(calls) == 2
    assert calls[1].chat_payload["messages"][-1]["content"] == tls.CORRECTION
    assert tls.counters()["silent_stop_tool_required.retried_ok"] == 1


def test_retry_exhaustion_bounded(monkeypatch):
    monkeypatch.setenv(tls.ENV_ENABLE, "1")
    out, calls = run([res(""), res("")])
    assert isinstance(out, ToolCallParseFailed) and len(calls) == 2
    assert tls.counters()["silent_stop_tool_required.exhausted"] == 1
    monkeypatch.setenv(tls.ENV_MAX_RETRIES, "3")
    out, calls = run([res("")] * 4)
    assert isinstance(out, ToolCallParseFailed) and len(calls) == 4
    monkeypatch.setenv(tls.ENV_MAX_RETRIES, "99")
    assert tls.max_retries() == tls.MAX_RETRIES_CAP


def test_prose_ok_when_not_required(monkeypatch):
    monkeypatch.setenv(tls.ENV_ENABLE, "1")
    out, calls = run([res("done")], req("auto"))
    assert out.output == "done" and len(calls) == 1


def _payload(last="tool"):
    return {"tools": TOOLS, "messages": [{"role": "user", "content": "x"}, {"role": last, "content": "y"}]}


def test_effort_default_off():
    p = _payload()
    rtb.apply_thinking_controls(p, "coder_escalation")
    assert "reasoning_effort" not in p.get("chat_template_kwargs", {})


@pytest.mark.parametrize("val,expect", [("medium", "medium"), ("low", "low")])
def test_effort_routes_routine_turn(monkeypatch, val, expect):
    monkeypatch.setenv(rtb.ENV_NON_DS41F_EFFORT, val)
    p = _payload()
    rtb.apply_thinking_controls(p, "coder_escalation")
    assert p["chat_template_kwargs"]["reasoning_effort"] == expect


def test_effort_keeps_complex_turns_high(monkeypatch):
    monkeypatch.setenv(rtb.ENV_NON_DS41F_EFFORT, "low")
    for payload, role in [(_payload("user"), "worker_general"), (_payload(), "architect_general"),
                          (_payload(), next(iter(rtb.DS41F_ROLES)))]:
        assert rtb.routine_tool_effort(payload, role) is None
    monkeypatch.setenv(rtb.ENV_NON_DS41F_EFFORT, "bogus")
    assert rtb.routine_tool_effort(_payload(), "coder_escalation") is None


def _trace():
    def t(tok_h, tok_m, tok_l, ok_l=True, **kw):
        a = {"p": 1}
        return tls.TraceTurn("f", a, {
            "high": {"thinking_tokens": tok_h, "tool": "f", "args": a, "stopharm": 0.1},
            "medium": {"thinking_tokens": tok_m, "tool": "f", "args": a, "stopharm": 0.1},
            "low": {"thinking_tokens": tok_l, "tool": "f" if ok_l else "g", "args": a, "stopharm": 0.2},
        }, **kw)
    return [t(1000, 400, 100, first_turn=True), t(800, 300, 50), t(900, 350, 60, ok_l=False)]


def test_trace_replay_metrics():
    s = tls.replay_traces(_trace())
    assert s["high"]["thinking_tokens"] == 2700 and s["high"]["accuracy"] == 1.0
    assert s["medium"]["token_savings_vs_high"] == pytest.approx(1 - 1050 / 2700)
    assert s["low"]["accuracy"] == pytest.approx(2 / 3)
    assert s["low"]["stopharm_pairs"][0] == (0, 0.1, 0.2)
    p = tls.replay_traces(_trace(), policy=True)
    # first turn stays high under the policy
    assert p["low"]["thinking_tokens"] == 1000 + 50 + 60
    assert p["low"]["accuracy_delta_vs_high"] == pytest.approx(-1 / 3)
