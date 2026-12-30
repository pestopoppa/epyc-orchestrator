"""Unit tests for the typed delegate_compute architect tool."""

from __future__ import annotations

import json

import pytest

from src.api.routes import chat_delegation_compute as dc
from src.api.routes.chat_delegation_decision import _parse_architect_decision
from src.prompt_builders import review

ARGS = {"target": "worker_fast", "kind": "sympy_verify", "spec": "d/dx x**2 == 2*x", "check": "True"}


def _forms(args):
    return {
        "tag": f"<delegate_compute>{json.dumps(args)}</delegate_compute>",
        "native": "<tool_call>"
        + json.dumps({"name": "delegate_compute", "arguments": args})
        + "</tool_call>",
        "xml": "<tool_call><function=delegate_compute>"
        + "".join(f"<parameter={k}>{v}</parameter>" for k, v in args.items())
        + "</function></tool_call>",
    }


@pytest.mark.parametrize("form", ["tag", "native", "xml"])
def test_all_wire_forms(form):
    call = dc.parse_delegate_compute(_forms(ARGS)[form])
    assert call == dc.DelegateComputeCall("worker_fast", "sympy_verify", ARGS["spec"], "True", "")


@pytest.mark.parametrize(
    "kind,target",
    [
        ("sympy_verify", "worker_fast"),
        ("numeric_check", "worker_fast"),
        ("web_lookup", "frontdoor"),
        ("code_exec", "coder_escalation"),
    ],
)
def test_default_target(kind, target):
    for bad in ({}, {"target": "nope"}):
        a = {"kind": kind, "spec": "x", **bad}
        assert dc.parse_delegate_compute(_forms(a)["tag"]).target == target


def test_rejections():
    f = lambda a: dc.parse_delegate_compute(_forms(a)["tag"])  # noqa: E731
    assert f({**ARGS, "spec": "  "}) is None
    assert f({**ARGS, "spec": "x" * 1201}) is None
    assert f({**ARGS, "check": "x" * 401}) is None
    assert f({**ARGS, "kind": "bogus"}) is None
    assert dc.parse_delegate_compute("") is None
    assert dc.parse_delegate_compute("<delegate_compute>not json</delegate_compute>") is None
    assert dc.parse_delegate_compute('<tool_call>{"name":"other","arguments":{}}</tool_call>') is None


def test_think_ignored_and_last_wins():
    a2 = {**ARGS, "spec": "second"}
    txt = "<think>" + _forms(ARGS)["tag"] + "</think>" + _forms(ARGS)["tag"] + _forms(a2)["tag"]
    assert dc.parse_delegate_compute(txt).spec == "second"


def test_tool_spec_compact_and_covers_targets():
    s = dc.format_delegate_compute_tool_spec()
    assert len(s.split()) < 120
    for t in ("worker_fast", "frontdoor", "coder_escalation"):
        assert t in s


def test_brief_per_kind():
    for kind, word in (("sympy_verify", "sympy"), ("numeric_check", "scipy"), ("web_lookup", "web_search")):
        b = dc.build_compute_specialist_brief(dc.DelegateComputeCall("worker_fast", kind, "S", "C"), task_id="t1")
        assert word in b and "SPEC: S" in b and "CHECK: C" in b and "GOAL:" in b


def test_decision_parser_wires_compute():
    d = _parse_architect_decision(_forms(ARGS)["native"])
    assert d["mode"] == "investigate" and d["delegate_to"] == "worker_fast"
    assert d["compute_kind"] == "sympy_verify"
    d = _parse_architect_decision(_forms({"kind": "web_lookup", "spec": "q"})["xml"], strict=True)
    assert d["delegate_to"] == "frontdoor"


def test_plain_decisions_unchanged():
    assert _parse_architect_decision("D|42")["answer"] == "42"
    assert "compute_kind" not in _parse_architect_decision("I|brief:look|to:coder_escalation")


def test_prompt_flag_gated(monkeypatch):
    base = review.build_architect_investigate_prompt("q?")
    assert "delegate_compute" not in base and "REPL:" in base
    monkeypatch.setattr(review, "_typed_delegate_compute_on", lambda: True)
    on = review.build_architect_investigate_prompt("q?")
    assert "delegate_compute" in on and "worker_fast" in on
    assert "REPL:" not in on and "compute in REPL" not in on
    assert "fenced ```python" not in on and "emit Python first" not in on
    assert "For symbolic/numeric checks use" not in on
    assert "Question: q?" in on
