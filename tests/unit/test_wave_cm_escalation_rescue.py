"""Wave CM Part 3: fast-worker offload, escalation brief, format rescue, semantic compress."""
import asyncio
from types import SimpleNamespace

import pytest

from src.api.routes.chat_delegation_decision import _phase_a_typed_fast_role
from src.api.routes.chat_pipeline.direct_stage import _enrich_escalation_prompt_with_brief
from src.graph import helpers as h
from src.tool_output import compress as c


@pytest.fixture
def fake_wfr(monkeypatch):
    """Install a fake worker_fast_routing attrs; returns mutable config."""
    import src.api.routes.worker_fast_routing as w

    cfg = {"ready": set(), "brief": None, "rescue": None, "sem": None}
    monkeypatch.setattr(w, "is_fast_worker_feature_ready", lambda n: n in cfg["ready"], raising=False)
    monkeypatch.setattr(w, "compress_case_brief_for_escalation", lambda *a, **k: cfg["brief"], raising=False)
    monkeypatch.setattr(w, "rescue_truncated_format", lambda *a, **k: cfg["rescue"], raising=False)
    monkeypatch.setattr(w, "semantic_compress_tool_output", lambda *a, **k: cfg["sem"], raising=False)
    return cfg


def test_phase_a_fast_role(fake_wfr, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_FAST_ROLE", raising=False)
    from src.backends.repl_thinking_budget import DS41F_ROLES

    arch = sorted(DS41F_ROLES)[0]
    assert _phase_a_typed_fast_role(arch) == "frontdoor"
    fake_wfr["ready"].add("worker_fast_routing")
    assert _phase_a_typed_fast_role(arch) == "worker_fast"
    monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_FAST_ROLE", "frontdoor")
    assert _phase_a_typed_fast_role(arch) == "frontdoor"


def test_brief_on_off_failopen(fake_wfr):
    long = "x" * 1500
    assert _enrich_escalation_prompt_with_brief(None, "P", long, "r") == "P"
    fake_wfr["ready"].add("worker_fast_escalation_brief")
    fake_wfr["brief"] = "short brief"
    t = {}
    out = _enrich_escalation_prompt_with_brief(None, "P", long, "r", telemetry=t)
    assert out.startswith("P\n\n[Prior attempt summary") and out.endswith("short brief")
    assert t["escalation_brief_applied"] is True
    assert _enrich_escalation_prompt_with_brief(None, "P", "short", "r") == "P"
    fake_wfr["brief"] = None
    assert _enrich_escalation_prompt_with_brief(None, "P", long, "r") == "P"


def test_semantic_compress(fake_wfr):
    text = "word " * 1200
    base = c.compress_tool_output_with_metadata(text, "")
    assert c.compress_tool_output_semantic(text, "", primitives=object()).text == base.text
    fake_wfr["ready"].add("worker_fast_tool_compress")
    assert c.compress_tool_output_semantic(text, "").text == base.text  # no primitives
    fake_wfr["sem"] = "digest"
    assert c.compress_tool_output_semantic(text, "", primitives=object()).text == "digest"
    fake_wfr["sem"] = None
    assert c.compress_tool_output_semantic(text, "", primitives=object()).text == base.text


def test_format_rescue(fake_wfr):
    calls = []

    async def fake_call(fn, prims, *a, **k):
        calls.append(1)
        return "retried", {}

    h._call_llm_capturing_meta, orig = fake_call, h._call_llm_capturing_meta
    try:
        deps = SimpleNamespace(primitives=SimpleNamespace(llm_call=lambda *a, **k: ""))
        state = SimpleNamespace(aggregate_tokens=0, turns=1)
        raw = "y" * 500
        def run():
            return asyncio.run(h._think_truncation_retry(deps, state, "coder_escalation", "P", {}, raw))

        assert run() == ("retried", {}) and len(calls) == 1  # OFF -> retry
        fake_wfr["ready"].add("worker_fast_format_rescue")
        fake_wfr["rescue"] = "clean"
        assert run() == ("clean", {"worker_fast_format_rescue": True}) and len(calls) == 1
        fake_wfr["rescue"] = None
        assert run() == ("retried", {}) and len(calls) == 2
    finally:
        h._call_llm_capturing_meta = orig


# ---------------------------------------------------------------------------
# End-to-end against the REAL worker_fast_routing helpers
# (only features() and health are patched)
# ---------------------------------------------------------------------------
import dataclasses  # noqa: E402
import json  # noqa: E402
from unittest.mock import Mock  # noqa: E402

import src.api.routes.worker_fast_routing as real_w  # noqa: E402
import src.features as feat_mod  # noqa: E402
from src.api.routes.chat_delegation_decision import emit_typed_phase_a_decision  # noqa: E402


@pytest.fixture
def real(monkeypatch):
    base = feat_mod.features()
    marks = []
    monkeypatch.setattr(
        feat_mod, "features",
        lambda: dataclasses.replace(
            base, worker_fast_routing=True, worker_fast_escalation_brief=True,
            worker_fast_format_rescue=True, worker_fast_tool_compress=True,
        ),
    )
    monkeypatch.setattr(real_w, "is_worker_fast_healthy", lambda *a, **k: True)
    monkeypatch.setattr(real_w, "mark_worker_fast_unhealthy", lambda *a, **k: marks.append(1))
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_FAST_ROLE", raising=False)
    return marks


_GOOD = json.dumps({"action": "direct", "answer": "42", "brief": "", "delegate_to": "", "delegate_mode": ""})


def _phase_a(behaviour):
    from src.backends.repl_thinking_budget import DS41F_ROLES

    arch = sorted(DS41F_ROLES)[0]
    roles = []

    def llm_call(prompt, *, role, **kw):
        roles.append(role)
        r = behaviour.get(role, _GOOD if role == arch else "[ERROR: x]")
        if isinstance(r, Exception):
            raise r
        return r

    prims = SimpleNamespace(
        llm_call=llm_call, server_urls={"worker_fast": "u", "frontdoor": "u", arch: "u"}
    )
    res = emit_typed_phase_a_decision("q", "r", primitives=prims, architect_role=arch)
    return res, roles, arch


def test_phase_a_chain_worker_fast_ok(real):
    res, roles, _ = _phase_a({"worker_fast": _GOOD})
    assert res["answer"] == "42" and roles == ["worker_fast"] and not real


@pytest.mark.parametrize("bad", [RuntimeError("down"), "[ERROR: down]"])
def test_phase_a_chain_falls_to_frontdoor(real, bad):
    res, roles, _ = _phase_a({"worker_fast": bad, "frontdoor": _GOOD})
    assert res["answer"] == "42" and roles == ["worker_fast", "frontdoor"] and real == [1]


def test_phase_a_chain_falls_to_architect(real):
    res, roles, arch = _phase_a({"worker_fast": RuntimeError("down"), "frontdoor": RuntimeError("x")})
    assert res["answer"] == "42" and roles == ["worker_fast", "frontdoor", arch] and real == [1]


def _prims(reply):
    def call(prompt, *, role, **kw):
        assert role == "worker_fast"
        if isinstance(reply, Exception):
            raise reply
        return reply

    return SimpleNamespace(llm_call=Mock(side_effect=call))


def test_brief_real(real):
    long = "x" * 1500
    out = _enrich_escalation_prompt_with_brief(_prims("tried A; failed B"), "P", long, "r")
    assert out.endswith("tried A; failed B") and not real


@pytest.mark.parametrize("reply", [RuntimeError("down"), "[ERROR: down]"])
def test_brief_real_marks_unhealthy(real, reply):
    assert _enrich_escalation_prompt_with_brief(_prims(reply), "P", "x" * 1500, "r") == "P"
    assert real == [1]


def _retry(prims, raw="y" * 500):
    calls = []

    async def fake_call(fn, prims_, *a, **k):
        calls.append(1)
        return "retried", {}

    orig = h._call_llm_capturing_meta
    h._call_llm_capturing_meta = fake_call
    try:
        deps = SimpleNamespace(primitives=prims)
        state = SimpleNamespace(aggregate_tokens=0, turns=1)
        out = asyncio.run(h._think_truncation_retry(deps, state, "coder_escalation", "P", {}, raw))
    finally:
        h._call_llm_capturing_meta = orig
    return out, calls


def test_format_rescue_real(real):
    out, calls = _retry(_prims("FINAL('clean answer')"))
    assert out == ("FINAL('clean answer')", {"worker_fast_format_rescue": True}) and not calls and not real


@pytest.mark.parametrize("reply", [RuntimeError("down"), "[ERROR: down]"])
def test_format_rescue_real_marks_unhealthy_and_retries(real, reply):
    out, calls = _retry(_prims(reply))
    assert out == ("retried", {}) and len(calls) == 1 and real == [1]


def test_semantic_compress_real(real):
    text = "word " * 1200
    base = c.compress_tool_output_with_metadata(text, "")
    res = c.compress_tool_output_semantic(text, "", primitives=_prims("digest"))
    assert res.text == "digest" and res.strategy.endswith("+semantic") and not real
    assert base.text != "digest"


@pytest.mark.parametrize("reply", [RuntimeError("down"), "[ERROR: down]"])
def test_semantic_compress_real_marks_unhealthy(real, reply):
    text = "word " * 1200
    base = c.compress_tool_output_with_metadata(text, "")
    assert c.compress_tool_output_semantic(text, "", primitives=_prims(reply)).text == base.text
    assert real == [1]
