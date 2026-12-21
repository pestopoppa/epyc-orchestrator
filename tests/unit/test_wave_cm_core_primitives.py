"""Wave CM core worker_fast primitives."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.api.routes import worker_fast_routing as w

NEW = ["worker_fast_repl_batch", "worker_fast_escalation_brief",
       "worker_fast_format_rescue", "worker_fast_tool_compress"]


class P:
    def __init__(self, batch=None, call="x", raises=False):
        self.batch, self.call, self.raises, self.calls = batch, call, raises, []

    def llm_batch(self, prompts, role=None, **kw):
        self.calls.append(("batch", role))
        if self.raises and role == "worker_fast":
            raise RuntimeError("down")
        if callable(self.batch):
            return self.batch(prompts, role)
        return [self.batch if self.batch is not None else "ok"] * len(prompts)

    def llm_call(self, prompt, role=None, **kw):
        self.calls.append(("call", role))
        if self.raises and role == "worker_fast":
            raise RuntimeError("down")
        return self.call


@pytest.fixture
def ready():
    w.reset_worker_fast_health_cache()
    with patch.object(w, "is_fast_worker_feature_ready", return_value=True):
        yield
    w.reset_worker_fast_health_cache()


@pytest.fixture
def off():
    with patch.object(w, "is_fast_worker_feature_ready", return_value=False):
        yield


def test_flags_everywhere():
    from scripts.autopilot.config_applicator import HOT_SWAP_FEATURES
    from src.features import Features

    f = Features()
    for n in NEW:
        assert n in HOT_SWAP_FEATURES
        assert getattr(f, n) is False


def test_launch_cmd_and_manifest():
    from scripts.server import orchestrator_stack as s

    cmd = s._build_worker_fast_command(8102, "m.gguf")
    assert cmd[cmd.index("-np") + 1] == "16"
    assert cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert cmd[cmd.index("-ctv") + 1] == "q8_0"
    assert cmd[cmd.index("-c") + 1] == "131072"


def test_ready_requires_flag_and_health():
    class F:
        worker_fast_repl_batch = True
    with patch("src.features.features", return_value=F()), \
         patch.object(w, "is_worker_fast_healthy", return_value=True):
        assert w.is_fast_worker_feature_ready("worker_fast_repl_batch")
        assert not w.is_fast_worker_feature_ready("worker_fast_routing")
    with patch("src.features.features", return_value=F()), \
         patch.object(w, "is_worker_fast_healthy", return_value=False):
        assert not w.is_fast_worker_feature_ready("worker_fast_repl_batch")
    with patch("src.features.features", side_effect=RuntimeError):
        assert not w.is_fast_worker_feature_ready()


def test_batch_happy_and_fallbacks(ready):
    p = P()
    assert w.llm_batch_with_fast_worker_fallback(p, ["a", "b"]) == ["ok", "ok"]
    assert p.calls == [("batch", "worker_fast")]
    p = P(raises=True)
    with patch.object(w, "mark_worker_fast_unhealthy") as m:
        assert w.llm_batch_with_fast_worker_fallback(p, ["a"]) == ["ok"]
    assert m.called and p.calls[-1] == ("batch", "worker_general")
    p = P(batch=lambda ps, r: ["[ERROR: x]"] * len(ps) if r == "worker_fast" else ["fb"] * len(ps))
    assert w.llm_batch_with_fast_worker_fallback(p, ["a"]) == ["fb"]
    p = P(batch=lambda ps, r: ["a"] if r == "worker_fast" else ["fb", "fb"])
    assert w.llm_batch_with_fast_worker_fallback(p, ["a", "b"]) == ["fb", "fb"]


def test_batch_off(off):
    p = P()
    w.llm_batch_with_fast_worker_fallback(p, ["a"])
    assert p.calls == [("batch", "worker_general")]


def test_rerank(ready):
    chunks = [f"c{i}" for i in range(8)]
    p = P(batch=lambda ps, r: ["YES" if i % 2 == 0 else "no" for i in range(len(ps))])
    assert w.rerank_chunks_with_fast_worker(p, "q", chunks, top_k=3) == ["c0", "c2", "c4"]
    assert w.rerank_chunks_with_fast_worker(P(batch="NO"), "q", chunks, top_k=3) == chunks[:3]
    assert w.rerank_chunks_with_fast_worker(P(batch="[ERROR: x]"), "q", chunks, top_k=2) == chunks[:2]
    assert w.rerank_chunks_with_fast_worker(P(raises=True), "q", chunks, top_k=2) == chunks[:2]
    assert w.rerank_chunks_with_fast_worker(P(), "q", [], top_k=2) == []


def test_rerank_off(off):
    p = P()
    assert w.rerank_chunks_with_fast_worker(p, "q", ["a", "b"], top_k=1) == ["a"]
    assert p.calls == []


def test_best_of_k(ready):
    p = P(batch=" A ", call="fb")
    assert w.best_of_k_mechanical(p, "q") == " A "
    p = P(batch=lambda ps, r: ["a", "a", "a", "b"], call="fb")
    assert w.best_of_k_mechanical(p, "q") == "fb"
    p = P(batch="a", call="fb")
    assert w.best_of_k_mechanical(p, "q", validator=lambda o: False) == "fb"
    assert w.best_of_k_mechanical(P(batch="[ERROR: x]", call="fb"), "q") == "fb"
    assert w.best_of_k_mechanical(P(raises=True, call="fb"), "q") == "fb"


def test_best_of_k_off(off):
    p = P(call="fb")
    assert w.best_of_k_mechanical(p, "q") == "fb"
    assert p.calls == [("call", "frontdoor")]


@pytest.mark.parametrize("fn,args,minc", [
    (w.compress_case_brief_for_escalation, ("q",), 1200),
    (w.rescue_truncated_format, ("q",), 400),
])
def test_text_helpers(ready, fn, args, minc):
    long = "x" * minc
    assert fn(P(call=" out "), *args, long) == "out"
    assert fn(P(call="out"), *args, "x" * (minc - 1)) is None
    assert fn(P(call="[ERROR: x]"), *args, long) is None
    assert fn(P(call="  "), *args, long) is None
    assert fn(P(raises=True), *args, long) is None


def test_text_helpers_off(off):
    assert w.compress_case_brief_for_escalation(P(), "q", "x" * 2000) is None
    assert w.rescue_truncated_format(P(), "q", "x" * 2000) is None
    assert w.semantic_compress_tool_output(P(), "x" * 5000) is None


def test_semantic_compress(ready):
    text = "x" * 4000
    assert w.semantic_compress_tool_output(P(call="short"), text, "ls") == "short"
    assert w.semantic_compress_tool_output(P(call="y" * 4001), text) is None
    assert w.semantic_compress_tool_output(P(call="[ERROR: x]"), text) is None
    assert w.semantic_compress_tool_output(P(call="short"), "x" * 100) is None
    assert w.semantic_compress_tool_output(P(raises=True), text) is None


def test_worker_fast_device_resolves_as_gpu_from_launch_manifest():
    from src.scheduling.device_model import DeviceClass, resolve_role_device

    rd = resolve_role_device("worker_fast")
    assert rd.device_class is DeviceClass.GPU
    assert rd.device == "ROCm0"
    assert rd.source == "launch_manifest"


def test_worker_fast_helpers_bound_oversized_prompts(monkeypatch):
    from types import SimpleNamespace
    from src.api.routes import worker_fast_routing as wfr

    seen: list[str] = []
    monkeypatch.setattr(wfr, "is_fast_worker_feature_ready", lambda _name: True)
    prims = SimpleNamespace(llm_call=lambda prompt, **kw: seen.append(prompt) or "ok")

    wfr.compress_case_brief_for_escalation(prims, "Q" * 30000, "A" * 30000)
    wfr.rescue_truncated_format(prims, "Q" * 30000, "R" * 40000)
    wfr.semantic_compress_tool_output(prims, "T" * 50000, "pytest")
    assert len(seen) == 3
    assert len(seen[0]) < 11000
    assert len(seen[1]) < 15000
    assert len(seen[2]) < 17000
