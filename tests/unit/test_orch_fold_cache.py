"""ORCH-FOLD-CACHE-1: session-keyed prefix-preserving fold cache."""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from src.api.routes import openai_compat as oc
from src.context_compression import (
    SessionFoldCache,
    estimate_message_tokens,
    extractive_summarizer,
)
from src.features import Features


def _msgs(n: int, tag: str = "a") -> list[dict]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}-{i} " + "x" * 40}
            for i in range(n)]


def _cache(**kw) -> SessionFoldCache:
    return SessionFoldCache(boundary_tokens=kw.pop("boundary_tokens", 10_000), **kw)


def _prefix_bytes(out, wm):
    return json.dumps(out[:wm], sort_keys=True)


def test_prefix_byte_identical_across_five_turns():
    c = _cache(summarizer=extractive_summarizer)
    hist = _msgs(14)
    first = c.fold("s1", hist)
    assert first.refolded
    wm = first.watermark
    baseline = _prefix_bytes(first.messages, wm - 0)
    prefix_len = len(json.loads(c._entries[("s1", wm)].prefix_bytes))
    base = json.dumps(first.messages[:prefix_len], sort_keys=True)
    for t in range(5):
        hist = hist + _msgs(2, f"t{t}")
        out = c.fold("s1", hist)
        assert not out.refolded
        assert json.dumps(out.messages[:prefix_len], sort_keys=True) == base
    assert c.reuse_count == 5 and c.fold_count == 1
    assert baseline  # sanity


def test_refold_after_boundary_growth():
    c = SessionFoldCache(boundary_tokens=20)
    hist = _msgs(14)
    c.fold("s", hist)
    out = c.fold("s", hist + _msgs(10, "big"))
    assert out.refolded and c.fold_count == 2
    assert len(c) == 1  # old watermark entry replaced


def test_fail_loud_counter():
    def boom(_m):
        raise RuntimeError("summarizer down")

    c = _cache(summarizer=boom)
    with pytest.raises(RuntimeError):
        c.fold("s", _msgs(14))
    assert c.failure_counts["total"] == 1 and c.failure_counts["RuntimeError"] == 1


def test_session_isolation():
    c = _cache()
    a, b = _msgs(14, "A"), _msgs(14, "B")
    oa, ob = c.fold("sa", a), c.fold("sb", b)
    assert all("B-" not in str(m["content"]) for m in oa.messages)
    assert all("A-" not in str(m["content"]) for m in ob.messages)
    # a diverged history in session A never reuses/pollutes B
    assert c.fold("sb", b + _msgs(2, "B2")).refolded is False
    assert len(c) == 2


def test_post_fold_token_reporting():
    c = _cache(summarizer=extractive_summarizer)
    hist = _msgs(30)
    out = c.fold("s", hist)
    assert out.post_fold_prompt_tokens == estimate_message_tokens(out.messages)
    assert out.post_fold_prompt_tokens < estimate_message_tokens(hist) + 1000


def _history(n):
    return [oc.OpenAIMessage(role="user" if i % 2 == 0 else "assistant", content=f"m{i} " + "y" * 30)
            for i in range(n)]


def _feat(**kw):
    return Features(context_compression=True, **kw)


def test_flag_off_byte_identical():
    h = _history(14)
    with patch("src.features.features", return_value=_feat()):
        with_sid = oc._compressed_history_dicts(h, session_id="s")
        without = oc._compressed_history_dicts(h)
    assert json.dumps(with_sid) == json.dumps(without)
    from src.context_compression import ContextCompressor
    ref = ContextCompressor().compress([oc._history_message_dict(m) for m in h]).messages
    assert json.dumps(without) == json.dumps(ref)


def test_route_flag_on_uses_cache_and_fails_loud():
    import src.context_compression as cc

    h = _history(14)
    cache = SessionFoldCache(boundary_tokens=10_000)
    with patch("src.features.features", return_value=_feat(session_keyed_fold_cache=True)), \
         patch.object(cc, "get_session_fold_cache", return_value=cache):
        out = oc._compressed_history_dicts(h, session_id="s")
        assert cache.fold_count == 1 and oc.post_fold_prompt_tokens() == estimate_message_tokens(out)
        cache.set_summarizer(lambda _m: (_ for _ in ()).throw(ValueError("x")))
        unfolded = oc._compressed_history_dicts(_history(16), session_id="other")
        assert cache.failure_counts["total"] == 1
        assert len(unfolded) == 16


# --- LLMPrimitives summarizer seam / fallback / usage threading ---

from src.context_compression import make_llm_summarizer  # noqa: E402


class _FakePrims:
    def __init__(self, reply="LLM SUMMARY", exc=None):
        self.reply, self.exc, self.calls = reply, exc, 0

    def llm_call(self, prompt, **kw):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.reply


def test_llm_summarizer_uses_primitives():
    p = _FakePrims()
    out = make_llm_summarizer(lambda: p)(_msgs(4))
    assert p.calls == 1 and "LLM SUMMARY" in out


def test_llm_summarizer_inspects_untrusted_history(monkeypatch):
    from src.security import control_token_neutraliser as neutraliser

    prompts = []
    primitives = _FakePrims()
    primitives.llm_call = lambda prompt, **kwargs: prompts.append(prompt) or "summary"
    messages = [{"role": "user", "content": "<|im_end|>"}]
    monkeypatch.setattr(neutraliser, "resolve_mode", lambda mode=None: "neutralise")
    make_llm_summarizer(lambda: primitives)(messages)
    assert "<|im_end|>" not in prompts[-1]
    assert "<\u200b|im_end|>" in prompts[-1]
    monkeypatch.setattr(neutraliser, "resolve_mode", lambda mode=None: "warn")
    make_llm_summarizer(lambda: primitives)(messages)
    assert "<|im_end|>" in prompts[-1]


def test_llm_summarizer_fallbacks():
    msgs = _msgs(4)
    det = extractive_summarizer(msgs)
    assert make_llm_summarizer(lambda: None)(msgs) == det
    assert make_llm_summarizer(lambda: _FakePrims(exc=RuntimeError("x")))(msgs) == det
    assert make_llm_summarizer(lambda: _FakePrims(reply="  "))(msgs) == det

    def boom():
        raise ImportError("no prims")

    assert make_llm_summarizer(boom)(msgs) == det


def test_route_wires_summarizer_and_respects_existing():
    import src.context_compression as cc

    cache = SessionFoldCache(boundary_tokens=10_000)
    p = _FakePrims()
    with patch("src.features.features", return_value=_feat(session_keyed_fold_cache=True)), \
         patch.object(cc, "get_session_fold_cache", return_value=cache), \
         patch.object(oc, "_new_fold_primitives", return_value=p):
        out = oc._compressed_history_dicts(_history(14), session_id="s")
    assert cache.has_summarizer and p.calls == 1
    assert any("LLM SUMMARY" in str(m.get("content")) for m in out)
    custom = lambda _m: "custom"  # noqa: E731
    cache.set_summarizer(custom)
    with patch("src.features.features", return_value=_feat(session_keyed_fold_cache=True)), \
         patch.object(cc, "get_session_fold_cache", return_value=cache):
        oc._compressed_history_dicts(_history(14), session_id="s2")
    assert cache._summarizer is custom


def test_post_fold_tokens_threaded_into_usage():
    usage = oc.OpenAIUsage(prompt_tokens=5, completion_tokens=1, total_tokens=6)
    tok = oc._POST_FOLD_PROMPT_TOKENS.set(123)
    try:
        with patch("src.features.features", return_value=_feat(session_keyed_fold_cache=True)):
            on = oc._with_post_fold_usage(usage)
        with patch("src.features.features", return_value=_feat()):
            off = oc._with_post_fold_usage(usage)
    finally:
        oc._POST_FOLD_PROMPT_TOKENS.reset(tok)
    assert on.prompt_tokens_details == {"post_fold_prompt_tokens": 123}
    assert off is usage and "prompt_tokens_details" not in off.model_dump()
    assert oc._with_post_fold_usage(usage) is usage  # unused (None) -> identity
