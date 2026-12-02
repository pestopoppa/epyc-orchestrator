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
