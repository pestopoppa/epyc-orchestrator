"""Wave BO-1: DelegationCache is bypassed (get and put) for eval-fence requests."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.api.routes import chat_delegation as d
from src.repl_environment import knowledge_fence

OK = "The answer is 42."


def _run(tmp_path, monkeypatch, cached=None):
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_REPORT_DIR", str(tmp_path))
    prim = MagicMock()
    prim._backends = {"t": True}
    prim.total_tokens_generated = 0
    state = MagicMock()
    state.tool_registry = None
    cache = MagicMock()
    cache.make_key.return_value = "k"
    cache.get.return_value = cached
    dec = MagicMock(return_value=("I|brief:investigate|to:coder_escalation", 1, 0))
    spec = MagicMock(return_value=(OK, 1, [], [], False, False, {"verified_clean": True}, []))
    with patch.object(d, "_run_architect_decision", dec), patch.object(
        d, "_run_specialist_loop", spec
    ), patch.object(d, "_compress_report_for_loop", return_value=(OK, None)), patch(
        "src.delegation_cache.get_delegation_cache", return_value=cache
    ):
        _ans, stats = d._architect_delegated_answer(
            question="compute x", context="", primitives=prim, state=state,
            max_loops=3, force_response_on_cap=True,
        )
    return stats, cache, spec


def test_production_hit_returns_cached(tmp_path, monkeypatch):
    knowledge_fence.clear()
    cached = SimpleNamespace(
        report="cached", full_report="cached full", report_handle=None, age_seconds=1.0
    )
    stats, cache, spec = _run(tmp_path, monkeypatch, cached=cached)
    cache.get.assert_called_once()
    spec.assert_not_called()
    assert stats["delegation_cache_hits"] == 1
    assert "delegation_cache_bypassed" not in stats


def test_production_miss_puts(tmp_path, monkeypatch):
    knowledge_fence.clear()
    stats, cache, spec = _run(tmp_path, monkeypatch)
    cache.get.assert_called_once()
    cache.put.assert_called_once()
    spec.assert_called()
    assert "delegation_cache_bypassed" not in stats


@pytest.mark.parametrize("armed", [True, False])
def test_eval_fence_bypasses_get_and_put(tmp_path, monkeypatch, armed):
    cached = SimpleNamespace(
        report="stale", full_report="stale full", report_handle=None, age_seconds=1.0
    )
    knowledge_fence.begin(armed)
    try:
        assert d._delegation_cache_bypassed() is True
        stats, cache, spec = _run(tmp_path, monkeypatch, cached=cached)
    finally:
        knowledge_fence.clear()
    cache.get.assert_not_called()
    cache.put.assert_not_called()
    spec.assert_called()
    assert stats["delegation_cache_bypassed"] is True
    for k in ("delegation_cache_lookups", "delegation_cache_hits", "delegation_cache_misses"):
        assert not stats.get(k)


def test_helper_false_in_production():
    knowledge_fence.clear()
    assert d._delegation_cache_bypassed() is False
