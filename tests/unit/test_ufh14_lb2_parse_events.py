"""UFH14-LB2: repl_final / tool-turn parse events carry the real stop signal.

The graph's model call crosses an ``asyncio.to_thread`` hop that discards
``serving_calls.last_call()``; ``_call_llm_capturing_meta`` now re-publishes the call's
``completion_reason`` / tokens / budget in the parent context so the next
``parse_with_repair(site="repl_final")`` is not classified ``unknown_stop``.
"""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from src.backends import serving_calls as sc
from src.graph import helpers
from src.structured_output import parse_events as pe
from src.structured_output import repair as rp

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


@pytest.fixture
def events(monkeypatch, tmp_path):
    path = tmp_path / "parse_events" / "parse_events.jsonl"
    monkeypatch.setenv(sc.LOG_ENV, str(tmp_path / "serving_calls" / "serving_calls.jsonl"))
    monkeypatch.setenv(pe.LOG_ENV, str(path))
    monkeypatch.setenv("ORCHESTRATOR_PATHS_LOG_DIR", str(tmp_path))
    sc._LAST_CALL.set(None)
    pe._NOTED.set(None)
    rp.reset_counts_for_tests()
    yield path
    pe._NOTED.set(None)


def _rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


class _Prims:
    def __init__(self, meta):
        self._meta = meta

    def get_last_inference_meta(self):
        return dict(self._meta)

    def llm_call(self, *a, **k):
        return "{not json"


def _call(meta, **kw):
    prims = _Prims(meta)
    return asyncio.run(helpers._call_llm_capturing_meta(prims.llm_call, prims, "p", **kw))


def _final_parse():
    return rp.parse_with_repair(
        "{not json", schema=SCHEMA, complete=lambda m, s: "still bad", site="repl_final"
    )


def test_repl_final_records_real_finish_reason(events):
    # Run in one context: the publish happens in the parent after the await.
    async def go():
        prims = _Prims({"completion_reason": "length", "tokens": 512})
        await helpers._call_llm_capturing_meta(prims.llm_call, prims, "p", n_tokens=512)
        _final_parse()

    asyncio.run(go())
    row = [r for r in _rows(events) if r["site"] == "repl_final"][-1]
    assert row["finish_reason"] == "length"
    assert row["n_tokens"] == 512
    assert row["max_tokens"] == 512
    assert row["generation_site"] == "graph.repl_turn"
    assert row["finish_reason_source"] == "noted_generation"
    assert row["truncated_by_length"] is True
    cls = pe.classify(_rows(events))["structured_output:repl_final"]
    assert "unknown_stop" not in cls
    assert cls["length_truncated"] == 1


def test_repl_final_stop_is_malformed_not_unknown(events):
    async def go():
        prims = _Prims({"completion_reason": "stop", "tokens": 9, "max_tokens": 4096})
        await helpers._call_llm_capturing_meta(prims.llm_call, prims, "p")
        _final_parse()

    asyncio.run(go())
    cls = pe.classify(_rows(events))["structured_output:repl_final"]
    assert cls.get("malformed") == 1 and "unknown_stop" not in cls


def test_without_publish_still_unknown_stop(events):
    _final_parse()
    cls = pe.classify(_rows(events))["structured_output:repl_final"]
    assert cls.get("unknown_stop") == 1


def test_missing_completion_reason_publishes_nothing(events):
    async def go():
        prims = _Prims({"tokens": 3})
        await helpers._call_llm_capturing_meta(prims.llm_call, prims, "p")
        return pe._NOTED.get()

    assert asyncio.run(go()) is None


def test_explicit_generation_context_wins_over_noted(events):
    pe.note_generation(finish_reason="length", n_tokens=1, max_tokens=2)
    with pe.generation_context(finish_reason="stop", n_tokens=5, max_tokens=9, call_site="x"):
        _final_parse()
    row = _rows(events)[-1]
    assert row["finish_reason"] == "stop" and row["finish_reason_source"] == "explicit"


def test_publish_never_raises(events):
    helpers._publish_generation_stop(types.SimpleNamespace(), {})
    helpers._publish_generation_stop({"completion_reason": "stop", "tokens": "x"}, {})
