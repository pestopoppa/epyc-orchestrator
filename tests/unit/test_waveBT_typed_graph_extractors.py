"""Typed json_schema extraction for scratchpad + compaction index."""
import asyncio
import json

from src.graph import compaction, session_log as sl


class _Prim:
    def __init__(self, reply, reject=False):
        self.reply, self.reject, self.kw = reply, reject, []

    def llm_call(self, prompt, **kw):
        self.kw.append(kw)
        if self.reject and "json_schema" in kw:
            raise TypeError("unexpected kwarg")
        return self.reply




def _run(prim):
    return asyncio.run(sl.summarize_session_with_worker(
        prim, [sl.TurnRecord(turn=1, role="r")], inline=True, extract_scratchpad=True, current_turn=3))


def test_scratchpad_typed():
    cat = sorted(sl.SCRATCHPAD_CATEGORIES)[0]
    reply = json.dumps({"summary": "sum", "insights": [{"category": cat, "insight": "i"}]})
    p = _Prim(reply)
    summary, entries = _run(p)
    assert p.kw[0]["json_schema"] is sl.SCRATCHPAD_EXTRACTION_SCHEMA
    assert "sum" in summary and entries[0].category == cat and entries[0].turn == 3


def test_scratchpad_fallback_on_reject_and_legacy():
    cat = sorted(sl.SCRATCHPAD_CATEGORIES)[0]
    legacy = f"plain\nINSIGHT|{cat}|hello"
    p = _Prim(legacy, reject=True)
    _, entries = _run(p)
    assert entries and "json_schema" not in p.kw[-1]
    _, entries = _run(_Prim(legacy))
    assert entries[0].insight == "hello"


def test_scratchpad_optout(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_TYPED_GRAPH_EXTRACTORS", "0")
    p = _Prim("x")
    _run(p)
    assert "json_schema" not in p.kw[0]


def test_index_render(monkeypatch):
    assert compaction._render_typed_index('{"index": ["a", "b"]}') == "- a\n- b"
    assert compaction._render_typed_index("- plain") == "- plain"
    assert compaction.COMPACTION_INDEX_SCHEMA["additionalProperties"] is False
    monkeypatch.setenv("ORCHESTRATOR_TYPED_GRAPH_EXTRACTORS", "0")
    assert not compaction._typed_index_enabled()
