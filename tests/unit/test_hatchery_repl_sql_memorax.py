import sqlite3

import pytest

from orchestration.repl_memory.hatchery_repl_sql import (
    ProvenanceMemoryRecord, ProvenanceMemoryStore, QueryTimeout,
    ReadOnlyViolation, ThreadsQueryHandle, build_event_db,
    decide_memory3_placement, run_frontier_meme_replay)


@pytest.fixture
def h(tmp_path):
    db = build_event_db(tmp_path / "e.db", [("s", i, "u", f"alpha beta {i}") for i in range(50)])
    hh = ThreadsQueryHandle(db, max_rows=10, timeout_s=0.2)
    yield hh
    hh.close()


@pytest.mark.parametrize("sql", [
    "DELETE FROM events", "INSERT INTO events(text) VALUES ('x')",
    "DROP TABLE events", "ATTACH DATABASE ':memory:' AS x",
    "PRAGMA query_only=OFF", "UPDATE events SET text='z'"])
def test_blocked(h, sql):
    with pytest.raises((ReadOnlyViolation, sqlite3.DatabaseError)):
        h.query(sql)
    assert len(h.query("SELECT id FROM events", ()).rows) == 10


def test_fts_and_row_cap(h):
    r = h.search("alpha", 100)
    assert len(r.rows) == 10
    assert h.query("SELECT * FROM events").truncated


def test_timeout(h):
    with pytest.raises(QueryTimeout):
        h.query("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
                "SELECT count(*) FROM c")


def test_provenance_schema_and_guard():
    assert ProvenanceMemoryRecord.FIELDS == (
        "subject_key", "predicate_key", "value", "timestamp", "source_ids")
    with pytest.raises(ValueError):
        ProvenanceMemoryRecord("a", "b", "c", 1.0, ())
    s = ProvenanceMemoryStore()
    s.add(ProvenanceMemoryRecord("alice", "owns", "billing", 1.0, ("e1",)))
    s.add(ProvenanceMemoryRecord("alice", "owns", "search", 2.0, ("e2",)))
    ok = s.query_with_leakage_guard("Alice", "owns", latest_only=True)
    assert ok.grounded and ok.records[0].value == "search"
    miss = s.query_with_leakage_guard("zeta", "gpu")
    assert miss.records == [] and miss.grounded is False
    assert s.query_with_leakage_guard("alice", "gpu").records == []


def test_memory3_gate():
    assert decide_memory3_placement(0.0, 100, 0.1) == "skip"
    assert decide_memory3_placement(5, 1000, 0.9) == "explicit_external"
    assert decide_memory3_placement(5, 1000, 0.1) == "parametric_internal"
    assert decide_memory3_placement(1, 10, 0.1) == "explicit_external"


def test_meme_replay():
    r = run_frontier_meme_replay()
    assert r["sql_score"] > r["static_score"]
    assert r["sql_leaks"] == 0
    assert r == run_frontier_meme_replay()
