"""Tests for MEMRL-RAW-LOG-HYBRID-FTS5-AND-MEME-EVAL-1 (raw_log_hybrid)."""

from __future__ import annotations

import inspect

import pytest

from orchestration.repl_memory import raw_log_hybrid as rlh
from orchestration.repl_memory.raw_log_hybrid import (
    ARMS,
    EvalQuestion,
    RawLogHybridStore,
    RetrievalResult,
    build_store,
    classify,
    frozen_meme_corpus,
    run_local_memory_eval,
)


@pytest.fixture
def store() -> RawLogHybridStore:
    return build_store(frozen_meme_corpus())


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_retrieves_standard_fact(store: RawLogHybridStore, arm: str) -> None:
    res = store.search("Which city does the user live in?", arm=arm)
    assert res.ids and res.ids[0] == "r2"
    assert res.latency_ms >= 0.0


def test_unknown_arm_rejected(store: RawLogHybridStore) -> None:
    with pytest.raises(ValueError):
        store.search("x", arm="nope")


def test_tombstone_deletion_hides_record(store: RawLogHybridStore) -> None:
    assert store.is_tombstoned("r1")
    for arm in ARMS:
        res = store.search("What is the user's favorite color?", arm=arm)
        assert "r1" not in res.ids
        assert res.ids[0] == "r8"
    kinds = {r["record_id"]: r["kind"] for r in store.tombstone_rows()}
    assert kinds["r1"] == "deleted" and kinds["r3"] == "deleted"


def test_transitive_cascade_invalidation() -> None:
    s = RawLogHybridStore()
    s.add("a", "alpha fact")
    s.add("b", "beta derived from alpha", ["a"])
    s.add("c", "gamma derived from beta", ["b"])
    s.add("d", "delta independent")
    assert s.delete("a") == ["a", "b", "c"]
    assert not s.is_tombstoned("d")
    rows = {r["record_id"]: r for r in s.tombstone_rows()}
    assert rows["c"]["kind"] == "cascade" and rows["c"]["cause_id"] == "a"
    assert ("b", "a") in s.dependency_rows()
    # A new record derived from a dead fact is born tombstoned.
    s.add("e", "epsilon derived from gamma", ["c"])
    assert s.is_tombstoned("e")
    for arm in ARMS:
        assert s.search("gamma derived beta", arm=arm).abstained


def test_cascade_queries_abstain(store: RawLogHybridStore) -> None:
    for arm in ARMS:
        res = store.search("When does Rex go to the vet clinic?", arm=arm)
        assert res.abstained, (arm, res.ids)


@pytest.mark.parametrize("arm", ARMS)
def test_absence_detection(store: RawLogHybridStore, arm: str) -> None:
    assert store.search("What is the user's passport number?", arm=arm).abstained


def test_custom_reranker_hook_is_used(store: RawLogHybridStore) -> None:
    calls = []

    def rev(query, cands):
        calls.append(query)
        return [(rid, -i) for i, (rid, _, _) in enumerate(reversed(cands))]

    store.reranker = rev
    store.search("user", arm="hybrid_reranker")
    assert calls == ["user"]


def test_classify_reasons() -> None:
    def r(*ids: str) -> RetrievalResult:
        return RetrievalResult("x", [rlh.Hit(i, "", 1.0) for i in ids], 0.1)

    assert classify(EvalQuestion("q", "q", "deletion", (), ("r1",)), r("r1")) == "stale_deleted"
    assert classify(EvalQuestion("q", "q", "cascade", (), ("r4",)), r("r4")) == "cascade_missed"
    assert classify(EvalQuestion("q", "q", "absence"), r("r9")) == "false_positive_absent"
    assert classify(EvalQuestion("q", "q", "standard", ("r2",)), r("r9", "r2")) == "rank_miss"
    assert classify(EvalQuestion("q", "q", "standard", ("r2",)), r()) == "rank_miss"
    assert classify(EvalQuestion("q", "q", "absence"), r()) == "ok"


def test_local_eval_reports_all_arms_with_tombstones() -> None:
    rep = run_local_memory_eval()
    assert set(rep["arms"]) == set(ARMS)
    assert rep["tombstones"] and rep["dependencies"]
    for arm, m in rep["arms"].items():
        assert m["accuracy"] == 1.0, (arm, m["per_query"])
        assert set(m["accuracy_by_category"]) == {"standard", "deletion", "cascade", "absence"}
        assert len(m["per_query"]) == rep["n_questions"]
        assert all(p["latency_ms"] >= 0.0 for p in m["per_query"])
        assert m["mean_latency_ms"] >= 0.0 and m["p95_latency_ms"] >= 0.0


def test_eval_without_tombstone_enforcement_classifies_failures() -> None:
    stale = build_store(frozen_meme_corpus(), enforce_tombstones=False)
    rep = run_local_memory_eval(store=stale, arms=("bm25", "hybrid"))
    for m in rep["arms"].values():
        fc = m["failure_counts"]
        assert fc["stale_deleted"] >= 1
        assert fc["cascade_missed"] >= 1
        assert m["accuracy"] < 1.0


def test_strategy_store_untouched_by_module() -> None:
    from orchestration.repl_memory import strategy_store

    assert "raw_log_hybrid" not in inspect.getsource(strategy_store)
    assert strategy_store._RRF_K == rlh._RRF_K
