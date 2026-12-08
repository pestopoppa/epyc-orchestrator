"""REPL-EMB-4.2: opt-in hybrid search_sections() on DocumentREPLEnvironment."""

import numpy as np
import pytest

from src.models.document import Section
from src.repl_document import DocumentContext, DocumentREPLEnvironment
from src.repl_environment import context_search as cs


def _repl(**kwargs):
    data = [
        ("Introduction", "General overview of the system."),
        ("Memory", "The allocator reserves pages. Allocator tuning matters."),
        ("Scheduling", "Threads are pinned to cores to reduce latency jitter."),
        ("Allocator Appendix", "allocator"),
    ]
    sections = [
        Section(id=f"s{i}", title=t, content=c, level=1, page_start=i, page_end=i)
        for i, (t, c) in enumerate(data, start=1)
    ]
    ctx = DocumentContext(sections, [], 4, [], "doc.pdf")
    return DocumentREPLEnvironment(context="x", document_context=ctx, **kwargs)


@pytest.fixture(autouse=True)
def _no_pool(monkeypatch):
    monkeypatch.setattr(cs, "pool_dense_embedder", lambda: None)


class _Embedder:
    model_id = "fake"

    def __init__(self, fail=False):
        self.fail = fail

    def embed(self, texts, *, timeout_s, admission_wait_s):
        if self.fail:
            raise RuntimeError("down")
        rows = [[1.0, 0.0] if ("pinned" in t or "affinity" in t) else [0.0, 1.0] for t in texts]
        return cs.DenseResult(np.array(rows), self.model_id)


def test_default_is_unchanged(monkeypatch):
    def boom():
        raise AssertionError("default search must not touch the pool")

    monkeypatch.setattr(cs, "pool_dense_embedder", boom)
    repl = _repl()
    results = repl._search_sections("ALLOCATOR")
    assert results == [
        {"section": 2, "title": "Memory", "matches": 2, "pages": "2-2"},
        {"section": 4, "title": "Allocator Appendix", "matches": 2, "pages": "4-4"},
    ]
    event = repl._exploration_log.events[-1]
    assert event.function == "search_sections"
    assert event.args == {"query": "ALLOCATOR"}
    assert repl._search_sections("pinned latency") == []
    assert len(repl._search_sections("")) == 4


def test_lexical_hybrid_finds_what_substring_misses():
    results = _repl()._search_sections("latency pinned threads", mode="hybrid")
    assert [r["section"] for r in results] == [3]
    assert results[0]["matches"] == 0
    assert results[0]["search_mode"] == "lexical"
    assert results[0]["score"] > 0


def test_idf_ranks_rare_term_first():
    results = _repl()._search_sections("the jitter", mode="hybrid")
    assert results[0]["section"] == 3


def test_instance_flag_and_explicit_override():
    repl = _repl(use_hybrid_search=True)
    assert repl._search_sections("latency pinned")[0]["section"] == 3
    assert repl._search_sections("latency pinned", mode="substring") == []


@pytest.mark.parametrize(
    "retriever",
    [_Embedder(), lambda q, texts: [0.9 if "pinned" in t else 0.1 for t in texts]],
    ids=["embedder", "callable"],
)
def test_rrf_fuses_dense_ranking(retriever):
    results = _repl()._search_sections("affinity allocator", retriever=retriever)
    by_section = {r["section"]: r for r in results}
    assert 3 in by_section  # dense only
    assert by_section[2]["score"] > by_section[3]["score"]  # in both rankings
    assert {r["search_mode"] for r in results} == {"hybrid"}


def test_pool_embedder_used_when_available(monkeypatch):
    monkeypatch.setattr(cs, "pool_dense_embedder", _Embedder)
    results = _repl()._search_sections("affinity", mode="hybrid")
    assert results[0]["section"] == 3
    assert results[0]["search_mode"] == "hybrid"


def _raises(query, texts):
    raise RuntimeError("down")


@pytest.mark.parametrize(
    "retriever",
    [_raises, _Embedder(fail=True), lambda q, t: None, lambda q, t: [1.0]],
    ids=["raises", "embedder_raises", "none", "shape"],
)
def test_fail_open_to_lexical(retriever):
    results = _repl()._search_sections("allocator", retriever=retriever)
    assert {r["section"] for r in results} == {2, 4}
    assert all(r["search_mode"].startswith("lexical_fallback:") for r in results)


def test_empty_zero_hit_and_bad_mode():
    repl = _repl()
    assert repl._search_sections("   ", mode="hybrid") == []
    assert repl._search_sections("zzzqqq", mode="hybrid") == []
    with pytest.raises(ValueError):
        repl._search_sections("a", mode="dense")


def test_top_k():
    repl = _repl()
    assert len(repl._search_sections("allocator", mode="hybrid", top_k=1)) == 1
    assert len(repl._search_sections("allocator", top_k=1)) == 1
    assert repl._search_sections("allocator", mode="hybrid", top_k=0) == []


def test_exploration_log_and_repl_execution():
    repl = _repl()
    repl.execute("r = search_sections('latency pinned', mode='hybrid')")
    event = repl._exploration_log.events[-1]
    assert event.function == "search_sections"
    assert event.args == {"query": "latency pinned", "search_mode": "lexical"}
    assert repl._exploration_calls >= 1
