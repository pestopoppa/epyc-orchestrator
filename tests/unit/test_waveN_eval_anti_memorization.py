"""Wave N: eval self-match exclusion in episodic routing retrieval + seeding."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from orchestration.repl_memory.episodic_store import MemoryEntry
from orchestration.repl_memory.retriever import RetrievalConfig, TwoPhaseRetriever

ROOT = Path(__file__).parent.parent.parent
QUERY = np.array([1.0, 0.0], dtype=np.float32)


def _mem(mid: str, cos: float, qid: str | None) -> MemoryEntry:
    emb = np.array([cos, float(np.sqrt(max(0.0, 1 - cos * cos)))], dtype=np.float32)
    ctx = {"objective": "x"}
    if qid:
        ctx["question_id"] = qid
    return MemoryEntry(id=mid, embedding=emb, action="frontdoor", action_type="routing",
                       context=ctx, q_value=0.8, update_count=5)


def _run(mems, task_ir):
    store = MagicMock()
    store.retrieve_by_similarity.return_value = mems
    embedder = MagicMock()
    embedder.embed_task_ir.return_value = QUERY
    r = TwoPhaseRetriever(store=store, embedder=embedder,
                          config=RetrievalConfig(min_similarity=0.0, semantic_k=5))
    out = r.retrieve_for_routing(task_ir)
    return store, {x.memory.id for x in out}


EVAL = {"objective": "x", "_eval_question_id": "q1", "_eval_max_self_similarity": 0.995}


def test_exact_question_id_excluded_at_low_cosine():
    _, ids = _run([_mem("self", 0.85, "q1"), _mem("other", 0.88, "q2")], dict(EVAL))
    assert ids == {"other"}


def test_legacy_row_without_qid_excluded_at_high_cosine():
    _, ids = _run([_mem("legacy", 0.999, None), _mem("other", 0.88, "q2")], dict(EVAL))
    assert ids == {"other"}


def test_distinct_neighbor_preserved_and_overfetched():
    store, ids = _run([_mem("n", 0.88, "q2")], dict(EVAL))
    assert ids == {"n"}
    assert store.retrieve_by_similarity.call_args.kwargs["k"] == 5 + 8


def test_non_eval_keeps_exact_match(monkeypatch):
    monkeypatch.delenv("EPYC_EPISODIC_EXCLUDE_EXACT_MATCH", raising=False)
    store, ids = _run([_mem("exact", 1.0, "q1"), _mem("n", 0.88, "q2")], {"objective": "x"})
    assert ids == {"exact", "n"}
    assert store.retrieve_by_similarity.call_args.kwargs["k"] == 5


def test_seed_graded_exclude_question_ids_file(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("seed_v13p1", ROOT / "scripts/memory/seed_v13p1_episodic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "load_prompt_pool", lambda _p: {})
    journal = tmp_path / "j.jsonl"
    qrs = [{"question_id": q, "route": "frontdoor", "suite": "s", "correct": True, "latency_ms": 100}
           for q in ("a", "b", "c")]
    journal.write_text(json.dumps({"trial_id": 2000, "eval_details": {"question_results": qrs}}) + "\n")
    ex = tmp_path / "ex.jsonl"
    ex.write_text('{"id": "a"}\n{"question_id": "b"}\n')
    assert mod.load_exclude_question_ids(ex) == {"a", "b"}
    ns = argparse.Namespace(journal=str(journal), min_trial=1516, pool="", apply=False,
                            exclude_question_ids_file=str(ex))
    assert mod.cmd_seed_graded(ns) == 0
    out = capsys.readouterr().out
    assert '"unique_question_route_pairs": 1' in out
    assert '"excluded_eval_ids": 2' in out
