"""UTM-V4-WIRE-1: answer-time evidence distiller + memory-read wiring."""

from __future__ import annotations

import pytest

from src.features import reset_features
from src.retrieval import evidence_distiller as ed

FLAG = "ORCHESTRATOR_ANSWER_EVIDENCE_DISTILLER"


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    reset_features()
    yield
    reset_features()


def _records(n=120):
    recs = [
        {"source_id": f"t{i}", "text": " ".join(f"fact{i}_{j} about topic alpha." for j in range(30)),
         "pointer": f"mem/t{i}.md"}
        for i in range(n)
    ]
    recs.append({"source_id": "stale1", "text": "The server is on port 80. Updated: port 8080 now.", "pointer": "old.md"})
    recs.append({"source_id": "conf1", "text": "Alice prefers tea. Alice prefers coffee.", "pointer": "turn3.md"})
    return recs


@pytest.mark.parametrize("budget", [1024, 2048])
def test_budget_enforced_and_recoverable(budget):
    recs = _records()
    d = ed.distill(recs, "alpha port alice", budget)
    assert 0 < d.token_count <= budget
    rep = ed.verify_recoverability(d.text, recs)
    assert rep["rate"] == 1.0 and rep["citations"] > 0 and not rep["ungrounded"]
    assert set(d.source_ids) == set(ed.cited_ids(d.text))
    assert all(v["pointer"] for v in d.source_ids.values())


def test_conflicting_stale_both_preserved_with_ids():
    d = ed.distill(_records(3), "alice port", 1024)
    assert "[src:stale1]" in d.text and "[src:conf1]" in d.text


def test_fabricated_ids_rejected_and_stripped():
    recs = _records(2)
    rep = ed.verify_recoverability("x [src:t0] y [src:ghost]", recs)
    assert rep["ungrounded"] == ["ghost"] and rep["rate"] < 1.0
    cleaned = ed.strip_ungrounded("[src:ghost] fake\n[src:t0] real [src:ghost]", recs)
    assert "ghost" not in cleaned and "[src:t0] real" in cleaned


def test_callback_output_is_sanitized_and_budgeted():
    recs = _records(2)
    d = ed.distill(recs, "q", 1024, callback=lambda r, q, b: "[src:ghost] bad\n[src:t0] ok\n" + "\n".join("[src:t1] " + "w " * 20 for _ in range(200)))
    assert "ghost" not in d.text and d.telemetry["mode"] == "callback"
    assert d.token_count <= 1024 and ed.verify_recoverability(d.text, recs)["rate"] == 1.0


def test_callback_failure_falls_back_deterministic():
    def boom(r, q, b):
        raise RuntimeError("down")

    d = ed.distill(_records(2), "alpha", 1024, callback=boom)
    assert d.telemetry["mode"] == "deterministic" and d.text


def _results():
    return [
        {"file": f"wiki/{i}.md", "line_range": (1, 9), "score": 0.9,
         "snippet": " ".join(f"sentence {i} {j} about alpha." for j in range(400))}
        for i in range(6)
    ]


def test_memory_read_flag_off_unchanged():
    res = _results()
    before = [dict(r) for r in res]
    assert ed.distill_retrieval_results(res, "alpha") == before


@pytest.mark.parametrize("budget", [1024, 2048])
def test_memory_read_flag_on_wired(monkeypatch, budget):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("ORCHESTRATOR_ANSWER_EVIDENCE_BUDGET", str(budget))
    reset_features()
    out = ed.distill_retrieval_results(_results(), "alpha")
    assert out and out[0]["evidence_distill"]["token_count"] <= budget
    assert out[0]["evidence_distill"]["recoverability"] == 1.0
    assert all(r["snippet"].startswith(f"[src:{r['source_id']}]") for r in out)


def test_kb_rag_query_calls_hook(monkeypatch, tmp_path):
    """query() routes through the distiller hook (no index -> [] either way)."""
    from src.retrieval import kb_rag

    assert kb_rag.query("alpha", index_dir=tmp_path) == []
    import inspect

    assert "distill_retrieval_results" in inspect.getsource(kb_rag.query)
