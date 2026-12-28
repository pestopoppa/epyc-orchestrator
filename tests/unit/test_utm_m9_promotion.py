"""UTM-M9: answer_evidence_distiller promoted to production default ON (test default OFF)."""

from __future__ import annotations

import pytest

from src.features import get_features, reset_features
from src.retrieval import evidence_distiller as ed

FLAG = "ORCHESTRATOR_ANSWER_EVIDENCE_DISTILLER"


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    reset_features()
    yield
    reset_features()


def test_prod_default_on():
    assert get_features(production=True).answer_evidence_distiller is True


def test_test_default_off_hermetic():
    assert get_features().answer_evidence_distiller is False


def test_env_zero_overrides_prod(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    assert get_features(production=True).answer_evidence_distiller is False


def test_live_path_preserves_source_ids(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    reset_features()
    results = [
        {"file": "mem/a.md", "line_range": (1, 3), "snippet": "Alice prefers tea on port 8080."},
        {"file": "mem/b.md", "line_range": (4, 6), "snippet": "Bob uses coffee."},
    ]
    out = ed.distill_retrieval_results(results, "alice tea port", budget=1024)
    assert out
    ids = {r["source_id"] for r in out}
    assert ids <= {"mem/a.md#1-3", "mem/b.md#4-6"}
    for r in out:
        assert r["snippet"].startswith(f"[src:{r['source_id']}]")
    # leak-free: no fabricated citations
    assert not ed.verify_recoverability(
        "\n".join(r["snippet"] for r in out),
        [{"source_id": "mem/a.md#1-3", "text": results[0]["snippet"], "pointer": "mem/a.md"},
         {"source_id": "mem/b.md#4-6", "text": results[1]["snippet"], "pointer": "mem/b.md"}],
    )["ungrounded"]


def test_off_returns_untouched():
    r = [{"file": "x", "snippet": "s"}]
    assert ed.distill_retrieval_results(r, "q") is r
