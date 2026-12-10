"""REPL-EMB-LIMIT-RRF-CONTROL-1: LIMIT-small control cell (synthetic dense, no model)."""

import importlib.util
from itertools import combinations
from pathlib import Path

import pytest

from src.trace.navigation import rrf_fuse

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "benchmark" / "repl_emb_limit_control.py"
_SPEC = importlib.util.spec_from_file_location("repl_emb_limit_control", _PATH)
lc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lc)


@pytest.fixture(scope="module")
def receipt():
    return lc.build_receipt()


def test_fixture_covers_every_pair_once_per_slice():
    fx = lc.build_fixture()
    assert len(fx["docs"]) == 46
    for name in ("lexical", "synonym"):
        golds = [tuple(q["gold"]) for q in fx["queries"] if q["slice"] == name]
        assert golds == list(combinations(range(46), 2))


def test_synonym_queries_share_no_token_with_any_document():
    fx = lc.build_fixture()
    doc_tokens = {t for d in fx["docs"] for t in lc.cs.tokenize(d)}
    for q in fx["queries"]:
        if q["slice"] == "synonym":
            assert not doc_tokens & set(lc.cs.tokenize(q["text"]))


def test_bm25_slices(receipt):
    bm25 = receipt["recall"]["bm25"]
    assert bm25["lexical"]["recall@2"] == 1.0
    assert bm25["synonym"]["recall@10"] == 0.0


@pytest.mark.parametrize("dim", [256, 768])
def test_rrf_demotes_exact_lexical_hits(receipt, dim):
    arm = f"rrf_bm25+synthetic@{dim}"
    demo = receipt["rrf_vs_bm25_lexical"][arm]
    assert demo["gold_bm25_hits"] == 2 * 1035
    lost = demo["pushed_out_of_top_k"]["2"]
    assert lost > 0
    assert receipt["recall"][arm]["lexical"]["recall@2"] == pytest.approx(1 - lost / 2070, abs=1e-4)


def test_rrf_k60_can_demote_a_bm25_only_top_hit():
    bm25 = [{"id": "exact"}, {"id": "a"}]
    dense = [{"id": "a"}, {"id": "b"}]
    assert [r["id"] for r in rrf_fuse([bm25, dense], k=lc.cs.RRF_K)][0] == "a"


def test_receipt_labels_embeddings_as_synthetic(receipt):
    assert receipt["rrf_k"] == 60
    assert "NOT EG2" in receipt["embeddings"]
    assert receipt["reranker"] == "not_run"
