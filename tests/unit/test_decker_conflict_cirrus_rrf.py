import numpy as np
import pytest

from src.tools.decker_cirrus_rrf import (
    CirrusPage,
    CirrusThreeIndexRRF,
    benchmark_product_key_lookup,
    detect_parametric_retrieval_conflict,
    plan_masked_relation_queries,
    product_key_top_k,
    run_minddr_multihop_fixture,
)


def test_weighted_rrf_collapses_passages_and_uses_one_based_ranks():
    pages = [
        CirrusPage("a", "Orchid", ("Orchid", "Orchid"), "Orchid taxonomy"),
        CirrusPage("b", "Taxonomy", ("Orchid taxonomy",), "Orchid taxonomy"),
    ]
    searcher = CirrusThreeIndexRRF(reversed(pages))
    query = "orchid"
    assert [hit.page_id for hit in searcher.search_index(query, "passage")] == ["a", "b"]
    results = searcher.search(query)
    assert [hit.page_id for hit in results] == ["a", "b"]
    assert results[0].score == pytest.approx((0.75 + 0.75 + 1.0) / 6)
    assert results[1].score == pytest.approx((0.75 + 1.0) / 7)
    assert searcher.search("unmatched") == []
    assert searcher.search(query, limit=0) == []


def test_minddr_fixture_improves_recall_and_mrr_at_one():
    metrics = run_minddr_multihop_fixture()
    assert metrics["rrf"]["recall"] > metrics["passage"]["recall"]
    assert metrics["rrf"]["mrr"] > metrics["passage"]["mrr"]
    assert metrics["rrf"] == {"recall": 1.0, "mrr": 1.0}
    assert run_minddr_multihop_fixture(limit=5)["passage"]["recall"] == 1.0


def test_masked_relation_plan_binds_prior_entity_and_retains_types():
    first, second = plan_masked_relation_queries(
        "Hamlet", [("author", "person"), ("birthplace", "town")]
    )
    assert first.retrieval_query() == "Hamlet author"
    assert first.object_type == "person"
    assert second.subject == first.object_slot == "[MASK_1]"
    assert second.object_slot == "[MASK_2]"
    assert second.object_type == "town"
    assert second.retrieval_query({first.object_slot: "William Shakespeare"}) == (
        "William Shakespeare birthplace"
    )
    with pytest.raises(KeyError):
        second.retrieval_query()


@pytest.mark.parametrize(
    ("parametric", "retrieved", "scores", "expected"),
    [
        (" New York ", "new  york", [0.95, 0.6], "inject"),
        ("Paris", "London", [0.6, 0.95], "flag_conflict"),
        ("Paris", "London", [0.95, 0.93], "abstain"),
        ("Paris", "London", [0.72, 0.2], "abstain"),
        ("Paris", "London", [0.95], "abstain"),
        (None, "London", [0.95, 0.6], "inject"),
    ],
)
def test_conflict_detector(parametric, retrieved, scores, expected):
    assert (
        detect_parametric_retrieval_conflict(
            parametric, retrieved, scores, min_top_score=0.8, min_margin=0.15
        )
        == expected
    )


@pytest.mark.parametrize("top_k", [1, 3, 10, 25])
def test_product_key_top_k_matches_brute_force(top_k):
    left = np.array([3, -1, 3, 8, 6])
    right = np.array([0, 7, 7, 2, -3])
    grid = (left[:, None] + right).ravel()
    expected = np.argsort(-grid, kind="stable")[:top_k]
    ids, scores = product_key_top_k(left, right, top_k)
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(scores, grid[expected])


def test_product_key_benchmark_reports_latency_and_effective_gbps():
    result = benchmark_product_key_lookup(sub_keys=8, top_k=3, repeats=3)
    assert result.keys() == {"n_keys", "top_k", "repeats", "latency_ms", "effective_bandwidth_gbps"}
    assert result["n_keys"] == 64
    assert result["top_k"] == result["repeats"] == 3
    assert result["latency_ms"] > 0
    assert result["effective_bandwidth_gbps"] == pytest.approx(
        2 * 8 * 8 / (result["latency_ms"] * 1e6)
    )
