from collections import Counter

import pytest

from src.typed_decisions.routing_replay import evaluate_route_matrix


def test_fit_selection_never_uses_test_labels():
    fit = {"f": {"a": (1, 2), "b": (0, 1)}}
    test = {"t": {"a": (0, 2), "b": (1, 1)}}
    result = evaluate_route_matrix(fit, test, {"t": "b"}, shuffles=3)
    assert result["best_single"]["arm"] == "a"
    assert result["best_single"]["test"] == {"quality": 0, "cost": 2}
    assert evaluate_route_matrix(fit, test, {"t": "b"}, cost_weight=2)["best_single"]["arm"] == "b"


def test_shuffle_preserves_counts_and_is_seeded():
    fit = {"f": {"a": (1, 1), "b": (0, 2)}}
    test = {str(i): {"a": (i % 2, 1), "b": (1 - i % 2, 2)} for i in range(10)}
    assignments = {str(i): "a" if i < 3 else "b" for i in range(10)}
    result = evaluate_route_matrix(fit, test, assignments, seed=41, shuffles=50)
    assert result == evaluate_route_matrix(fit, test, assignments, seed=41, shuffles=50)
    assert result["shuffle"]["shares_preserved"]
    for replicate in result["shuffle"]["replicates"]:
        assert Counter(replicate["assignments"].values()) == Counter(assignments.values())
    assert result != evaluate_route_matrix(fit, test, assignments, seed=42, shuffles=50)


def test_query_dependent_router_and_blind_mix():
    fit = {"f": {"a": (1, 2), "b": (0, 2)}}
    test = {str(i): {"a": (int(i % 2 == 0), 2), "b": (int(i % 2 == 1), 2)} for i in range(100)}
    skilled = {str(i): "a" if i % 2 == 0 else "b" for i in range(100)}
    result = evaluate_route_matrix(fit, test, skilled, seed=7, shuffles=500)
    assert result["dominates_both"]
    assert result["comparisons"]["shuffle"]["quality_delta"] > 0.4
    assert "router" in result["frontier"]
    blind = {str(i): "a" if i < 50 else "b" for i in range(100)}
    result = evaluate_route_matrix(fit, test, blind, seed=7, shuffles=500)
    assert result["comparisons"]["shuffle"]["quality_delta"] == pytest.approx(0, abs=0.02)
    assert not result["dominates_both"]


def test_rejects_leakage_and_incomplete_counterfactuals():
    matrix = {"x": {"a": (1, 1), "b": (0, 1)}}
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_route_matrix(matrix, matrix, {"x": "a"})
    with pytest.raises(ValueError, match="same arms"):
        evaluate_route_matrix(matrix, {"y": {"a": (1, 1)}}, {"y": "a"})
