import pytest

from scripts.benchmark.td1d0_alternated_acceptance import (
    CURRENT_WORKER_MODEL,
    evaluate_receipt,
)


@pytest.fixture
def receipt():
    return {
        "n_reps": 4,
        "arm_order": "ABABABAB",
        "worker_models": {"A": CURRENT_WORKER_MODEL, "B": CURRENT_WORKER_MODEL},
        "paired_latency_speedup": {
            "n_pairs": 4,
            "estimate": 11.5,
            "confidence_level": 0.95,
            "ci": [10.5, 12.5],
        },
        "paired_accuracy_delta": {
            "n_pairs": 4,
            "estimate": 0,
            "confidence_level": 0.95,
            "ci": [-0.01, 0.01],
        },
    }


def test_legacy_is_strictly_best_effort():
    result = evaluate_receipt({"date": "2026-09-17", "n_reps": 1})
    assert result["status"] == "best_effort_not_cleared"
    assert result["verdict"] == "NOT_CLEARED"
    assert result["reason"] == "best-effort 6.4-9.6x, bar not cleared; do not adopt id_only default"


@pytest.mark.parametrize("n_reps, order", [(3, "ABABAB"), (4, "AAAABBBB"), (4, "ABAB")])
def test_rejects_insufficient_or_non_alternated_runs(receipt, n_reps, order):
    receipt.update(n_reps=n_reps, arm_order=order)
    assert evaluate_receipt(receipt)["verdict"] == "NOT_CLEARED"


@pytest.mark.parametrize(
    "models",
    [
        {"A": CURRENT_WORKER_MODEL, "B": "different-worker"},
        {"A": "different-worker", "B": "different-worker"},
    ],
)
def test_rejects_mismatched_worker(receipt, models):
    receipt["worker_models"] = models
    assert evaluate_receipt(receipt)["verdict"] == "NOT_CLEARED"


@pytest.mark.parametrize("order", ["ABABABAB", "ABBAABBA", "BABABABA"])
def test_accepts_valid_alternated_receipt(receipt, order):
    receipt["arm_order"] = order
    assert evaluate_receipt(receipt)["verdict"] == "CLEARED"


@pytest.mark.parametrize(
    "field, changes",
    [
        ("paired_accuracy_delta", {"confidence_level": 0.9}),
        ("paired_accuracy_delta", {"n_pairs": 3}),
        ("paired_accuracy_delta", {"ci": [0.01, 0.02]}),
        ("paired_latency_speedup", {"ci": [9.6, 12.5]}),
        ("paired_latency_speedup", {"estimate": float("nan")}),
    ],
)
def test_rejects_invalid_statistics_or_uncleared_bar(receipt, field, changes):
    receipt[field].update(changes)
    assert evaluate_receipt(receipt)["verdict"] == "NOT_CLEARED"
