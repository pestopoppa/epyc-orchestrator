"""Order-swap audit exercises both recorded and live pairwise verdicts."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "eval"))
import judge_validity_gate as gate  # noqa: E402


def test_seeded_initial_order_is_reproducible_and_paired():
    pairs = [(str(i), f"a{i}", f"b{i}") for i in range(32)]
    calls = []

    def judge(first, second):
        calls.append((first, second))
        return "first"

    first = gate.run_order_swap_audit(judge, pairs, seed=7)
    assert all(calls[i] == calls[i + 1][::-1] for i in range(0, len(calls), 2))
    second = gate.run_order_swap_audit(judge, pairs, seed=7)
    different = gate.run_order_swap_audit(judge, pairs, seed=8)
    assert first == second
    assert [p["initial_order"] for p in first["pairs"]] != [
        p["initial_order"] for p in different["pairs"]
    ]
    assert {p["initial_order"] for p in first["pairs"]} == {"ab", "ba"}


def test_order_biased_judge_detected():
    # B wins all BA presentations, but only 15 of 32 AB presentations.
    pairs = [(str(i), ("a", i), ("b", i)) for i in range(32)]

    def judge(first, second):
        if first[0] == "b":
            return "first"
        return "second" if first[1] < 15 else "first"

    result = gate.run_order_swap_audit(judge, pairs)
    assert result["n_flipped"] == 17
    assert result["order_flip_rate"] == 17 / 32
    assert result["verdict"] == gate.FAIL
    assert list(result["reconciled_outcomes"].values()).count("inconsistent") == 17


def test_candidate_consistent_judge_passes():
    result = gate.run_order_swap_audit(
        lambda first, second: "first" if first < second else "second",
        [(str(i), 0, 1) for i in range(10)],
    )
    assert result["order_flip_rate"] == 0.0
    assert result["position_consistency_rate"] == 1.0
    assert result["verdict"] == gate.PASS


def test_ties_are_retained_in_all_denominators():
    result = gate.audit_order_swaps(
        [
            {"item_id": "both", "winner_ab": "tie", "winner_ba": "tie"},
            {"item_id": "one", "winner_ab": "tie", "winner_ba": "first"},
            {"item_id": "win", "winner_ab": "first", "winner_ba": "second"},
            {"item_id": "flip", "winner_ab": "first", "winner_ba": "first"},
        ]
    )
    assert (result["n_ties_forward"], result["n_ties_reverse"], result["n_ties_both"]) == (2, 1, 1)
    assert result["tie_rate"] == 3 / 8
    assert result["first_position_preference_rate"] == 4 / 8
    assert result["position_consistency_rate"] == 0.5
    assert result["order_flip_rate"] == 0.25
    assert result["reconciled_outcomes"] == {
        "both": "tie",
        "one": "inconsistent",
        "win": "a",
        "flip": "inconsistent",
    }
    assert result["verdict"] == gate.FAIL


def test_empty_and_invalid_input():
    assert gate.audit_order_swaps([])["verdict"] == gate.INCONCLUSIVE
    with pytest.raises(ValueError):
        gate.audit_order_swaps([], max_order_flip_rate=float("nan"))
    with pytest.raises(ValueError):
        gate.audit_order_swaps([{"item_id": "x", "winner_ab": "A", "winner_ba": "tie"}])
