from scripts.autopilot.screening_tier_runner import (
    evaluate_screening_promotion,
    pareto_frontier_candidates,
)


def row(name, fa, fr, cr, n=1000, cost=10):
    return {
        "pairing_id": name,
        "n_gate_fail": n,
        "n_gate_pass": n,
        "reviewer_fa_rate": fa,
        "reviewer_fr_rate": fr,
        "consistency_rate": cr,
        "review_decision_latency_ms": cost,
    }


def test_dominance_and_frontier():
    rows = [
        row("bad", 0.8, 0.8, 0.2),
        row("good", 0.1, 0.1, 0.9),
        row("cheap", 0.8, 0.8, 0.2, cost=1),
    ]
    result = {r["pairing_id"]: r for r in evaluate_screening_promotion(rows)}
    assert result["bad"]["decision"] == "DROP"
    assert result["bad"]["dominance_witnesses"] == ["good"]
    assert [r["pairing_id"] for r in pareto_frontier_candidates(rows)] == ["cheap", "good"]


def test_wide_intervals_retain_small_sample_ties():
    rows = [row("a", 0, 0, 1, n=2), row("b", 0.5, 0.5, 0.5, n=2)]
    result = evaluate_screening_promotion(rows)
    assert all(r["decision"] == "PROMOTE" for r in result)
    assert result[0]["metrics"]["FA"]["ci95"][1] > 0.5


def test_missing_denominators_and_minimum_hold():
    zero = row("zero", 0, 0, 1)
    zero["n_gate_fail"] = 0
    rows = [zero, row("small", 0, 0, 1, n=2), row("missing_cost", 0, 0, 1)]
    rows[-1]["review_decision_latency_ms"] = None
    assert all(r["decision"] == "HOLD" for r in evaluate_screening_promotion(rows, min_n=3))


def test_output_is_deterministic():
    rows = [row("b", 0.8, 0.8, 0.2), row("a", 0.1, 0.1, 0.9)]
    assert evaluate_screening_promotion(rows) == evaluate_screening_promotion(reversed(rows))
