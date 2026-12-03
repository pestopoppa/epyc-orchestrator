"""BSV-2: differential accept gate (pure, offline)."""

from __future__ import annotations

import math

import pytest

from src.autopilot_core import differential_accept_gate as dg
from src.autopilot_core.differential_accept_gate import GateConfig, evaluate_differential


def _rows(spec, **extra):
    return [{"qid": f"q{i}", "correct": ok, **extra} for i, ok in enumerate(spec)]


ALL_PASS = [True] * 20


# ── McNemar ──────────────────────────────────────────────────────────────


def test_mcnemar_no_discordant_is_one():
    assert dg.mcnemar_exact_p(0, 0) == 1.0


def test_mcnemar_symmetric_and_known_value():
    assert dg.mcnemar_exact_p(3, 7) == dg.mcnemar_exact_p(7, 3)
    # n=10, k=0 -> 2 * 1/1024
    assert math.isclose(dg.mcnemar_exact_p(0, 10), 2 / 1024)


def test_mcnemar_capped_at_one():
    assert dg.mcnemar_exact_p(5, 5) == 1.0


def test_mcnemar_rejects_negative():
    with pytest.raises(ValueError):
        dg.mcnemar_exact_p(-1, 2)


# ── classification ───────────────────────────────────────────────────────


def test_identical_runs_pass():
    r = evaluate_differential(_rows(ALL_PASS), _rows(ALL_PASS))
    assert r.decision == dg.PASS and r.promote
    assert r.tie_pass == 20 and r.regressions == r.improvements == 0
    assert r.accuracy_delta == 0.0 and r.severity == "none" and r.blockers == []


def test_outcome_classification():
    base = _rows([True, False, True, False] + [True] * 16)
    cand = _rows([False, True, True, False] + [True] * 16)
    r = evaluate_differential(base, cand)
    by = {p.qid: p.outcome for p in r.pairs}
    assert by["q0"] == dg.REGRESSION
    assert by["q1"] == dg.IMPROVEMENT
    assert by["q2"] == dg.TIE_PASS
    assert by["q3"] == dg.TIE_FAIL
    assert r.regressions == 1 and r.improvements == 1


def test_score_field_and_threshold():
    base = [{"qid": f"q{i}", "score": 0.9} for i in range(12)]
    cand = [{"qid": f"q{i}", "score": 0.9 if i else 0.2} for i in range(12)]
    r = evaluate_differential(base, cand)
    assert r.regressions == 1
    r2 = evaluate_differential(base, cand, config=GateConfig(score_threshold=0.1))
    assert r2.regressions == 0


def test_unscorable_rows_excluded():
    base = _rows(ALL_PASS)
    cand = _rows(ALL_PASS)
    cand[0]["correct"] = None
    cand[1]["correct"] = float("nan")
    r = evaluate_differential(base, cand)
    assert r.n_excluded == 2 and r.n_scored == 18


def test_infra_error_excluded_not_regression():
    base = _rows(ALL_PASS)
    cand = _rows(ALL_PASS)
    cand[0].update(correct=False, status="infra_error")
    r = evaluate_differential(base, cand)
    assert r.regressions == 0 and r.n_excluded == 1
    assert r.pairs[0].outcome == dg.EXCLUDED


def test_infra_contamination_blocks():
    base = _rows(ALL_PASS)
    cand = [dict(row, status="infra_error") if i < 6 else row for i, row in enumerate(_rows(ALL_PASS))]
    r = evaluate_differential(base, cand, config=GateConfig(min_coverage=0.0))
    assert r.decision == dg.BLOCK
    assert any(b.startswith("infra_contaminated") for b in r.blockers)


# ── scalar gating ────────────────────────────────────────────────────────


def test_single_regression_watches():
    base = _rows(ALL_PASS)
    cand = _rows([False] + [True] * 19)
    r = evaluate_differential(base, cand, config=GateConfig(max_accuracy_drop=0.1))
    assert r.decision == dg.WATCH and r.promote
    assert "regressions:1" in r.warnings and "net_loss" in r.warnings


def test_accuracy_drop_blocks():
    base = _rows(ALL_PASS)
    cand = _rows([False, False] + [True] * 18)  # -0.10
    r = evaluate_differential(base, cand)
    assert r.decision == dg.BLOCK and not r.promote
    assert any(b.startswith("accuracy_drop") for b in r.blockers)


def test_significant_regression_blocks_even_with_loose_drop():
    base = _rows([True] * 40)
    cand = _rows([False] * 8 + [True] * 32)
    r = evaluate_differential(base, cand, config=GateConfig(max_accuracy_drop=1.0, critical_change_fraction=1.0))
    assert any(b.startswith("significant_regression") for b in r.blockers)
    assert r.mcnemar_p < 0.05


def test_flat_aggregate_with_churn_is_not_silent():
    # same accuracy, but 4 swaps each way -> behaviour changed
    base = _rows([True] * 4 + [False] * 4 + [True] * 12)
    cand = _rows([False] * 4 + [True] * 4 + [True] * 12)
    r = evaluate_differential(base, cand)
    assert r.accuracy_delta == 0.0
    assert r.regressions == 4 and r.improvements == 4
    assert r.decision in (dg.WATCH, dg.BLOCK)
    assert r.severity in ("major", "critical")


def test_improvement_only_passes():
    base = _rows([False] + [True] * 19)
    cand = _rows(ALL_PASS)
    r = evaluate_differential(base, cand)
    assert r.decision == dg.PASS and r.accuracy_delta > 0


# ── coverage / pairing ───────────────────────────────────────────────────


def test_insufficient_pairs_blocks():
    r = evaluate_differential(_rows([True] * 3), _rows([True] * 3))
    assert r.decision == dg.BLOCK
    assert any(b.startswith("insufficient_pairs") for b in r.blockers)


def test_low_coverage_blocks_and_reports_missing():
    base = _rows(ALL_PASS)
    cand = _rows(ALL_PASS)[:15]
    r = evaluate_differential(base, cand)
    assert r.missing_in_candidate == sorted(f"q{i}" for i in range(15, 20))
    assert any(b.startswith("low_coverage") for b in r.blockers)


def test_missing_in_baseline_reported():
    base = _rows(ALL_PASS)
    cand = _rows(ALL_PASS) + [{"qid": "extra", "correct": True}]
    r = evaluate_differential(base, cand)
    assert r.missing_in_baseline == ["extra"]
    assert r.decision == dg.PASS  # 20/21 coverage > 0.9


def test_duplicates_and_blank_qids():
    base = _rows(ALL_PASS) + [{"qid": "q0", "correct": False}, {"qid": "", "correct": True}, {"correct": True}]
    r = evaluate_differential(base, _rows(ALL_PASS))
    assert r.duplicate_qids == ["q0"] and "duplicate_qids" in r.warnings
    assert r.n_baseline == 20
    assert next(p for p in r.pairs if p.qid == "q0").outcome == dg.TIE_PASS  # first wins


def test_empty_inputs_block():
    r = evaluate_differential([], [])
    assert r.decision == dg.BLOCK and r.accuracy_delta is None and r.mcnemar_p is None


def test_generators_accepted():
    r = evaluate_differential((x for x in _rows(ALL_PASS)), iter(_rows(ALL_PASS)))
    assert r.n_scored == 20


# ── snapshot attribution ─────────────────────────────────────────────────


def test_snapshot_mismatch_blocks():
    r = evaluate_differential(
        _rows(ALL_PASS),
        _rows(ALL_PASS),
        baseline_snapshot={"model": "m", "server_commit": "a"},
        candidate_snapshot={"model": "m", "server_commit": "b"},
    )
    assert r.decision == dg.BLOCK
    assert r.snapshot_mismatch == {"server_commit": ("a", "b")}


def test_snapshot_one_sided_key_mismatch():
    assert dg.compare_snapshots({"model": "m"}, {}) == {"model": ("m", None)}


def test_snapshot_matching_and_unrelated_keys_ignored():
    snap = {"model": "m", "core_id": "c1", "wall_s": 1}
    other = {"model": "m", "core_id": "c1", "wall_s": 99}
    assert dg.compare_snapshots(snap, other) == {}
    assert dg.compare_snapshots(None, None) == {}


# ── behavioural signature ────────────────────────────────────────────────


def test_answer_change_on_tie_is_minor():
    base = _rows(ALL_PASS, answer="42")
    cand = _rows(ALL_PASS, answer="42")
    cand[0]["answer"] = "forty-two"
    r = evaluate_differential(base, cand)
    assert r.signature_counts["answer_changed"] == 1
    assert r.severity == "minor" and r.decision == dg.PASS


def test_answer_normalization_ignores_whitespace_case():
    base = _rows(ALL_PASS, answer="Paris  France")
    cand = _rows(ALL_PASS, answer=" paris france ")
    r = evaluate_differential(base, cand)
    assert r.signature_counts["answer_changed"] == 0


def test_new_candidate_error_is_major():
    base = _rows(ALL_PASS, status="completed")
    cand = _rows(ALL_PASS, status="completed")
    cand[5].update(status="candidate_error")
    r = evaluate_differential(base, cand)
    assert r.pairs[[p.qid for p in r.pairs].index("q5")].new_candidate_error
    assert r.severity == "major" and r.decision == dg.WATCH


def test_status_none_equals_completed():
    base = _rows(ALL_PASS)
    cand = _rows(ALL_PASS, status="completed")
    r = evaluate_differential(base, cand)
    assert r.signature_counts["status_changed"] == 0


def test_token_inflation_detected_and_bounded():
    base = _rows(ALL_PASS, tokens_generated=100)
    cand = _rows(ALL_PASS, tokens_generated=100)
    cand[0]["tokens_generated"] = 400  # inflated
    cand[1]["tokens_generated"] = 160  # 1.6x but +60 < min_abs
    r = evaluate_differential(base, cand)
    assert r.signature_counts["token_inflation"] == 1


def test_widespread_behaviour_change_is_critical_and_blocks():
    base = _rows(ALL_PASS, tokens_generated=100)
    cand = _rows(ALL_PASS, tokens_generated=1000)
    r = evaluate_differential(base, cand)
    assert r.severity == "critical"
    assert "signature_critical" in r.blockers and r.decision == dg.BLOCK


def test_excluded_pairs_do_not_contribute_signature():
    base = _rows(ALL_PASS, tokens_generated=100)
    cand = _rows(ALL_PASS, tokens_generated=100)
    cand[0].update(status="infra_error", tokens_generated=9999)
    r = evaluate_differential(base, cand)
    assert r.signature_counts["token_inflation"] == 0
    assert r.severity == "none"


# ── protected sentinels ──────────────────────────────────────────────────


def test_protected_regression_blocks():
    base = _rows(ALL_PASS)
    cand = _rows([False] + [True] * 19)
    cfg = GateConfig(max_accuracy_drop=0.5, protected_qids=frozenset({"q0"}))
    r = evaluate_differential(base, cand, config=cfg)
    assert "protected_regression:q0" in r.blockers


def test_protected_unscored_blocks():
    base = _rows(ALL_PASS)
    cand = _rows(ALL_PASS)
    cand[3].update(status="infra_error")
    r = evaluate_differential(base, cand, config=GateConfig(protected_qids=frozenset({"q3"})))
    assert "protected_unscored:q3" in r.blockers


def test_protected_absent_from_baseline_ignored():
    r = evaluate_differential(
        _rows(ALL_PASS), _rows(ALL_PASS), config=GateConfig(protected_qids=frozenset({"nope"}))
    )
    assert r.decision == dg.PASS


# ── API surface ──────────────────────────────────────────────────────────


def test_accept_gate_and_to_dict():
    ok, report = dg.accept_gate(
        _rows(ALL_PASS),
        _rows(ALL_PASS),
        baseline_snapshot={"model": "a"},
        candidate_snapshot={"model": "b"},
    )
    assert ok is False
    d = report.to_dict()
    assert d["promote"] is False and d["decision"] == "block"
    assert d["snapshot_mismatch"] == {"model": ["a", "b"]}
    assert isinstance(d["pairs"], list) and d["pairs"][0]["qid"] == "q0"


def test_deterministic():
    base = _rows([True, False] * 10)
    cand = _rows([False, True] * 10)
    a = evaluate_differential(base, cand).to_dict()
    b = evaluate_differential(list(reversed(base)), list(reversed(cand))).to_dict()
    assert a == b
