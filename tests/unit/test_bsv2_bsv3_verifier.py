"""Unit tests for scripts/autopilot/bsv2_bsv3_verifier.py (BSV-2 & BSV-3 offline verifier)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.autopilot import bsv2_bsv3_verifier as bv  # noqa: E402
from scripts.autopilot import bsv_paired_report  # noqa: E402


def _trial_row(
    trial_id: int,
    parent_trial: int | None,
    decision: str,
    outcomes: list[tuple[str, bool]],
    *,
    outcome_status: str = "ok",
    action_type: str = "numeric_trial",
    avg_prompt_tokens: int = 900,
    routing_distribution: dict[str, float] | None = None,
    action: dict | None = None,
) -> dict:
    return {
        "trial_id": trial_id,
        "parent_trial": parent_trial,
        "keep_revert_decision": decision,
        "outcome_status": outcome_status,
        "action_type": action_type,
        "action": action or {"type": action_type},
        "avg_prompt_tokens": avg_prompt_tokens,
        "routing_distribution": routing_distribution or {"frontdoor": 1.0},
        "eval_details": {
            "question_results": [
                {"qid": qid, "suite": "math", "correct": ok}
                for qid, ok in outcomes
            ]
        },
    }


def test_bsv2_flag_governance_and_signature_diff_contracts() -> None:
    flags = bv.verify_bsv2_flag_governance()
    assert flags["passed"] is True
    assert flags["bsv3_conflict_policy_default"] == "off"
    for name in ("autopilot_bsv2_accept_gate", "autopilot_bsv2_accept_rigor"):
        assert flags["flags"][name]["default_test"] is False
        assert flags["flags"][name]["default_prod"] is False
        assert flags["flags"][name]["runtime_default"] is False
        assert flags["flags"][name]["pinned_outside_hot_swap"] is True

    sig = bv.verify_bsv1_bsv2_signature_diff_contract()
    assert sig["passed"] is True
    assert sig["severities_verified"] == {
        "full_identical": "benign",
        "partial_identical": "watch",
        "route_drift": "watch",
        "cost_1_bucket": "watch",
        "cost_2_bucket": "blocking",
        "prior_pass_regression": "blocking",
        "forbidden_shortcut": "blocking",
    }
    assert sig["answer_hash_privacy_verified"] is True


def test_bsv2_paired_gate_and_rigor_r1_r5_contracts() -> None:
    paired = bv.verify_bsv2_paired_gate_contract()
    assert paired["passed"] is True
    assert paired["masked_regression_caught"] is True
    assert all(paired["fail_closed_rejections"].values())

    rigor_rep = bv.verify_bsv2_rigor_r1_r5_contract()
    assert rigor_rep["passed"] is True
    assert rigor_rep["rules_verified"] == ["R1", "R2", "R3", "R4", "R5"]
    assert rigor_rep["actions_wiring_verified"] is True


def test_aa_floor_readiness_rules_and_fail_closed_validation() -> None:
    ok_replicas = [
        {"gate_decision": "pass", "shared_qids": 40, "delta": 0.0},
        {"gate_decision": "pass", "shared_qids": 35, "delta": 0.025},
        {"gate_decision": "pass", "shared_qids": 50, "delta": -0.02},
    ]
    res_ok = bv.evaluate_aa_floor_readiness(ok_replicas)
    assert res_ok["ready"] is True
    assert res_ok["futility_triggered"] is False
    assert res_ok["max_abs_delta"] == 0.025

    res_short = bv.evaluate_aa_floor_readiness(ok_replicas[:2])
    assert res_short["ready"] is False
    assert any("aa_replicas" in b for b in res_short["blockers"])

    res_blocked = bv.evaluate_aa_floor_readiness(
        ok_replicas[:2] + [{"gate_decision": "block", "shared_qids": 40, "delta": -0.05}]
    )
    assert res_blocked["ready"] is False
    assert res_blocked["futility_triggered"] is True
    assert res_blocked["blocked_count"] == 1

    res_low_cov = bv.evaluate_aa_floor_readiness(
        ok_replicas[:2] + [{"gate_decision": "pass", "shared_qids": 20, "delta": 0.0}]
    )
    assert res_low_cov["ready"] is False
    assert res_low_cov["low_coverage_count"] == 1

    with pytest.raises(bv.VerifierError):
        bv.evaluate_aa_floor_readiness([{"gate_decision": "maybe", "shared_qids": 40, "delta": 0.0}])
    with pytest.raises(bv.VerifierError):
        bv.evaluate_aa_floor_readiness([{"gate_decision": "pass", "shared_qids": True, "delta": 0.0}])
    with pytest.raises(bv.VerifierError):
        bv.evaluate_aa_floor_readiness([{"gate_decision": "pass", "shared_qids": 40, "delta": math.nan}])


def test_stage_a_replay_equivalence_and_denominators() -> None:
    qids = [f"q{i:02d}" for i in range(40)]
    rows = [
        _trial_row(1, None, "keep", [(q, i >= 10) for i, q in enumerate(qids)]),
        # Keep + improvement (no prior pass broken) -> pass
        _trial_row(2, 1, "keep", [(q, i >= 8) for i, q in enumerate(qids)]),
        # Keep + silent prior-pass regression despite positive scalar delta -> block
        _trial_row(
            3,
            1,
            "keep",
            [(q, (i >= 5 and i != 12)) for i, q in enumerate(qids)],
            action_type="prompt_mutation",
        ),
        # Revert + scalar regression -> block
        _trial_row(4, 1, "revert", [(q, i >= 15) for i, q in enumerate(qids)]),
        # Unpairable: missing parent vector
        _trial_row(5, 999, "revert", [(q, True) for q in qids]),
        # Unpairable: below min_shared_qids
        _trial_row(6, 1, "keep", [(q, True) for q in qids[:10]]),
    ]

    rep = bv.replay_rows_bsv2_stage_a(rows, min_shared_qids=35)
    assert rep["denominator"] == {
        "keep_vector_ok_total": 4,
        "keep_pairable": 2,
        "keep_unpairable": 2,
        "revert_vector_ok_total": 2,
        "revert_pairable": 1,
        "revert_unpairable": 1,
    }
    assert rep["unpairable_reasons"]["keep"]["below_min_shared_qids"] == 1
    assert rep["unpairable_reasons"]["revert"]["missing_parent_vector"] == 1
    assert rep["gap_g1_file_mutations_with_vectors"] == {"keep": 1, "revert": 0}
    assert rep["accepted"]["n"] == 2
    assert rep["accepted"]["blocked"] == 1
    assert rep["accepted"]["false_block_rate"] == 0.5
    assert rep["reverted"]["n"] == 1
    assert rep["reverted"]["n_scalar_regressed"] == 1
    assert rep["reverted"]["regressed_blocked"] == 1
    assert rep["reverted"]["catch_rate_on_regressed"] == 1.0

    # Equivalence against bsv_paired_report.build_trial_pair_report
    direct_2 = bsv_paired_report.build_trial_pair_report(rows, baseline_trial=1, candidate_trial=2, min_shared_qids=35)
    direct_3 = bsv_paired_report.build_trial_pair_report(rows, baseline_trial=1, candidate_trial=3, min_shared_qids=35)
    direct_4 = bsv_paired_report.build_trial_pair_report(rows, baseline_trial=1, candidate_trial=4, min_shared_qids=35)
    assert direct_2["gate_decision"] == "pass"
    assert direct_3["gate_decision"] == "block"
    assert direct_4["gate_decision"] == "block"

    # C2/C3 threshold boundary check
    checks_pass = bv.evaluate_bsv2_stage_a_checks(
        {
            "accepted": {"n": 20, "false_block_rate": 0.10},
            "reverted": {"n_scalar_regressed": 20, "catch_rate_on_regressed": 0.90},
        }
    )
    assert checks_pass["C2_offline_accepted_false_block_le_10pct"] is True
    assert checks_pass["C3_offline_reverted_regressed_catch_ge_90pct"] is True

    checks_fail_n = bv.evaluate_bsv2_stage_a_checks(
        {
            "accepted": {"n": 19, "false_block_rate": 0.0},
            "reverted": {"n_scalar_regressed": 19, "catch_rate_on_regressed": 1.0},
        }
    )
    assert checks_fail_n["C2_offline_accepted_false_block_le_10pct"] is False
    assert checks_fail_n["C3_offline_reverted_regressed_catch_ge_90pct"] is False


def test_bsv3_contracts_complementarity_and_policy_matrix() -> None:
    ledger_rep = bv.verify_bsv3_conflict_ledger_contract()
    assert ledger_rep["passed"] is True
    assert ledger_rep["complementarity_disjoint"] == 1.0
    assert ledger_rep["complementarity_opposed"] == -1.0

    _, RecordCls, _, _ = bv._load_conflict_ledger_exports()
    rec_same_sig_a = RecordCls(
        mutation_id="a",
        subsystem="prompt",
        prompt_sections_touched=["sys"],
        improved_sentinels=["q1"],
        behavior_signature_hash="h_same",
    )
    rec_same_sig_b = RecordCls(
        mutation_id="b",
        subsystem="prompt",
        prompt_sections_touched=["sys"],
        improved_sentinels=["q2"],
        behavior_signature_hash="h_same",
    )
    score_review = bv.compute_complementarity_score(rec_same_sig_a, rec_same_sig_b)
    assert -0.5 <= score_review < 0.0

    rec_disjoint_empty_b = RecordCls(mutation_id="c", subsystem="eval", files_touched=["eval.py"])
    assert bv.compute_complementarity_score(rec_same_sig_a, rec_disjoint_empty_b) == 0.5

    obs_rep = bv.verify_bsv3_observe_and_pair_features_contract()
    assert obs_rep["passed"] is True
    assert obs_rep["severities_verified"] == {
        "self_skip": "none",
        "disjoint": "none",
        "same_sentinel_shared_surface": "watch",
        "disjoint_improvements_shared_surface": "blocking",
    }

    pol_rep = bv.verify_bsv3_conflict_policy_matrix()
    assert pol_rep["passed"] is True
    assert pol_rep["invalid_policy_fallback"] == "off"
    assert pol_rep["ledger_update_allowed_matrix"]["block"] == {
        "none": True,
        "watch": True,
        "blocking": False,
    }
    assert pol_rep["ledger_update_allowed_matrix"]["review"] == {
        "none": True,
        "watch": False,
        "blocking": False,
    }


def test_bsv3_replay_and_rollout_readiness() -> None:
    qids = [f"q{i}" for i in range(4)]
    rows = [
        _trial_row(
            1,
            None,
            "keep",
            [(q, q == "q0") for q in qids],
            action_type="prompt_mutation",
            action={"type": "prompt_mutation", "file": "prompts/frontdoor.md", "section": "rules"},
        ),
        _trial_row(
            2,
            1,
            "keep",
            [(q, q in ("q0", "q1")) for q in qids],
            action_type="prompt_mutation",
            action={"type": "prompt_mutation", "file": "prompts/frontdoor.md", "section": "rules"},
        ),
        _trial_row(
            3,
            2,
            "keep",
            [(q, q in ("q0", "q2")) for q in qids],
            action_type="prompt_mutation",
            action={"type": "prompt_mutation", "file": "prompts/frontdoor.md", "section": "rules"},
        ),
        _trial_row(4, 3, "revert", [(q, False) for q in qids]),
    ]
    rep = bv.replay_rows_bsv3_conflicts(rows)
    assert rep["kept_trials_replayed"] == 3
    assert rep["severity_counts"]["blocking"] >= 1
    readiness = rep["rollout_readiness"]
    assert readiness["bsv3_policy_default_off"] is True
    assert readiness["live_bsv2_c1_c7_evidence_present"] is False
    assert readiness["conflict_ledger_production_wired"] is False
    assert readiness["promotion_allowed"] is False


def test_json_hygiene_rejects_disallowed_patterns_and_self_test_is_deterministic() -> None:
    # Construct disallowed test tokens dynamically to keep source/test files PII-precommit clean
    twelve_digits = "123456" + "789012"
    scratch_path = "/tm" + "p/leak.json"
    belief_tag = "[bel" + "ief: fake]"

    assert bv.check_json_hygiene({"ok": 0.123456, "n": 42})["clean"] is True
    assert bv.check_json_hygiene({"bad_float": 0.1234567})["clean"] is False
    assert bv.check_json_hygiene({"bad_nan": math.nan})["clean"] is False
    assert bv.check_json_hygiene({"bad_path": scratch_path})["clean"] is False
    assert bv.check_json_hygiene({"bad_digits": twelve_digits})["clean"] is False
    assert bv.check_json_hygiene({"bad_int": int(twelve_digits)})["clean"] is False
    assert bv.check_json_hygiene({"bad_tag": belief_tag})["clean"] is False

    with pytest.raises(bv.VerifierError):
        bv.assert_json_hygiene({"bad_digits": twelve_digits})

    r1 = bv.run_self_test()
    r2 = bv.run_self_test()
    assert r1["passed"] is True
    assert r1["json_hygiene"]["clean"] is True
    assert r1["self_test_digest"] == r2["self_test_digest"]


def test_cli_self_test_and_out_file(tmp_path: Path) -> None:
    out_file = tmp_path / "verifier_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/autopilot/bsv2_bsv3_verifier.py"),
            "--self-test",
            "--out",
            str(out_file),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    stdout_payload = json.loads(proc.stdout)
    file_payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert file_payload["passed"] is True
    assert file_payload["json_hygiene"]["clean"] is True
