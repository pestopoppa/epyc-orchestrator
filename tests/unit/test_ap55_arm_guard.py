"""Unit tests for AP-55-ARM / AP-54b offline arm-eligibility, replay, and guardrails."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "autopilot")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ap55_arm_guard as guard  # noqa: E402
from src.autopilot_core import ap55_promotion_gate as gate_mod  # noqa: E402


def _fp(evidence: str = "live", declared: str = "v10-bin", **overrides: str) -> dict:
    return guard._synthetic_fp(evidence=evidence, declared=declared, **overrides)


def _shadow_gate_summary(
    entries: list[dict],
    *,
    candidate_counts: tuple[int, int] = (30, 50),
    candidate_fp: dict | None = None,
    candidate_key: str = "cand-cfg",
) -> dict:
    res = gate_mod.promotion_gate(
        entries,
        tier=1,
        baseline_revision="rev1",
        candidate_key=candidate_key,
        candidate_counts=candidate_counts,
        candidate_fingerprint=candidate_fp,
        counts_fn=lambda r: tuple(r["counts"]),
        key_fn=lambda r: str(r["cfg"]),
        mode="shadow",
    )
    return gate_mod.gate_summary(res)


# ── 1. Coupled arm configuration & budget validation ─────────────────────────


def test_validate_arm_config_positive_postures():
    shadow = guard.validate_arm_config(
        {"AUTOPILOT_AP55_PROMOTION_GATE": "shadow", "AUTOPILOT_AP55_SEED_RERUN": "0"}
    )
    assert shadow.valid is True
    assert shadow.posture == "pinned_shadow"
    assert shadow.gate_mode == "shadow"
    assert shadow.seed_rerun_enabled is False
    assert shadow.min_trials == 3
    assert shadow.max_attempts == 3
    assert shadow.alpha == 0.05
    assert shadow.empty_frontier_min_repro == 3
    assert shadow.eval_fence_request_armed is True

    enforce = guard.validate_arm_config(
        {
            "AUTOPILOT_AP55_PROMOTION_GATE": "enforce",
            "AUTOPILOT_AP55_SEED_RERUN": "1",
            "AUTOPILOT_AP55_REGIME_REFRESH_MIN_TRIALS": "5",
            "AUTOPILOT_AP55_SEED_RERUN_MAX_ATTEMPTS": "4",
            "AUTOPILOT_AP55_HOMOGENEITY_ALPHA": "0.01",
            "AUTOPILOT_EMPTY_FRONTIER_MIN_REPRO": "2",
            "AUTOPILOT_EVAL_FENCE": "0",
        }
    )
    assert enforce.valid is True
    assert enforce.posture == "armed_enforce"
    assert enforce.seed_rerun_enabled is True
    assert enforce.min_trials == 5
    assert enforce.max_attempts == 4
    assert enforce.alpha == 0.01
    assert enforce.empty_frontier_min_repro == 2
    assert enforce.eval_fence_request_armed is False

    strict = guard.validate_arm_config(
        {"AUTOPILOT_AP55_PROMOTION_GATE": "strict", "AUTOPILOT_AP55_SEED_RERUN": "true"}
    )
    assert strict.valid is True
    assert strict.posture == "armed_strict"


@pytest.mark.parametrize(
    "env, expected_prefix",
    [
        ({"AUTOPILOT_AP55_PROMOTION_GATE": "enforce", "AUTOPILOT_AP55_SEED_RERUN": "0"}, "enforce_without_seed_rerun"),
        ({"AUTOPILOT_AP55_PROMOTION_GATE": "strict", "AUTOPILOT_AP55_SEED_RERUN": "false"}, "enforce_without_seed_rerun"),
        ({"AUTOPILOT_AP55_PROMOTION_GATE": "shadow", "AUTOPILOT_AP55_SEED_RERUN": "1"}, "shadow_with_forced_seed_rerun"),
        ({"AUTOPILOT_AP55_PROMOTION_GATE": "bogus", "AUTOPILOT_AP55_SEED_RERUN": "0"}, "unknown_gate_mode:"),
        ({"AUTOPILOT_AP55_SEED_RERUN": "0"}, "unknown_gate_mode:"),
        ({"AUTOPILOT_AP55_PROMOTION_GATE": "shadow"}, "missing_seed_rerun_pin:"),
        ({"AUTOPILOT_AP55_PROMOTION_GATE": "shadow", "AUTOPILOT_AP55_SEED_RERUN": "maybe"}, "invalid_seed_rerun_flag:"),
        (
            {
                "AUTOPILOT_AP55_PROMOTION_GATE": "shadow",
                "AUTOPILOT_AP55_SEED_RERUN": "0",
                "AUTOPILOT_AP55_REGIME_REFRESH_MIN_TRIALS": "0",
            },
            "invalid_min_trials:",
        ),
        (
            {
                "AUTOPILOT_AP55_PROMOTION_GATE": "shadow",
                "AUTOPILOT_AP55_SEED_RERUN": "0",
                "AUTOPILOT_AP55_SEED_RERUN_MAX_ATTEMPTS": "0",
            },
            "invalid_max_attempts:",
        ),
        (
            {
                "AUTOPILOT_AP55_PROMOTION_GATE": "shadow",
                "AUTOPILOT_AP55_SEED_RERUN": "0",
                "AUTOPILOT_EMPTY_FRONTIER_MIN_REPRO": "1",
            },
            "empty_frontier_min_repro_below_floor:",
        ),
        (
            {
                "AUTOPILOT_AP55_PROMOTION_GATE": "shadow",
                "AUTOPILOT_AP55_SEED_RERUN": "0",
                "AUTOPILOT_AP55_HOMOGENEITY_ALPHA": "1.0",
            },
            "alpha_out_of_bounds:",
        ),
        (
            {
                "AUTOPILOT_AP55_PROMOTION_GATE": "shadow",
                "AUTOPILOT_AP55_SEED_RERUN": "0",
                "AUTOPILOT_AP55_HOMOGENEITY_ALPHA": "nan",
            },
            "alpha_out_of_bounds:",
        ),
        (
            {
                "AUTOPILOT_AP55_PROMOTION_GATE": "shadow",
                "AUTOPILOT_AP55_SEED_RERUN": "0",
                "AUTOPILOT_EVAL_FENCE": "weird",
            },
            "invalid_eval_fence_flag:",
        ),
    ],
)
def test_validate_arm_config_fail_closed_refusals(env: dict[str, str], expected_prefix: str):
    report = guard.validate_arm_config(env)
    assert report.valid is False
    assert report.posture == "invalid"
    assert any(v.startswith(expected_prefix) for v in report.violations)


def test_authority_daemon_pins_currently_pinned_shadow():
    pins = guard.inspect_authority_daemon_pins()
    assert pins["pins"]["AUTOPILOT_AP55_PROMOTION_GATE"] == "shadow"
    assert pins["pins"]["AUTOPILOT_AP55_SEED_RERUN"] == "0"
    assert pins["config_validation"]["valid"] is True
    assert pins["config_validation"]["posture"] == "pinned_shadow"


# ── 2. Seed re-run budget & churn guardrail ──────────────────────────────────


def test_seed_rerun_budget_lifecycle_and_reference_reset():
    ref1 = {"tier": 1, "latest_reference_trial_id": 50, "reason": "regime_changed"}
    state: dict = {}

    disabled = guard.evaluate_seed_rerun_budget(state, ref1, trial_counter=51, seed_rerun_enabled=False)
    assert disabled["allow_force"] is False
    assert disabled["decision"] == "disabled"

    init = guard.evaluate_seed_rerun_budget(state, ref1, trial_counter=51, min_trials=3, max_attempts=2)
    assert init["allow_force"] is True
    assert init["decision"] == "allow_initial"
    assert init["remaining_attempts"] == 2

    state = guard.record_seed_rerun_attempt(state, ref1, trial_counter=51)
    assert state[guard.AP55_STATE_ATTEMPTS_KEY]["count"] == 1

    # Trial 52 and 53 are inside the 3-trial cooldown window (51 + 3 = 54)
    cool = guard.evaluate_seed_rerun_budget(state, ref1, trial_counter=53, min_trials=3, max_attempts=2)
    assert cool["allow_force"] is False
    assert cool["decision"] == "cooldown_active"
    assert cool["next_eligible_trial_id"] == 54

    # Exact boundary trial 54 unlocks retry 2
    retry = guard.evaluate_seed_rerun_budget(state, ref1, trial_counter=54, min_trials=3, max_attempts=2)
    assert retry["allow_force"] is True
    assert retry["decision"] == "allow_retry"
    assert retry["remaining_attempts"] == 1

    state = guard.record_seed_rerun_attempt(state, ref1, trial_counter=54)
    exhausted = guard.evaluate_seed_rerun_budget(state, ref1, trial_counter=65, min_trials=3, max_attempts=2)
    assert exhausted["allow_force"] is False
    assert exhausted["decision"] == "cap_exhausted"
    assert exhausted["remaining_attempts"] == 0

    # A new landed reference draw changes the attempt key and resets the budget
    ref2 = {"tier": 1, "latest_reference_trial_id": 66, "reason": "regime_changed"}
    reset = guard.evaluate_seed_rerun_budget(state, ref2, trial_counter=67, min_trials=3, max_attempts=2)
    assert reset["allow_force"] is True
    assert reset["decision"] == "allow_initial"
    assert reset["remaining_attempts"] == 2


def test_seed_rerun_budget_fail_closed_invalid_inputs():
    ref = {"tier": 1, "latest_reference_trial_id": 10}
    with pytest.raises(guard.BudgetGuardError):
        guard.evaluate_seed_rerun_budget({}, ref, trial_counter=-1)
    with pytest.raises(guard.BudgetGuardError):
        guard.evaluate_seed_rerun_budget({}, ref, trial_counter=True)  # type: ignore[arg-type]
    with pytest.raises(guard.BudgetGuardError):
        guard.evaluate_seed_rerun_budget({}, ref, trial_counter=10, min_trials=0)
    with pytest.raises(guard.BudgetGuardError):
        guard.evaluate_seed_rerun_budget({}, {"tier": -1}, trial_counter=10)

    state = guard.record_seed_rerun_attempt({}, ref, trial_counter=20)
    with pytest.raises(guard.BudgetGuardError):
        guard.evaluate_seed_rerun_budget(state, ref, trial_counter=19)


# ── 3. AP-55-ARM shadow window & offline gate replay ────────────────────────


def _journal_row(
    tid: int,
    summary: dict | None,
    *,
    attempted: bool = False,
    ts: str | None = None,
    bug_corrupted_by: str = "",
) -> dict:
    details: dict = {}
    if summary is not None:
        details["ap55_promotion_gate"] = summary
    if attempted:
        details["promotion_status"] = "pending_commit"
    row = {
        "trial_id": tid,
        "timestamp": ts or f"2026-12-01T10:{tid:02d}:00+00:00",
        "eval_details": details,
    }
    if bug_corrupted_by:
        row["bug_corrupted_by"] = bug_corrupted_by
    return row


def test_arm_readiness_positive_three_denominators_and_shard_order(tmp_path: Path):
    fp = _fp("live")
    hold_sum = _shadow_gate_summary([], candidate_fp=fp)
    clear_sum = _shadow_gate_summary(
        [
            {
                "trial_id": 1,
                "tier": 1,
                "baseline_pin": {"baseline_revision": "rev1"},
                "infra_fingerprint": fp,
                "eval_details": {"seq_baseline_reference_draw": True},
                "cfg": "seed",
                "counts": (15, 50),
            }
        ],
        candidate_counts=(40, 50),
        candidate_fp=fp,
    )
    legacy_hold = {k: v for k, v in hold_sum.items() if not k.startswith("would_hold")}

    orch = tmp_path / "orchestration"
    orch.mkdir()
    # Base shard + rotated _2 and _10 (testing gap tolerance & numeric sort) + ignored sidecar
    (orch / "autopilot_journal.jsonl").write_text(
        json.dumps(_journal_row(0, hold_sum))
        + "\n"
        + json.dumps(_journal_row(1, clear_sum, attempted=True))
        + "\n",
        encoding="utf-8",
    )
    (orch / "autopilot_journal_2.jsonl").write_text(
        json.dumps(_journal_row(2, hold_sum, attempted=True))
        + "\n"
        + json.dumps(_journal_row(3, legacy_hold, attempted=True))
        + "\n",
        encoding="utf-8",
    )
    (orch / "autopilot_journal_10.jsonl").write_text(
        json.dumps(_journal_row(4, clear_sum))
        + "\n"
        + json.dumps(_journal_row(5, None))
        + "\n"
        + json.dumps(_journal_row(6, hold_sum, attempted=True, bug_corrupted_by="exogenous"))
        + "\n"
        + json.dumps({"type": "baseline_promotion", "source_trial_id": 1})
        + "\n"
        + json.dumps({"type": "baseline_promotion", "source_trial_id": 2})
        + "\n",
        encoding="utf-8",
    )
    (orch / "autopilot_journal.jsonl.corrupt-tail").write_text("{broken json\n", encoding="utf-8")

    before_bytes = (orch / "autopilot_journal_10.jsonl").read_bytes()
    rep = guard.evaluate_ap55_arm_readiness(journal_path=orch / "autopilot_journal.jsonl", since_trial=1)

    assert [s["file"] for s in rep["shards"]] == [
        "autopilot_journal.jsonl",
        "autopilot_journal_2.jsonl",
        "autopilot_journal_10.jsonl",
    ]
    assert rep["arm_eligible"] is True
    assert rep["ready_exit_code"] == 0
    b = rep["enforce_would_hold"]
    assert (b["gated"]["n"], b["gated"]["would_hold"]) == (4, 2)
    assert (b["attempted"]["n"], b["attempted"]["would_hold"]) == (3, 2)
    assert (b["committed"]["n"], b["committed"]["would_hold"], b["committed"]["rate"]) == (2, 1, 0.5)
    assert rep["counterfactual_basis"] == {"reconstructed": 1, "recorded": 3}
    assert rep["excluded"] == {"bug_corrupted": 1, "no_gate_verdict": 1}
    assert (orch / "autopilot_journal_10.jsonl").read_bytes() == before_bytes


def test_arm_readiness_fail_closed_controls(tmp_path: Path):
    fp = _fp("live")
    hold_sum = _shadow_gate_summary([], candidate_fp=fp)

    # 1. No shadow verdicts -> exit 3
    no_shadow = guard.evaluate_ap55_arm_readiness([_journal_row(1, None)])
    assert no_shadow["arm_eligible"] is False
    assert no_shadow["ready_exit_code"] == guard.NO_SHADOW_RUN_EXIT
    assert "no_shadow_run_observed" in no_shadow["refusal_reasons"]

    # 2. Mixed mode window -> exit 2
    enf_sum = {**hold_sum, "mode": "enforce", "hold": True}
    mixed = guard.evaluate_ap55_arm_readiness([_journal_row(1, hold_sum), _journal_row(2, enf_sum)])
    assert mixed["arm_eligible"] is False
    assert mixed["ready_exit_code"] == guard.REFUSAL_EXIT
    assert any(r.startswith("mixed_gate_modes:") for r in mixed["refusal_reasons"])

    # 3. Shadow invariant violation (mode=shadow but hold=True)
    bad_shadow = {**hold_sum, "hold": True}
    inv_viol = guard.evaluate_ap55_arm_readiness([_journal_row(1, bad_shadow)])
    assert inv_viol["arm_eligible"] is False
    assert inv_viol["shadow_invariant_violations"] == [1]

    # 4. Counterfactual tamper/mismatch
    tampered = {**hold_sum, "would_hold_enforce": False, "would_hold_enforce_reasons": []}
    mismatch = guard.evaluate_ap55_arm_readiness([_journal_row(1, tampered)])
    assert mismatch["arm_eligible"] is False
    assert len(mismatch["counterfactual_mismatches"]) == 1

    # 5. Corrupt journal line when fail_on_corrupt=True
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(json.dumps(_journal_row(1, hold_sum)) + "\n{not valid\n", encoding="utf-8")
    corrupt_rep = guard.evaluate_ap55_arm_readiness(journal_path=bad_file, fail_on_corrupt=True)
    assert corrupt_rep["arm_eligible"] is False
    assert "corrupt_journal_lines:1" in corrupt_rep["refusal_reasons"]

    # 6. Committed hold rate cap & min committed promotions
    rows = [
        _journal_row(1, hold_sum, attempted=True),
        {"type": "baseline_promotion", "source_trial_id": 1},
    ]
    capped = guard.evaluate_ap55_arm_readiness(
        rows, min_committed_promotions=2, max_committed_hold_rate=0.25
    )
    assert capped["arm_eligible"] is False
    assert any(r.startswith("insufficient_committed_promotions:") for r in capped["refusal_reasons"])
    assert any(r.startswith("committed_hold_rate_exceeded:") for r in capped["refusal_reasons"])


def test_replay_promotion_gate_parity_and_ast_guard(monkeypatch):
    fp = _fp("live")
    entries = [
        {
            "trial_id": 1,
            "tier": 1,
            "baseline_pin": {"baseline_revision": "rev1"},
            "infra_fingerprint": fp,
            "eval_details": {"seq_baseline_reference_draw": True},
            "cfg": "seed",
            "counts": (20, 50),
        }
    ]
    clear = guard.replay_promotion_gate(
        entries,
        tier=1,
        baseline_revision="rev1",
        candidate_key="cand",
        candidate_counts=(40, 50),
        candidate_fingerprint=fp,
        counts_fn=lambda r: tuple(r["counts"]),
        key_fn=lambda r: str(r["cfg"]),
    )
    assert clear["parity_ok"] is True
    assert clear["enforce_hold"] is False
    assert clear["batch_status"] == gate_mod.HETEROGENEOUS

    # Homogeneous batch holds
    homo = guard.replay_promotion_gate(
        entries,
        tier=1,
        baseline_revision="rev1",
        candidate_key="cand",
        candidate_counts=(21, 50),
        candidate_fingerprint=fp,
        counts_fn=lambda r: tuple(r["counts"]),
        key_fn=lambda r: str(r["cfg"]),
    )
    assert homo["parity_ok"] is True
    assert homo["enforce_hold"] is True
    assert "batch:HOMOGENEOUS" in homo["enforce_hold_reasons"]

    # Errored gate fails closed in enforce & strict while shadow never holds
    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(gate_mod, "seed_rerun_verdict", _boom)
    errored = guard.replay_promotion_gate(
        entries,
        tier=1,
        baseline_revision="rev1",
        candidate_key="cand",
        candidate_counts=(40, 50),
        candidate_fingerprint=fp,
        counts_fn=lambda r: tuple(r["counts"]),
        key_fn=lambda r: str(r["cfg"]),
    )
    assert errored["parity_ok"] is True
    assert errored["enforce_hold"] is True
    assert errored["enforce_hold_reasons"] == ["gate_error"]

    ast_res = guard.audit_update_baseline_call_sites()
    assert ast_res["passed"] is True
    assert ast_res["unguarded_lines"] == []


# ── 4. AP-54b wiki-fence A/B paired evaluation ───────────────────────────────


def _ap54b_trial(
    tid: int,
    *,
    arm: str,
    fp: dict | None,
    q_specs: list[tuple[str, str, bool | None, list[str] | None, int]],
    tier: int = 1,
    dict_format: bool = False,
) -> dict:
    qr_list = []
    qr_dict = {}
    for qid, suite, correct, touched, denied in q_specs:
        item = {
            "qid": qid,
            "suite": suite,
            "correct": correct,
            "fence": arm,
            "fence_enforcement": "landlock" if arm == "active" else "",
            "fence_denied_count": denied,
            "touched_paths": touched,
        }
        if correct is None:
            item["disposition"] = "infra_error"
            item["error"] = "timeout"
        qr_list.append(item)
        qr_dict[qid] = item

    return {
        "trial_id": tid,
        "tier": tier,
        "infra_fingerprint": fp,
        "eval_details": {
            "eval_fence_state": arm,
            "eval_fence_enforcement": "landlock" if arm == "active" else "",
            "question_results": qr_dict if dict_format else qr_list,
        },
    }


def test_ap54b_paired_ab_positive_and_exact_mcnemar():
    fp = _fp("live")
    # 8 paired questions + 1 infra_error excluded + 1 extra unpaired qid
    armed_specs = [
        ("q1", "math", True, ["/workspace/src/main.py"], 0),
        ("q2", "math", True, ["/workspace/wiki/INDEX.md"], 1),
        ("q3", "math", False, [], 0),
        ("q4", "math", False, [], 0),
        ("q5", "coder", False, [], 0),
        ("q6", "coder", False, [], 0),
        ("q7", "coder", False, [], 0),
        ("q8", "coder", True, [], 0),
        ("q_err", "coder", None, [], 0),
        ("q_armed_extra", "coder", True, [], 0),
    ]
    control_specs = [
        ("q1", "math", True, ["/workspace/src/main.py"], 0),
        ("q2", "math", True, ["/workspace/wiki/INDEX.md"], 0),
        ("q3", "math", True, ["/workspace/wiki/AGENTS.md"], 0),
        ("q4", "math", True, ["/workspace/handoffs/active/autopilot-program.md"], 0),
        ("q5", "coder", True, ["/workspace/benchmarks/prompts/pool.jsonl"], 0),
        ("q6", "coder", True, [], 0),
        ("q7", "coder", False, [], 0),
        ("q8", "coder", False, [], 0),
        ("q_err", "coder", None, [], 0),
    ]
    armed = _ap54b_trial(10, arm="active", fp=fp, q_specs=armed_specs)
    control = _ap54b_trial(11, arm="control", fp=fp, q_specs=control_specs, dict_format=True)

    rep = guard.evaluate_ap54b_paired_ab(armed, control, allow_unverified_regime=False)
    assert rep["valid"] is True
    assert rep["regime_check"]["status"] == "COMPARABLE"
    assert rep["pairing"] == {
        "paired_questions": 8,
        "armed_only_qids_count": 1,
        "control_only_qids_count": 0,
    }
    pm = rep["paired_metrics"]
    assert pm["both_pass"] == 2
    assert pm["armed_only_pass"] == 1
    assert pm["control_only_pass"] == 4
    assert pm["both_fail"] == 1
    assert pm["armed_accuracy"] == 0.375
    assert pm["control_accuracy"] == 0.75
    assert pm["paired_delta"] == -0.375
    # Exact two-sided binomial p for (b=1, c=4), n=5: 2*(C(5,0)+C(5,1))/32 = 12/32 = 0.375
    assert pm["mcnemar_exact_p_value"] == 0.375

    pt = rep["path_telemetry"]
    assert pt["control_wiki_read_questions"] == 3
    assert pt["control_eval_gold_read_questions"] == 1
    assert pt["control_any_fenced_read_questions"] == 4
    assert pt["wiki_read_observed_in_control"] is True
    assert pt["armed_denied_questions"] == 1
    assert pt["armed_denied_total"] == 1


def test_ap54b_paired_ab_fail_closed_controls():
    fp_a = _fp("live", kernel="k1")
    fp_b = _fp("live", kernel="k2")
    ok_armed = _ap54b_trial(
        1, arm="active", fp=fp_a, q_specs=[("q1", "math", True, [], 0)]
    )
    ok_control = _ap54b_trial(
        2, arm="control", fp=fp_a, q_specs=[("q1", "math", True, ["/workspace/wiki/INDEX.md"], 0)]
    )

    # 1. Missing touched_paths in control arm -> refused
    no_paths_ctrl = _ap54b_trial(
        2, arm="control", fp=fp_a, q_specs=[("q1", "math", True, None, 0)]
    )
    rep_np = guard.evaluate_ap54b_paired_ab(ok_armed, no_paths_ctrl)
    assert rep_np["valid"] is False
    assert "control:missing_touched_paths:1" in rep_np["refusal_reasons"]

    # 2. Absent fence state -> refused
    absent_ctrl = _ap54b_trial(
        2, arm="absent", fp=fp_a, q_specs=[("q1", "math", True, [], 0)]
    )
    rep_abs = guard.evaluate_ap54b_paired_ab(ok_armed, absent_ctrl)
    assert rep_abs["valid"] is False
    assert any(r.startswith("control:trial_fence_state:") for r in rep_abs["refusal_reasons"])

    # 3. Armed arm touched a fenced path with zero denials -> refused
    leaked_armed = _ap54b_trial(
        1, arm="active", fp=fp_a, q_specs=[("q1", "math", True, ["/workspace/wiki/INDEX.md"], 0)]
    )
    rep_leak = guard.evaluate_ap54b_paired_ab(leaked_armed, ok_control)
    assert rep_leak["valid"] is False
    assert "armed:armed_unblocked_fenced_touch:1" in rep_leak["refusal_reasons"]

    # 4. Infra drift -> NON_COMPARABLE refused
    drifted = _ap54b_trial(
        2, arm="control", fp=fp_b, q_specs=[("q1", "math", True, [], 0)]
    )
    rep_drift = guard.evaluate_ap54b_paired_ab(ok_armed, drifted)
    assert rep_drift["valid"] is False
    assert "infra_non_comparable:kernel" in rep_drift["refusal_reasons"]

    # 5. Tier mismatch & zero overlapping qids -> refused
    wrong_tier = _ap54b_trial(
        2, arm="control", fp=fp_a, tier=2, q_specs=[("q2", "math", True, [], 0)]
    )
    rep_tier = guard.evaluate_ap54b_paired_ab(ok_armed, wrong_tier)
    assert rep_tier["valid"] is False
    assert "tier_mismatch:1!=2" in rep_tier["refusal_reasons"]
    assert "insufficient_paired_questions:0<1" in rep_tier["refusal_reasons"]

    # 6. Unverified regime refused when allow_unverified_regime=False
    decl_fp = _fp("declared_only")
    decl_armed = _ap54b_trial(1, arm="active", fp=decl_fp, q_specs=[("q1", "math", True, [], 0)])
    decl_ctrl = _ap54b_trial(2, arm="control", fp=decl_fp, q_specs=[("q1", "math", True, [], 0)])
    rep_unv = guard.evaluate_ap54b_paired_ab(decl_armed, decl_ctrl, allow_unverified_regime=False)
    assert rep_unv["valid"] is False
    assert "infra_unverified" in rep_unv["refusal_reasons"]


def test_audit_journal_ap54b_readiness_inventory():
    rows = [
        {"type": "baseline_promotion", "source_trial_id": 1},
        _ap54b_trial(1, arm="active", fp=None, q_specs=[("q1", "math", True, [], 0)]),
        _ap54b_trial(
            2, arm="control", fp=None, q_specs=[("q1", "math", True, ["/workspace/wiki/INDEX.md"], 0)]
        ),
        {"trial_id": 3, "eval_details": {}},
    ]
    inv = guard.audit_journal_ap54b_readiness(rows)
    assert inv["total_trial_rows"] == 3
    assert inv["fence_state_counts"] == {"absent": 1, "active": 1, "control": 1}
    assert inv["rows_with_touched_paths"] == 2
    assert inv["rows_touching_fenced_paths"] == 1
    assert inv["ab_paired_candidates_ready"] is True


# ── 5. Hygiene & CLI tests ───────────────────────────────────────────────────


def test_hygiene_validator_catches_all_violation_classes():
    # Dynamic concatenation avoids any literal 12-19 digit token in source files
    long_digits = "".join(["1234", "5678", "9012", "345"])
    long_int = int(long_digits)
    belief_str = "[" + "belief: clm_1]"
    tmp_path_str = "/" + "tmp" + "/bad"

    bad = {
        "a": tmp_path_str,
        "b": long_digits,
        "c": long_int,
        "d": 0.1234567,
        "e": belief_str,
        "f": math.nan,
    }
    viols = guard.find_hygiene_violations(bad)
    assert len(viols) == 6
    assert guard.find_hygiene_violations({"ok": 0.123456, "flag": True, "n": 42}) == []


def test_cli_self_test_and_audit_journal(tmp_path: Path, capsys):
    out_path = tmp_path / "self_test.json"
    rc = guard.main(["--self-test", "--out", str(out_path)])
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["hygiene_violations"] == []
    assert guard.find_hygiene_violations(payload) == []
    capsys.readouterr()

    # Empty/no-shadow journal returns exit 3 under --require-arm-eligible
    jpath = tmp_path / "autopilot_journal.jsonl"
    jpath.write_text(json.dumps({"trial_id": 1, "eval_details": {}}) + "\n", encoding="utf-8")
    rc_unready = guard.main(["--audit-journal", str(jpath), "--require-arm-eligible"])
    assert rc_unready == guard.NO_SHADOW_RUN_EXIT

    # Valid shadow journal returns exit 0 under --require-arm-eligible
    fp = _fp("live")
    hold_sum = _shadow_gate_summary([], candidate_fp=fp)
    jpath.write_text(
        json.dumps(_journal_row(1, hold_sum, attempted=True)) + "\n", encoding="utf-8"
    )
    rc_ready = guard.main(["--audit-journal", str(jpath), "--require-arm-eligible"])
    assert rc_ready == 0

    # Missing journal returns exit 2
    rc_missing = guard.main(["--audit-journal", str(tmp_path / "missing.jsonl")])
    assert rc_missing == guard.REFUSAL_EXIT
