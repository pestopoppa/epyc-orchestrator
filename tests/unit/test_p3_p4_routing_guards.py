"""Unit tests for P3-3, P3-4, and P4-2 offline non-inference routing guards."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.routing.p3_p4_routing_guards import (
    CANONICAL_CONSULT_SIGNALS,
    ConsultRewardCalibrationError,
    ConsultRewardConfig,
    ConsultTurnOutcome,
    P33ShadowReadinessInput,
    P34SignalRolloutRequest,
    P42CalibrationState,
    StrategyCandidate,
    canonicalize_consult_signal,
    check_payload_hygiene,
    combine_delegation_and_consult_reward,
    compute_consult_reward_head,
    compute_p3_3_calibration_summary,
    evaluate_p3_3_shadow_readiness,
    evaluate_p3_4_regression_and_rollback,
    evaluate_p4_2_calibration_gate,
    evaluate_strategy_retrieval_readiness,
    main,
    project_p4_2_memrl_reward_heads,
    run_self_test,
    sanitize_hygiene_payload,
    summarize_j17_canary_summary,
    validate_p3_4_rollback_handoff,
    validate_p3_4_signal_rollout,
)
from src.trace.harness_schema import ConsultIntegrationQualityRecord


def _sample_turns(
    *,
    tiers: tuple[int, ...] = (2, 3),
    turns_per_tier: int = 10,
    include_false_skip: bool = False,
) -> list[ConsultTurnOutcome]:
    rows: list[ConsultTurnOutcome] = []
    for tier in tiers:
        for idx in range(turns_per_tier):
            tid = f"t{tier}_q{idx:02d}"
            base_ok = idx < (turns_per_tier - 3)
            consult_ok = idx < (turns_per_tier - 2)
            is_skip = idx == (turns_per_tier - 1)
            gated_ok = (not include_false_skip) if is_skip else consult_ok
            if include_false_skip and is_skip:
                consult_ok = True
            rows.append(
                ConsultTurnOutcome(
                    task_id=tid,
                    arm="baseline",
                    tier=tier,
                    task_suite="targeted",
                    passed=base_ok,
                    wall_s=5.0,
                )
            )
            rows.append(
                ConsultTurnOutcome(
                    task_id=tid,
                    arm="always_consult",
                    tier=tier,
                    task_suite="targeted",
                    passed=consult_ok,
                    wall_s=20.0,
                    consult_calls=1,
                    rerun_requests=1 if idx in (turns_per_tier - 3, turns_per_tier - 2) else 0,
                )
            )
            rows.append(
                ConsultTurnOutcome(
                    task_id=tid,
                    arm="targeted_gate",
                    tier=tier,
                    task_suite="targeted",
                    passed=gated_ok,
                    wall_s=15.0 if not is_skip else 5.0,
                    consult_calls=0 if is_skip else 1,
                    consult_skips=1 if is_skip else 0,
                    rerun_requests=1 if (not is_skip and idx == turns_per_tier - 3) else 0,
                    gate_reasons=(
                        ("no_parsed_file_blocks",)
                        if is_skip
                        else (
                            "parser_data_contract_or_compatibility",
                            "hidden_verifier_or_transaction_risk",
                        )
                    ),
                    advice_provided_value=(idx % 2 == 0) if not is_skip else None,
                )
            )
    return rows


def _sample_strategy_candidates() -> list[StrategyCandidate]:
    return [
        StrategyCandidate(
            entry_id="journal-consult-gate-trial-9999",
            species="consult_gate",
            description="superseded corrupted canary",
            insight="consult gate parser data contract T3 targeted review_before_commit",
            metadata={"tier": 3, "task_suite": "targeted", "pareto_status": "frontier"},
            excluded=True,
        ),
        StrategyCandidate(
            entry_id="journal-consult-gate-trial-1251",
            species="consult_gate",
            description="consult_gate_probe T3 targeted: prefer targeted consult gate",
            insight="review_before_commit targeted gate trial=1251 tier=3 task_suite=targeted",
            generalized_content="prefer targeted consult gate for review_before_commit on T3 targeted",
            source_trial_id=1251,
            metadata={
                "tier": 3,
                "task_suite": "targeted",
                "pareto_status": "frontier",
                "gate_reason_counts": {
                    "hidden_verifier_or_transaction_risk": 7,
                    "parser_data_contract_or_compatibility": 5,
                },
            },
        ),
        StrategyCandidate(
            entry_id="journal-frontier-trial-1200",
            species="numeric_trial",
            description="unrelated numeric trial",
            insight="debugbench speed tuning",
            metadata={"tier": 1, "task_suite": "debugbench"},
        ),
    ]


# ─── P3-3 Tests ───────────────────────────────────────────────────────────────


def test_p3_3_calibration_summary_metrics_and_false_skips() -> None:
    turns = _sample_turns(tiers=(2, 3), turns_per_tier=10, include_false_skip=True)
    summary = compute_p3_3_calibration_summary(turns)

    assert summary.covered_tiers == (2, 3)
    assert summary.turns_by_tier == {2: 10, 3: 10}
    assert summary.arms["baseline"].solved_task_quality == 0.7
    assert summary.arms["always_consult"].consult_call_rate == 1.0
    assert summary.arms["targeted_gate"].consult_call_rate == 0.9
    assert summary.arms["targeted_gate"].consult_skips == 2
    assert summary.false_skips == 2
    assert summary.false_skip_rate == 0.1
    assert summary.false_skip_among_skips_rate == 1.0
    assert summary.false_skip_task_ids == ("t2_q09", "t3_q09")
    assert summary.rerun_quality_lift_pp == 100.0
    assert summary.rerun_lift_basis == "matched_baseline_tasks"
    assert summary.advice_value_rate is not None and summary.advice_value_rate > 0.30


def test_p3_3_j17_artifact_summary_replay_if_present() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    summary_path = (
        repo_root
        / "orchestration"
        / "reports"
        / "internal_interaction_j17_ab_20260707T140837Z"
        / "summary.json"
    )
    if not summary_path.is_file():
        pytest.skip("J17 summary artifact not present in worktree")
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    summary = summarize_j17_canary_summary(raw, tier=3, tasks_per_hour_override=171.736)
    assert summary.arms["baseline"].solved_task_quality == 0.7
    assert summary.arms["targeted_gate"].solved_task_quality == 0.8
    assert summary.quality_vs_baseline_pp == 10.0
    assert summary.arms["targeted_gate"].consult_calls == 9
    assert summary.arms["targeted_gate"].consult_skips == 1
    assert summary.arms["targeted_gate"].tasks_per_hour == 171.736
    assert summary.pareto_frontier_vs_always_consult is True

    turns_path = summary_path.parent / "turns.jsonl"
    if turns_path.is_file():
        turn_rows = [
            ConsultTurnOutcome.from_dict(json.loads(line), default_tier=3, default_task_suite="targeted")
            for line in turns_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        turns_summary = compute_p3_3_calibration_summary(turn_rows)
        assert turns_summary.arms["baseline"].passes == 7
        assert turns_summary.arms["always_consult"].passes == 8
        assert turns_summary.arms["targeted_gate"].passes == 8
        assert turns_summary.arms["targeted_gate"].consult_calls == 9
        assert turns_summary.arms["targeted_gate"].consult_skips == 1
        assert turns_summary.false_skips == 0


def test_p3_3_strategy_retrieval_excludes_quarantined_and_surfaces_top_hit() -> None:
    report = evaluate_strategy_retrieval_readiness(
        "consult gate parser data contract T3 targeted review_before_commit",
        _sample_strategy_candidates(),
        expected_entry_id="journal-consult-gate-trial-1251",
    )
    assert report.excluded_count == 1
    assert report.top_hit_id == "journal-consult-gate-trial-1251"
    assert report.top_hit_matched is True
    assert report.within_top_k is True


def test_p3_3_shadow_readiness_fail_closed_and_pass_controls() -> None:
    retrieval_ok = evaluate_strategy_retrieval_readiness(
        "consult gate parser data contract T3 targeted review_before_commit",
        _sample_strategy_candidates(),
        expected_entry_id="journal-consult-gate-trial-1251",
    )

    # Negative control: T3-only and < 168h fails closed
    t3_summary = compute_p3_3_calibration_summary(_sample_turns(tiers=(3,), turns_per_tier=10))
    bad_readiness = evaluate_p3_3_shadow_readiness(
        P33ShadowReadinessInput(
            shadow_hours=12.0,
            calibration_summary=t3_summary,
            strategy_retrieval=retrieval_ok,
        )
    )
    assert bad_readiness.ready is False
    assert "insufficient_shadow_hours" in bad_readiness.blocking_reasons
    assert "missing_tier_2_coverage" in bad_readiness.blocking_reasons

    # Negative control: exact boundary 167.99h still fails, NaN fails
    full_summary = compute_p3_3_calibration_summary(_sample_turns(tiers=(2, 3), turns_per_tier=10))
    sub_week = evaluate_p3_3_shadow_readiness(
        P33ShadowReadinessInput(
            shadow_hours=167.99,
            calibration_summary=full_summary,
            strategy_retrieval=retrieval_ok,
        )
    )
    assert sub_week.ready is False
    assert "insufficient_shadow_hours" in sub_week.blocking_reasons

    nan_hours = evaluate_p3_3_shadow_readiness(
        P33ShadowReadinessInput(
            shadow_hours=float("nan"),
            calibration_summary=full_summary,
            strategy_retrieval=retrieval_ok,
        )
    )
    assert nan_hours.ready is False
    assert "invalid_shadow_hours" in nan_hours.blocking_reasons

    # Positive control: exact 168.0h boundary + T2/T3 passes
    boundary_ok = evaluate_p3_3_shadow_readiness(
        P33ShadowReadinessInput(
            shadow_hours=168.0,
            calibration_summary=full_summary,
            strategy_retrieval=retrieval_ok,
        )
    )
    assert boundary_ok.ready is True
    assert boundary_ok.status == "READY_FOR_P3_4"


def test_p3_3_rejects_invalid_turn_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ConsultTurnOutcome(task_id="", arm="baseline", tier=3)
    with pytest.raises(ValueError, match="tier"):
        ConsultTurnOutcome(task_id="q1", arm="baseline", tier=4)
    with pytest.raises(ValueError, match="wall_s"):
        ConsultTurnOutcome(task_id="q1", arm="baseline", tier=3, wall_s=-1.0)
    with pytest.raises(ValueError, match="Unsupported consult arm"):
        ConsultTurnOutcome(task_id="q1", arm="bogus_arm", tier=3)


# ─── P3-4 Tests ───────────────────────────────────────────────────────────────


def test_p3_4_signal_rollout_enforces_week_gate_and_one_signal_at_a_time() -> None:
    # Negative control 1: < 1 week shadow data blocks even a single signal
    pre_week = validate_p3_4_signal_rollout(
        P34SignalRolloutRequest(
            previous_enforced_signals=(),
            proposed_enforced_signals=("parser_data_contract_or_compatibility",),
            shadow_hours=100.0,
            p3_3_ready=False,
        )
    )
    assert pre_week.allowed is False
    assert "p3_3_shadow_readiness_not_met" in pre_week.blocking_reasons
    assert "p3_3_shadow_week_not_met" in pre_week.blocking_reasons

    # Negative control 2: enabling 2 signals simultaneously is rejected
    two_at_once = validate_p3_4_signal_rollout(
        P34SignalRolloutRequest(
            previous_enforced_signals=(),
            proposed_enforced_signals=(
                "parser_data_contract_or_compatibility",
                "hidden_verifier_or_transaction_risk",
            ),
            shadow_hours=180.0,
            p3_3_ready=True,
        )
    )
    assert two_at_once.allowed is False
    assert "multi_signal_rollout_forbidden" in two_at_once.blocking_reasons

    # Negative control 3: unknown signal rejected fail-closed
    unknown = validate_p3_4_signal_rollout(
        P34SignalRolloutRequest(
            previous_enforced_signals=(),
            proposed_enforced_signals=("invented_signal",),
            shadow_hours=180.0,
            p3_3_ready=True,
        )
    )
    assert unknown.allowed is False
    assert unknown.status == "INVALID_SIGNAL_REJECTED"

    # Negative control 4: unresolved regression blocks adding another signal
    blocked_by_reg = validate_p3_4_signal_rollout(
        P34SignalRolloutRequest(
            previous_enforced_signals=("parser_data_contract_or_compatibility",),
            proposed_enforced_signals=(
                "parser_data_contract_or_compatibility",
                "hidden_verifier_or_transaction_risk",
            ),
            shadow_hours=200.0,
            p3_3_ready=True,
            active_unresolved_regression=True,
        )
    )
    assert blocked_by_reg.allowed is False
    assert "unresolved_regression_blocks_rollout" in blocked_by_reg.blocking_reasons

    # Positive control: enabling exactly 1 signal after >= 168h passes
    ok = validate_p3_4_signal_rollout(
        P34SignalRolloutRequest(
            previous_enforced_signals=(),
            proposed_enforced_signals=("parser_data_contract_or_compatibility",),
            shadow_hours=168.0,
            p3_3_ready=True,
        )
    )
    assert ok.allowed is True
    assert ok.status == "SINGLE_SIGNAL_ENFORCEMENT_ALLOWED"
    assert ok.newly_enabled_signal == "parser_data_contract_or_compatibility"

    # Positive control: pure rollback is always allowed
    rb = validate_p3_4_signal_rollout(
        P34SignalRolloutRequest(
            previous_enforced_signals=("parser_data_contract_or_compatibility",),
            proposed_enforced_signals=(),
            shadow_hours=168.0,
            p3_3_ready=True,
        )
    )
    assert rb.allowed is True
    assert rb.status == "SIGNAL_ROLLBACK_ALLOWED"
    assert rb.rolled_back_signals == ("parser_data_contract_or_compatibility",)


@pytest.mark.parametrize(
    ("base_q", "enf_q", "expect_regressed"),
    [
        (0.80, 0.7901, False),  # 0.99 pp < 1.0 pp
        (0.80, 0.79, True),     # exact 1.00 pp boundary
        (0.81, 0.80, True),     # IEEE-754 0.81 - 0.80 boundary = 1.00 pp
        (0.80, 0.775, True),    # 2.50 pp regression
        (0.80, 0.82, False),    # +2.00 pp improvement
    ],
)
def test_p3_4_regression_threshold_and_explicit_rollback_handoff(
    base_q: float, enf_q: float, expect_regressed: bool
) -> None:
    assessment = evaluate_p3_4_regression_and_rollback(
        signal_under_test="hidden_verifier_or_transaction_risk",
        previous_enforced_signals=(
            "parser_data_contract_or_compatibility",
            "hidden_verifier_or_transaction_risk",
        ),
        baseline_quality=base_q,
        enforced_quality=enf_q,
        n_eval=100,
        eval_slice="code_edit",
    )
    assert assessment.regressed is expect_regressed
    assert assessment.rollback_required is expect_regressed
    assert assessment.enforcement_allowed is (not expect_regressed)

    if expect_regressed:
        assert assessment.handoff is not None
        assert assessment.handoff.signal_rolled_back == "hidden_verifier_or_transaction_risk"
        assert assessment.handoff.reverted_enforced_signals == (
            "parser_data_contract_or_compatibility",
        )
        ok, errs = validate_p3_4_rollback_handoff(assessment, assessment.handoff)
        assert ok is True and errs == ()

        # Negative control: missing or malformed handoff fails validation
        missing_ok, missing_errs = validate_p3_4_rollback_handoff(assessment, None)
        assert missing_ok is False
        assert "missing_explicit_gate_rollback_handoff" in missing_errs
    else:
        assert assessment.handoff is None


def test_p3_4_regression_fails_closed_on_invalid_inputs() -> None:
    bad = evaluate_p3_4_regression_and_rollback(
        signal_under_test="unknown_sig",
        previous_enforced_signals=(),
        baseline_quality=math.nan,
        enforced_quality=0.80,
        n_eval=0,
    )
    assert bad.enforcement_allowed is False
    assert bad.rollback_required is True
    assert "insufficient_eval_samples" in bad.blocking_reasons
    assert "invalid_baseline_quality" in bad.blocking_reasons


def test_canonical_consult_signals_cover_review_gate() -> None:
    for sig in (
        "parser_data_contract_or_compatibility",
        "hidden_verifier_or_transaction_risk",
        "delete_or_removal",
        "multi_file_edit_surface",
        "public_api_registry_or_config_surface",
        "tier_2_hard_workflow",
        "tier_3_hard_workflow",
        "routing_or_blast_radius_risk",
        "difficulty_hard",
        "recent_failure_pressure",
        "hard_benchmark_class",
        "memrl_consult_hint",
    ):
        assert canonicalize_consult_signal(sig) in CANONICAL_CONSULT_SIGNALS


# ─── P4-2 Tests ───────────────────────────────────────────────────────────────


def test_p4_2_consult_reward_head_from_p41_record() -> None:
    p41_rec = ConsultIntegrationQualityRecord(
        advice_adopted_correctly=True,
        issue_catch_rate=0.80,
        false_block_rate=0.05,
        downstream_answer_quality_delta=0.25,
        contention_impact_tax=0.10,
        requester_role="worker_general",
        consult_role="architect_general",
        task_id="t_p41_1",
        session_id="s_p41_1",
        skill="review_before_commit",
    )
    res = compute_consult_reward_head(p41_rec)
    assert res.valid is True
    assert res.head_name == "consult_reward"
    assert res.blended_with_delegation is False
    assert res.delegation_reward_untouched is True
    assert res.consult_reward is not None and 0.5 < res.consult_reward <= 1.0
    assert res.join_keys["task_id"] == "t_p41_1"

    # Negative consult outcome (unadopted, false block, negative quality delta, contention tax)
    bad_rec = {
        "advice_adopted_correctly": False,
        "issue_catch_rate": 0.0,
        "false_block_rate": 0.90,
        "downstream_answer_quality_delta": -0.50,
        "contention_impact_tax": 0.60,
    }
    bad_res = compute_consult_reward_head(bad_rec)
    assert bad_res.valid is True
    assert bad_res.consult_reward is not None and bad_res.consult_reward < 0.0


def test_p4_2_consult_reward_fails_closed_on_empty_or_invalid_metrics() -> None:
    empty_res = compute_consult_reward_head({})
    assert empty_res.valid is False
    assert empty_res.consult_reward is None
    assert empty_res.error == "no_observed_consult_metrics"

    nan_res = compute_consult_reward_head({"issue_catch_rate": float("nan")})
    assert nan_res.valid is False
    assert nan_res.error == "invalid_issue_catch_rate"

    oob_res = compute_consult_reward_head({"false_block_rate": 1.2})
    assert oob_res.valid is False
    assert oob_res.error == "invalid_false_block_rate"

    bad_bool = compute_consult_reward_head({"advice_adopted_correctly": "yes"})
    assert bad_bool.valid is False
    assert bad_bool.error == "invalid_advice_adopted_correctly"


def test_p4_2_forbids_blending_with_delegation_reward_until_calibrated() -> None:
    consult_res = compute_consult_reward_head(
        {
            "advice_adopted_correctly": True,
            "issue_catch_rate": 0.90,
            "false_block_rate": 0.0,
            "downstream_answer_quality_delta": 0.30,
            "contention_impact_tax": 0.05,
        }
    )
    assert consult_res.valid is True

    # Negative control 1: calibration=None
    decision_none = combine_delegation_and_consult_reward(
        0.65, consult_res, calibration=None, requested_blend_weight=0.25
    )
    assert decision_none.blended is False
    assert decision_none.blend_weight_applied == 0.0
    assert decision_none.effective_delegation_reward == 0.65
    assert decision_none.consult_reward == consult_res.consult_reward
    assert decision_none.head_mode == "separate_unblended"

    # Negative control 2: ECE too high / missing tier / <168h
    uncal = P42CalibrationState(
        p3_3_calibrated=True,
        shadow_hours=176.0,
        covered_tiers=(3,),
        sample_count=50,
        ece=0.18,
        positive_advice_value_rate=0.45,
        mean_false_block_rate=0.05,
        calibration_artifact_digest="cal_bad",
    )
    gate = evaluate_p4_2_calibration_gate(uncal)
    assert gate.calibrated is False
    assert "missing_calibrated_tier_2" in gate.blocking_reasons
    assert "calibration_ece_missing_or_exceeded" in gate.blocking_reasons

    # Strict mode raises when uncalibrated blending is attempted
    with pytest.raises(ConsultRewardCalibrationError, match="Uncalibrated"):
        combine_delegation_and_consult_reward(
            0.65,
            consult_res,
            calibration=uncal,
            requested_blend_weight=0.20,
            strict=True,
        )

    # Positive control: calibrated state unlocks bounded blending
    cal_ok = P42CalibrationState(
        p3_3_calibrated=True,
        shadow_hours=168.0,
        covered_tiers=(2, 3),
        sample_count=30,
        ece=0.05,
        positive_advice_value_rate=0.45,
        mean_false_block_rate=0.05,
        calibration_artifact_digest="cal_p3_3_week1",
    )
    projected = project_p4_2_memrl_reward_heads(
        {"advice_adopted_correctly": True, "issue_catch_rate": 0.90},
        delegation_reward=0.60,
        calibration=cal_ok,
        requested_blend_weight=0.20,
    )
    heads = projected["memrl_reward_heads"]
    assert heads["blended"] is True
    assert heads["head_mode"] == "calibrated_blended"
    assert heads["blend_weight_applied"] == 0.2
    assert heads["effective_delegation_reward"] != 0.60

    # Zero blend weight keeps heads separate even when calibrated
    sep = combine_delegation_and_consult_reward(
        0.60, consult_res, calibration=cal_ok, requested_blend_weight=0.0
    )
    assert sep.blended is False
    assert sep.effective_delegation_reward == 0.60
    assert sep.head_mode == "separate_unblended"


def test_p4_2_rejects_excessive_blend_weight_or_bad_config() -> None:
    with pytest.raises(ValueError, match="max_blend_weight"):
        ConsultRewardConfig(max_blend_weight=1.5)
    consult_res = compute_consult_reward_head({"advice_adopted_correctly": True})
    with pytest.raises(ValueError, match="exceeds max_blend_weight"):
        combine_delegation_and_consult_reward(0.5, consult_res, requested_blend_weight=0.75)


# ─── Self-Test CLI & Hygiene Tests ────────────────────────────────────────────


def test_self_test_and_hygiene_cli(capsys: pytest.CaptureFixture[str]) -> None:
    payload = run_self_test()
    assert payload["self_test_passed"] is True
    assert check_payload_hygiene(payload) == []

    rc = main(["--self-test"])
    assert rc == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["self_test_passed"] is True
    assert check_payload_hygiene(parsed) == []


def test_hygiene_checker_catches_forbidden_tokens() -> None:
    bad_digits = {"id": "123456" + "789012"}
    assert "forbidden_12_to_19_digit_token" in check_payload_hygiene(bad_digits)
    bad_tmp = {"path": "/" + "tmp" + "/bad"}
    assert "forbidden_tmp_path_reference" in check_payload_hygiene(bad_tmp)
    bad_belief = {"note": "[belief: clm_demo]"}
    assert "forbidden_vidya_belief_tag" in check_payload_hygiene(bad_belief)
    bad_float = {"x": 0.123456789}
    assert any(v.startswith("float_exceeds_6_decimals") for v in check_payload_hygiene(bad_float))
    rounded = sanitize_hygiene_payload(bad_float)
    assert check_payload_hygiene(rounded) == []
