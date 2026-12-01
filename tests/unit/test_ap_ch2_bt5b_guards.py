"""Unit tests for AP-CH-2 and P17.BT-5b offline guards, trace hook, and replay analyzer."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from scripts.autopilot import ap_ch2_bt5b_guards as g


def _make_bt5a_signal(**overrides) -> dict:
    base = {
        "verdict": "SIGNAL",
        "hinted_trials": 24,
        "follow_trials": 12,
        "oppose_trials": 12,
        "uplift_follow_vs_baseline": 0.25,
        "scrambled_control": {"one_sided_p": 0.002},
    }
    base.update(overrides)
    return base


def _make_candidate(
    cid: str = "cand-1",
    *,
    arm: str = "reset_free",
    trajectories: tuple[str, ...] = ("traj-1",),
    proposer: str = "proposer-a",
    kind: str = "prompt",
    target: str = "frontdoor.prompt",
    before: str = "old text",
    after: str = "new text",
    sig: str = "err:timeout",
    step: int = 10,
    tokens: int = 200,
    tools: int = 1,
    cost: float = 0.01,
    wall: float = 1.0,
) -> g.CandidateEnvelope:
    return g.CandidateEnvelope(
        candidate_id=cid,
        arm=arm,
        source_trajectory_ids=trajectories,
        proposer_identity=proposer,
        component_kind=kind,
        target_id=target,
        before_content=before,
        after_content=after,
        claimed_failure_signature=sig,
        cadence_step=step,
        tokens_used=tokens,
        tool_calls_used=tools,
        cost_usd=cost,
        wall_seconds=wall,
    )


def _make_true_records(n: int = 6, *, policy: str = "reset_on_accept") -> list[dict]:
    cues = [
        "Increase numeric_swarm.temperature relative to 0.3",
        "Decrease repl.turn_token_cap relative to 4096",
        "Expand retrieval.top_k for sparse context",
        "Reduce prompt_preamble verbosity",
    ]
    records = []
    buf = g.FeedbackBuffer(policy=policy, initial_champion_id="champ-0")
    for i in range(n):
        accepted = i in (2, 5)
        champ = buf.champion_id
        fb = cues[i % len(cues)]
        streak = buf.observe(candidate_id=f"c-{i}", feedback_text=fb, accepted=accepted)
        records.append(
            g.build_bt5b_trace_record(
                trial_id=i + 1,
                candidate_id=f"c-{i}",
                champion_id=champ,
                candidate_text=f"candidate artifact text {i}",
                champion_text=f"champion artifact text {champ}",
                preference="candidate" if accepted else "champion",
                feedback_text=fb,
                accepted=accepted,
                streak_index=streak,
                arm="true_feedback",
                buffer_policy=policy,
                scorer_id="rubric-v1",
                era_id="E22-cpu-membw-ddr5-5600-20261129",
            )
        )
    return records


# ---------------------------------------------------------------------------
# AP-CH-2 / AP-CH-1 tests
# ---------------------------------------------------------------------------


def test_authority_proposal_only_enforced_fail_closed():
    ok = g.assert_proposal_only_authority(g.AuthoritySpec())
    assert ok == g.AuthoritySpec()

    with pytest.raises(g.AuthorityEscalationError):
        g.assert_proposal_only_authority(None)

    for flag in (
        "can_write_live_prompts",
        "can_execute_python",
        "can_mutate_skills_or_memory",
        "can_self_select",
        "can_keep_change",
    ):
        with pytest.raises(g.AuthorityEscalationError):
            g.assert_proposal_only_authority(g.AuthoritySpec(**{flag: True}))

    with pytest.raises(g.AuthorityEscalationError):
        g.assert_proposal_only_authority(
            g.AuthoritySpec(), metadata={"exec_python": True}
        )
    with pytest.raises(g.AuthorityEscalationError):
        g.assert_proposal_only_authority({"can_write_live_prompts": False})


def test_cadence_is_declared_experimental_variable_not_default():
    with pytest.raises(g.CadenceConfigError):
        g.validate_cadence_config(None)

    with pytest.raises(g.CadenceConfigError):
        g.validate_cadence_config(
            g.CadenceSpec(arm="reset_free", declared=False, mode="fixed", steps=(10, 20))
        )

    with pytest.raises(g.CadenceConfigError):
        g.validate_cadence_config(
            g.CadenceSpec(arm="episodic", declared=True, mode="fixed", steps=(10, 20))
        )

    with pytest.raises(g.CadenceConfigError):
        g.validate_cadence_config(
            g.CadenceSpec(arm="reset_free", declared=True, mode="episodic_end", steps=(20,))
        )

    with pytest.raises(g.CadenceConfigError):
        g.validate_cadence_config(
            g.CadenceSpec(arm="reset_free", declared=True, mode="fixed", steps=(20, 20))
        )

    declared_upstream = g.build_declared_cadence(
        arm="reset_free",
        mode="piecewise",
        horizon_steps=300,
        early_interval=25,
        late_interval=100,
        transition_step=200,
        rationale="Explicitly testing upstream schedule",
    )
    assert declared_upstream.matches_upstream_25_100() is True

    declared_alt = g.build_declared_cadence(
        arm="reset_free",
        mode="fixed",
        horizon_steps=60,
        fixed_interval=15,
    )
    assert declared_alt.steps == (15, 30, 45, 60)
    assert declared_alt.matches_upstream_25_100() is False


def test_bounded_trajectory_window_slicing_and_validation():
    t1 = g.TrajectoryRecord(
        trajectory_id="t1",
        completed=True,
        steps=(
            g.TrajectoryStep(0, "user", "alpha"),
            g.TrajectoryStep(1, "assistant", "beta", failed=True, error_signature="err:x"),
        ),
    )
    t2 = g.TrajectoryRecord(
        trajectory_id="t2",
        completed=True,
        steps=(
            g.TrajectoryStep(0, "user", "gamma"),
            g.TrajectoryStep(1, "assistant", "delta-1234567890"),
        ),
    )
    win = g.build_bounded_trajectory_window([t1, t2], max_window_steps=3, max_window_chars=25)
    assert win.source_trajectory_ids == ("t1", "t2")
    assert win.truncated is True
    assert win.total_chars <= 25
    assert win.steps[-1].content == "delta-1234567890"

    incomplete = g.TrajectoryRecord(
        trajectory_id="t3", completed=False, steps=(g.TrajectoryStep(0, "user", "x"),)
    )
    with pytest.raises(g.SchemaValidationError):
        g.build_bounded_trajectory_window([incomplete], max_window_steps=5, max_window_chars=100)


def test_candidate_envelope_and_reset_free_adapter_default_off_and_capping():
    for kind in g.COMPONENT_KINDS:
        env = g.validate_candidate_envelope(_make_candidate(kind=kind))
        assert env.component_kind == kind

    with pytest.raises(g.SchemaValidationError):
        g.validate_candidate_envelope(_make_candidate(kind="invalid_kind"))

    with pytest.raises(g.SchemaValidationError):
        g.validate_candidate_envelope(_make_candidate(before="same", after="same"))

    cadence = g.build_declared_cadence(
        arm="reset_free", mode="fixed", horizon_steps=40, fixed_interval=10
    )
    traj = g.TrajectoryRecord(
        trajectory_id="traj-1",
        completed=True,
        steps=(g.TrajectoryStep(0, "user", "solve"),),
    )

    disabled = g.ResetFreeProposalAdapter(
        enabled=False, cadence=cadence, proposer_identity="proposer-a"
    )
    res_off = disabled.process_window([traj], [_make_candidate()])
    assert res_off["enabled"] is False
    assert res_off["emitted"] == []

    adapter = g.ResetFreeProposalAdapter(
        enabled=True,
        cadence=cadence,
        proposer_identity="proposer-a",
        max_equivalent_proposals=1,
    )
    c1 = _make_candidate("c1", step=10, after="patch A")
    c2 = _make_candidate("c2", step=20, after="patch B")
    c3_osc = _make_candidate("c3", step=30, before="patch B", after="patch A")
    out = adapter.process_window([traj], [c1, c2, c3_osc])
    assert len(out["emitted"]) == 2
    assert out["duplicate_capped_events"] == 1
    assert out["oscillation_events"] == 1


def test_equal_budget_parity_rejects_every_mismatch():
    rf_cad = g.build_declared_cadence(
        arm="reset_free", mode="fixed", horizon_steps=40, fixed_interval=20
    )
    ep_cad = g.build_declared_cadence(
        arm="episodic", mode="episodic_end", steps=(40,)
    )
    base_kw = dict(
        trajectory_ids=("traj-1",),
        proposer_model="proposer-a",
        proposer_token_budget=1000,
        proposer_tool_budget=4,
        candidate_schema_version=g.CANDIDATE_ENVELOPE_SCHEMA_VERSION,
        evaluator_id="eval-v1",
        held_out_task_ids=("h1", "h2"),
    )
    rf = g.ArmProtocolSpec(arm="reset_free", cadence=rf_cad, **base_kw)
    ep = g.ArmProtocolSpec(arm="episodic", cadence=ep_cad, **base_kw)
    assert g.verify_equal_budget_parity(rf, ep)["parity_verified"] is True

    mismatches = [
        {"trajectory_ids": ("traj-2",)},
        {"proposer_model": "proposer-b"},
        {"proposer_token_budget": 1001},
        {"proposer_tool_budget": 5},
        {"candidate_schema_version": "other.v2"},
        {"evaluator_id": "eval-v2"},
        {"held_out_task_ids": ("h1", "h3")},
    ]
    for patch in mismatches:
        bad_kw = dict(base_kw, **patch)
        bad_ep = g.ArmProtocolSpec(arm="episodic", cadence=ep_cad, **bad_kw)
        with pytest.raises(g.EqualBudgetParityError):
            g.verify_equal_budget_parity(rf, bad_ep)


def test_evaluate_ap_ch2_comparison_metrics_and_budget_overrun():
    rf_cad = g.build_declared_cadence(
        arm="reset_free", mode="fixed", horizon_steps=40, fixed_interval=20
    )
    ep_cad = g.build_declared_cadence(
        arm="episodic", mode="episodic_end", steps=(40,)
    )
    rf_spec = g.ArmProtocolSpec(
        arm="reset_free",
        trajectory_ids=("traj-1",),
        proposer_model="proposer-a",
        proposer_token_budget=1000,
        proposer_tool_budget=4,
        candidate_schema_version=g.CANDIDATE_ENVELOPE_SCHEMA_VERSION,
        evaluator_id="eval-v1",
        held_out_task_ids=("h1", "h2"),
        cadence=rf_cad,
    )
    ep_spec = g.ArmProtocolSpec(
        arm="episodic",
        trajectory_ids=("traj-1",),
        proposer_model="proposer-a",
        proposer_token_budget=1000,
        proposer_tool_budget=4,
        candidate_schema_version=g.CANDIDATE_ENVELOPE_SCHEMA_VERSION,
        evaluator_id="eval-v1",
        held_out_task_ids=("h1", "h2"),
        cadence=ep_cad,
    )
    baseline = {"h1": 0.5, "h2": 0.6}
    rf_attempts = [
        g.ProposalAttempt(
            _make_candidate("rf1", step=20, tokens=400, tools=1, cost=0.02, wall=1.5),
            held_out_scores={"h1": 0.7, "h2": 0.5},  # h2 regresses by -0.1
            eval_cost_usd=0.01,
            eval_wall_seconds=1.0,
        ),
        g.ProposalAttempt(
            _make_candidate("rf2", step=40, tokens=400, tools=1, before="x", after="x"),
        ),
    ]
    ep_attempts = [
        g.ProposalAttempt(
            _make_candidate("ep1", arm="episodic", step=40, tokens=500, tools=2, cost=0.03, wall=2.0),
            held_out_scores={"h1": 0.6, "h2": 0.7},
            eval_cost_usd=0.01,
            eval_wall_seconds=1.0,
        ),
    ]

    rep = g.evaluate_ap_ch2_comparison(
        reset_free_spec=rf_spec,
        reset_free_attempts=rf_attempts,
        episodic_spec=ep_spec,
        episodic_attempts=ep_attempts,
        baseline_held_out_scores=baseline,
    )
    assert rep["reset_free"]["valid_candidate_rate"] == 0.5
    assert rep["reset_free"]["invalid_breakdown"]["noop"] == 1
    assert rep["reset_free"]["regressions"]["task_events"] == 1
    assert rep["reset_free"]["regressions"]["worst_regression_delta"] == -0.1
    assert rep["episodic"]["valid_candidate_rate"] == 1.0
    assert rep["episodic"]["held_out_lift_best"] == 0.1
    assert rep["upstream_cadence_is_default"] is False
    assert rep["live_autopilot_resumed"] is False
    assert rep["acceptance_policy_changed"] is False

    # Token budget overrun, tool budget overrun, and held-out task mismatch must fail closed
    over_budget = [
        g.ProposalAttempt(
            _make_candidate("rf-over", step=20, tokens=1001, tools=1),
            held_out_scores={"h1": 0.7, "h2": 0.7},
        )
    ]
    with pytest.raises(g.EqualBudgetParityError):
        g.evaluate_ap_ch2_comparison(
            reset_free_spec=rf_spec,
            reset_free_attempts=over_budget,
            episodic_spec=ep_spec,
            episodic_attempts=ep_attempts,
            baseline_held_out_scores=baseline,
        )

    over_tools = [
        g.ProposalAttempt(
            _make_candidate("rf-tools", step=20, tokens=100, tools=5),
            held_out_scores={"h1": 0.7, "h2": 0.7},
        )
    ]
    with pytest.raises(g.EqualBudgetParityError):
        g.evaluate_ap_ch2_comparison(
            reset_free_spec=rf_spec,
            reset_free_attempts=over_tools,
            episodic_spec=ep_spec,
            episodic_attempts=ep_attempts,
            baseline_held_out_scores=baseline,
        )

    partial_tasks = [
        g.ProposalAttempt(
            _make_candidate("rf-partial", step=20, tokens=100, tools=1),
            held_out_scores={"h1": 0.7},
        )
    ]
    with pytest.raises(g.EqualBudgetParityError):
        g.evaluate_ap_ch2_comparison(
            reset_free_spec=rf_spec,
            reset_free_attempts=partial_tasks,
            episodic_spec=ep_spec,
            episodic_attempts=ep_attempts,
            baseline_held_out_scores=baseline,
        )


def test_ap_ch2_oscillation_on_revert_to_initial_before_content():
    rf_cad = g.build_declared_cadence(
        arm="reset_free", mode="fixed", horizon_steps=40, fixed_interval=20
    )
    ep_cad = g.build_declared_cadence(
        arm="episodic", mode="episodic_end", steps=(40,)
    )
    rf_spec = g.ArmProtocolSpec(
        arm="reset_free",
        trajectory_ids=("traj-1",),
        proposer_model="proposer-a",
        proposer_token_budget=2000,
        proposer_tool_budget=8,
        candidate_schema_version=g.CANDIDATE_ENVELOPE_SCHEMA_VERSION,
        evaluator_id="eval-v1",
        held_out_task_ids=("h1",),
        cadence=rf_cad,
    )
    ep_spec = g.ArmProtocolSpec(
        arm="episodic",
        trajectory_ids=("traj-1",),
        proposer_model="proposer-a",
        proposer_token_budget=2000,
        proposer_tool_budget=8,
        candidate_schema_version=g.CANDIDATE_ENVELOPE_SCHEMA_VERSION,
        evaluator_id="eval-v1",
        held_out_task_ids=("h1",),
        cadence=ep_cad,
    )
    rf_attempts = [
        g.ProposalAttempt(_make_candidate("c1", step=20, before="state A", after="state B")),
        g.ProposalAttempt(_make_candidate("c2", step=40, before="state B", after="state A")),
    ]
    ep_attempts = [
        g.ProposalAttempt(
            _make_candidate("e1", arm="episodic", step=40, before="state A", after="state B")
        ),
    ]
    rep = g.evaluate_ap_ch2_comparison(
        reset_free_spec=rf_spec,
        reset_free_attempts=rf_attempts,
        episodic_spec=ep_spec,
        episodic_attempts=ep_attempts,
        baseline_held_out_scores={"h1": 0.5},
    )
    assert rep["reset_free"]["oscillation_count"] == 1
    assert rep["reset_free"]["duplicate_or_oscillation_rate"] == 0.5


# ---------------------------------------------------------------------------
# P17.BT-5b (+ BT-5a Gate + BT-5c Pair Content) tests
# ---------------------------------------------------------------------------


def test_bt5a_signal_gate_boundaries():
    assert g.verify_bt5a_signal_gate(_make_bt5a_signal())["allowed"] is True
    nested = {"backtest": {"quality": _make_bt5a_signal()}}
    assert g.verify_bt5a_signal_gate(nested)["allowed"] is True

    bad_cases = [
        None,
        _make_bt5a_signal(verdict="INCONCLUSIVE_INSUFFICIENT_COVERAGE"),
        _make_bt5a_signal(verdict="NO_SIGNAL"),
        _make_bt5a_signal(hinted_trials=19),
        _make_bt5a_signal(follow_trials=7),
        _make_bt5a_signal(oppose_trials=7),
        _make_bt5a_signal(uplift_follow_vs_baseline=0.0999),
        _make_bt5a_signal(scrambled_control={"one_sided_p": 0.0501}),
    ]
    for bad in bad_cases:
        with pytest.raises(g.BT5AGateClosedError):
            g.verify_bt5a_signal_gate(bad, fail_closed=True)
        res = g.verify_bt5a_signal_gate(bad, fail_closed=False)
        assert res["allowed"] is False


def test_classify_feedback_tier_and_buffer_policies():
    d_pos = g.classify_feedback_tier("Increase temperature for diversity")
    assert d_pos["tier"] == "directional" and d_pos["sign"] == 1
    d_neg = g.classify_feedback_tier("Decrease turn_token_cap")
    assert d_neg["tier"] == "directional" and d_neg["sign"] == -1
    nd = g.classify_feedback_tier("Adjust temperature carefully", target_param="temperature")
    assert nd["tier"] == "non_directional" and nd["sign"] == 0
    sc = g.classify_feedback_tier("Score was 0.42")
    assert sc["tier"] == "scalar" and sc["sign"] == 0

    with pytest.raises(g.SchemaValidationError):
        g.classify_feedback_tier("Decrease cap", explicit_sign=1)

    reset_buf = g.FeedbackBuffer(policy="reset_on_accept", initial_champion_id="ch-0")
    assert reset_buf.observe(candidate_id="c1", feedback_text="fb1", accepted=False) == 0
    assert reset_buf.observe(candidate_id="c2", feedback_text="fb2", accepted=False) == 1
    assert len(reset_buf.active_items()) == 2
    assert reset_buf.observe(candidate_id="c3", feedback_text="fb3", accepted=True) == 2
    assert reset_buf.champion_id == "c3"
    assert reset_buf.streak_index == 0
    assert reset_buf.active_items() == ()

    acc_buf = g.FeedbackBuffer(
        policy="accumulate_subsample", initial_champion_id="ch-0", max_items=2, seed=7
    )
    acc_buf.observe(candidate_id="c1", feedback_text="fb1", accepted=False)
    acc_buf.observe(candidate_id="c2", feedback_text="fb2", accepted=True)
    acc_buf.observe(candidate_id="c3", feedback_text="fb3", accepted=False)
    assert len(acc_buf.active_items()) == 2


def test_bt5b_trace_hook_writes_bt5c_pair_content_and_verifies_integrity(tmp_path: Path):
    log_path = tmp_path / "bt5b_trace.jsonl"
    with pytest.raises(g.BT5AGateClosedError):
        g.BT5BTraceHookWriter(
            log_path,
            bt5a_summary=_make_bt5a_signal(verdict="NO_SIGNAL"),
            buffer_policy="reset_on_accept",
            scorer_id="rubric-v1",
            era_id="E22-cpu-membw-ddr5-5600-20261129",
        )

    writer = g.BT5BTraceHookWriter(
        log_path,
        bt5a_summary=_make_bt5a_signal(),
        buffer_policy="reset_on_accept",
        scorer_id="rubric-v1",
        era_id="E22-cpu-membw-ddr5-5600-20261129",
    )
    rec = writer.append_record(
        trial_id=1,
        candidate_id="cand-1",
        champion_id="champ-0",
        candidate_text="new prompt artifact body",
        champion_text="old prompt artifact body",
        preference="candidate",
        feedback_text="Increase specificity on edge cases",
        accepted=True,
        streak_index=0,
        arm="true_feedback",
    )
    assert rec["winner_candidate_id"] == "cand-1"
    assert rec["loser_candidate_id"] == "champ-0"
    assert rec["winner_text"] == "new prompt artifact body"
    assert rec["loser_text"] == "old prompt artifact body"

    loaded = g.read_bt5b_trace_log(log_path)
    assert len(loaded) == 1
    assert loaded[0]["record_sha256"] == rec["record_sha256"]

    # Tampering must fail closed
    tampered = dict(rec)
    tampered["winner_text"] = "tampered text"
    log_path.write_text(json.dumps(tampered) + "\n", encoding="utf-8")
    with pytest.raises(g.TraceHookIntegrityError):
        g.read_bt5b_trace_log(log_path)

    # Empty winner/loser text or inconsistent accepted/preference must fail closed
    with pytest.raises(g.TraceHookIntegrityError):
        g.build_bt5b_trace_record(
            trial_id=2,
            candidate_id="c2",
            champion_id="ch0",
            candidate_text="",
            champion_text="champ text",
            preference="candidate",
            feedback_text="Increase clarity",
            accepted=True,
            streak_index=0,
            arm="true_feedback",
            buffer_policy="reset_on_accept",
            scorer_id="rubric-v1",
            era_id="E22-cpu-membw-ddr5-5600-20261129",
        )
    with pytest.raises(g.TraceHookIntegrityError):
        g.build_bt5b_trace_record(
            trial_id=3,
            candidate_id="c3",
            champion_id="ch0",
            candidate_text="c3 text",
            champion_text="champ text",
            preference="champion",
            feedback_text="Increase clarity",
            accepted=True,
            streak_index=0,
            arm="true_feedback",
            buffer_policy="reset_on_accept",
            scorer_id="rubric-v1",
            era_id="E22-cpu-membw-ddr5-5600-20261129",
        )


def test_bt5b_scrambled_control_and_400_comparison_acceptance_boundaries():
    true_recs = _make_true_records(8)
    scram_recs = g.build_scrambled_feedback_arm(true_recs, seed=42)
    assert all(
        a["feedback_text"] != b["feedback_text"] for a, b in zip(true_recs, scram_recs)
    )

    with pytest.raises(g.ScrambledControlError):
        g.evaluate_bt5b_pilot(
            [],
            bt5a_summary=_make_bt5a_signal(),
            true_arm_records=true_recs,
            scrambled_arm_records=None,
        )

    # Identical (unscrambled) feedback must be rejected
    fake_scram = [dict(r, arm="scrambled_feedback") for r in true_recs]
    for r in fake_scram:
        body = {k: v for k, v in r.items() if k != "record_sha256"}
        r["record_sha256"] = g._canonical_sha256(body)
    with pytest.raises(g.ScrambledControlError):
        g.evaluate_bt5b_pilot(
            [],
            bt5a_summary=_make_bt5a_signal(),
            true_arm_records=true_recs,
            scrambled_arm_records=fake_scram,
        )

    # 324 / 400 = 0.81 exact acceptance pass
    pass_cmps = [
        g.BT5BAlignmentComparison(
            comparison_id=f"p-{i}",
            true_candidate_id=f"c-{i % 8}",
            scrambled_candidate_id=f"s-{i % 8}",
            preferred_arm="true_feedback" if i < 324 else "scrambled_feedback",
        )
        for i in range(400)
    ]
    res_pass = g.evaluate_bt5b_pilot(
        pass_cmps,
        bt5a_summary=_make_bt5a_signal(),
        true_arm_records=true_recs,
        scrambled_arm_records=scram_recs,
    )
    assert res_pass["verdict"] == "PASS_ALIGNMENT"
    assert res_pass["alignment"]["preference_rate"] == 0.81
    assert res_pass["alignment"]["binomial_log10_p"] < -10.0

    # 323 / 400 = 0.8075 < 0.81 -> FAIL_ALIGNMENT
    fail_cmps = [
        g.BT5BAlignmentComparison(
            comparison_id=f"f-{i}",
            true_candidate_id=f"c-{i % 8}",
            scrambled_candidate_id=f"s-{i % 8}",
            preferred_arm="true_feedback" if i < 323 else "scrambled_feedback",
        )
        for i in range(400)
    ]
    res_fail = g.evaluate_bt5b_pilot(
        fail_cmps,
        bt5a_summary=_make_bt5a_signal(),
        true_arm_records=true_recs,
        scrambled_arm_records=scram_recs,
    )
    assert res_fail["verdict"] == "FAIL_ALIGNMENT"
    assert res_fail["alignment"]["meets_threshold_rate"] is False

    # 399 comparisons < 400 -> INSUFFICIENT_COMPARISONS
    res_short = g.evaluate_bt5b_pilot(
        pass_cmps[:399],
        bt5a_summary=_make_bt5a_signal(),
        true_arm_records=true_recs,
        scrambled_arm_records=scram_recs,
    )
    assert res_short["verdict"] == "INSUFFICIENT_COMPARISONS"


def test_bt5b_flags_scrambled_below_no_feedback_hazard():
    true_recs = _make_true_records(4)
    # Mark all scrambled records as rejected while no_feedback has 1/4 accepted
    scram_raw = g.build_scrambled_feedback_arm(true_recs, seed=99)
    scram_rejected = []
    for r in scram_raw:
        upd = g.build_bt5b_trace_record(
            trial_id=r["trial_id"],
            candidate_id=r["candidate_id"],
            champion_id=r["champion_id"],
            candidate_text=r["winner_text"] if r["winner_candidate_id"] == r["candidate_id"] else r["loser_text"],
            champion_text=r["loser_text"] if r["winner_candidate_id"] == r["candidate_id"] else r["winner_text"],
            preference="champion",
            feedback_text=r["feedback_text"],
            accepted=False,
            streak_index=r["streak_index"],
            arm="scrambled_feedback",
            buffer_policy=r["buffer_policy"],
            scorer_id=r["scorer_id"],
            era_id=r["era_id"],
        )
        scram_rejected.append(upd)

    no_fb = [
        g.build_bt5b_trace_record(
            trial_id=200 + i,
            candidate_id=f"nf-{i}",
            champion_id="champ-0",
            candidate_text=f"nf text {i}",
            champion_text="champ text",
            preference="candidate" if i == 0 else "champion",
            feedback_text="",
            accepted=(i == 0),
            streak_index=i,
            arm="no_feedback",
            buffer_policy="reset_on_accept",
            scorer_id="rubric-v1",
            era_id="E22-cpu-membw-ddr5-5600-20261129",
        )
        for i in range(4)
    ]
    cmps = [
        g.BT5BAlignmentComparison(
            comparison_id=f"h-{i}",
            true_candidate_id=f"c-{i % 4}",
            scrambled_candidate_id=f"s-{i % 4}",
            preferred_arm="true_feedback",
        )
        for i in range(400)
    ]
    res = g.evaluate_bt5b_pilot(
        cmps,
        bt5a_summary=_make_bt5a_signal(),
        true_arm_records=true_recs,
        scrambled_arm_records=scram_rejected,
        no_feedback_arm_records=no_fb,
    )
    assert res["arm_acceptance_rates"]["scrambled_below_no_feedback"] is True


def test_self_test_cli_and_hygiene_detector(tmp_path: Path, capsys):
    out_file = tmp_path / "self_test_out.json"
    rc = g.main(["--self-test", "--out", str(out_file)])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["passed"] is True
    assert captured["hygiene_violations"] == []
    assert g.find_hygiene_violations(captured) == []
    assert json.loads(out_file.read_text(encoding="utf-8")) == captured

    # Verify hygiene detector catches every forbidden class without putting literals in source
    bad_payload = {
        "tmp_ref": "/" + "tmp/bad_path",
        "long_num": "9" * 14,
        "precision": 0.1234567,
        "tag": "[" + "belief: forbidden]",
    }
    violations = g.find_hygiene_violations(bad_payload)
    assert len(violations) >= 4


def test_bt5b_scramble_and_audit_edge_cases(tmp_path: Path, capsys):
    recs = _make_true_records(2)
    with pytest.raises(g.ScrambledControlError):
        g.build_scrambled_feedback_arm(recs[:1])

    same_fb = [
        g.build_bt5b_trace_record(
            trial_id=i + 1,
            candidate_id=f"c-{i}",
            champion_id="ch-0",
            candidate_text=f"cand {i}",
            champion_text="champ 0",
            preference="champion",
            feedback_text="Increase cap uniformly",
            accepted=False,
            streak_index=i,
            arm="true_feedback",
            buffer_policy="accumulate_subsample",
            scorer_id="rubric-v1",
            era_id="E22-cpu-membw-ddr5-5600-20261129",
        )
        for i in range(2)
    ]
    with pytest.raises(g.ScrambledControlError):
        g.build_scrambled_feedback_arm(same_fb)

    bad_log = tmp_path / "corrupt.jsonl"
    bad_log.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(g.TraceHookIntegrityError):
        g.read_bt5b_trace_log(bad_log)
    with pytest.raises(g.TraceHookIntegrityError):
        g.read_bt5b_trace_log(tmp_path / "missing.jsonl")

    empty_jdir = tmp_path / "empty_journal"
    empty_jdir.mkdir()
    rc = g.main(["--audit-journal", str(empty_jdir)])
    assert rc == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["read_only"] is True
    assert audit["shards_found"] == 0
    assert audit["bt5a_gate"]["allowed"] is False
