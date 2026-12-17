"""BG-2: matched references, fixed-N gates, staging, and active rotation."""

from types import SimpleNamespace as NS

import autopilot
import pytest
from src.autopilot_core.multitier_decision import DEFAULT_MAX_ATTEMPTS_PER_TIER


def row(tid, qids, **kw):
    details = {"question_results": [{"qid": q, "correct": True} for q in qids]}
    details.update(kw.pop("details", {}))
    return NS(trial_id=tid, tier=1, eval_details=details, **kw)


def test_reference_overlap_preference_and_self_exclusion():
    qids = {f"q{i}" for i in range(10)}
    marked = row(1, {"old"}, details={"seq_baseline_reference_draw": True})
    incumbent = row(2, qids, pareto_status="frontier")
    dominated = row(3, qids, pareto_status="dominated")
    candidate = row(4, qids, pareto_status="frontier")
    journal = NS(entries_with_supersessions=lambda: [marked, incumbent, dominated, candidate])
    old = autopilot._latest_seq_baseline_reference_vector(journal, tier=1)
    assert old["trial_id"] == 1
    ref = autopilot._latest_seq_baseline_reference_vector(
        journal,
        tier=1,
        candidate_qids=qids,
        exclude_trial_id=4,
    )
    assert ref["trial_id"] == 2
    assert ref["reference_kind"] == "latest_same_cohort_incumbent"
    ref = autopilot._latest_seq_baseline_reference_vector(
        journal,
        tier=1,
        candidate_qids=qids,
        allow_same_cohort_fallback=False,
    )
    assert ref["reference_kind"] == "marked_baseline_reference_low_overlap"


def test_reference_rejects_bad_rows_and_uses_latest_dominated():
    qids = {str(i) for i in range(10)}
    entries = [
        row(1, qids),
        row(2, qids, outcome_status="invalid"),
        row(3, qids, bug_corrupted_by="bad"),
    ]
    journal = NS(entries_with_supersessions=lambda: entries)
    assert (
        autopilot._latest_seq_baseline_reference_vector(
            journal,
            tier=1,
            candidate_qids=qids,
        )["trial_id"]
        == 1
    )
    entries[0].tier = 2
    assert (
        autopilot._latest_seq_baseline_reference_vector(journal, tier=1, candidate_qids=qids)
        is None
    )


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    monkeypatch.setattr(autopilot, "MULTITIER_PROMOTION_ENABLED", True)


def pending_state():
    return {
        autopilot.MULTITIER_PENDING_STATE_KEY: {
            "status": "pending",
            "candidate": "x",
            "candidate_action": {"type": "numeric_trial"},
            "next_tier": 2,
        }
    }


def record(state, monkeypatch, *, status="pass", incomplete=False, early_stop=None):
    result = NS(details={"early_stop_reason": early_stop})
    monkeypatch.setattr(
        autopilot, "build_tier_candidate_evidence", lambda _: {"outcomes": {"q": True}}
    )
    monkeypatch.setattr(autopilot, "eval_incomplete", lambda _: incomplete)
    monkeypatch.setattr(
        autopilot,
        "evaluate_tier_validation",
        lambda *a, **k: NS(
            to_dict=lambda: {"status": status, "reason": "test", "improvement": True}
        ),
    )
    return autopilot._record_multitier_validation_result(
        state,
        context={"candidate": "x", "tier": 2, "stage": "tier_2"},
        eval_result=result,
        verdict=True,
        trial_counter=42,
    )


def test_formal_gate_waits_for_fixed_n(monkeypatch):
    assert DEFAULT_MAX_ATTEMPTS_PER_TIER == 1
    monkeypatch.setenv("AUTOPILOT_MULTITIER_TIER_MAX_ATTEMPTS", "3")
    state = pending_state()
    for _ in range(2):
        assert record(state, monkeypatch)["status"] == "provisional_pass_awaiting_final_n"
        assert state[autopilot.MULTITIER_PENDING_STATE_KEY]["next_tier"] == 2
    assert record(state, monkeypatch)["status"] == "pass"
    pending = state[autopilot.MULTITIER_PENDING_STATE_KEY]
    assert pending["next_tier"] == 3
    assert "incomplete" not in pending["attempts_by_tier"]["2"][0]


@pytest.mark.parametrize(
    "status,early_stop", [("regression", None), ("futility", None), ("pass", "t2_chunk_futility")]
)
def test_futility_and_regression_reject_before_n(monkeypatch, status, early_stop):
    monkeypatch.setenv("AUTOPILOT_MULTITIER_TIER_MAX_ATTEMPTS", "3")
    state = pending_state()
    record(state, monkeypatch, status=status, early_stop=early_stop)
    assert state["multitier_rollback_pending"] is True


def test_incomplete_cannot_advance_even_with_retry_flag_off(monkeypatch):
    monkeypatch.setattr(autopilot, "progress_aware_retry_cap_enabled", lambda: False)
    monkeypatch.setenv("AUTOPILOT_MULTITIER_TIER_MAX_ATTEMPTS", "1")
    state = pending_state()
    record(state, monkeypatch, incomplete=True)
    pending = state[autopilot.MULTITIER_PENDING_STATE_KEY]
    assert state["multitier_rollback_pending"] is True
    assert pending["attempts_by_tier"]["2"][0]["incomplete"] is True


@pytest.mark.parametrize(
    "quality,speed,expected",
    [(1.55, 10, False), (1.67, 10, True), (1.58, 10.5, True), (1.56, 20, False)],
)
def test_staging_uses_cohort_and_excludes_self(monkeypatch, quality, speed, expected):
    monkeypatch.setattr(autopilot, "MULTITIER_PROMOTION_ENABLED", True)
    monkeypatch.setattr(autopilot, "_multitier_required_baselines_ready", lambda _: (True, "ok"))
    monkeypatch.setattr(autopilot, "_seq_promotion_replay_blocker", lambda *a: None)
    gate = NS(use_sequential=False, baseline=NS(quality_for_tier=lambda *a, **k: 1.0, speed=10))
    archive = NS(
        frontier=lambda _: [
            NS(trial_id=1, objectives=(1.6, 10)),
            NS(trial_id=42, objectives=(3, 100)),
        ]
    )
    eligible, _ = autopilot._multitier_candidate_is_eligible(
        state={"trial_counter": 42},
        gate=gate,
        action={"type": "test_mutation"},
        eval_result=NS(tier=1, quality=quality, speed=speed),
        verdict=True,
        pareto_status="frontier",
        archive=archive,
    )
    assert eligible is expected


def test_t2_baseline_attached_after_blacklist(monkeypatch):
    state = pending_state()
    monkeypatch.setattr(autopilot, "_seq_promotion_replay_blocker", lambda *a: None)
    monkeypatch.setattr(autopilot, "_multitier_served_content_mismatch", lambda *a: None)
    monkeypatch.setattr(autopilot, "MULTITIER_PROMOTION_ENABLED", True)
    monkeypatch.setattr(
        autopilot, "_multitier_baseline_for", lambda *a: {"outcomes": {"a": 1, "b": 0}}
    )
    seen = []
    monkeypatch.setattr(autopilot, "check_blacklist", lambda action, _: seen.append(dict(action)))
    forced, _, _ = autopilot._maybe_force_multitier_due_action(
        state=state, blacklist=[], trial_counter=43
    )
    assert seen == [{"type": "deep_eval", "tier": 2}]
    assert forced == {"type": "deep_eval", "tier": 2}
    assert state["_pending_t2_baseline_outcomes"] == {"a": True, "b": False}


@pytest.mark.parametrize(
    "action", ["rollback", "deep_eval", "seed_batch", "distill_model", "train_lora", "reset_memory"]
)
def test_rotation_ignores_passive_and_failed_trials(monkeypatch, action):
    monkeypatch.setenv("AUTOPILOT_ROTATION_ACTIVE_MUTATIONS_ONLY", "1")
    state = {"trial_counter": 1640}
    assert autopilot._rotation_counter(state, 1640) == 1640
    autopilot._advance_active_mutation_counter(state, action={"type": action}, outcome_status="ok")
    for status in ("invalid", "skipped"):
        autopilot._advance_active_mutation_counter(
            state, action={"type": "numeric_trial"}, outcome_status=status
        )
    assert state["active_mutation_counter"] == 1640
    autopilot._advance_active_mutation_counter(
        state, action={"type": "numeric_trial"}, outcome_status="ok"
    )
    assert state["active_mutation_counter"] == 1641
    assert state["trial_counter"] == 1640


def test_sampling_adapter_and_opt_out(monkeypatch):
    state = {"trial_counter": 1660, "active_mutation_counter": 1640}
    tower = NS(eval_t1=lambda **kw: kw)
    autopilot._install_active_rotation_sampling(tower, state)
    monkeypatch.setenv("AUTOPILOT_ROTATION_ACTIVE_MUTATIONS_ONLY", "1")
    assert tower.eval_t1(trial_id=1660)["trial_id"] == 1640
    assert autopilot._active_core_rotation_index(state, 1660) == 82
    monkeypatch.setenv("AUTOPILOT_ROTATION_ACTIVE_MUTATIONS_ONLY", "0")
    assert tower.eval_t1(trial_id=1660)["trial_id"] == 1660
    assert autopilot._rotation_counter(state, 1660) == 1660


def test_journal_reconstruction_preserves_explicit_rotation():
    from experiment_journal import JournalEntry

    entry = JournalEntry(
        trial_id=1700,
        timestamp="2026-12-17T00:00:00+00:00",
        species="test",
        action_type="numeric_trial",
        tier=1,
        quality=1.5,
        speed=10.0,
        cost=0.1,
        reliability=1.0,
        pareto_status="frontier",
        eval_details={"core_rotation_index": 82},
    )
    journal = NS(all_entries=lambda: [entry])
    assert autopilot._journal_rows_for_archive(journal)[0]["core_rotation_index"] == 82


def test_staging_speed_fastpath_uses_qph_not_toks(monkeypatch):
    monkeypatch.setattr(autopilot, "MULTITIER_PROMOTION_ENABLED", True)
    monkeypatch.setattr(autopilot, "_multitier_required_baselines_ready", lambda _: (True, "ok"))
    monkeypatch.setattr(autopilot, "_seq_promotion_replay_blocker", lambda *a: None)
    gate = NS(
        use_sequential=False,
        baseline=NS(quality_for_tier=lambda *a, **k: 1.0, speed=20.0, frontdoor_task_rate_qph=280.0),
    )
    archive = NS(frontier=lambda _: [NS(trial_id=1, objectives=(1.6, 300.0, -0.1, 1.0))])
    # 60 questions in 600s = 360 qph (+20% vs 300 qph) even though tok/s is unchanged (20.0).
    fast = NS(tier=1, quality=1.58, speed=20.0, n_questions=60, eval_wall_s=600.0)
    ok, _ = autopilot._multitier_candidate_is_eligible(
        state={"trial_counter": 42},
        gate=gate,
        action={"type": "test_mutation"},
        eval_result=fast,
        verdict=True,
        pareto_status="frontier",
        archive=archive,
    )
    assert ok is True
    # 60 questions in 710s = 304.2 qph (+1.4% < 5%) must NOT stage.
    slow = NS(tier=1, quality=1.58, speed=20.0, n_questions=60, eval_wall_s=710.0)
    ok_slow, _ = autopilot._multitier_candidate_is_eligible(
        state={"trial_counter": 42},
        gate=gate,
        action={"type": "test_mutation"},
        eval_result=slow,
        verdict=True,
        pareto_status="frontier",
        archive=archive,
    )
    assert ok_slow is False


def test_reconstruct_reads_nested_eval_details_rotation():
    from src.autopilot_core.journal_reconstruction import reconstruct_archive_from_journal_rows
    from src.autopilot_core.tier_specs import LEGACY_OBJECTIVE_POLICY

    rows = [
        {
            "trial_id": 1700,
            "timestamp": "2026-12-17T12:00:00+00:00",
            "species": "numeric",
            "action_type": "numeric_trial",
            "tier": 1,
            "quality": 1.8,
            "speed": 20.0,
            "cost": 0.1,
            "reliability": 1.0,
            "reasoning": "",
            "config_snapshot": {"type": "numeric_trial"},
            "eval_details": {"core_rotation_index": 82},
        }
    ]
    out = reconstruct_archive_from_journal_rows(
        rows,
        None,
        current_run_only=True,
        objective_policy=LEGACY_OBJECTIVE_POLICY,
        apply_frontier_hygiene=True,
        rotation_period=20,
        current_rotation_floor=82,
    )
    entries = out["all_entries"]
    assert entries[0]["core_rotation_index"] == 82
    assert entries[0]["pareto_status"] == "frontier"


def test_reference_skips_incompatible_infrastructure(monkeypatch):
    qids = {str(i) for i in range(10)}
    first, second = row(1, qids), row(2, qids, pareto_status="frontier")
    first.infra_fingerprint, second.infra_fingerprint = "same", "different"
    monkeypatch.setattr(
        autopilot,
        "compare_infra_fingerprints",
        lambda a, b: {"status": autopilot.INFRA_NON_COMPARABLE if a != b else "comparable"},
    )
    journal = NS(entries_with_supersessions=lambda: [first, second])
    assert (
        autopilot._latest_seq_baseline_reference_vector(
            journal,
            tier=1,
            candidate_qids=qids,
            candidate_fingerprint="same",
        )["trial_id"]
        == 1
    )


def test_real_sealed_tiers_advance_to_final_t1(monkeypatch):
    from src.autopilot_core.multitier_decision import build_tier_baseline_evidence

    monkeypatch.setenv("AUTOPILOT_MULTITIER_TIER_MAX_ATTEMPTS", "1")
    outcomes = {str(i): i % 2 == 0 for i in range(100)}

    def result(tier):
        return NS(
            tier=tier,
            quality=1.5,
            reliability=1.0,
            core_id=f"t{tier}",
            question_results=[{"qid": q, "correct": v} for q, v in outcomes.items()],
            details={},
        )

    state = pending_state()
    state[autopilot.MULTITIER_BASELINE_STATE_KEY] = {
        "policy_version": autopilot.MULTITIER_POLICY_VERSION,
        "tiers": {str(t): build_tier_baseline_evidence(result(t)) for t in (2, 3)},
    }
    for tier, next_tier in ((2, 3), (3, "final_t1")):
        payload = autopilot._record_multitier_validation_result(
            state,
            context={"candidate": "x", "tier": tier, "stage": f"tier_{tier}"},
            eval_result=result(tier),
            verdict=True,
            trial_counter=42 + tier,
        )
        assert payload["status"] == "pass"
        assert state[autopilot.MULTITIER_PENDING_STATE_KEY]["next_tier"] == next_tier
