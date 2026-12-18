"""Wave BH-B: served identities, T2 pairing, and rotation anchors."""

from types import SimpleNamespace as NS

import autopilot
import pytest
from actions import _action_deep_eval
from frontier_hygiene import is_observational_entry


SERVED = {"files": {"prompt.md": "a" * 64}}


@pytest.mark.parametrize("kind", ["prompt_mutation", "gepa_optimize"])
@pytest.mark.parametrize("field", ["candidate_served_content", "served_content"])
def test_fresh_eval_preserves_served_identity(kind, field):
    pending = {"action": {"type": kind}, field: SERVED, "candidate": "x", "tier": 1}
    state = {"seq_pending_promotion_fresh_eval": pending}
    action, _, context = autopilot._maybe_force_seq_promotion_fresh_eval(
        {"type": "seed_batch"},
        state=state,
        blacklist=[],
        rationale={},
        trial_counter=10,
        enabled=True,
    )
    assert action["type"] == "deep_eval"
    assert context is not None
    assert state["_seq_promotion_candidate_replay"]["candidate_served_content"] == SERVED


@pytest.mark.parametrize("kind", ["prompt_mutation", "gepa_optimize"])
@pytest.mark.parametrize("location", ["details", "attribute", "files", "missing"])
def test_accumulating_candidate_identity(kind, location):
    entry = NS(
        trial_id=10,
        tier=1,
        config_snapshot={"type": kind},
        eval_details={},
        seq={"candidate": "x", "state": "accumulating", "k": 1, "E_quality": 2, "E_rate_noninf": 2},
    )
    if location == "details":
        entry.eval_details["served_content"] = SERVED
    elif location == "attribute":
        entry.served_content = SERVED
    elif location == "files":
        entry.eval_details["served_files"] = SERVED["files"]
    payload = autopilot._seq_candidate_replay_payload(
        NS(entries_with_supersessions=lambda: [entry]),
        tier=1,
        min_combined_e=0,
        min_quality_e=0,
    )
    assert (payload is None) == (location == "missing")
    if payload:
        assert payload["candidate_served_content"] == SERVED


def row(tid, count=200, **kw):
    return NS(
        trial_id=tid,
        tier=2,
        outcome_status="ok",
        eval_details={"question_results": [{"qid": str(i), "correct": True} for i in range(count)]},
        **kw,
    )


def fp(digest="d", reg="r"):
    return {"digest": digest, "component_digests": {"evaluator": reg}} if digest else {"digest": digest}


def _cmp_for(table):
    def cmp(a, b):
        return table.get(b.get("digest") if isinstance(b, dict) else b, {"status": "COMPARABLE"})

    return cmp


DECLARED = {
    "status": "UNVERIFIED",
    "unverified_components": ["kernel"],
    "kernel_basis": "declared_only",
}


@pytest.mark.parametrize(
    "baseline",
    [
        None,
        {"core_id": "legacy_t2", "outcomes": {"old": True}},
        {"core_id": "new", "outcomes": {"old": True}},
    ],
)
def test_t2_fallback_prefers_latest_large_comparable_vector(monkeypatch, baseline):
    monkeypatch.setattr(autopilot, "MULTITIER_PROMOTION_ENABLED", True)
    monkeypatch.setattr(autopilot, "_multitier_baseline_for", lambda *a: baseline)
    monkeypatch.setattr(
        autopilot,
        "compare_infra_fingerprints",
        _cmp_for(
            {
                "bad": {"status": autopilot.INFRA_NON_COMPARABLE, "differing_components": ["models"]},
                "unv": {"status": "UNVERIFIED"},
            }
        ),
    )
    marked = row(1, 54)
    marked.eval_details["seq_baseline_reference_draw"] = True
    journal = NS(
        entries_with_supersessions=lambda: [
            marked,
            row(2, infra_fingerprint=fp()),
            row(3, bug_corrupted_by="bad", infra_fingerprint=fp()),
            row(4, infra_fingerprint=fp("bad")),
            row(5, 199, infra_fingerprint=fp()),
            row(6, infra_fingerprint=fp("unv")),
        ]
    )
    state = {
        autopilot.MULTITIER_PENDING_STATE_KEY: {
            "status": "pending",
            "candidate": "x",
            "next_tier": 2,
            "candidate_action": {"type": "numeric_trial", "params": {"routing.x": 1}},
        }
    }
    action, _, _ = autopilot._maybe_force_multitier_due_action(
        state=state,
        blacklist=[],
        trial_counter=6,
        journal=journal,
        candidate_fingerprint=fp(),
    )
    assert action == {"type": "deep_eval", "tier": 2}
    assert len(state["_pending_t2_baseline_outcomes"]) == 200
    assert "old" not in state["_pending_t2_baseline_outcomes"]
    assert autopilot._latest_seq_baseline_reference_vector(journal, tier=2)["trial_id"] == 1


def _run_t2(monkeypatch, rows, baseline, cmp=None):
    monkeypatch.setattr(autopilot, "MULTITIER_PROMOTION_ENABLED", True)
    monkeypatch.setattr(autopilot, "_multitier_baseline_for", lambda *a: baseline)
    if cmp is not None:
        monkeypatch.setattr(autopilot, "compare_infra_fingerprints", lambda a, b: cmp)
    journal = NS(entries_with_supersessions=lambda: rows)
    state = {
        autopilot.MULTITIER_PENDING_STATE_KEY: {
            "status": "pending",
            "candidate": "x",
            "next_tier": 2,
            "candidate_action": {"type": "numeric_trial", "params": {"routing.x": 1}},
        }
    }
    autopilot._maybe_force_multitier_due_action(
        state=state, blacklist=[], trial_counter=6, journal=journal, candidate_fingerprint=fp()
    )
    return state


def test_question_outcome_bool_preserved(monkeypatch):

    r = row(2, 0, infra_fingerprint=fp())
    r.eval_details["question_results"] = [
        {"qid": str(i), "correct": i % 3 == 0} for i in range(200)
    ]
    state = _run_t2(monkeypatch, [r], None, {"status": "COMPARABLE"})
    out = state["_pending_t2_baseline_outcomes"]
    assert len(out) == 200
    assert all(out[str(i)] is (i % 3 == 0) for i in range(200))


@pytest.mark.parametrize(
    "cmp",
    [
        {"status": "COMPARABLE"},
        DECLARED,
        {**DECLARED, "unverified_components": ["kernel"], "kernel_basis": "live"},
        {"status": autopilot.INFRA_NON_COMPARABLE, "differing_components": ["orchestrator"]},
        {
            **DECLARED,
            "status": autopilot.INFRA_NON_COMPARABLE,
            "differing_components": ["orchestrator"],
        },
    ],
)
def test_futility_regime_accepts(cmp):
    assert autopilot._futility_regime_matches(fp(), fp(), cmp)


@pytest.mark.parametrize(
    "cand,ent,cmp",
    [
        (fp(), fp(""), {"status": "COMPARABLE"}),
        (fp(), {"digest": None}, {"status": "COMPARABLE"}),
        (fp(), fp(), {**DECLARED, "differing_components": ["evaluator"]}),
        (fp(), fp(), {**DECLARED, "differing_components": ["models"]}),
        (fp(), fp(), {**DECLARED, "differing_components": ["kernel"]}),
        (fp(), fp(), {**DECLARED, "unverified_components": ["models"]}),
        (fp(), fp(), {"status": "UNVERIFIED"}),
        (fp(), fp(), {"status": "UNVERIFIED", "unverified_components": ["kernel"]}),
        (fp(), fp(), {**DECLARED, "evaluator_method_mismatch": True}),
        (fp(reg="a"), fp(reg="b"), DECLARED),
    ],
)
def test_futility_regime_rejects(cand, ent, cmp):
    assert not autopilot._futility_regime_matches(cand, ent, cmp)


def test_stale_legacy_baseline_not_passed(monkeypatch):
    state = _run_t2(
        monkeypatch,
        [row(2, 54, infra_fingerprint=fp())],
        {"core_id": "legacy_t2", "outcomes": {"old": True}},
        {"status": "COMPARABLE"},
    )
    assert "_pending_t2_baseline_outcomes" not in state


def test_rotation_initialization_and_scheduling(monkeypatch):
    monkeypatch.setenv("AUTOPILOT_ROTATION_ANCHOR", "1")
    monkeypatch.setattr(autopilot, "_active_core_rotation_index", lambda s, t: t)
    state = {"trial_counter": 100}
    autopilot._init_rotation_anchors(state, 83)
    autopilot._init_rotation_anchors(state, 84)
    assert state["rotation_anchors"] == {"83": {"skipped_initial": True}}
    assert autopilot._maybe_force_rotation_anchor(state, trial_counter=83) is None
    assert (
        autopilot._maybe_force_rotation_anchor(
            state, trial_counter=84, pending_multitier={"status": "pending"}
        )
        is None
    )
    state["multitier_rollback_pending"] = True
    assert autopilot._maybe_force_rotation_anchor(state, trial_counter=84) is None
    state.pop("multitier_rollback_pending")
    assert (
        autopilot._maybe_force_rotation_anchor(
            state, trial_counter=84, pending_multitier={"status": "rejected"}
        )
        is not None
    )
    action, _, _ = autopilot._maybe_force_rotation_anchor(state, trial_counter=84)
    assert action == {"type": "deep_eval", "tier": 1, "rotation_anchor": True, "rotation": 84}
    assert is_observational_entry({"config_snapshot": action})
    state["active_mutation_counter"] = 50
    autopilot._advance_active_mutation_counter(state, action=action, outcome_status="ok")
    assert state["active_mutation_counter"] == 50
    # Default-on when env var unset; opt-out with "0".
    monkeypatch.delenv("AUTOPILOT_ROTATION_ANCHOR")
    assert autopilot._maybe_force_rotation_anchor(state, trial_counter=85) is not None
    monkeypatch.setenv("AUTOPILOT_ROTATION_ANCHOR", "0")
    assert autopilot._maybe_force_rotation_anchor(state, trial_counter=85) is None
    fresh = {"trial_counter": 0}
    autopilot._init_rotation_anchors(fresh, 0)
    assert fresh["rotation_anchors"] == {}


def test_anchor_hv_chain_and_reference_stamp(monkeypatch):
    monkeypatch.setattr(autopilot, "objectives_from", lambda result: result)
    state = {"rotation_anchors": {"83": {"skipped_initial": True}}}
    # Realistic 4D objectives with neg_cost=-0.5 (ref=(0, 0, -1, 0) => HV = 0.5 * q).
    for rot, hv in [(84, 8), (85, 4), (86, 2)]:
        details = {}
        autopilot._record_rotation_anchor(
            state,
            rot=rot,
            trial_id=rot * 10,
            eval_result=(hv, 1.0, -0.5, 1.0),
            eval_details_dict=details,
        )
        assert details["seq_baseline_reference_draw"] is True
        assert details["seq_baseline_reference_reason"] == f"rotation_{rot}_anchor"
        assert details["rotation_anchor"] == state["rotation_anchors"][str(rot)]
    assert state["rotation_anchors"]["84"]["hv"] == 4.0
    assert state["rotation_anchors"]["84"]["prev_rotation"] is None
    assert state["rotation_anchors"]["84"]["cumulative_scale"] == 1
    assert state["rotation_anchors"]["85"]["prev_rotation"] == 84
    assert state["rotation_anchors"]["85"]["scale_vs_prev"] == 2
    assert state["rotation_anchors"]["86"]["cumulative_scale"] == 4
    monkeypatch.setattr(autopilot, "objectives_from", lambda _: (_ for _ in ()).throw(ValueError()))
    autopilot._record_rotation_anchor(
        state, rot=87, trial_id=870, eval_result=None, eval_details_dict={}
    )
    assert state["rotation_anchors"]["87"]["hv"] == 0


def test_anchor_deep_eval_dispatch_is_observational():
    calls = []
    result = NS(details={})
    ctx = NS(state={}, tower=NS(evaluate=lambda **kw: calls.append(kw) or result))
    action = {"type": "deep_eval", "tier": 1, "rotation_anchor": True, "rotation": 84}
    assert _action_deep_eval(action, ctx) == (result, "seeder")
    assert calls == [{"tier": 1}]


def test_anchor_preplanner_priority_and_policy_preservation(monkeypatch):
    monkeypatch.setenv("AUTOPILOT_ROTATION_ANCHOR", "1")
    monkeypatch.setattr(autopilot, "_active_core_rotation_index", lambda *a: 84)
    monkeypatch.setattr(autopilot, "_infra_fingerprint_for_trial", lambda: {})
    forced = [None]
    monkeypatch.setattr(
        autopilot, "_maybe_force_multitier_due_action", lambda **kw: (forced[0], None, None)
    )
    monkeypatch.setattr(autopilot, "_maybe_force_seq_due_action", lambda **kw: (None,) * 5)
    state = {}
    kwargs = dict(
        state=state,
        journal=None,
        archive=None,
        gate=NS(use_sequential=False),
        lab=None,
        blacklist=[],
        trial_counter=42,
        phase=None,
    )
    selection = autopilot._select_preplanner_forced(**kwargs)
    assert selection.action["rotation_anchor"]
    assert (
        autopilot._apply_post_planner_policies(
            selection,
            **{k: v for k, v in kwargs.items() if k != "lab"},
            memory_count=0,
            planner_evidence_text="",
            outcome_progress_pressure_text="",
        )
        is None
    )
    assert selection.action["rotation_anchor"]
    forced[0] = {"type": "rollback"}
    assert autopilot._select_preplanner_forced(**kwargs).action == forced[0]
    forced[0] = None
    monkeypatch.setattr(
        autopilot,
        "_maybe_force_seq_due_action",
        lambda **kw: ({"type": "deep_eval", "tier": 2}, None, {}, None, None),
    )
    assert autopilot._select_preplanner_forced(**kwargs).action == {"type": "deep_eval", "tier": 2}


def test_forced_rotation_anchor_bypasses_ap9_only_when_marked(monkeypatch):
    import actions
    import controller_io

    monkeypatch.setenv("AUTOPILOT_ROTATION_ANCHOR", "1")
    monkeypatch.setattr(autopilot, "_active_core_rotation_index", lambda *a: 84)
    monkeypatch.setattr(autopilot, "_infra_fingerprint_for_trial", lambda: {})
    monkeypatch.setattr(
        autopilot, "_maybe_force_multitier_due_action", lambda **kw: (None, None, None)
    )
    monkeypatch.setattr(autopilot, "_maybe_force_seq_due_action", lambda **kw: (None,) * 5)

    state = {"trial_counter": 1696}
    selection = autopilot._select_preplanner_forced(
        state=state,
        journal=None,
        archive=None,
        gate=NS(use_sequential=False),
        lab=None,
        blacklist=[],
        trial_counter=1696,
        phase=None,
    )
    action = selection.action
    assert action == {"type": "deep_eval", "tier": 1, "rotation_anchor": True, "rotation": 84}
    # Planner schema remains closed: spoofed/unmarked rotation_anchor is still rejected by AP-9.
    assert "rotation_anchor" not in controller_io._ACTION_SCHEMAS["deep_eval"]["allowed"]
    assert controller_io.validate_single_variable(action)
    assert not actions._is_forced_rotation_anchor(action, {"trial_counter": 1696})
    # Exact marker + matching trial_counter passes; stale trial, wrong tier, or extra key fail.
    assert actions._is_forced_rotation_anchor(action, state)
    assert not actions._is_forced_rotation_anchor(action, {**state, "trial_counter": 1697})
    bad_tier = {**action, "tier": 2}
    assert not actions._is_forced_rotation_anchor(
        bad_tier, {"trial_counter": 1696, "rotation_anchor_forced": {"trial_id": 1696, "action": bad_tier}}
    )
    bool_tier = {**action, "tier": True}
    assert not actions._is_forced_rotation_anchor(
        bool_tier, {"trial_counter": 1696, "rotation_anchor_forced": {"trial_id": 1696, "action": bool_tier}}
    )

