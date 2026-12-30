"""frontier_rerun must not pick suppressed or restart-class numeric surfaces."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_AP = str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot")
if _AP not in sys.path:
    sys.path.insert(0, _AP)

import autopilot  # noqa: E402


def test_frontier_rerun_skips_suppressed_and_restart(monkeypatch):
    surfaces = ("pdf_lighton", "kv_compaction", "spec_decode_role_restart", "good_a", "good_b")
    monkeypatch.setattr(autopilot, "_configured_numeric_surfaces", lambda: surfaces)
    monkeypatch.setattr(
        autopilot.controller_io, "suppressed_numeric_surfaces",
        lambda: {"pdf_lighton", "kv_compaction"},
    )
    monkeypatch.setattr(
        autopilot, "_is_restart_class_numeric_surface",
        lambda s: s == "spec_decode_role_restart",
    )
    assert autopilot._dispatchable_numeric_surfaces() == ("good_a", "good_b")
    for tc in range(6):
        a, _ = autopilot._first_unblacklisted_numeric_trial_action([], trial_counter=tc)
        assert a["surface"] in {"good_a", "good_b"}


def test_all_ineligible_returns_none(monkeypatch):
    monkeypatch.setattr(autopilot, "_configured_numeric_surfaces", lambda: ("x_restart",))
    monkeypatch.setattr(autopilot, "_is_restart_class_numeric_surface", lambda s: True)
    a, reason = autopilot._first_unblacklisted_numeric_trial_action([], trial_counter=0)
    assert a is None and reason


@pytest.mark.parametrize("override", ["frontier", "outcome_progress", "preflight", None])
def test_post_planner_keeps_multitier_context_only_for_selected_action(
    monkeypatch, override
) -> None:
    monkeypatch.setattr(autopilot, "_ap55_seed_rerun_forcing_enabled", lambda: False)
    monkeypatch.setattr(autopilot, "_critic_rejected_signature_skip", lambda *a: None)
    original = {"type": "deep_eval", "tier": 2}
    replacement = {"type": "numeric_trial", "surface": "test"}
    context = {"stage": "t2", "tier": 2}
    pending = {"status": "pending", "next_tier": 2}
    state = {
        "_multitier_candidate_validation": context,
        "_pending_t2_baseline_outcomes": {"q1": True},
        autopilot.MULTITIER_PENDING_STATE_KEY: pending,
    }
    if override == "frontier":
        state["frontier_rerun_required"] = {"required": True}
        monkeypatch.setattr(
            autopilot,
            "_first_unblacklisted_numeric_trial_action",
            lambda *a, **k: (replacement, None),
        )
    elif override == "outcome_progress":
        monkeypatch.setattr(
            autopilot,
            "_maybe_force_outcome_progress_action",
            lambda *a, **k: (replacement, k["rationale"]),
        )
    elif override == "preflight":
        monkeypatch.setattr(
            autopilot,
            "_maybe_defer_seq_unreachable_candidate_action",
            lambda *a, **k: (replacement, k["rationale"], None),
        )
    selection = autopilot.TrialSelection(
        action=original,
        multitier_validation_context=context,
        seq_due_bypassed_planner=override != "outcome_progress",
    )
    if override == "frontier":
        selection.seq_fresh_eval_context = {"candidate": "c"}
        selection.seq_candidate_replay_context = {"candidate": "c"}
        state["_seq_promotion_candidate_replay"] = {"candidate": "c"}

    halt = autopilot._apply_post_planner_policies(
        selection,
        state=state,
        journal=None,
        archive=None,
        gate=SimpleNamespace(use_sequential=False),
        blacklist=[],
        memory_count=0,
        trial_counter=5,
        planner_evidence_text="",
        outcome_progress_pressure_text="",
        phase=None,
    )

    assert halt is None

    assert state[autopilot.MULTITIER_PENDING_STATE_KEY] == {"status": "pending", "next_tier": 2}
    assert not state.get("multitier_rollback_pending")
    if override is None:
        assert selection.action == original
        assert selection.multitier_validation_context is context
        assert state["_multitier_candidate_validation"] is context
    else:
        assert selection.action == replacement
        assert selection.multitier_validation_context is None
        assert "_multitier_candidate_validation" not in state
        assert "_pending_t2_baseline_outcomes" not in state
        assert not selection.seq_forced
        assert "_seq_promotion_candidate_replay" not in state
