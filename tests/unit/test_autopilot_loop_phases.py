"""Unit tests for the loop phases extracted from ``_run_loop_inner`` (LOOP-82 / D1).

Each extracted seam is exercised directly, with its collaborators patched on the
``autopilot`` module exactly as the loop harness patches them. The end-to-end
behaviour of the same paths stays covered by the real-loop suites
(test_autopilot_loop_halts/lifecycle/beliefs, test_autopilot_sequential_wiring).
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import pytest

from tests.unit.autopilot_loop_harness import autopilot

SEED = {"type": "seed_batch", "n_questions": autopilot.SAFE_FALLBACK_SEED_N}


class Phase:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def set(self, name: str, **fields: Any) -> None:
        self.calls.append((name, fields))

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


class Gate:
    use_sequential = False


def _no(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("must not be called")


# ── B1-05: LoopHalt / _latch_operator_halt ──────────────────────────────────


def test_latch_operator_halt_latches_then_logs_then_publishes(monkeypatch, caplog) -> None:
    order: list[str] = []
    latched: list[tuple[str, dict[str, Any]]] = []

    def fake_latch(state: dict[str, Any], deficiency: str, **fields: Any) -> None:
        order.append("latch")
        latched.append((deficiency, fields))

    class OrderedPhase(Phase):
        def set(self, name: str, **fields: Any) -> None:
            order.append("phase")
            super().set(name, **fields)

    monkeypatch.setattr(autopilot, "_latch_daemon_halt", fake_latch)
    phase = OrderedPhase()
    halt = autopilot.LoopHalt(
        deficiency="skip_action_loop",
        phase="skip_loop_halt",
        message="Planner emitted %d consecutive non-executing actions",
        args=(4,),
        state_updates={"last_invalid_reason": "r"},
        phase_fields={"skip_streak": 4},
    )
    with caplog.at_level(logging.INFO, logger=autopilot.log.name):
        trigger = autopilot._latch_operator_halt({}, phase, 17, halt)

    assert trigger == "skip_action_loop" == halt.exit_trigger
    assert latched == [("skip_action_loop", {"last_invalid_reason": "r"})]
    assert phase.calls == [("skip_loop_halt", {"trial_id": 17, "skip_streak": 4})]
    [record] = [r for r in caplog.records if "non-executing" in r.getMessage()]
    assert record.levelno == logging.ERROR
    assert record.getMessage() == "Planner emitted 4 consecutive non-executing actions"
    assert order == ["latch", "phase"]


def test_loop_halt_level_is_carried(monkeypatch, caplog) -> None:
    monkeypatch.setattr(autopilot, "_latch_daemon_halt", lambda *a, **k: None)
    halt = autopilot.LoopHalt("meta_action_loop", "meta_loop_halt", "converged", level=logging.WARNING)
    with caplog.at_level(logging.INFO, logger=autopilot.log.name):
        autopilot._latch_operator_halt({}, Phase(), 1, halt)
    assert [r.levelno for r in caplog.records if r.getMessage() == "converged"] == [logging.WARNING]


def test_real_latch_persists_pause_and_deficiency(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(autopilot, "STATE_PATH", tmp_path / "autopilot_state.json")
    saved: list[dict[str, Any]] = []
    monkeypatch.setattr(autopilot, "save_state", lambda state, **_k: saved.append(dict(state)))
    state: dict[str, Any] = {"paused": False}
    halt = autopilot.LoopHalt(
        "seq_gate_preflight_blocked",
        "seq_gate_preflight_halt",
        "blocked",
        state_updates={"last_invalid_status": "seq_gate_preflight_blocked"},
    )
    autopilot._latch_operator_halt(state, Phase(), 3, halt)
    assert saved[-1]["paused"] is True
    assert saved[-1]["_dispatch_deficiency"] == "seq_gate_preflight_blocked"
    assert saved[-1]["last_invalid_status"] == "seq_gate_preflight_blocked"


# ── TrialSelection / pre-planner forcers ────────────────────────────────────


def test_trial_selection_defaults_and_seq_forced() -> None:
    selection = autopilot.TrialSelection()
    assert selection.action is None and selection.seq_gate_preflight is None
    assert not selection.seq_forced
    for field in (
        "seq_fresh_eval_context",
        "seq_baseline_draw_reference",
        "seq_candidate_replay_context",
    ):
        assert autopilot.TrialSelection(**{field: {"candidate": "c"}}).seq_forced
    assert not autopilot.TrialSelection(multitier_validation_context={"stage": "t2"}).seq_forced


def _patch_preplanner(monkeypatch, *, multitier=None, seq=None, frontier=None) -> list[str]:
    calls: list[str] = []

    def multitier_forcer(**_kwargs: Any) -> Any:
        calls.append("multitier")
        return multitier or (None, None, None)

    def seq_forcer(**_kwargs: Any) -> Any:
        calls.append("seq")
        return seq or (None, None, None, None, None)

    def frontier_forcer(action: dict[str, Any], *_args: Any, **kwargs: Any) -> Any:
        calls.append("frontier")
        return frontier or (action, kwargs.get("rationale"))

    monkeypatch.setattr(autopilot, "_maybe_force_multitier_due_action", multitier_forcer)
    monkeypatch.setattr(autopilot, "_maybe_force_seq_due_action", seq_forcer)
    monkeypatch.setattr(autopilot, "_maybe_force_frontier_rerun_action", frontier_forcer)
    return calls


def _preplanner(phase: Phase | None = None) -> Any:
    return autopilot._select_preplanner_forced(
        state={},
        journal=object(),
        archive=object(),
        gate=Gate(),
        lab=None,
        blacklist=[],
        trial_counter=9,
        phase=phase or Phase(),
    )


def test_preplanner_returns_empty_selection_when_no_forcer_claims(monkeypatch) -> None:
    calls = _patch_preplanner(monkeypatch)
    phase = Phase()
    selection = _preplanner(phase)
    assert selection == autopilot.TrialSelection()
    assert calls == ["multitier", "seq", "frontier"]
    assert phase.calls == []


def test_preplanner_multitier_final_t1_carries_seq_fresh_eval_context(monkeypatch) -> None:
    context = {
        "stage": "final_t1",
        "seq_context": {},
        "candidate": "cand",
        "source_trial_id": 4,
    }
    calls = _patch_preplanner(monkeypatch, multitier=(dict(SEED), {"why": 1}, context))
    selection = _preplanner()
    assert calls == ["multitier"]
    assert selection.multitier_validation_context is context
    assert selection.seq_fresh_eval_context == {"candidate": "cand", "source_trial_id": 4}
    assert selection.rationale == {"why": 1}


def test_preplanner_seq_due_action_wins_before_frontier(monkeypatch) -> None:
    replay = {"candidate": "c", "k": 2}
    calls = _patch_preplanner(monkeypatch, seq=(dict(SEED), {}, None, None, replay))
    selection = _preplanner()
    assert calls == ["multitier", "seq"]
    assert selection.seq_candidate_replay_context is replay
    assert selection.seq_forced


def test_preplanner_frontier_rerun_publishes_bypass_phase(monkeypatch) -> None:
    rerun = {"type": "numeric_trial", "surface": "s"}
    _patch_preplanner(monkeypatch, frontier=(rerun, None))
    phase = Phase()
    selection = _preplanner(phase)
    assert selection.action == rerun
    assert selection.rationale == {}
    assert phase.calls == [
        (
            "planner_bypassed_preemptive_gate",
            {"trial_id": 9, "gate": "frontier_rerun", "action_type": "numeric_trial"},
        )
    ]


# ── Fallback when nothing was selected ──────────────────────────────────────


def test_fallback_defaults_to_seed_batch() -> None:
    action, halt = autopilot._fallback_when_no_action({}, None, 1)
    assert action == SEED and halt is None


def test_fallback_deterministic_block_substitutes_seed_then_halts(monkeypatch) -> None:
    decision = types.SimpleNamespace(deterministic_block_reason="bad flag")
    saves: list[dict[str, Any]] = []
    monkeypatch.setattr(autopilot, "save_state", lambda state, **k: saves.append(k))
    monkeypatch.setattr(
        autopilot, "_planner_deterministic_block_decision", lambda state, d: ("substitute", 1)
    )
    action, halt = autopilot._fallback_when_no_action({}, decision, 1)
    assert action == SEED and halt is None
    assert saves == [{"merge_control": True}]

    monkeypatch.setattr(
        autopilot, "_planner_deterministic_block_decision", lambda state, d: ("halt", 3)
    )
    action, halt = autopilot._fallback_when_no_action({}, decision, 1)
    assert action is None
    assert halt.deficiency == "planner_deterministic_guard"
    assert halt.phase == "planner_deterministic_guard_halt"
    assert halt.args == (3, "bad flag")


def test_fallback_providers_offline_prefers_memrl_surface(monkeypatch) -> None:
    pkg = types.ModuleType("species")
    mod = types.ModuleType("species.numeric_swarm")
    mod.SURFACES = {"zeta": 1, "memrl_retrieval": 2}
    monkeypatch.setitem(sys.modules, "species", pkg)
    monkeypatch.setitem(sys.modules, "species.numeric_swarm", mod)
    decision = types.SimpleNamespace(providers_unavailable=True)
    action, halt = autopilot._fallback_when_no_action({}, decision, 1)
    assert action == {"type": "numeric_trial", "surface": "memrl_retrieval"} and halt is None

    mod.SURFACES = {}
    action, halt = autopilot._fallback_when_no_action({}, decision, 1)
    assert action is None
    assert halt.deficiency == "planners_offline_no_deterministic_fallback"
    assert halt.phase == "planners_offline_halt"


# ── Post-planner policies (B1-10) ───────────────────────────────────────────


def _patch_post_planner(monkeypatch, *, ap55: bool, draw=None, preflight=None) -> list[str]:
    calls: list[str] = []

    def passthrough(name: str):
        def _forcer(action: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            rationale = kwargs.get("rationale", args[1] if len(args) > 1 else None)
            return action, rationale

        return _forcer

    monkeypatch.setattr(autopilot, "_critic_rejected_signature_skip", lambda a, s: None)
    for name in (
        "_force_metric_action_after_meta",
        "_enforce_experiment_quota",
        "_replace_w8_candidate_generation_deferral",
        "_maybe_force_higher_tier_probe",
        "_maybe_force_outcome_progress_action",
        "_maybe_force_frontier_rerun_action",
    ):
        monkeypatch.setattr(autopilot, name, passthrough(name))
    for name in (
        "_maybe_force_seq_promotion_fresh_eval",
        "_maybe_force_seq_candidate_replay",
    ):
        monkeypatch.setattr(autopilot, name, _no)
    monkeypatch.setattr(autopilot, "_ap55_seed_rerun_forcing_enabled", lambda: ap55)

    def baseline_draw(action: dict[str, Any], **kwargs: Any) -> Any:
        calls.append("_maybe_force_seq_baseline_draw")
        return (draw or {}).get("action", action), kwargs["rationale"], (draw or {}).get("ref")

    monkeypatch.setattr(autopilot, "_maybe_force_seq_baseline_draw", baseline_draw)

    def defer(action: dict[str, Any], **kwargs: Any) -> Any:
        calls.append("_maybe_defer_seq_unreachable_candidate_action")
        return action, kwargs["rationale"], preflight

    monkeypatch.setattr(autopilot, "_maybe_defer_seq_unreachable_candidate_action", defer)
    return calls


def _post_planner(selection: Any, phase: Phase | None = None) -> Any:
    return autopilot._apply_post_planner_policies(
        selection,
        state={},
        journal=object(),
        archive=object(),
        gate=Gate(),
        blacklist=[],
        memory_count=0,
        trial_counter=5,
        planner_evidence_text="",
        outcome_progress_pressure_text="",
        phase=phase or Phase(),
    )


def test_post_planner_does_not_rerun_seq_forcers_without_ap55(monkeypatch) -> None:
    calls = _patch_post_planner(monkeypatch, ap55=False)
    selection = autopilot.TrialSelection(action=dict(SEED), rationale={})
    assert _post_planner(selection) is None
    assert calls == [
        "_force_metric_action_after_meta",
        "_enforce_experiment_quota",
        "_replace_w8_candidate_generation_deferral",
        "_maybe_force_higher_tier_probe",
        "_maybe_force_outcome_progress_action",
        "_maybe_force_frontier_rerun_action",
        "_maybe_defer_seq_unreachable_candidate_action",
    ]


def test_post_planner_ap55_regime_recheck_claims_trial(monkeypatch) -> None:
    draw_action = {"type": "seed_batch", "n_questions": 9}
    calls = _patch_post_planner(
        monkeypatch, ap55=True, draw={"action": draw_action, "ref": {"reason": "regime"}}
    )
    selection = autopilot.TrialSelection(action=dict(SEED), rationale={})
    assert _post_planner(selection) is None
    assert selection.action == draw_action
    assert selection.seq_baseline_draw_reference == {"reason": "regime"}
    # A claimed seq trial must not be rewritten by the planner-steering forcers.
    assert "_maybe_force_higher_tier_probe" not in calls
    assert "_maybe_force_seq_baseline_draw" in calls


def test_post_planner_skips_steering_for_bypassed_selection(monkeypatch) -> None:
    calls = _patch_post_planner(monkeypatch, ap55=True)
    monkeypatch.setattr(autopilot, "_critic_rejected_signature_skip", _no)
    selection = autopilot.TrialSelection(
        action=dict(SEED), rationale={}, seq_due_bypassed_planner=True
    )
    assert _post_planner(selection) is None
    assert calls == [
        "_maybe_force_frontier_rerun_action",
        "_maybe_defer_seq_unreachable_candidate_action",
    ]


def test_post_planner_critic_repeat_skip_short_circuits(monkeypatch) -> None:
    calls = _patch_post_planner(monkeypatch, ap55=False)
    skip = object()
    monkeypatch.setattr(autopilot, "_critic_rejected_signature_skip", lambda a, s: skip)
    selection = autopilot.TrialSelection(action=dict(SEED), rationale={})
    assert _post_planner(selection) is None
    assert selection.critic_repeat_skip is skip
    assert selection.seq_gate_preflight is None
    assert calls == []


def test_post_planner_seq_gate_preflight_block_returns_halt(monkeypatch) -> None:
    preflight = {"status": "blocked", "reason": "unreachable", "original_action": {"type": "x"}}
    _patch_post_planner(monkeypatch, ap55=False, preflight=preflight)
    monkeypatch.setattr(
        autopilot, "_seq_gate_preflight_dispatch_block_reason", lambda p: "seq unreachable"
    )
    phase = Phase()
    selection = autopilot.TrialSelection(
        action=dict(SEED), rationale={}, seq_candidate_replay_context={"c": 1}
    )
    halt = _post_planner(selection, phase)
    assert selection.seq_candidate_replay_context is None
    assert phase.names() == ["seq_gate_preflight"]
    assert halt.deficiency == "seq_gate_preflight_blocked"
    assert halt.phase == "seq_gate_preflight_halt"
    assert halt.state_updates == {
        "last_invalid_action": {"type": "x"},
        "last_invalid_reason": "seq unreachable",
        "last_invalid_status": "seq_gate_preflight_blocked",
    }
    assert halt.phase_fields == {
        "seq_gate_preflight_status": "blocked",
        "seq_gate_preflight_reason": "unreachable",
    }


# ── Non-metric outcomes ─────────────────────────────────────────────────────


def _non_metric(monkeypatch, state: dict[str, Any], eval_result: Any, action: dict[str, Any]):
    saves: list[dict[str, Any]] = []
    monkeypatch.setattr(autopilot, "save_state", lambda s, **k: saves.append(dict(s)))
    outcome = autopilot._handle_non_metric_outcome(
        state=state,
        journal=object(),
        action=action,
        eval_result=eval_result,
        species_name="seed",
        memory_count=0,
        rationale={},
        trial_counter=10,
        blacklist=[],
        phase=Phase(),
    )
    return outcome, saves


def test_meta_noop_does_not_consume_a_trial(monkeypatch) -> None:
    state: dict[str, Any] = {"in_flight_trial": {"trial_id": 10}}
    outcome, saves = _non_metric(monkeypatch, state, None, {"type": "reset_memories"})
    assert outcome == autopilot.NonMetricOutcome(10, [])
    assert state["consecutive_meta_actions"] == 1
    assert saves[-1]["in_flight_trial"] is None


@pytest.mark.parametrize(
    "reason, level", [("converged", logging.WARNING), ("stuck", logging.ERROR)]
)
def test_meta_streak_halt_level_follows_classification(monkeypatch, reason, level) -> None:
    record = types.SimpleNamespace(
        reason=types.SimpleNamespace(value=reason), to_dict=lambda: {"reason": reason}
    )
    monkeypatch.setattr(autopilot, "_classify_meta_halt_record", lambda journal: record)
    state = {"consecutive_meta_actions": autopilot.MAX_CONSECUTIVE_META - 1}
    outcome, _ = _non_metric(monkeypatch, state, None, {"type": "reset_memories"})
    halt = outcome.halt
    assert halt.deficiency == "meta_action_loop" and halt.phase == "meta_loop_halt"
    assert halt.level == level
    assert halt.state_updates["_meta_halt_reason"] == reason
    assert halt.state_updates["_meta_halt_record"]["meta_streak"] == autopilot.MAX_CONSECUTIVE_META
    assert halt.phase_fields["halt_record"] == {"reason": reason}


def test_skip_outcome_journals_counts_and_halts_on_streak(monkeypatch) -> None:
    recorded: list[tuple] = []
    monkeypatch.setattr(autopilot, "_record_skip_trial", lambda *a, **k: recorded.append(a))
    monkeypatch.setattr(autopilot, "_in_flight_run_manifest", lambda s, t: None)
    skip = autopilot.SkipOutcome(status="skipped", reason="scope", action_type="numeric_trial")
    state = {"consecutive_skip_actions": autopilot.MAX_CONSECUTIVE_SKIP - 2}
    action = {"type": "numeric_trial", "surface": "s"}

    outcome, saves = _non_metric(monkeypatch, state, skip, action)
    assert outcome.trial_counter == 11 and outcome.halt is None
    assert state["last_invalid_reason"] == "scope"
    assert saves[-1]["trial_counter"] == 11 and saves[-1]["in_flight_trial"] is None
    assert recorded and recorded[0][1] == 10

    outcome, _ = _non_metric(monkeypatch, state, skip, action)
    assert outcome.halt is not None
    assert outcome.halt.deficiency == "skip_action_loop"
    assert outcome.halt.phase_fields == {"skip_streak": autopilot.MAX_CONSECUTIVE_SKIP}


def test_skip_journal_failure_preserves_in_flight_marker(monkeypatch) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise OSError("disk")

    monkeypatch.setattr(autopilot, "_record_skip_trial", boom)
    monkeypatch.setattr(autopilot, "_in_flight_run_manifest", lambda s, t: None)
    state: dict[str, Any] = {"in_flight_trial": {"trial_id": 10}}
    with pytest.raises(OSError):
        _non_metric(monkeypatch, state, autopilot.SkipOutcome("invalid", "bad"), {"type": "x"})
    assert state["in_flight_trial"] == {"trial_id": 10}


# ── B1-07: sequential inputs short-circuit ──────────────────────────────────


def test_seq_inputs_skip_journal_fold_when_sequential_disabled() -> None:
    class ExplodingJournal:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"journal.{name} must not be read")

    inputs = autopilot._seq_inputs_for_trial(
        journal=ExplodingJournal(),
        action={"type": "numeric_trial", "surface": "s"},
        tier=1,
        candidate_override="cand",
        sequential_enabled=False,
    )
    assert inputs["candidate"] == "cand"
    assert inputs["baseline_profile"] == {} and inputs["baseline_task_rate"] is None
    assert inputs["prior_quality_obs"] == [] == inputs["prior_rate_obs"]
    assert inputs["baseline_reference"] is None and inputs["alpha_wealth"] is None
    assert inputs["quality_era_witness"] == {"version": 1, "quality_exclude_before_ts": None}
    assert inputs["rate_era_witness"]["speed_exclude_before_ts"] is None


# ── B1-12: promotion helpers ────────────────────────────────────────────────


def test_seq_confirmed_from_verdict() -> None:
    assert autopilot._seq_confirmed_from_verdict(types.SimpleNamespace(seq=None)) is None
    assert autopilot._seq_confirmed_from_verdict(types.SimpleNamespace(seq={})) is False
    finalized = types.SimpleNamespace(seq={"baseline_promotion_finalized": 1})
    assert autopilot._seq_confirmed_from_verdict(finalized) is True


def test_stage_multitier_if_eligible(monkeypatch) -> None:
    started: list[dict[str, Any]] = []
    monkeypatch.setattr(
        autopilot, "_start_multitier_validation", lambda state, **k: started.append(k) or {"p": 1}
    )
    kwargs = dict(
        gate=None,
        action={},
        eval_result=None,
        verdict=None,
        pareto_status="frontier",
        served_content=None,
        trial_counter=3,
    )
    monkeypatch.setattr(autopilot, "_multitier_candidate_is_eligible", lambda **k: (False, "no"))
    assert autopilot._stage_multitier_if_eligible({}, **kwargs) == (False, "no", None)
    assert started == []
    monkeypatch.setattr(autopilot, "_multitier_candidate_is_eligible", lambda **k: (True, "ok"))
    assert autopilot._stage_multitier_if_eligible({}, **kwargs) == (True, "ok", {"p": 1})
    assert started[0]["trial_counter"] == 3

def test_admit_representative_stamps_journal_timestamp(monkeypatch) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []

    class Archive:
        def upsert_representative(self, *a: Any, **k: Any) -> tuple[str, list[float]]:
            calls.append((a, k))
            return "frontier", [0.5]

    monkeypatch.setattr(autopilot, "objectives_from", lambda r: (1.0, 2.0))
    out = autopilot._admit_representative(
        Archive(),
        fingerprint="fp",
        eval_result=types.SimpleNamespace(tier=1),
        trial_counter=7,
        effective_action={"type": "x"},
        species_name="sp",
        timestamp="2026-01-01T00:00:00",
        memory_count=4,
    )
    assert out == ("frontier", [0.5])
    args, kw = calls[0]
    assert args == ("fp", 1, (1.0, 2.0))
    assert kw["timestamp"] == "2026-01-01T00:00:00"
    assert kw["trial_id"] == 7 and kw["memory_count"] == 4 and kw["species"] == "sp"
    assert kw["config_snapshot"] == {"type": "x"}
    assert kw["reasoning"] == '{"type": "x"}'


def test_decision_block_computes_final_t1_once_and_admits_via_helper() -> None:
    import inspect

    src = inspect.getsource(autopilot)
    assert src.count('multitier_validation_context.get("stage") == "final_t1"') == 1
    assert "allow_multitier_final" not in src
    # the only direct call lives inside _admit_representative
    assert src.count("archive.upsert_representative(") == 1


# ── Journal-entry helpers ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "action, expected",
    [
        ({"type": "x", "description": "mine"}, "mine"),
        ({"type": "seed_batch", "n_questions": 3}, "Seed 3 questions across all"),
        ({"type": "numeric_trial", "surface": "s"}, "Optimize s surface"),
        ({"type": "structural_experiment", "flags": {"a": 1}}, "Toggle flags: {'a': 1}"),
        ({"type": "consult_gate_probe"}, "Probe targeted review-before-commit consult gate"),
        ({"type": "train_routing_models"}, "Train Routing Models"),
        ({"type": "deep_eval"}, ""),
    ],
)
def test_hypothesis_for_action(action, expected) -> None:
    assert autopilot._hypothesis_for_action(action) == expected


def test_expected_mechanism_and_config_diff() -> None:
    assert autopilot._expected_mechanism_for_action({"type": "t", "surface": "s"}) == "s"
    assert autopilot._expected_mechanism_for_action({"type": "t"}) == "t"
    assert autopilot._config_diff({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4}) == {
        "b": {"old": 2, "new": 3},
        "c": {"old": None, "new": 4},
    }


def test_selection_context_details() -> None:
    assert autopilot._selection_context_details(
        seq_baseline_draw_reference=None,
        seq_fresh_eval_context=None,
        seq_candidate_replay_context=None,
        multitier_validation_context=None,
        multitier_tier_verdict=None,
    ) == {}
    details = autopilot._selection_context_details(
        seq_baseline_draw_reference={"reason": "due"},
        seq_fresh_eval_context={"candidate": "c", "source_trial_id": 1, "extra": 0},
        seq_candidate_replay_context={"candidate": "c", "source_trial_id": 2, "k": 3},
        multitier_validation_context={"stage": "t2", "tier": 2, "candidate": "c"},
        multitier_tier_verdict="pass",
    )
    assert details["seq_baseline_reference_draw"] is True
    assert details["seq_baseline_reference_reason"] == "due"
    assert details["seq_promotion_fresh_eval"] == {"candidate": "c", "source_trial_id": 1}
    assert details["seq_candidate_replay"]["combined_E"] is None
    assert details["multitier_validation"]["policy_version"] == autopilot.MULTITIER_POLICY_VERSION
    assert details["multitier_validation"]["verdict"] == "pass"


def test_eval_fence_fields() -> None:
    absent = {"eval_fence_state": "absent", "eval_fence_enforcement": ""}
    assert autopilot._eval_fence_fields(types.SimpleNamespace(details=None)) == absent
    assert autopilot._eval_fence_fields(types.SimpleNamespace(details={})) == absent
    fenced = types.SimpleNamespace(
        details={"eval_fence": {"state": "enforced", "fence_enforcement": "strict"}}
    )
    assert autopilot._eval_fence_fields(fenced) == {
        "eval_fence_state": "enforced",
        "eval_fence_enforcement": "strict",
    }


def test_bsv_observe_is_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("AUTOPILOT_BSV_OBSERVE", raising=False)
    state: dict[str, Any] = {}
    payload = autopilot._bsv_observe_payload(
        state=state,
        eval_result=None,
        species_name="s",
        trial_counter=1,
        action={},
        parent_trial_id=None,
        pareto_status="frontier",
        verdict=True,
    )
    assert payload == {} and state == {}


def test_plot_paths_live_under_plots_dir() -> None:
    paths = autopilot._plot_paths()
    assert len(paths) == 6
    assert all(p.startswith(str(autopilot.PLOTS_DIR)) and p.endswith(".png") for p in paths)


# ── B1-06: controller prompt assembly ───────────────────────────────────────


def test_prompt_section_folds_failures_into_text() -> None:
    assert autopilot._prompt_section(lambda: "ok", "(x: {exc})") == "ok"

    def boom() -> str:
        raise ValueError("nope")

    assert autopilot._prompt_section(boom, "(x unavailable: {exc})") == "(x unavailable: nope)"


def test_journal_trustworthiness_text_renders_static_guidance(monkeypatch) -> None:
    class Journal:
        def trustworthiness_score(self) -> dict[str, Any]:
            return {
                "total": 4,
                "trustworthy": 3,
                "corrupted": 1,
                "ratio": 0.75,
                "corrupted_by": {"abc": 1},
                "low_signal": True,
            }

        def recent(self, n: int) -> list[Any]:
            return [types.SimpleNamespace(deficiency_category="reproduction_confirmed")]

    host = types.ModuleType("host_health")

    class HostHealthState:
        @staticmethod
        def snapshot() -> Any:
            return types.SimpleNamespace(
                is_throttled=lambda: (False, []), memory_residency_warnings=lambda: []
            )

    host.HostHealthState = HostHealthState
    monkeypatch.setitem(sys.modules, "host_health", host)
    text = autopilot._journal_trustworthiness_text(Journal())
    lines = text.split("\n")
    assert lines[:5] == [
        "total trials: 4",
        "trustworthy:  3",
        "corrupted:    1",
        "ratio:        75.0%",
        "corrupted-by breakdown: abc:1",
    ]
    assert lines[5] == autopilot._TRUST_LOW_SIGNAL_TEXT
    assert lines[6].startswith("reproduction_confirmed (convergence, last 10): 1 — these reproduce")
    assert lines[7] == autopilot._TRUST_ATTRIBUTION_GUARD_TEXT
    assert lines[8] == "host-health: " + autopilot._TRUST_HOST_NOMINAL_TEXT


def test_build_controller_prompt_refuses_without_model_signatures(monkeypatch, caplog) -> None:
    def unavailable() -> Any:
        raise autopilot.ModelSignaturesUnavailableError("no descriptor")

    monkeypatch.setattr(autopilot, "_read_guidance_file", lambda *a: "")
    monkeypatch.setattr(autopilot, "_render_system_card", lambda state: "")
    monkeypatch.setattr(autopilot, "_format_blacklist_for_prompt", lambda bl: "")
    monkeypatch.setattr(autopilot, "load_model_signatures", unavailable)
    monkeypatch.setattr(autopilot, "_batch_telemetry_text", _no)
    with caplog.at_level(logging.CRITICAL, logger=autopilot.log.name):
        prompt = autopilot._build_controller_prompt(
            state={},
            journal=None,
            archive=None,
            gate=None,
            seeder=None,
            meta=None,
            memory=None,
            lab=None,
            blacklist=[],
            strategy_store=None,
            memory_count=0,
            converged=False,
            dry_run=True,
            trial_counter=1,
            last_criticism_text="",
            plot_paths=[],
            quality_exclude_before_ts=None,
            belief_ready=None,
        )
    assert prompt is None
    assert any("model signatures unavailable" in r.getMessage() for r in caplog.records)


def test_planner_known_actions_is_the_full_vocabulary() -> None:
    assert len(autopilot._PLANNER_KNOWN_ACTIONS) == len(set(autopilot._PLANNER_KNOWN_ACTIONS)) == 15
    assert {"seed_batch", "numeric_trial", "rollback"} <= set(autopilot._PLANNER_KNOWN_ACTIONS)


# ── B1-11: authority gate env derived lazily ────────────────────────────────


def test_required_gate_env_is_derived_lazily_and_cached(monkeypatch) -> None:
    calls: list[int] = []
    monkeypatch.delitem(autopilot.__dict__, "AUTOPILOT_REQUIRED_GATE_ENV", raising=False)
    monkeypatch.setattr(autopilot, "_required_gate_env", lambda: calls.append(1) or {"K": "v"})
    try:
        assert autopilot.AUTOPILOT_REQUIRED_GATE_ENV == {"K": "v"}
        assert autopilot._authority_gate_env() == {"K": "v"}
        assert calls == [1]
    finally:
        autopilot.__dict__.pop("AUTOPILOT_REQUIRED_GATE_ENV", None)
    with pytest.raises(AttributeError):
        autopilot.NO_SUCH_AUTOPILOT_NAME  # noqa: B018


def test_patched_gate_env_global_is_what_attestation_reads(monkeypatch) -> None:
    monkeypatch.setattr(autopilot, "AUTOPILOT_REQUIRED_GATE_ENV", {"LOOP82_TEST_KEY": "on"})
    monkeypatch.delenv("LOOP82_TEST_KEY", raising=False)
    payload = autopilot._startup_attestation_payload()
    assert payload["missing_or_mismatch"]["LOOP82_TEST_KEY"] == {"expected": "on", "actual": ""}
    assert "LOOP82_TEST_KEY" in payload["gate_env"]


# ── B1-19: dead definitions stay removed ────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    [
        "_pool_total_question_count",
        "SYSTEM_CARD_PATH",
        "_read_baseline_yaml",
        "invoke_controller",
        "_invoke_controller_impl",
        "_canonical_action",
    ],
)
def test_dead_definitions_are_gone(name: str) -> None:
    assert name not in autopilot.__dict__


# ── B1-18: size ratchet on autopilot.py ─────────────────────────────────────
# Ceilings start at today's values. Lower them whenever the loop is split further;
# never raise them without an operator decision.

AUTOPILOT_LOC_CEILING = 13_960
DEFAULT_FUNCTION_LIMIT = 210
FUNCTION_LIMITS = {"_run_loop_inner": 2_170}


def test_size_ratchet_autopilot_module_and_functions() -> None:
    import ast
    from pathlib import Path

    src = Path(autopilot.__file__).read_text()
    loc = len(src.splitlines())
    assert loc <= AUTOPILOT_LOC_CEILING, (
        f"autopilot.py grew to {loc} lines (ceiling {AUTOPILOT_LOC_CEILING}); extract code"
    )
    over = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            length = node.end_lineno - node.lineno + 1
            limit = FUNCTION_LIMITS.get(node.name, DEFAULT_FUNCTION_LIMIT)
            if length > limit:
                over[node.name] = (length, limit)
    assert not over, f"functions over their length limit (length, limit): {over}"
