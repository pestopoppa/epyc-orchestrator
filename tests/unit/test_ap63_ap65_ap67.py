"""Unit tests for AP-63(a), AP-65, and AP-67 autopilot preconditions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "autopilot"))

import actions  # noqa: E402
import autopilot  # noqa: E402
import config_applicator  # noqa: E402
import safety_gate  # noqa: E402
from experiment_journal import (  # noqa: E402
    ExperimentJournal,
    JournalEntry,
    measurement_tuple,
    resolve_parent_id,
)
from run_manifest import build_run_manifest  # noqa: E402
from species import numeric_swarm  # noqa: E402
from src.features import Features, reset_features  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_feature_cache():
    reset_features()
    yield
    reset_features()


def _entry(trial_id: int, species: str = "seeder", **kw) -> JournalEntry:
    base = dict(
        trial_id=trial_id,
        timestamp="2026-12-01T00:00:00+00:00",
        species=species,
        action_type="seed_batch",
        tier=1,
        quality=2.0,
        speed=10.0,
        cost=0.1,
        reliability=1.0,
        pareto_status="frontier",
    )
    base.update(kw)
    return JournalEntry(**base)


def _promote(journal: ExperimentJournal, trial_id: int) -> None:
    journal.append_baseline_promotion_event(
        source_trial_id=trial_id,
        tier=1,
        previous_quality=1.0,
        new_quality=2.0,
        reason="test",
        proof={},
        result_metrics={},
        baseline_state={},
    )


# ── AP-63(a): manifest stamping + explicit parent_id precedence ─────────────


def test_ap63_default_flag_off():
    assert Features().autopilot_explicit_parent_id is False
    assert autopilot._explicit_parent_id_enabled() is False


def test_ap63_manifest_and_parent_id_round_trip(tmp_path: Path):
    src = tmp_path / "src.py"
    src.write_text("x = 1\n", encoding="utf-8")
    manifest = build_run_manifest(
        source_paths={"autopilot": src},
        task={"type": "seed_batch"},
        evaluator={"class": "EvalTower", "url": "http://127.0.0.1:8000"},
    )
    journal = ExperimentJournal(journal_dir=tmp_path / "journal", segment_snapshots=False)
    journal.record(_entry(0, run_manifest=manifest, parent_id=42, parent_trial=99))

    reloaded = ExperimentJournal(journal_dir=tmp_path / "journal", segment_snapshots=False)
    row = reloaded.all_entries()[0]
    assert row.run_manifest == manifest
    assert row.run_manifest_sha256 == manifest["manifest_sha256"]
    assert row.measurement["run_manifest"] == manifest["manifest_sha256"]
    assert row.parent_id == 42
    assert row.parent_trial == 99
    assert resolve_parent_id(row) == 42
    assert row.effective_parent_id() == 42


def test_ap63_explicit_parent_id_precedence_and_legacy_fallback(tmp_path: Path, monkeypatch):
    journal = ExperimentJournal(journal_dir=tmp_path / "journal", segment_snapshots=False)
    journal.record(_entry(0, config_snapshot={"k": "promoted"}))
    _promote(journal, 0)
    # Trial 1 is newer same-species, NOT promoted (heuristic would pick 1).
    journal.record(_entry(1, config_snapshot={"k": "unpromoted"}))

    # Flag OFF (default): heuristic wins and explicit parent_id stays None.
    monkeypatch.delenv("AUTOPILOT_EXPLICIT_PARENT_ID", raising=False)
    lin = {"parent_trial_id": 0}
    pid_off, ptid_off, pentry_off = autopilot.resolve_explicit_trial_parent(
        journal, "seeder", lin, {"type": "seed_batch"}
    )
    assert pid_off is None
    assert ptid_off == 1
    assert pentry_off is not None and pentry_off.trial_id == 1

    # Flag ON: explicit parent_id from lineage or action wins over heuristic.
    monkeypatch.setenv("AUTOPILOT_EXPLICIT_PARENT_ID", "1")
    pid_on, ptid_on, pentry_on = autopilot.resolve_explicit_trial_parent(
        journal, "seeder", lin, {"type": "seed_batch"}
    )
    assert pid_on == 0
    assert ptid_on == 0
    assert pentry_on is not None and pentry_on.trial_id == 0

    pid_act, ptid_act, pentry_act = autopilot.resolve_explicit_trial_parent(
        journal, "seeder", lin, {"type": "seed_batch", "parent_id": 0}
    )
    assert pid_act == 0 and ptid_act == 0 and pentry_act.trial_id == 0

    # Legacy JSONL row without parent_id or run_manifest_sha256 loads cleanly and falls back.
    jsonl = next((tmp_path / "journal").glob("*.jsonl"))
    rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    for r in rows:
        if "trial_id" in r:
            r.pop("parent_id", None)
            r.pop("run_manifest_sha256", None)
            r.pop("run_manifest", None)
            r.pop("lineage", None)
            r["parent_trial"] = 7
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    legacy = ExperimentJournal(journal_dir=tmp_path / "journal", segment_snapshots=False).all_entries()[1]
    assert legacy.parent_id is None
    assert legacy.run_manifest_sha256 == ""
    assert legacy.parent_trial == 7
    assert resolve_parent_id(legacy) == 7
    assert "run_manifest" not in measurement_tuple(legacy)


# ── AP-65: _proxy_check default warning-only + opt-in thresholded gate ──────


def _proxy_gate(tmp_path: Path) -> safety_gate.SafetyGate:
    gate = safety_gate.SafetyGate(baseline_path=tmp_path / "absent.yaml", use_sequential=False)
    gate.baseline.quality = 1.67
    gate.baseline.baselines_by_tier = {1: 1.67}
    gate.baseline.per_suite_quality = {"easy": 1.0, "hard_a": 2.0, "hard_b": 2.0}
    gate.baseline.per_suite_quality_by_tier = {1: {"easy": 1.0, "hard_a": 2.0, "hard_b": 2.0}}
    gate.baseline.frontdoor_speed = 10.0
    return gate


def test_ap65_default_off_stays_warning_only(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("AUTOPILOT_PROXY_CHECK_ENFORCE", raising=False)
    assert Features().autopilot_proxy_check_enforce is False
    gate = _proxy_gate(tmp_path)
    cand = safety_gate.EvalResult(
        tier=1,
        quality=1.80,
        speed=12.0,
        cost=0.1,
        reliability=1.0,
        per_suite_quality={"easy": 2.0, "hard_a": 1.91, "hard_b": 1.91},
        routing_distribution={"worker": 1.0},
    )
    verdict = gate.check(cand)
    assert verdict.passed is True
    assert any("Proxy-only improvement" in w for w in verdict.warnings)
    assert "proxy_only_improvement" not in verdict.categories


def test_ap65_opt_in_enforce_binds_above_threshold_and_respects_tradeoffs(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_PROXY_CHECK_ENFORCE", "1")
    gate = _proxy_gate(tmp_path)

    # Binding case: overall +0.13, 1 suite +1.00 >= 0.30, 2 suites -0.30 each (sum -0.60 <= -0.50).
    # Note: per-suite drops are -0.09 (> -0.10) or sparse so per_suite_regression doesn't mask it.
    gate.baseline.per_suite_quality_by_tier = {1: {"easy": 1.0, "hard_a": 2.0, "hard_b": 2.0}}
    gate.baseline.per_suite_counts_by_tier = {1: {"easy": 2, "hard_a": 2, "hard_b": 2}}
    proxy_cand = safety_gate.EvalResult(
        tier=1,
        quality=1.80,
        speed=12.0,
        cost=0.1,
        reliability=1.0,
        per_suite_quality={"easy": 2.0, "hard_a": 1.7, "hard_b": 1.7},
        per_suite_counts={"easy": 2, "hard_a": 2, "hard_b": 2},
        routing_distribution={"worker": 1.0},
    )
    ev = safety_gate.gate_evidence_from(gate, proxy_cand)
    pure = safety_gate.verdict_from_evidence(proxy_cand, ev)
    verdict = gate.check(proxy_cand)
    assert verdict.passed is False
    assert "proxy_only_improvement" in verdict.categories
    assert any("Proxy-only improvement (enforced)" in v for v in verdict.violations)
    assert (pure.passed, pure.violations, pure.warnings, pure.categories) == (
        verdict.passed, verdict.violations, verdict.warnings, verdict.categories
    )

    # Non-binding case 1: negative overall quality delta (e.g. speed/cost Pareto tradeoff) stays warning-only.
    tradeoff = safety_gate.EvalResult(
        tier=1,
        quality=1.60,  # >= 95% of 1.67 so no aggregate regression violation, but overall_delta < 0
        speed=25.0,
        cost=0.05,
        reliability=1.0,
        per_suite_quality={"easy": 2.0, "hard_a": 1.7, "hard_b": 1.7},
        per_suite_counts={"easy": 2, "hard_a": 2, "hard_b": 2},
        routing_distribution={"worker": 1.0},
    )
    tv = gate.check(tradeoff)
    assert tv.passed is True
    assert "proxy_only_improvement" not in tv.categories
    assert any("Proxy-only improvement" in w for w in tv.warnings)

    # Non-binding case 2: single declined suite (n_declined=1 < 2) stays warning-only.
    one_dec = safety_gate.EvalResult(
        tier=1,
        quality=1.80,
        speed=12.0,
        cost=0.1,
        reliability=1.0,
        per_suite_quality={"easy": 2.0, "hard_a": 1.7, "hard_b": 2.0},
        per_suite_counts={"easy": 2, "hard_a": 2, "hard_b": 2},
        routing_distribution={"worker": 1.0},
    )
    ov = gate.check(one_dec)
    assert ov.passed is True
    assert "proxy_only_improvement" not in ov.categories
    assert any("Proxy-only improvement" in w for w in ov.warnings)


# ── AP-67: multi-param planner numeric tell with live preimage fill ─────────


THINK_HARDER_ENV_PREIMAGE = {
    "schema_version": config_applicator.PARAM_PREIMAGE_SCHEMA,
    "status": "ok",
    "reversible": True,
    "source_pid": 1234,
    "params": [
        "think_harder.cot_roi_threshold",
        "think_harder.min_expected_roi",
        "think_harder.token_budget_max",
        "think_harder.token_budget_min",
    ],
    "hot_swap": {},
    "env": {
        "ORCHESTRATOR_THINK_HARDER_MIN_EXPECTED_ROI": {"present": True, "value": "0.02"},
        "ORCHESTRATOR_THINK_HARDER_TOKEN_BUDGET_MIN": {"present": True, "value": "1024"},
        "ORCHESTRATOR_THINK_HARDER_TOKEN_BUDGET_MAX": {"present": True, "value": "4096"},
        "ORCHESTRATOR_THINK_HARDER_COT_ROI_THRESHOLD": {"present": True, "value": "0.3"},
    },
}


def test_ap67_single_param_and_multi_param_with_complete_preimage(tmp_path: Path, monkeypatch):
    assert Features().autopilot_planner_numeric_tell is False
    monkeypatch.setenv("AUTOPILOT_PLANNER_NUMERIC_TELL", "1")
    swarm = numeric_swarm.NumericSwarm(db_path=tmp_path / "numeric.db")
    gate = safety_gate.SafetyGate(baseline_path=tmp_path / "absent.yaml", use_sequential=False)

    class Tower:
        def hybrid_eval(self):
            return safety_gate.EvalResult(
                tier=1,
                quality=2.1,
                speed=20.0,
                cost=0.1,
                reliability=1.0,
                n_questions=1,
                eval_wall_s=2.0,
                question_results=[{"qid": "q1"}],
                details={"cost_tier_observed_count": 1, "reliability_observed_count": 1},
            )

    def _patch_apply_and_preimage(monkeypatch, preimage_payload):
        for name in ("scripts.autopilot.autopilot", "autopilot"):
            mod = sys.modules.get(name)
            if mod is not None:
                monkeypatch.setattr(mod, "apply_params", lambda _p: {"status": "ok"})
        for name in ("scripts.autopilot.actions", "actions"):
            mod = sys.modules.get(name)
            if mod is not None:
                monkeypatch.setattr(mod, "_capture_param_preimage", lambda _p: dict(preimage_payload))

    _patch_apply_and_preimage(monkeypatch, THINK_HARDER_ENV_PREIMAGE)

    # 1. Single-param surface still works end-to-end.
    state_one: dict = {}
    res_one, _ = autopilot.dispatch_action(
        {"type": "numeric_trial", "surface": "chat_pipeline", "params": {"chat.try_cheap_first_q_threshold": 0.6}},
        seeder=None, swarm=swarm, forge=None, lab=None, tower=Tower(),
        gate=gate, archive=None, journal=None, state=state_one,
    )
    verdict_one, obs_one = actions.run_numeric_gate_check(state_one, gate, res_one)
    actions.finalize_numeric_trial(state_one, swarm, res_one, verdict_one, gate, observation=obs_one)
    assert len(swarm._get_study("chat_pipeline").trials) == 1
    assert res_one.details["planner_numeric_tell"]["status"] == "recorded"

    # 2. 1-param explicit planner trial on 4-param surface fills untouched params from live preimage.
    state_multi: dict = {}
    res_multi, _ = autopilot.dispatch_action(
        {"type": "numeric_trial", "surface": "think_harder", "params": {"think_harder.min_expected_roi": 0.05}},
        seeder=None, swarm=swarm, forge=None, lab=None, tower=Tower(),
        gate=gate, archive=None, journal=None, state=state_multi,
    )
    verdict_multi, obs_multi = actions.run_numeric_gate_check(state_multi, gate, res_multi)
    actions.finalize_numeric_trial(state_multi, swarm, res_multi, verdict_multi, gate, observation=obs_multi)

    study = swarm._get_study("think_harder")
    assert len(study.trials) == 1
    t = study.trials[0]
    assert t.state.name == "COMPLETE"
    assert t.user_attrs["source"] == "planner"
    assert t.user_attrs["planner_explicit_params"] == ["think_harder.min_expected_roi"]
    assert t.user_attrs["preimage_filled_params"] == [
        "think_harder.cot_roi_threshold",
        "think_harder.token_budget_max",
        "think_harder.token_budget_min",
    ]
    assert t.params == {
        "think_harder.min_expected_roi": 0.05,
        "think_harder.token_budget_min": 1024,
        "think_harder.token_budget_max": 4096,
        "think_harder.cot_roi_threshold": 0.3,
    }
    assert res_multi.details["planner_numeric_tell"]["status"] == "recorded"

    # NSGA-II continues suggesting full 4-param vectors cleanly after ingesting the planner trial.
    sug = swarm.suggest_trial("think_harder")
    assert set(sug["params"]) == set(t.params)


def test_ap67_fail_closed_on_incomplete_preimage_no_zero_fill(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_PLANNER_NUMERIC_TELL", "1")
    swarm = numeric_swarm.NumericSwarm(db_path=tmp_path / "numeric.db")
    gate = safety_gate.SafetyGate(baseline_path=tmp_path / "absent.yaml", use_sequential=False)

    incomplete = json.loads(json.dumps(THINK_HARDER_ENV_PREIMAGE))
    incomplete["env"]["ORCHESTRATOR_THINK_HARDER_COT_ROI_THRESHOLD"] = {"present": False, "value": None}

    # Direct record_planner_trial refuses incomplete preimage and never substitutes 0.0.
    out = swarm.record_planner_trial(
        "think_harder",
        {"think_harder.min_expected_roi": 0.05},
        (2.0, 10.0, -0.1, 1.0),
        cost_tier_observed_count=1,
        reliability_observed_count=1,
        preimage=incomplete,
    )
    assert out["status"] == "skipped"
    assert "incomplete_preimage_missing_params" in out["reason"]
    assert "think_harder.cot_roi_threshold" in out["reason"]
    assert len(swarm._get_study("think_harder").trials) == 0

    # End-to-end dispatch -> finalize also records the fail-closed reason without touching study.
    class Tower:
        def hybrid_eval(self):
            return safety_gate.EvalResult(
                tier=1, quality=2.1, speed=20.0, cost=0.1, reliability=1.0,
                n_questions=1, eval_wall_s=2.0, question_results=[{"qid": "q1"}],
                details={"cost_tier_observed_count": 1, "reliability_observed_count": 1},
            )

    for name in ("scripts.autopilot.autopilot", "autopilot"):
        mod = sys.modules.get(name)
        if mod is not None:
            monkeypatch.setattr(mod, "apply_params", lambda _p: {"status": "ok"})
    for name in ("scripts.autopilot.actions", "actions"):
        mod = sys.modules.get(name)
        if mod is not None:
            monkeypatch.setattr(mod, "_capture_param_preimage", lambda _p: incomplete)
    state: dict = {}
    res, _ = autopilot.dispatch_action(
        {"type": "numeric_trial", "surface": "think_harder", "params": {"think_harder.min_expected_roi": 0.05}},
        seeder=None, swarm=swarm, forge=None, lab=None, tower=Tower(),
        gate=gate, archive=None, journal=None, state=state,
    )
    verdict, obs = actions.run_numeric_gate_check(state, gate, res)
    actions.finalize_numeric_trial(state, swarm, res, verdict, gate, observation=obs)
    assert len(swarm._get_study("think_harder").trials) == 0
    assert res.details["planner_numeric_tell"]["status"] == "skipped"
    assert "think_harder.cot_roi_threshold" in res.details["planner_numeric_tell"]["reason"]


def test_ap67_strict_refusal_to_tell_planner_failures(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_PLANNER_NUMERIC_TELL", "1")
    swarm = numeric_swarm.NumericSwarm(db_path=tmp_path / "numeric.db")

    # 1. Direct refusal of failure outcome classes on record_planner_trial.
    for cls in ("startup", "preflight", "runtime", "unknown", "failed", "infeasible"):
        out = swarm.record_planner_trial(
            "think_harder",
            {"think_harder.min_expected_roi": 0.05},
            (0.0, 0.0, -1.0, 0.0),
            outcome_class=cls,
            cost_tier_observed_count=1,
            reliability_observed_count=1,
            preimage=THINK_HARDER_ENV_PREIMAGE,
        )
        assert out["status"] == "skipped"
        assert "planner_failure_not_told" in out["reason"]

    # 2. finalize_numeric_trial refuses infra/scoring failure, unmeasured, retry_not_revert, excluded, and bare failed verdict.
    base_marker = {
        "surface": "think_harder",
        "params": {"think_harder.min_expected_roi": 0.05},
        "preimage": THINK_HARDER_ENV_PREIMAGE,
    }
    cases = [
        (dict(infra_failed_count=1), safety_gate.SafetyVerdict(passed=True), {}),
        (dict(scoring_failed_count=1), safety_gate.SafetyVerdict(passed=True), {}),
        (dict(quality_measured=False), safety_gate.SafetyVerdict(passed=True), {}),
        ({}, safety_gate.SafetyVerdict(passed=False, reliability_blocked=True), {}),
        ({}, safety_gate.SafetyVerdict(passed=True), {"excluded": True}),
        ({}, safety_gate.SafetyVerdict(passed=False, violations=["boom"]), {"observation": None}),
    ]
    for res_kw, verdict, fin_kw in cases:
        res = safety_gate.EvalResult(
            tier=1,
            quality=1.0,
            speed=10.0,
            cost=0.1,
            reliability=1.0,
            details={
                "cost_tier_observed_count": 1,
                "reliability_observed_count": 1,
                "numeric_trial_applied_params": {"think_harder.min_expected_roi": 0.05},
            },
            **res_kw,
        )
        state = {actions.PLANNER_NUMERIC_STATE_KEY: dict(base_marker)}
        actions.finalize_numeric_trial(state, swarm, res, verdict, None, **fin_kw)
        assert actions.PLANNER_NUMERIC_STATE_KEY not in state
    assert len(swarm._get_study("think_harder").trials) == 0
