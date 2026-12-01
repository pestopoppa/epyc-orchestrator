"""W3 acceptance tests: safe role-restart applicator, boundary exclusion, and batched protocol."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "autopilot"))

from scripts.autopilot import actions  # noqa: E402
from scripts.autopilot import config_applicator as applicator  # noqa: E402
from scripts.autopilot.experiment_journal import (  # noqa: E402
    EXOGENOUS_ROLE_RESTART_EVENT_TYPE,
    ExperimentJournal,
    JournalEntry,
    is_learning_eligible,
)
from scripts.autopilot.safety_gate import EvalResult, SafetyVerdict  # noqa: E402
from src.autopilot_core.journal_reconstruction import (  # noqa: E402
    reconstruct_archive_from_journal_rows,
)
from src.autopilot_core.learning_exclusions import (  # noqa: E402
    classify_learning_exclusion,
)
from src.registry.capability_registry import load_capability_registry  # noqa: E402


SAMPLE_REGISTRY_WITH_COMMENTS = """# Header comment must survive rollback byte-identically
server_mode:
  frontdoor:
    # Keep formatting and trailing spaces intact
    host: "127.0.0.1"
    port: 8070
    acceleration:
      draft_max: 16
      p_split: 0.0
  worker_general:
    host: "127.0.0.1"
    port: 8070
    compaction_profile: "default"
"""


@pytest.fixture(autouse=True)
def _hermetic_restart_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests isolated from host GPU-quiet/MI210 window locks."""
    monkeypatch.setattr(applicator, "_ap3_restart_block", lambda: None)


def _write_autopilot_state(tmp_path: Path, *, paused: bool = False) -> Path:
    state_path = tmp_path / "autopilot_state.json"
    state_path.write_text(
        json.dumps({"paused": paused, "trial_counter": 42}, indent=2) + "\n",
        encoding="utf-8",
    )
    return state_path


def _write_registry(tmp_path: Path, text: str = SAMPLE_REGISTRY_WITH_COMMENTS) -> tuple[Path, bytes]:
    reg_path = tmp_path / "model_registry.yaml"
    reg_path.write_text(text, encoding="utf-8")
    return reg_path, reg_path.read_bytes()


def test_w3_shadowed_role_restart_passes_health_smoke_journals_and_resumes_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state_path = _write_autopilot_state(tmp_path, paused=False)
    reg_path, _orig_bytes = _write_registry(tmp_path)
    journal = ExperimentJournal(journal_dir=tmp_path / "journal", create=True)
    monkeypatch.setenv("AUTOPILOT_W3_TEST_ENV", "baseline")

    events_seen: list[str] = []
    reload_calls: list[dict[str, Any]] = []
    health_ports: list[int] = []

    def fake_reload(cmd, *, cwd, env, timeout, check):
        events_seen.append("reload")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        assert state["paused"] is True
        assert state["pause_owner"] == applicator.DISPATCH_PAUSE_OWNER
        reg = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
        assert reg["server_mode"]["frontdoor"]["acceleration"]["draft_max"] == 24
        assert env["AUTOPILOT_W3_TEST_ENV"] == "candidate"
        reload_calls.append({"cmd": cmd, "cwd": cwd, "env": env, "timeout": timeout, "check": check})

    def fake_wait_for_health(port: int, timeout: int = 120, path: str = "/health") -> bool:
        events_seen.append("health")
        health_ports.append(port)
        assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is True
        return True

    def fake_smoke(role: str, affected: list[str]) -> dict[str, Any]:
        events_seen.append("smoke")
        assert role == "frontdoor"
        assert affected == ["frontdoor", "coder_escalation"]
        assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is True
        return {"status": "ok", "tokens_predicted": 1, "timing_excluded": True}

    result = applicator.restart_role(
        "frontdoor",
        env_overrides={"AUTOPILOT_W3_TEST_ENV": "candidate"},
        registry_overrides={"server_mode.frontdoor.acceleration.draft_max": 24},
        affected_roles=["coder_escalation", "frontdoor"],
        smoke_check=fake_smoke,
        strict=True,
        pause_dispatch=True,
        autopilot_state_path=state_path,
        dispatch_pause_grace_s=0.0,
        registry_path=reg_path,
        journal=journal,
        trial_id=42,
        reload_runner=fake_reload,
        wait_for_health_fn=fake_wait_for_health,
    )

    assert result["status"] == "ok"
    assert events_seen[0] == "reload"
    assert events_seen[-1] == "smoke"
    assert set(events_seen[1:-1]) == {"health"}
    assert len(reload_calls) == 1
    assert reload_calls[0]["cmd"][-2:] == ["reload", "frontdoor"]
    assert 8070 in health_ports
    assert result["health_gate"]["status"] == "ok"
    assert result["smoke_check"]["status"] == "ok"
    assert result["affected_roles"] == ["frontdoor", "coder_escalation"]

    # Exogenous role restart boundary event persisted on disk
    exo_events = journal.exogenous_role_restart_events()
    assert len(exo_events) == 1
    assert exo_events[0]["type"] == EXOGENOUS_ROLE_RESTART_EVENT_TYPE
    assert exo_events[0]["role"] == "frontdoor"
    assert exo_events[0]["affected_roles"] == ["frontdoor", "coder_escalation"]
    assert exo_events[0]["status"] == "ok"
    assert exo_events[0]["started_at"]
    assert exo_events[0]["finished_at"]
    assert exo_events[0]["env_keys"] == ["AUTOPILOT_W3_TEST_ENV"]
    assert exo_events[0]["registry_override_keys"] == [
        "server_mode.frontdoor.acceleration.draft_max"
    ]

    # Reload from disk proves append-only round-trip without creating a fake trial row
    reloaded = ExperimentJournal(journal_dir=tmp_path / "journal")
    assert reloaded.count() == 0
    assert reloaded.exogenous_role_restart_events() == exo_events

    # Dispatch cleanly resumed
    final_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert final_state["paused"] is False
    assert final_state["pause_owner"] is None
    assert final_state["pause_token"] is None


def test_w3_failed_health_gate_rolls_back_byte_identically_and_resumes_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state_path = _write_autopilot_state(tmp_path, paused=False)
    reg_path, orig_bytes = _write_registry(tmp_path)
    journal = ExperimentJournal(journal_dir=tmp_path / "journal", create=True)
    monkeypatch.setenv("AUTOPILOT_W3_PRIOR_ENV", "original_val")
    monkeypatch.delenv("AUTOPILOT_W3_NEW_ENV", raising=False)

    reload_envs: list[dict[str, str]] = []
    smoke_called: list[str] = []

    def fake_reload(cmd, *, cwd, env, timeout, check):
        reload_envs.append(dict(env))
        if len(reload_envs) == 2:
            # Before rollback reload runs, registry must already be byte-identical.
            assert reg_path.read_bytes() == orig_bytes

    result = applicator.restart_role(
        "frontdoor",
        env_overrides={
            "AUTOPILOT_W3_PRIOR_ENV": "mutated_val",
            "AUTOPILOT_W3_NEW_ENV": "added_val",
        },
        registry_overrides={"server_mode.frontdoor.acceleration.draft_max": 32},
        affected_roles=["frontdoor"],
        smoke_check=lambda r, _a: smoke_called.append(r) or True,
        strict=True,
        pause_dispatch=True,
        autopilot_state_path=state_path,
        dispatch_pause_grace_s=0.0,
        registry_path=reg_path,
        journal=journal,
        reload_runner=fake_reload,
        wait_for_health_fn=lambda port, timeout=120: False,
    )

    assert result["status"] == "error"
    assert result["error"] == "health_gate_failed"
    assert smoke_called == []
    assert result["rollback"]["attempted"] is True
    assert result["rollback"]["status"] == "ok"
    assert result["rollback"]["registry"]["status"] == "ok"
    assert reg_path.read_bytes() == orig_bytes

    assert len(reload_envs) == 2
    assert reload_envs[0]["AUTOPILOT_W3_PRIOR_ENV"] == "mutated_val"
    assert reload_envs[0]["AUTOPILOT_W3_NEW_ENV"] == "added_val"
    assert reload_envs[1]["AUTOPILOT_W3_PRIOR_ENV"] == "original_val"
    assert "AUTOPILOT_W3_NEW_ENV" not in reload_envs[1]

    exo_events = journal.exogenous_role_restart_events()
    assert len(exo_events) == 1
    assert exo_events[0]["status"] == "error"
    assert exo_events[0]["rollback_status"] == "ok"

    assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is False


def test_w3_failed_smoke_completion_rolls_back_byte_identically(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state_path = _write_autopilot_state(tmp_path, paused=False)
    reg_path, orig_bytes = _write_registry(tmp_path)
    journal = ExperimentJournal(journal_dir=tmp_path / "journal", create=True)
    monkeypatch.setenv("AUTOPILOT_W3_SMOKE_ENV", "v1")

    reload_envs: list[dict[str, str]] = []

    def fake_reload(cmd, *, cwd, env, timeout, check):
        reload_envs.append(dict(env))

    result = applicator.restart_role(
        "worker_general",
        env_overrides={"AUTOPILOT_W3_SMOKE_ENV": "v2"},
        registry_overrides={"server_mode.worker_general.compaction_profile": "S8"},
        affected_roles=["worker_general"],
        smoke_check=lambda _r, _a: {"status": "error", "error": "canned completion failed"},
        strict=True,
        pause_dispatch=True,
        autopilot_state_path=state_path,
        dispatch_pause_grace_s=0.0,
        registry_path=reg_path,
        journal=journal,
        reload_runner=fake_reload,
        wait_for_health_fn=lambda port, timeout=120: True,
    )

    assert result["status"] == "error"
    assert result["error"] == "canned completion failed"
    assert result["health_gate"]["status"] == "ok"
    assert result["smoke_check"]["status"] == "error"
    assert result["rollback"]["status"] == "ok"
    assert reg_path.read_bytes() == orig_bytes
    assert len(reload_envs) == 2
    assert reload_envs[1]["AUTOPILOT_W3_SMOKE_ENV"] == "v1"
    assert journal.exogenous_role_restart_events()[0]["rollback_status"] == "ok"
    assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is False


def test_w3_health_exception_rolls_back_and_grace_sleep_exception_restores_pause(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Health hook raises: must still roll back registry + env and resume dispatch.
    state_path = _write_autopilot_state(tmp_path, paused=False)
    reg_path, orig_bytes = _write_registry(tmp_path)
    journal = ExperimentJournal(journal_dir=tmp_path / "journal", create=True)
    monkeypatch.setenv("AUTOPILOT_W3_EXC_ENV", "before")

    reload_calls: list[dict[str, str]] = []

    def exploding_health(_port: int, timeout: int = 120) -> bool:
        raise RuntimeError("socket exploded")

    result = applicator.restart_role(
        "frontdoor",
        env_overrides={"AUTOPILOT_W3_EXC_ENV": "after"},
        registry_overrides={"server_mode.frontdoor.acceleration.draft_max": 48},
        affected_roles=["frontdoor"],
        smoke_check=lambda _r, _a: True,
        strict=True,
        pause_dispatch=True,
        autopilot_state_path=state_path,
        dispatch_pause_grace_s=0.0,
        registry_path=reg_path,
        journal=journal,
        reload_runner=lambda _c, *, env, **_kw: reload_calls.append(dict(env)),
        wait_for_health_fn=exploding_health,
    )

    assert result["status"] == "error"
    assert result["error"] == "health_gate_exception"
    assert reg_path.read_bytes() == orig_bytes
    assert len(reload_calls) == 2
    assert reload_calls[1]["AUTOPILOT_W3_EXC_ENV"] == "before"
    assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is False

    # 2. If grace_s sleep raises after lease was claimed, dispatch must NOT stay stuck paused.
    monkeypatch.setattr(
        applicator.time,
        "sleep",
        lambda _s: (_ for _ in ()).throw(RuntimeError("sleep interrupted")),
    )
    reload_after_sleep_fail: list[object] = []
    res2 = applicator.restart_role(
        "frontdoor",
        affected_roles=["frontdoor"],
        smoke_check=lambda _r, _a: True,
        strict=True,
        pause_dispatch=True,
        autopilot_state_path=state_path,
        dispatch_pause_grace_s=1.0,
        reload_runner=lambda *a, **kw: reload_after_sleep_fail.append(a),
    )
    assert res2["status"] == "error"
    assert res2["error"] == "failed to pause autopilot dispatch"
    assert reload_after_sleep_fail == []
    assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is False


def test_w3_strict_validation_rejects_missing_affected_roles_and_smoke_hook_never_infers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state_path = _write_autopilot_state(tmp_path, paused=False)
    monkeypatch.setattr(
        applicator,
        "resolve_restart_affected_roles",
        lambda *_a, **_kw: pytest.fail("strict restart must never infer affected_roles"),
    )
    reload_calls: list[object] = []

    for bad_affected in (None, [], ["   "]):
        res = applicator.restart_role(
            "frontdoor",
            affected_roles=bad_affected,
            smoke_check=lambda _r, _a: True,
            strict=True,
            autopilot_state_path=state_path,
            dispatch_pause_grace_s=0.0,
            reload_runner=lambda *a, **kw: reload_calls.append(a),
        )
        assert res["status"] == "error"
        assert res["reason"] == "affected_roles_required"

    for bad_smoke in (None, "not_callable"):
        res = applicator.restart_role(
            "frontdoor",
            affected_roles=["frontdoor"],
            smoke_check=bad_smoke,  # type: ignore[arg-type]
            strict=True,
            autopilot_state_path=state_path,
            dispatch_pause_grace_s=0.0,
            reload_runner=lambda *a, **kw: reload_calls.append(a),
        )
        assert res["status"] == "error"
        assert res["reason"] == "smoke_check_required"

    assert reload_calls == []
    assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is False


def test_w3_spanning_trials_crossing_exogenous_role_restart_are_auto_excluded(
    tmp_path: Path,
) -> None:
    journal = ExperimentJournal(journal_dir=tmp_path / "journal", create=True)

    # Trial 0: completed before restart window
    journal.record(
        JournalEntry(
            trial_id=0,
            timestamp="2026-12-01T09:02:00+00:00",
            species="numeric",
            action_type="numeric_trial",
            tier=1,
            quality=1.8,
            speed=20.0,
            cost=0.4,
            reliability=1.0,
            pareto_status="frontier",
            eval_details={"started_at": "2026-12-01T09:00:00+00:00", "eval_wall_s": 120.0},
        )
    )
    # Trial 1: started before (09:04:00) and finished after (09:06:00) restart -> SPANS!
    journal.record(
        JournalEntry(
            trial_id=1,
            timestamp="2026-12-01T09:06:00+00:00",
            species="numeric",
            action_type="numeric_trial",
            tier=1,
            quality=2.9,
            speed=99.0,
            cost=0.1,
            reliability=1.0,
            pareto_status="frontier",
            eval_details={"started_at": "2026-12-01T09:04:00+00:00", "eval_wall_s": 120.0},
        )
    )
    # Trial 2: started inside restart window via eval_wall_s -> SPANS!
    journal.record(
        JournalEntry(
            trial_id=2,
            timestamp="2026-12-01T09:05:30+00:00",
            species="numeric",
            action_type="numeric_trial",
            tier=1,
            quality=2.8,
            speed=95.0,
            cost=0.1,
            reliability=1.0,
            pareto_status="frontier",
            eval_details={"eval_wall_s": 40.0},
        )
    )
    # Trial 3: started strictly after restart finished (09:06:30..09:08:00) -> CLEAN!
    journal.record(
        JournalEntry(
            trial_id=3,
            timestamp="2026-12-01T09:08:00+00:00",
            species="numeric",
            action_type="numeric_trial",
            tier=1,
            quality=1.9,
            speed=22.0,
            cost=0.35,
            reliability=1.0,
            pareto_status="frontier",
            eval_details={"started_at": "2026-12-01T09:06:30+00:00", "eval_wall_s": 90.0},
        )
    )

    journal.append_exogenous_role_restart_event(
        role="frontdoor",
        affected_roles=["frontdoor", "coder_escalation"],
        env_keys=["LLAMA_ARG_MOE_SPEC_BUDGET"],
        status="ok",
        reason="W3 shadowed restart",
        started_at="2026-12-01T09:04:30+00:00",
        finished_at="2026-12-01T09:05:10+00:00",
    )

    reloaded = ExperimentJournal(journal_dir=tmp_path / "journal")
    spanning = reloaded.find_spanning_role_restart_trials()
    assert sorted(spanning) == [1, 2]
    assert reloaded.is_trial_excluded_by_role_restart(1) is True
    assert reloaded.is_trial_excluded_by_role_restart(2) is True
    assert reloaded.is_trial_excluded_by_role_restart(0) is False
    assert reloaded.is_trial_excluded_by_role_restart(3) is False

    folded = {e.trial_id: e for e in reloaded.entries_with_supersessions()}
    assert folded[1].bug_corrupted_by == EXOGENOUS_ROLE_RESTART_EVENT_TYPE
    assert folded[1].keep_revert_decision == "excluded"
    assert is_learning_eligible(folded[1]) is False
    assert folded[2].bug_corrupted_by == EXOGENOUS_ROLE_RESTART_EVENT_TYPE
    assert is_learning_eligible(folded[2]) is False
    assert is_learning_eligible(folded[0]) is True
    assert is_learning_eligible(folded[3]) is True

    # Offline archive reconstruction also auto-excludes spanning trials 1 & 2.
    rows = [asdict(entry) for entry in reloaded.all_entries()] + reloaded.ledger_events()
    archive = reconstruct_archive_from_journal_rows(rows, None, current_run_only=False)
    assert archive is not None
    assert [e["trial_id"] for e in archive["all_entries"]] == [0, 3]
    assert archive["exclusions"]["role_restart_boundary"]["excluded_trial_ids"] == [1, 2]

    # Learning exclusion classifier recognizes exogenous_role_restart boundary metadata.
    ev_res = EvalResult(
        tier=1,
        quality=2.0,
        speed=20.0,
        cost=0.5,
        reliability=1.0,
        details={"exogenous_role_restart_boundary": {"role": "frontdoor"}},
    )
    by, reason, cat = classify_learning_exclusion(SafetyVerdict(passed=True), ev_res)
    assert by == "exogenous_role_restart"
    assert cat == "exogenous_role_restart"
    assert "frontdoor" in reason


def test_w3_dispatch_gate_enforces_batched_restart_protocol_and_runs_1_restart_n_trials_restore(
    tmp_path: Path,
) -> None:
    caps = load_capability_registry()
    state_path = _write_autopilot_state(tmp_path, paused=False)
    reg_path, orig_bytes = _write_registry(tmp_path)
    journal = ExperimentJournal(journal_dir=tmp_path / "journal", create=True)

    # 1. Dispatch gate rejects missing affected_roles, missing smoke hook, and n_trials < min_trials.
    eval_calls = 0

    class FakeTower:
        def hybrid_eval(self) -> EvalResult:
            nonlocal eval_calls
            eval_calls += 1
            reg_now = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
            assert reg_now["server_mode"]["frontdoor"]["acceleration"]["draft_max"] == 6
            return EvalResult(tier=1, quality=2.1, speed=25.0, cost=0.3, reliability=1.0)

    def _dispatch(action: dict[str, Any], *, smoke: Any = None):
        return actions.dispatch_action(
            action,
            seeder=None,  # type: ignore[arg-type]
            swarm=None,  # type: ignore[arg-type]
            forge=None,  # type: ignore[arg-type]
            lab=None,  # type: ignore[arg-type]
            tower=FakeTower(),  # type: ignore[arg-type]
            gate=None,  # type: ignore[arg-type]
            archive=None,  # type: ignore[arg-type]
            journal=journal,
            state={"trial_counter": 100},
            capability_registry=caps,
            restart_smoke_check=smoke,
            reload_runner=lambda *a, **kw: None,
            wait_for_health_fn=lambda *a, **kw: True,
            autopilot_state_path=state_path,
            registry_path=reg_path,
        )

    # Missing affected_roles -> rejected
    res_no_roles, _ = _dispatch(
        {
            "type": "numeric_trial",
            "surface": "spec_decode_role_restart",
            "capability_id": "draft_max_p_split",
            "role": "frontdoor",
            "n_trials": 5,
            "params": {"role_restart.frontdoor_draft_max": 24},
        },
        smoke=lambda _r, _a: True,
    )
    assert isinstance(res_no_roles, actions.SkipOutcome)
    assert res_no_roles.status == "invalid"
    assert "affected_roles" in res_no_roles.reason

    # Missing smoke_check -> rejected
    res_no_smoke, _ = _dispatch(
        {
            "type": "numeric_trial",
            "surface": "spec_decode_role_restart",
            "capability_id": "draft_max_p_split",
            "role": "frontdoor",
            "affected_roles": ["frontdoor"],
            "n_trials": 5,
            "params": {"role_restart.frontdoor_draft_max": 24},
        },
        smoke=None,
    )
    assert isinstance(res_no_smoke, actions.SkipOutcome)
    assert res_no_smoke.status == "invalid"
    assert "smoke_check" in res_no_smoke.reason

    # n_trials < min_trials (draft_max_p_split requires min_trials=5) -> rejected
    res_few, _ = _dispatch(
        {
            "type": "numeric_trial",
            "surface": "spec_decode_role_restart",
            "capability_id": "draft_max_p_split",
            "role": "frontdoor",
            "affected_roles": ["frontdoor"],
            "n_trials": 2,
            "params": {"role_restart.frontdoor_draft_max": 24},
        },
        smoke=lambda _r, _a: True,
    )
    assert isinstance(res_few, actions.SkipOutcome)
    assert res_few.status == "invalid"
    assert "n_trials >= 5" in res_few.reason

    # restore_after_batch=False -> rejected
    res_no_restore, _ = _dispatch(
        {
            "type": "numeric_trial",
            "surface": "spec_decode_role_restart",
            "capability_id": "draft_max_p_split",
            "role": "frontdoor",
            "affected_roles": ["frontdoor"],
            "n_trials": 5,
            "restore_after_batch": False,
            "params": {"role_restart.frontdoor_draft_max": 24},
        },
        smoke=lambda _r, _a: True,
    )
    assert isinstance(res_no_restore, actions.SkipOutcome)
    assert res_no_restore.status == "invalid"
    assert "restore_after_batch" in res_no_restore.reason
    assert eval_calls == 0

    # 2. Valid batched restart-class action: 1 apply restart -> 5 trials -> 1 restore.
    reload_commands: list[tuple[list[str], int]] = []

    def tracking_reload(cmd, *, cwd, env, timeout, check):
        reg_now = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
        draft_max_now = reg_now["server_mode"]["frontdoor"]["acceleration"]["draft_max"]
        reload_commands.append((list(cmd[-2:]), draft_max_now))

    state_dict: dict[str, Any] = {"trial_counter": 100}
    res_ok, species = actions.dispatch_action(
        {
            "type": "numeric_trial",
            "surface": "spec_decode_role_restart",
            "capability_id": "draft_max_p_split",
            "role": "frontdoor",
            "affected_roles": ["frontdoor", "coder_escalation"],
            "n_trials": 5,
            "params": {"role_restart.frontdoor_draft_max": 6},
        },
        seeder=None,  # type: ignore[arg-type]
        swarm=None,  # type: ignore[arg-type]
        forge=None,  # type: ignore[arg-type]
        lab=None,  # type: ignore[arg-type]
        tower=FakeTower(),  # type: ignore[arg-type]
        gate=None,  # type: ignore[arg-type]
        archive=None,  # type: ignore[arg-type]
        journal=journal,
        state=state_dict,
        capability_registry=caps,
        restart_smoke_check=lambda _r, _a: True,
        reload_runner=tracking_reload,
        wait_for_health_fn=lambda *a, **kw: True,
        autopilot_state_path=state_path,
        registry_path=reg_path,
    )

    assert species == "numeric_swarm"
    assert isinstance(res_ok, EvalResult)
    assert eval_calls == 5
    # Exact sequence: 1 apply reload (draft_max=6) -> 5 trials -> 1 restore reload (draft_max=16)
    assert reload_commands == [
        (["reload", "frontdoor"], 6),
        (["reload", "frontdoor"], 16),
    ]
    assert reg_path.read_bytes() == orig_bytes
    assert res_ok.details["batched_restart_protocol"] == {
        "capability_id": "draft_max_p_split",
        "role": "frontdoor",
        "affected_roles": ["frontdoor", "coder_escalation"],
        "restarts_count": 1,
        "trials_requested": 5,
        "trials_completed": 5,
        "restored": True,
        "status": "ok",
    }
    assert len(journal.exogenous_role_restart_events()) == 2
    assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is False


def test_w3_batched_restart_restores_byte_identical_config_even_if_trial_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state_path = _write_autopilot_state(tmp_path, paused=False)
    reg_path, orig_bytes = _write_registry(tmp_path)
    monkeypatch.setenv("AUTOPILOT_W3_BATCH_ENV", "baseline")
    reload_envs: list[str | None] = []

    def fake_reload(_cmd, *, env, **_kw):
        reload_envs.append(env.get("AUTOPILOT_W3_BATCH_ENV"))

    def failing_trial_runner(idx: int) -> str:
        if idx == 2:
            raise RuntimeError("mid-batch eval crash")
        return f"trial-{idx}"

    batch = applicator.execute_batched_restart_protocol(
        role="frontdoor",
        affected_roles=["frontdoor"],
        smoke_check=lambda _r, _a: True,
        trial_runner=failing_trial_runner,
        n_trials=3,
        env_overrides={"AUTOPILOT_W3_BATCH_ENV": "candidate"},
        registry_overrides={"server_mode.frontdoor.acceleration.draft_max": 32},
        autopilot_state_path=state_path,
        dispatch_pause_grace_s=0.0,
        registry_path=reg_path,
        reload_runner=fake_reload,
        wait_for_health_fn=lambda *a, **kw: True,
    )

    assert batch["status"] == "error"
    assert "mid-batch eval crash" in batch["error"]
    assert batch["trials_completed"] == 2
    assert batch["restored"] is True
    assert reg_path.read_bytes() == orig_bytes
    assert reload_envs == ["candidate", "baseline"]
    assert json.loads(state_path.read_text(encoding="utf-8"))["paused"] is False
