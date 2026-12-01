"""Behavioral & regression tests for LOOP-90 / D9 autopilot structure refactors.

Covers: B3-10, B3-11, B3-17, B3-18, B3-19, B3-21, B3-22, B3-25, B4-07, B4-11,
B4-17, B4-18, B5-04.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUTOPILOT_DIR = ROOT / "scripts" / "autopilot"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(AUTOPILOT_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOPILOT_DIR))

import actions  # noqa: E402
import baseline_evidence_io  # noqa: E402
import config_applicator as ca  # noqa: E402
import controller_io  # noqa: E402
import durable_io  # noqa: E402
import experiment_journal as ej  # noqa: E402
import journal_shards  # noqa: E402
import meta_optimizer  # noqa: E402
import model_gate_report as mgr  # noqa: E402
from multitier_state import (  # noqa: E402
    MULTITIER_LAST_EVENT,
    MULTITIER_LAST_REJECTED,
    MULTITIER_PENDING_VALIDATION,
    MULTITIER_ROLLBACK_FAILURES,
    MULTITIER_ROLLBACK_PENDING,
    MULTITIER_ROLLBACK_STALLED,
    MultitierState,
)
import placement_runner_common as prc  # noqa: E402
from safety_gate import SafetyVerdict  # noqa: E402
import state_store  # noqa: E402
from tests.unit.autopilot_factories import make_eval_result  # noqa: E402


# ── B3-10: Shared 4-gate mutation acceptance ladder ──────────────────────────


@pytest.mark.parametrize("artifact_kind,record_cov,label", [
    ("prompt", True, "Simplicity criterion:"),
    ("prompt", False, "GEPA"),
    ("code", True, "Simplicity criterion:"),
])
@pytest.mark.parametrize("failing_gate", [
    "safety_gate",
    "simplicity",
    "skill_efficacy",
    "bsv2_accept_gate",
    "none",
])
def test_b3_10_acceptance_ladder_all_gates_and_kinds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_kind: str,
    record_cov: bool,
    label: str,
    failing_gate: str,
) -> None:
    journal = ej.ExperimentJournal(journal_dir=tmp_path)
    state: dict = {}
    reverted: list[bool] = []
    ledger_rows: list[dict] = []
    cov_calls: list[str] = []

    monkeypatch.setattr(
        actions,
        "_record_rejected_mutation",
        lambda ctx, **kw: ledger_rows.append(kw),
    )
    monkeypatch.setattr(
        actions,
        "_record_mutation_diversity_coverage",
        lambda ev, ctx, **kw: cov_calls.append(kw["decision"]),
    )
    monkeypatch.setattr(
        actions,
        "_action_gate_check",
        lambda action, ctx, ev: SafetyVerdict(
            passed=(failing_gate != "safety_gate"),
            violations=["drop"] if failing_gate == "safety_gate" else [],
        ),
    )
    monkeypatch.setattr(
        actions,
        "_simplicity_check",
        lambda mut, ev, ctx, **kw: (
            (False, "shrinkage") if failing_gate == "simplicity" else (True, None)
        ),
    )
    monkeypatch.setattr(
        actions,
        "_skill_efficacy_accepts",
        lambda **kw: failing_gate != "skill_efficacy",
    )
    monkeypatch.setattr(
        actions,
        "_bsv2_accepts",
        lambda **kw: failing_gate != "bsv2_accept_gate",
    )

    ctx = actions._ActionContext(
        seeder=None,
        swarm=None,
        forge=None,
        lab=None,
        tower=None,
        gate=None,
        archive=None,
        journal=journal,
        state=state,
    )
    mutation = SimpleNamespace(
        file="frontdoor.md",
        original_content="a" * 100,
        mutated_content="a" * 10,
    )
    eval_result = make_eval_result(quality=0.8, cost=0.1)
    trial = actions.MutationTrial(
        ctx=ctx,
        action={"type": "prompt_mutation", "file": "frontdoor.md"},
        mutation=mutation,
        target="frontdoor.md",
        mutation_type="gepa" if not record_cov else "targeted_fix",
        artifact_kind=artifact_kind,
        description="test",
        revert=lambda: reverted.append(True),
        skill_without=None,
        bsv2_baseline=None,
        record_coverage=record_cov,
        simplicity_label=label,
    )

    rejected = actions._run_acceptance_ladder(trial, eval_result)
    if failing_gate == "none":
        assert rejected is None
        assert not reverted
        assert not ledger_rows
        assert not cov_calls
    else:
        assert rejected == failing_gate
        assert reverted == [True]
        assert len(ledger_rows) == 1
        assert ledger_rows[0]["rejecting_gate"] == failing_gate
        assert ledger_rows[0]["artifact_kind"] == artifact_kind
        if record_cov:
            assert len(cov_calls) == 1
        else:
            assert cov_calls == []
        if failing_gate == "simplicity":
            assert state.get("_dispatch_deficiency") == "shrinkage"
        else:
            assert "_dispatch_deficiency" not in state


# ── B3-11: Parameter objects & B3-22 refusal ordering ────────────────────────


def test_b3_11_role_restart_request_refusal_ordering() -> None:
    # 1. Empty role refused first
    res = ca.restart_role(ca.RoleRestartRequest(role="  ", strict=True))
    assert res["status"] == "error"
    assert "role is required" in res["error"]

    # 2. Strict mode without affected_roles refused before smoke_check
    res = ca.restart_role(ca.RoleRestartRequest(role="frontdoor", strict=True))
    assert res["status"] == "error"
    assert res["reason"] == "affected_roles_required"

    # 3. Strict mode with affected_roles but no smoke_check refused next
    res = ca.restart_role(
        ca.RoleRestartRequest(role="frontdoor", affected_roles=["frontdoor"], strict=True)
    )
    assert res["status"] == "error"
    assert res["reason"] == "smoke_check_required"


def test_b3_11_dispatch_action_accepts_action_context() -> None:
    ctx = actions._ActionContext(
        seeder=None,
        swarm=None,
        forge=None,
        lab=None,
        tower=None,
        gate=None,
        archive=None,
        journal=None,
        state={},
    )
    outcome, species = actions.dispatch_action(
        {"type": "nonexistent_action_type"},
        ctx=ctx,
    )
    assert isinstance(outcome, actions.SkipOutcome)
    assert outcome.status == "skipped"
    assert species == "unknown"


def test_b3_11_journal_append_event_dataclass(tmp_path: Path) -> None:
    @dataclass
    class _DummyEvent:
        type: str = "custom_boundary"
        reason: str = "unit_test"

    journal = ej.ExperimentJournal(journal_dir=tmp_path)
    out = journal.append_event(_DummyEvent())
    assert out["type"] == "custom_boundary"
    assert out["reason"] == "unit_test"
    reloaded = ej.ExperimentJournal(journal_dir=tmp_path)
    assert len(reloaded.ledger_events()) == 1
    assert reloaded.ledger_events()[0]["type"] == "custom_boundary"


# ── B3-17: MetaOptimizer calibrated stagnation floor ─────────────────────────


def test_b3_17_meta_optimizer_custom_stagnation_floor() -> None:
    opt = meta_optimizer.MetaOptimizer()
    b_no_boost = opt.rebalance({}, hv_slope=0.005, memory_count=600, is_converged=False, stagnation_floor=0.001)
    pf_no_boost = b_no_boost.prompt_forge

    opt2 = meta_optimizer.MetaOptimizer()
    b_boost = opt2.rebalance({}, hv_slope=0.005, memory_count=600, is_converged=False, stagnation_floor=0.01)
    assert b_boost.prompt_forge > pf_no_boost


# ── B3-18: Unified knob family normalize + validate ──────────────────────────


def test_b3_18_knob_families_roundtrip_and_teleport_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOPILOT_AXA3_TELEPORT_ENABLE", raising=False)
    axa_knob = next(
        k for k in ca.AXA3_POLICY_KNOB_SPECS.values() if k.name != "teleport_enabled"
    )
    sample = {
        "max_review_iterations": 2,
        axa_knob.name: axa_knob.default,
        "worker_spec_type": "draft-mtp",
    }
    norm = ca.normalize_knob_params(sample)
    assert norm == {
        "delegation.max_review_iterations": 2,
        axa_knob.apply_key: axa_knob.default,
        "role_restart.worker_spec_type": "draft-mtp",
    }
    assert ca.validate_knob_params(norm) is None

    # Out-of-bounds message matches per-family validator
    bad = {"max_review_iterations": 999}
    assert ca.validate_knob_params(bad) == ca.validate_review_plane_params(bad)

    # AXA-3 teleport_enabled fails closed without env gate
    err = ca.validate_knob_params({"teleport_enabled": True})
    assert err is not None and "AUTOPILOT_AXA3_TELEPORT_ENABLE=1" in err


# ── B3-19: Durable I/O & pause-lease funnel ──────────────────────────────────


def test_b3_19_durable_io_strict_json_and_torn_tail(tmp_path: Path) -> None:
    sanitized = durable_io.json_sanitize({"a": math.nan, "b": [math.inf, 1.5]})
    assert sanitized == {"a": None, "b": [None, 1.5]}

    target = tmp_path / "state.json"
    durable_io.atomic_write_json(target, {"score": math.nan, "ok": True})
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded == {"score": None, "ok": True}

    jsonl = tmp_path / "log.jsonl"
    jsonl.write_text('{"id": 1}\n{"id": 2, "broken', encoding="utf-8")
    durable_io.append_jsonl_durable(jsonl, json.dumps({"id": 3}))
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line]
    assert rows == [{"id": 1}, {"id": 3}]


def test_b3_19_dispatch_pause_claim_and_release_funnel(tmp_path: Path) -> None:
    sp = tmp_path / "autopilot_state.json"
    sp.write_text(json.dumps({"paused": False, "trial_counter": 1}), encoding="utf-8")
    paused_pre, token = state_store.claim_dispatch_pause_state(sp, "test_owner")
    assert paused_pre is False
    assert token is not None
    on_disk = json.loads(sp.read_text(encoding="utf-8"))
    assert on_disk["paused"] is True
    assert on_disk["pause_owner"] == "test_owner"

    rel = state_store.release_dispatch_pause_state(sp, token)
    assert rel["status"] == "ok"
    assert rel["restored"] is True
    assert json.loads(sp.read_text(encoding="utf-8"))["paused"] is False


# ── B3-21: JournalEntry.from_row equivalence ─────────────────────────────────


def test_b3_21_journal_entry_from_row_legacy_and_null_semantics() -> None:
    legacy_row = {
        "trial_id": 7,
        "timestamp": "2026-06-01T00:00:00Z",
        "species": "seeder",
        "action_type": "seed_batch",
        "config_snapshot": None,
        "measurement": None,
        "eval_details": {
            "metric_schema_version": 2,
            "harness_metrics": {"m": 1},
            "oracle_adequacy": {"ok": True},
        },
    }
    entry = ej.JournalEntry.from_row(legacy_row)
    assert entry.tier == 0
    assert entry.quality == 0.0
    assert entry.pareto_status == "dominated"
    assert entry.config_snapshot is None  # explicit null preserved
    assert entry.measurement == {}  # provenance dict coerced to {}
    assert entry.metric_schema_version == 2
    assert entry.harness_metrics == {"m": 1}
    assert entry.oracle_adequacy == {"ok": True}


# ── B3-25: MultitierState transition table ───────────────────────────────────


def test_b3_25_multitier_state_transitions() -> None:
    raw: dict = {
        MULTITIER_ROLLBACK_PENDING: True,
        MULTITIER_PENDING_VALIDATION: {"candidate": "c1"},
    }
    mt = MultitierState(raw)

    # Failure below cap does not stall
    f1, stalled1 = mt.record_failure("err1", max_failures=2, now_iso="2026-12-01T00:00:00Z")
    assert (f1, stalled1) == (1, False)
    assert MULTITIER_ROLLBACK_STALLED not in raw

    # Failure at cap stalls loudly
    f2, stalled2 = mt.record_failure("err2", max_failures=2, now_iso="2026-12-01T00:00:01Z")
    assert (f2, stalled2) == (2, True)
    assert raw[MULTITIER_ROLLBACK_STALLED]["failures"] == 2

    # External-change retirement intentionally preserves stalled key
    pending = dict(raw[MULTITIER_PENDING_VALIDATION])
    mt.retire_external_change(
        pending,
        {"status": "external_change"},
        public_pending=dict(pending),
        reason="external",
    )
    assert MULTITIER_ROLLBACK_PENDING not in raw
    assert MULTITIER_PENDING_VALIDATION not in raw
    assert MULTITIER_ROLLBACK_FAILURES not in raw
    assert MULTITIER_ROLLBACK_STALLED in raw  # explicit policy
    assert raw[MULTITIER_LAST_REJECTED]["candidate"] == "c1"
    assert raw[MULTITIER_LAST_EVENT]["event"] == "rollback_skipped_external_change"

    # Successful rollback clears all four keys including stalled
    raw[MULTITIER_ROLLBACK_PENDING] = True
    raw[MULTITIER_PENDING_VALIDATION] = {"candidate": "c2"}
    raw[MULTITIER_ROLLBACK_FAILURES] = 1
    mt.clear_after_rollback({"status": "ok"}, {"status": "ok"})
    for k in (
        MULTITIER_ROLLBACK_PENDING,
        MULTITIER_PENDING_VALIDATION,
        MULTITIER_ROLLBACK_FAILURES,
        MULTITIER_ROLLBACK_STALLED,
    ):
        assert k not in raw
    assert raw[MULTITIER_LAST_EVENT]["event"] == "rollback_applied"


# ── B4-07: journal_shards.load_journal_rows numeric order ────────────────────


def test_b4_07_load_journal_rows_numeric_shard_order(tmp_path: Path) -> None:
    (tmp_path / "autopilot_journal.jsonl").write_text('{"trial_id": 1}\n', encoding="utf-8")
    (tmp_path / "autopilot_journal_2.jsonl").write_text('{"trial_id": 2001}\n', encoding="utf-8")
    (tmp_path / "autopilot_journal_10.jsonl").write_text('{"trial_id": 10001}\n', encoding="utf-8")
    rows = journal_shards.load_journal_rows(tmp_path / "autopilot_journal.jsonl")
    assert [r["trial_id"] for r in rows] == [1, 2001, 10001]


# ── B4-11: placement_runner_common double-gate ───────────────────────────────


def test_b4_11_placement_runner_common_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    summary = prc.transport_summary()
    assert summary["transport"] == "placement_queue"
    assert summary["uses_chat_endpoint"] is False

    monkeypatch.delenv("TEST_GATE_A", raising=False)
    assert prc.execution_gate("TEST_GATE_A", execute=False) == (False, "dry_run_default")
    allowed, reason = prc.execution_gate("TEST_GATE_A", execute=True)
    assert not allowed and "TEST_GATE_A=1" in reason

    monkeypatch.setenv("TEST_GATE_A", "1")
    assert prc.execution_gate("TEST_GATE_A", execute=True) == (True, "")


# ── B4-17 / B4-18 / B5-04 / B3-14 checks ────────────────────────────────────


def test_b4_17_repo_cd_and_next_actions_snapshot() -> None:
    assert mgr._repo_cd(mgr.CANONICAL_ORCH_DIR, "echo hi") == (
        "cd /mnt/raid0/llm/epyc-orchestrator && echo hi"
    )
    assert mgr._repo_cd(mgr.CANONICAL_RESEARCH_DIR) == (
        "cd /mnt/raid0/llm/epyc-inference-research &&"
    )
    assert mgr.build_next_actions([]) == []


def test_b4_18_canonical_json_sha256() -> None:
    h1 = baseline_evidence_io.canonical_json_sha256({"b": 1, "a": math.nan})
    h2 = baseline_evidence_io.canonical_json_sha256({"a": None, "b": 1})
    assert h1 == h2 and len(h1) == 64


def test_b5_04_apply_params_no_sys_modules_lookup() -> None:
    src = inspect.getsource(actions._apply_params)
    assert "sys.modules.get(" not in src
    assert "import sys" not in src


def test_b3_14_stale_session_stderr_detector() -> None:
    assert controller_io._is_stale_session_stderr("Error: No conversation found for id")
    assert controller_io._is_stale_session_stderr("Session ID abc123 is expired")
    assert not controller_io._is_stale_session_stderr("Network timeout connecting to API")
