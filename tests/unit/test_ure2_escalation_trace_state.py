"""Unit tests for URE-2 — Approval/escalation as harness state.

Verifies:
  1. Typed, schema-versioned ``EscalationApprovalRecord`` validation & round-trip
     for all 11 minimum URE-2 fields (including HG-2 verifier-disagreement & HG-3
     protected-action escalation payloads) in the canonical trace store (NO
     duplicate SQLite DB).
  2. Querying by ``request_id``, ``task_signature``, ``behavior_signature``,
     ``actor``, and composite filters (including read-only navigation & legacy
     ``approval_live`` / v2-migrated rows).
  3. Downstream outcome backfill (``pending -> approved/rejected/reverted/completed``,
     ``approved -> completed/reverted``, ``selected_pending_execution -> completed``)
     with strict in-memory and SQLite trigger-enforced immutability of prior audit
     fields.
  4. Additive, default-safe hooks on ``EscalationSink`` and
     ``ArchitectReviewService`` (zero regressions & default-inert parity).

All DB writes target pytest's ``tmp_path`` — zero live inference, zero pollution
of ``data/trace/events.sqlite``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.autopilot_core.protected_actions import ProtectedActionClass
from src.proactive_delegation.escalation_sink import EscalationSink
from src.proactive_delegation.policy_reducer import (
    FA_CANDIDATE,
    FR_CANDIDATE,
    PROTECTED_ACTION_ESCALATION_REASON,
    VERIFIER_DISAGREEMENT_ESCALATION_REASON,
)
from src.proactive_delegation.review_service import ArchitectReviewService
from src.proactive_delegation.types import ArchitectReview, ReviewDecision
from src.trace import (
    ESCALATION_APPROVAL_SCHEMA_ID,
    ESCALATION_APPROVAL_SCHEMA_VERSION,
    IMMUTABLE_AUDIT_FIELDS,
    MINIMUM_REQUIRED_FIELDS,
    SCHEMA_VERSION,
    ApprovalRecord,
    BehaviorSignature,
    DownstreamOutcome,
    EscalationApprovalNotFound,
    EscalationApprovalRecord,
    EscalationApprovalValidationError,
    EscalationTraceStore,
    GovernanceLevel,
    OutcomeTransitionError,
    build_hg2_escalation_record,
    build_hg3_escalation_record,
    compute_escalation_behavior_signature,
    count_escalation_approvals,
    ensure_harness_schema,
    ensure_schema,
    get_escalation_approval,
    insert_approval_record,
    insert_behavior_signature,
    persist_escalation_approval,
    query_escalation_approvals,
    table_counts,
    update_downstream_outcome,
)
from src.trace import approval_live
from src.trace.navigation import TraceNavigationError, get_escalation_approvals


# ─── Helpers ────────────────────────────────────────────────────────────────────


class _StubPrimitives:
    def __init__(self, model_name: str = "qwen3-27b-critic") -> None:
        self.registry = MagicMock()
        self.registry.get_role.return_value = MagicMock(model=MagicMock(name=model_name))
        self.registry.get_role.return_value.model.name = model_name

    def llm_call(self, prompt: str, role: str | None = None, **kwargs: Any) -> str:
        return "{}"


def _sample_record(**overrides: Any) -> EscalationApprovalRecord:
    base: dict[str, Any] = {
        "request_id": "req-ure2-001",
        "task_signature": "task-sig-refactor-router",
        "selected_role": "architect_critic",
        "selected_model": "qwen3-27b-critic",
        "alternatives_considered": ("frontdoor", "coder_escalation", "architect_critic"),
        "quality_score": 0.82,
        "uncertainty_score": 0.74,
        "uncertainty_components": {
            "flat_q": 0.85,
            "q_top2_margin": 0.78,
            "low_q_confidence": 0.60,
        },
        "trigger_reason": "high_uncertainty",
        "approval_boundary": "permit one escalation re-answer with architect_critic; no file writes",
        "actor": "system:router",
        "downstream_outcome": DownstreamOutcome.PENDING,
        "behavior_signature": "bsig-sha256-0001",
    }
    base.update(overrides)
    return EscalationApprovalRecord(**base)


def _conclusive_check(
    outcome: str = "fail",
    *,
    check_id: str = "pytest-unit",
    criterion_id: str = "functional_correctness",
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "criterion_id": criterion_id,
        "kind": "test",
        "outcome": outcome,
        "logical_status": outcome,
        "execution_status": "ok",
        "severity": "critical",
        "authority": {"class": "proof"},
        "required": True,
    }


def _inconclusive_check(outcome: str = "fail", *, check_id: str = "style-lint") -> dict[str, Any]:
    return {
        "check_id": check_id,
        "criterion_id": "style",
        "kind": "lint",
        "outcome": outcome,
        "logical_status": outcome,
        "execution_status": "ok",
        "severity": "low",
        "confidence": 0.5,
        "advisory": True,
    }


def _review(
    decision: ReviewDecision = ReviewDecision.APPROVE,
    *,
    subtask_id: str = "S1",
    score: float = 0.88,
    confidence: float = 0.72,
    tripwire: bool = False,
) -> ArchitectReview:
    return ArchitectReview(
        subtask_id=subtask_id,
        decision=decision,
        feedback="candidate reviewed",
        score=score,
        approved_output="proposed output" if decision is ReviewDecision.APPROVE else None,
        confidence=confidence,
        tripwire=tripwire,
    )


# ─── 1. Schema validation & persistence round-trip ──────────────────────────────


class TestSchemaValidationAndRoundTrip:
    def test_minimum_required_fields_count_and_contract(self) -> None:
        assert len(MINIMUM_REQUIRED_FIELDS) == 11
        rec = _sample_record()
        assert rec.schema_version == ESCALATION_APPROVAL_SCHEMA_VERSION == SCHEMA_VERSION
        assert rec.schema_id == ESCALATION_APPROVAL_SCHEMA_ID
        as_dict = rec.to_dict()
        for key in (
            "request_id",
            "task_signature",
            "selected_role",
            "selected_model",
            "alternatives_considered",
            "quality_score",
            "uncertainty_score",
            "uncertainty_components",
            "trigger_reason",
            "approval_boundary",
            "actor",
            "downstream_outcome",
            "behavior_signature",
            "schema_version",
            "schema_id",
            "governance_level",
        ):
            assert key in as_dict
        rebuilt = EscalationApprovalRecord.from_dict(as_dict)
        assert rebuilt == rec

    def test_record_is_frozen_in_memory(self) -> None:
        rec = _sample_record()
        with pytest.raises(dataclasses.FrozenInstanceError):
            rec.trigger_reason = "tampered"  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            rec.approval_boundary = "allow_anything"  # type: ignore[misc]

    @pytest.mark.parametrize(
        "field_name,bad_value",
        [
            ("request_id", ""),
            ("request_id", "   "),
            ("request_id", None),
            ("task_signature", ""),
            ("selected_role", ""),
            ("selected_model", "   "),
            ("alternatives_considered", "not-a-list"),
            ("alternatives_considered", [""]),
            ("quality_score", True),
            ("quality_score", math.nan),
            ("quality_score", math.inf),
            ("uncertainty_score", -0.01),
            ("uncertainty_score", 1.01),
            ("uncertainty_score", False),
            ("uncertainty_score", math.nan),
            ("uncertainty_components", {"": 0.5}),
            ("uncertainty_components", {"entropy": True}),
            ("uncertainty_components", {"entropy": math.inf}),
            ("uncertainty_components", "bad"),
            ("trigger_reason", ""),
            ("approval_boundary", "   "),
            ("actor", ""),
            ("downstream_outcome", "bogus_outcome"),
            ("governance_level", "untrusted_tier"),
            ("behavior_signature", "  "),
            ("schema_version", 0),
            ("schema_version", True),
        ],
    )
    def test_schema_validation_rejects_invalid_fields(
        self, field_name: str, bad_value: Any
    ) -> None:
        with pytest.raises(EscalationApprovalValidationError):
            _sample_record(**{field_name: bad_value})

    def test_persistence_roundtrip_all_11_fields_single_canonical_db(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        with EscalationTraceStore(db) as store:
            rec = _sample_record(
                metadata={"route_source": "hybrid_router", "attempt": 1},
            )
            saved = store.record(rec)
            assert saved.record_id is not None and saved.record_id > 0
            assert saved.behavior_signature == "bsig-sha256-0001"
            assert saved.behavior_signature_id is not None

            # Verify single canonical DB: only one SQLite file exists in tmp_path.
            sqlite_files = list(tmp_path.glob("*.sqlite*"))
            assert sqlite_files == [db]

            # Re-fetch by record_id and verify every single URE-2 field round-tripped.
            loaded = store.get(saved.record_id)
            assert loaded is not None
            assert loaded.request_id == "req-ure2-001"
            assert loaded.task_signature == "task-sig-refactor-router"
            assert loaded.selected_role == "architect_critic"
            assert loaded.selected_model == "qwen3-27b-critic"
            assert loaded.alternatives_considered == (
                "frontdoor",
                "coder_escalation",
                "architect_critic",
            )
            assert loaded.quality_score == pytest.approx(0.82)
            assert loaded.uncertainty_score == pytest.approx(0.74)
            assert loaded.uncertainty_components == {
                "flat_q": 0.85,
                "q_top2_margin": 0.78,
                "low_q_confidence": 0.60,
            }
            assert loaded.trigger_reason == "high_uncertainty"
            assert (
                loaded.approval_boundary
                == "permit one escalation re-answer with architect_critic; no file writes"
            )
            assert loaded.actor == "system:router"
            assert loaded.downstream_outcome == DownstreamOutcome.PENDING
            assert loaded.behavior_signature == "bsig-sha256-0001"
            assert loaded.behavior_signature_id == saved.behavior_signature_id
            assert loaded.governance_level == GovernanceLevel.RAW
            assert loaded.schema_version == SCHEMA_VERSION
            assert loaded.schema_id == ESCALATION_APPROVAL_SCHEMA_ID
            assert loaded.metadata == {"route_source": "hybrid_router", "attempt": 1}

            # Verify linked behavior_signature row exists in canonical harness table.
            counts = table_counts(store.conn)
            assert counts["approval_record"] == 1
            assert counts["behavior_signature"] == 1

        # Top-level get_escalation_approval by path also round-trips cleanly.
        assert get_escalation_approval(db, saved.record_id) == loaded
        assert get_escalation_approval(db, 999999) is None

    def test_auto_behavior_signature_and_exm3_link(self, tmp_path: Path) -> None:
        db = tmp_path / "events.sqlite"
        rec = _sample_record(behavior_signature=None)
        saved = persist_escalation_approval(db, rec)
        expected_sig = compute_escalation_behavior_signature(
            task_signature=rec.task_signature,
            selected_role=rec.selected_role,
            selected_model=rec.selected_model,
            alternatives_considered=rec.alternatives_considered,
            trigger_reason=rec.trigger_reason,
            approval_boundary=rec.approval_boundary,
        )
        assert saved.behavior_signature == expected_sig
        assert saved.behavior_signature_id is not None

        # Persisting an identical behavioral shape reuses the existing behavior_signature row.
        saved2 = persist_escalation_approval(
            db, _sample_record(request_id="req-ure2-002", behavior_signature=None)
        )
        assert saved2.behavior_signature == expected_sig
        assert saved2.behavior_signature_id == saved.behavior_signature_id

    def test_explicit_behavior_signature_object_and_mismatch_rejection(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        conn = ensure_schema(db)
        try:
            bs_obj = BehaviorSignature(
                archive_member_id="cfg-champion",
                trial_id=42,
                signature_hash="bsig-explicit-42",
                signature_confidence="full",
            )
            saved = persist_escalation_approval(
                conn,
                _sample_record(behavior_signature="bsig-explicit-42"),
                behavior_signature_obj=bs_obj,
            )
            assert saved.behavior_signature == "bsig-explicit-42"
            assert saved.behavior_signature_id is not None

            # Conflicting behavior_signature_id + behavior_signature must fail closed.
            with pytest.raises(EscalationApprovalValidationError):
                persist_escalation_approval(
                    conn,
                    _sample_record(
                        request_id="req-conflict",
                        behavior_signature="bsig-different",
                        behavior_signature_id=saved.behavior_signature_id,
                    ),
                )
            # Non-existent behavior_signature_id must fail closed.
            with pytest.raises(EscalationApprovalValidationError):
                persist_escalation_approval(
                    conn,
                    _sample_record(
                        request_id="req-dangling",
                        behavior_signature=None,
                        behavior_signature_id=99999,
                    ),
                )
        finally:
            conn.close()

    def test_v2_to_v3_migration_preserves_legacy_rows(self, tmp_path: Path) -> None:
        """A legacy v2 approval_record table migrates cleanly to v3 without losing data."""
        db = tmp_path / "legacy_v2.sqlite"
        conn = sqlite3.connect(str(db))
        conn.executescript(
            """
            CREATE TABLE behavior_signature (
              id INTEGER PRIMARY KEY,
              archive_member_id TEXT,
              trial_id INTEGER,
              event_id INTEGER,
              sentinel_outcomes TEXT,
              answer_hash TEXT,
              route_path_hash TEXT,
              tool_sequence_hash TEXT,
              escalation_path_hash TEXT,
              latency_bucket TEXT,
              token_bucket TEXT,
              harness_metrics_id INTEGER,
              oracle_adequacy_version INTEGER,
              signature_hash TEXT,
              signature_confidence TEXT NOT NULL DEFAULT 'full',
              schema_version INTEGER NOT NULL,
              created_ts_utc TEXT NOT NULL
            );
            CREATE TABLE approval_record (
              id INTEGER PRIMARY KEY,
              request_id TEXT,
              event_id INTEGER,
              task_signature TEXT,
              selected_role TEXT,
              selected_model TEXT,
              alternatives TEXT,
              quality_score REAL,
              uncertainty_score REAL,
              uncertainty_components TEXT,
              trigger_reason TEXT,
              approval_boundary TEXT,
              actor TEXT,
              downstream_outcome TEXT,
              behavior_signature_id INTEGER,
              schema_version INTEGER NOT NULL,
              created_ts_utc TEXT NOT NULL
            );
            INSERT INTO behavior_signature (id, signature_hash, schema_version, created_ts_utc)
            VALUES (7, 'legacy-bsig-hash', 2, '2026-10-01T00:00:00+00:00');
            INSERT INTO approval_record (
              request_id, task_signature, selected_role, selected_model, alternatives,
              quality_score, uncertainty_score, uncertainty_components, trigger_reason,
              approval_boundary, actor, downstream_outcome, behavior_signature_id,
              schema_version, created_ts_utc
            ) VALUES (
              'legacy-req-1', 'legacy-task', 'coder_escalation', 'qwen3-27b',
              '["frontdoor"]', 0.65, 0.55, '{"margin": 0.1}', 'quality_retry',
              're-answer once', 'system', 'selected_pending_execution', 7,
              2, '2026-10-01T00:00:01+00:00'
            );
            """
        )
        conn.commit()
        ensure_harness_schema(conn)
        try:
            # Legacy row is queryable via linked behavior_signature.signature_hash!
            rows = query_escalation_approvals(conn, behavior_signature="legacy-bsig-hash")
            assert len(rows) == 1
            assert rows[0].request_id == "legacy-req-1"
            assert rows[0].behavior_signature == "legacy-bsig-hash"
            assert rows[0].behavior_signature_id == 7

            # And legacy row can be backfilled while keeping audit fields immutable!
            updated = update_downstream_outcome(
                conn,
                "legacy-req-1",
                DownstreamOutcome.COMPLETED,
                actor="system:post_exec",
                note="finished cleanly",
            )
            assert updated.downstream_outcome == DownstreamOutcome.COMPLETED
            assert updated.trigger_reason == "quality_retry"
            assert updated.actor == "system"
            assert updated.outcome_actor == "system:post_exec"
        finally:
            conn.close()


# ─── 2. Querying by request_id, task_signature, behavior_signature, actor ──────


class TestQueryAndRetrieval:
    def test_query_by_request_task_behavior_signature_and_actor(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        with EscalationTraceStore(db) as store:
            r1 = store.record(
                _sample_record(
                    request_id="req-A",
                    task_signature="sig-alpha",
                    behavior_signature="bsig-111",
                    actor="system:review_service",
                    trigger_reason=VERIFIER_DISAGREEMENT_ESCALATION_REASON,
                    created_ts_utc="2026-12-01T08:00:01+00:00",
                )
            )
            r2 = store.record(
                _sample_record(
                    request_id="req-A",
                    task_signature="sig-alpha",
                    behavior_signature="bsig-222",
                    actor="human:operator",
                    trigger_reason=PROTECTED_ACTION_ESCALATION_REASON,
                    downstream_outcome=DownstreamOutcome.APPROVED,
                    governance_level=GovernanceLevel.HUMAN_REVIEWED,
                    created_ts_utc="2026-12-01T08:00:02+00:00",
                )
            )
            r3 = store.record(
                _sample_record(
                    request_id="req-B",
                    task_signature="sig-beta",
                    behavior_signature="bsig-111",
                    actor="human:operator",
                    selected_role="coder_escalation",
                    trigger_reason="high_uncertainty",
                    created_ts_utc="2026-12-01T08:00:03+00:00",
                )
            )

            # Query by request_id
            by_req = store.query(request_id="req-A", order="asc")
            assert [r.record_id for r in by_req] == [r1.record_id, r2.record_id]

            # Query by task_signature
            by_task = store.query(task_signature="sig-beta")
            assert [r.record_id for r in by_task] == [r3.record_id]

            # Query by behavior_signature
            by_bsig = store.query(behavior_signature="bsig-111", order="asc")
            assert [r.record_id for r in by_bsig] == [r1.record_id, r3.record_id]

            # Query by actor
            by_actor = store.query(actor="human:operator", order="asc")
            assert [r.record_id for r in by_actor] == [r2.record_id, r3.record_id]

            # Composite query + count + pagination
            assert store.count(actor="human:operator") == 2
            assert store.count(request_id="req-A", actor="human:operator") == 1
            page1 = store.query(order="asc", limit=2, offset=0)
            page2 = store.query(order="asc", limit=2, offset=2)
            assert [r.record_id for r in page1] == [r1.record_id, r2.record_id]
            assert [r.record_id for r in page2] == [r3.record_id]

        # Read-only navigation surface returns exact same records without mutating DB.
        nav_rows = get_escalation_approvals(
            db_path=db, behavior_signature="bsig-111", order="asc"
        )
        assert [r["request_id"] for r in nav_rows] == ["req-A", "req-B"]
        assert get_escalation_approvals(db_path=tmp_path / "missing.sqlite") == []
        with pytest.raises(TraceNavigationError):
            get_escalation_approvals(db_path=db, order="invalid")

    def test_query_finds_live_escalation_records_by_behavior_signature(
        self, tmp_path: Path
    ) -> None:
        """Records written by approval_live.record_live_escalation are directly queryable."""
        db = tmp_path / "events.sqlite"
        rid = approval_live.record_live_escalation(
            request_id="live-req-99",
            prompt="explain memory bandwidth",
            from_role="frontdoor",
            to_role="coder_escalation",
            reason="repetition",
            db_path=db,
        )
        assert rid is not None
        rows = query_escalation_approvals(db, request_id="live-req-99")
        assert len(rows) == 1
        rec = rows[0]
        assert rec.behavior_signature is not None
        assert rec.behavior_signature_id is not None

        # Lookup by the linked behavior_signature succeeds!
        by_sig = query_escalation_approvals(db, behavior_signature=rec.behavior_signature)
        assert len(by_sig) == 1
        assert by_sig[0].request_id == "live-req-99"

        # And lookup works even for raw insert_approval_record that only sets behavior_signature_id.
        conn = ensure_schema(db)
        try:
            bs_id = insert_behavior_signature(
                conn,
                BehaviorSignature(signature_hash="raw-bsig-777", signature_confidence="partial"),
            )
            insert_approval_record(
                conn,
                ApprovalRecord(
                    request_id="raw-req-777",
                    task_signature="raw-task",
                    selected_role="architect_general",
                    trigger_reason="manual",
                    approval_boundary="once",
                    actor="system",
                    behavior_signature_id=bs_id,
                ),
            )
            joined = query_escalation_approvals(conn, behavior_signature="raw-bsig-777")
            assert len(joined) == 1
            assert joined[0].request_id == "raw-req-777"
            assert joined[0].behavior_signature == "raw-bsig-777"
        finally:
            conn.close()


# ─── 3. Downstream outcome backfill & audit-field immutability ──────────────────


class TestDownstreamOutcomeBackfillAndImmutability:
    @pytest.mark.parametrize(
        "target_outcome",
        [
            DownstreamOutcome.APPROVED,
            DownstreamOutcome.REJECTED,
            DownstreamOutcome.REVERTED,
            DownstreamOutcome.COMPLETED,
        ],
    )
    def test_pending_to_target_outcomes_preserve_all_prior_audit_fields(
        self, tmp_path: Path, target_outcome: str
    ) -> None:
        db = tmp_path / f"events_{target_outcome}.sqlite"
        with EscalationTraceStore(db) as store:
            created = store.record(
                _sample_record(
                    request_id=f"req-{target_outcome}",
                    downstream_outcome=DownstreamOutcome.PENDING,
                    metadata={"source": "unit_test"},
                )
            )
            before_audit = created.audit_snapshot()

            updated = store.update_downstream_outcome(
                created.request_id,
                target_outcome,
                actor="human:reviewer-alice",
                note=f"transitioned to {target_outcome}",
                governance_level=GovernanceLevel.HUMAN_REVIEWED,
            )
            assert updated.downstream_outcome == target_outcome
            assert updated.outcome_actor == "human:reviewer-alice"
            assert updated.outcome_updated_ts_utc is not None
            assert updated.governance_level == GovernanceLevel.HUMAN_REVIEWED
            assert len(updated.outcome_history) == 1
            assert updated.outcome_history[0]["from"] == DownstreamOutcome.PENDING
            assert updated.outcome_history[0]["to"] == target_outcome
            assert updated.outcome_history[0]["actor"] == "human:reviewer-alice"
            assert updated.outcome_history[0]["note"] == f"transitioned to {target_outcome}"

            # Every single prior audit field MUST be byte-for-byte identical.
            assert updated.audit_snapshot() == before_audit
            for key in IMMUTABLE_AUDIT_FIELDS:
                assert updated.to_dict()[key] == created.to_dict()[key]

    def test_two_step_lifecycle_pending_to_approved_to_completed_and_reverted(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        with EscalationTraceStore(db) as store:
            r_ok = store.record(_sample_record(request_id="req-2step-ok"))
            before_ok = r_ok.audit_snapshot()
            step1 = store.update_downstream_outcome(
                "req-2step-ok", DownstreamOutcome.APPROVED, actor="human:op"
            )
            assert step1.downstream_outcome == DownstreamOutcome.APPROVED
            step2 = store.update_downstream_outcome(
                "req-2step-ok", DownstreamOutcome.COMPLETED, actor="system:executor"
            )
            assert step2.downstream_outcome == DownstreamOutcome.COMPLETED
            assert [e["to"] for e in step2.outcome_history] == ["approved", "completed"]
            assert step2.audit_snapshot() == before_ok

            # Approved can also be reverted on rollback.
            r_rev = store.record(_sample_record(request_id="req-2step-rev"))
            before_rev = r_rev.audit_snapshot()
            store.update_downstream_outcome(
                "req-2step-rev", DownstreamOutcome.APPROVED, actor="human:op"
            )
            rev = store.update_downstream_outcome(
                "req-2step-rev",
                DownstreamOutcome.REVERTED,
                actor="system:rollback",
                note="post-deploy check failed",
            )
            assert rev.downstream_outcome == DownstreamOutcome.REVERTED
            assert [e["to"] for e in rev.outcome_history] == ["approved", "reverted"]
            assert rev.audit_snapshot() == before_rev

    @pytest.mark.parametrize(
        "terminal_state",
        [
            DownstreamOutcome.REJECTED,
            DownstreamOutcome.REVERTED,
            DownstreamOutcome.COMPLETED,
        ],
    )
    def test_terminal_outcomes_cannot_be_overwritten(
        self, tmp_path: Path, terminal_state: str
    ) -> None:
        db = tmp_path / f"term_{terminal_state}.sqlite"
        with EscalationTraceStore(db) as store:
            store.record(_sample_record(request_id="req-term"))
            store.update_downstream_outcome("req-term", terminal_state, actor="human:op")
            with pytest.raises(OutcomeTransitionError):
                store.update_downstream_outcome(
                    "req-term", DownstreamOutcome.APPROVED, actor="human:op2"
                )
            with pytest.raises(OutcomeTransitionError):
                store.update_downstream_outcome(
                    "req-term", DownstreamOutcome.COMPLETED, actor="human:op2"
                )

    def test_invalid_transitions_and_unknown_request_fail_closed(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        with EscalationTraceStore(db) as store:
            with pytest.raises(EscalationApprovalNotFound):
                store.update_downstream_outcome("req-missing", DownstreamOutcome.APPROVED)

            store.record(_sample_record(request_id="req-open"))
            with pytest.raises(OutcomeTransitionError):
                store.update_downstream_outcome("req-open", DownstreamOutcome.PENDING)
            with pytest.raises(OutcomeTransitionError):
                store.update_downstream_outcome("req-open", "not_a_real_state")

            # Approved -> rejected is illegal (must revert or fail, never retroactively reject).
            store.update_downstream_outcome("req-open", DownstreamOutcome.APPROVED)
            with pytest.raises(OutcomeTransitionError):
                store.update_downstream_outcome("req-open", DownstreamOutcome.REJECTED)

    def test_sqlite_trigger_blocks_direct_mutation_of_audit_fields(
        self, tmp_path: Path
    ) -> None:
        """Even raw SQL UPDATE against any decision-time audit column aborts."""
        db = tmp_path / "events.sqlite"
        with EscalationTraceStore(db) as store:
            saved = store.record(_sample_record(request_id="req-immutable-sql"))
            immutable_updates = [
                ("request_id", "tampered-req"),
                ("task_signature", "tampered-sig"),
                ("selected_role", "tampered-role"),
                ("selected_model", "tampered-model"),
                ("alternatives", '["tampered"]'),
                ("quality_score", 0.01),
                ("uncertainty_score", 0.01),
                ("uncertainty_components", '{"tampered": 1.0}'),
                ("trigger_reason", "tampered-reason"),
                ("approval_boundary", "tampered-boundary"),
                ("actor", "tampered-actor"),
                ("behavior_signature", "tampered-bsig"),
                ("metadata_json", '{"tampered": true}'),
                ("schema_version", 999),
                ("created_ts_utc", "2000-01-01T00:00:00+00:00"),
            ]
            for col, val in immutable_updates:
                with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                    store.conn.execute(
                        f"UPDATE approval_record SET {col} = ? WHERE id = ?",
                        (val, saved.record_id),
                    )


# ─── 4. HG-2 & HG-3 payloads + EscalationSink / ArchitectReviewService wiring ──


class TestHG2HG3AndServiceWiring:
    def test_hg2_builders_and_review_service_persistence(self, tmp_path: Path) -> None:
        db = tmp_path / "events.sqlite"
        store = EscalationTraceStore(db)
        sink = EscalationSink(conn=store.conn)
        events: list[Any] = []
        svc = ArchitectReviewService(
            _StubPrimitives("qwen3-27b-critic"),
            trace_sink=events.append,
            escalation_trace_store=store,
        )
        try:
            # 1) HG-2 FA candidate: reviewer APPROVE vs conclusive FAIL
            approve_rev = _review(ReviewDecision.APPROVE, subtask_id="S-hg2-fa", score=0.91, confidence=0.80)
            fail_report = {"report_id": "R-fa-1", "checks": [_conclusive_check("fail")]}
            adjusted, result = svc.apply_verifier_disagreement(
                approve_rev,
                fail_report,
                escalation_sink=sink,
                session_id="sess-hg2",
                request_id="req-hg2-fa",
                task_signature="task-hg2-fa",
            )
            assert adjusted.decision is ReviewDecision.ESCALATE
            assert result.disagreement_event == FA_CANDIDATE

            fa_rows = store.query(request_id="req-hg2-fa")
            assert len(fa_rows) == 1
            fa = fa_rows[0]
            assert fa.task_signature == "task-hg2-fa"
            assert fa.selected_role == svc.architect_role
            assert fa.selected_model == "qwen3-27b-critic"
            assert fa.quality_score == pytest.approx(0.91)
            assert fa.uncertainty_score is not None and 0.0 <= fa.uncertainty_score <= 1.0
            assert fa.uncertainty_components["conclusive_verifier_conflict"] == 1.0
            assert fa.uncertainty_components["reviewer_uncertainty"] == pytest.approx(0.2)
            assert fa.trigger_reason == VERIFIER_DISAGREEMENT_ESCALATION_REASON
            assert "disagreement" in fa.approval_boundary.lower()
            assert fa.actor == "system:review_service"
            assert fa.downstream_outcome == DownstreamOutcome.PENDING
            assert fa.behavior_signature is not None
            assert fa.behavior_signature_id is not None
            assert fa.escalation_id is not None and fa.escalation_id.startswith("esc-")
            assert fa.metadata["rule"] == "HG-2"
            assert fa.metadata["disagreement_event"] == FA_CANDIDATE
            assert fa.metadata["report_id"] == "R-fa-1"
            assert len(fa.metadata["conflicting_conclusive_checks"]) == 1

            # 2) HG-2 FR candidate: reviewer REJECT vs conclusive PASS
            reject_rev = _review(
                ReviewDecision.REJECT, subtask_id="S-hg2-fr", score=0.25, confidence=0.85, tripwire=True
            )
            pass_report = {"report_id": "R-fr-1", "checks": [_conclusive_check("pass")]}
            adjusted_fr, result_fr = svc.apply_verifier_disagreement(
                reject_rev,
                pass_report,
                escalation_sink=sink,
                request_id="req-hg2-fr",
                task_signature="task-hg2-fr",
            )
            assert adjusted_fr.decision is ReviewDecision.ESCALATE
            assert result_fr.disagreement_event == FR_CANDIDATE
            fr = store.get_by_request_id("req-hg2-fr")[0]
            assert fr.metadata["disagreement_event"] == FR_CANDIDATE
            assert fr.trigger_reason == VERIFIER_DISAGREEMENT_ESCALATION_REASON

            # 3) HG-2 inconclusive conflict -> NO escalation and NO approval_record row
            out_inc, res_inc = svc.apply_verifier_disagreement(
                approve_rev,
                {"report_id": "R-inc-1", "checks": [_inconclusive_check("fail")]},
                escalation_sink=sink,
                request_id="req-hg2-inc",
            )
            assert out_inc.decision is ReviewDecision.APPROVE
            assert res_inc.should_escalate is False
            assert store.get_by_request_id("req-hg2-inc") == []

            # Backfill outcome via ArchitectReviewService.update_downstream_outcome
            done = svc.update_downstream_outcome(
                "req-hg2-fa",
                DownstreamOutcome.REJECTED,
                actor="human:lead",
                note="conclusive unit test failure confirmed",
                governance_level=GovernanceLevel.HUMAN_REVIEWED,
            )
            assert done.downstream_outcome == DownstreamOutcome.REJECTED
            assert done.audit_snapshot() == fa.audit_snapshot()
        finally:
            sink.close()
            store.close()

    def test_hg3_all_five_protected_classes_and_human_approval_state(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        store = EscalationTraceStore(db)
        sink = EscalationSink(conn=store.conn, persist_approval_state=True)
        svc = ArchitectReviewService(
            _StubPrimitives("qwen3-27b-critic"),
            warn_only=False,
            trace_sink=lambda _ev: None,
            escalation_trace_store=store,
        )
        try:
            review = _review(ReviewDecision.APPROVE, score=0.95, confidence=0.90)
            for cls in ProtectedActionClass:
                req_id = f"req-hg3-{cls.value}"
                art = svc.shadow_decide(
                    review,
                    action_context={"action_type": cls.value},
                    escalation_sink=sink,
                    request_id=req_id,
                    task_signature=f"task-{cls.value}",
                )
                assert art["decision"] == "escalate"
                assert art["approved_output"] is None

                # Shared sink + service store MUST write exactly ONE record (zero duplicates!).
                rows = store.get_by_request_id(req_id)
                assert len(rows) == 1
                rec = rows[0]
                assert rec.trigger_reason == PROTECTED_ACTION_ESCALATION_REASON
                assert cls.value in rec.approval_boundary
                assert rec.metadata["rule"] == "HG-3"
                assert rec.metadata["matched_classes"] == [cls.value]
                assert rec.metadata["contract_digest"].startswith("sha256:")
                assert rec.escalation_id is not None
                assert rec.event_id is not None
                assert rec.behavior_signature is not None
                assert rec.downstream_outcome == DownstreamOutcome.PENDING

            # Resolving one via EscalationSink automatically backfills downstream_outcome!
            deploy_rec = store.get_by_request_id("req-hg3-deploy")[0]
            assert deploy_rec.escalation_id is not None
            before_audit = deploy_rec.audit_snapshot()
            sink.resolve(
                deploy_rec.escalation_id,
                {"code": "RESOLVED_APPROVED", "actor": "human:operator", "note": "approved release"},
            )
            after_deploy = store.get(deploy_rec.record_id)
            assert after_deploy is not None
            assert after_deploy.downstream_outcome == DownstreamOutcome.APPROVED
            assert after_deploy.outcome_actor == "human:operator"
            assert after_deploy.governance_level == GovernanceLevel.HUMAN_REVIEWED
            assert after_deploy.audit_snapshot() == before_audit

            # Explicit human_approved=True on protected action records an approved harness-state entry.
            art_human = svc.shadow_decide(
                review,
                action_context={"paths": ["MEASUREMENT.md"]},
                human_approved=True,
                request_id="req-hg3-human-ok",
                task_signature="task-measurement-amend",
                actor="human:operator",
            )
            assert art_human["decision"] == "approve"
            human_rows = store.get_by_request_id("req-hg3-human-ok")
            assert len(human_rows) == 1
            assert human_rows[0].downstream_outcome == DownstreamOutcome.APPROVED
            assert human_rows[0].actor == "human:operator"
            assert human_rows[0].governance_level == GovernanceLevel.HUMAN_REVIEWED
            assert human_rows[0].metadata["human_approved"] is True
        finally:
            sink.close()
            store.close()

    def test_escalation_sink_standalone_hook_and_idempotency(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        with EscalationSink(db, persist_approval_state=True) as sink:
            eid1 = sink.escalate(
                {"request_id": "req-sink-1", "task_signature": "sig-sink-1", "selected_role": "coder"},
                "PROTECTED_ACTION_GATE",
                options={"alternatives": ["frontdoor", "coder"], "quality_score": 0.77},
                idempotency_key="idem-sink-1",
            )
            # Re-raising with same idempotency_key does NOT duplicate event OR approval_record.
            eid2 = sink.escalate(
                {"request_id": "req-sink-1", "task_signature": "sig-sink-1", "selected_role": "coder"},
                "PROTECTED_ACTION_GATE",
                idempotency_key="idem-sink-1",
            )
            assert eid1 == eid2
            rows = sink.query_approval_records(request_id="req-sink-1")
            assert len(rows) == 1
            rec = rows[0]
            assert rec.escalation_id == eid1
            assert rec.event_id is not None
            assert rec.alternatives_considered == ("frontdoor", "coder")
            assert rec.quality_score == pytest.approx(0.77)
            assert rec.behavior_signature is not None

            # Resolve -> automatic backfill; audit fields stay immutable.
            before = rec.audit_snapshot()
            sink.resolve(eid1, {"code": "RESOLVED_HUMAN", "actor": "human:op", "note": "checked"})
            after = sink.query_approval_records(escalation_id=eid1)[0]
            assert after.downstream_outcome == DownstreamOutcome.COMPLETED
            assert after.outcome_actor == "human:op"
            assert after.governance_level == GovernanceLevel.HUMAN_REVIEWED
            assert after.audit_snapshot() == before
            assert sink.integrity_check() == []

    def test_escalation_sink_runtime_attachment_and_update_downstream_outcome(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        with EscalationTraceStore(db) as store, EscalationSink(conn=store.conn) as sink:
            assert sink.approval_state_enabled is False
            # Default-inert: no approval_record written before attachment.
            sink.escalate("pkg-default", "MANUAL")
            assert store.count() == 0

            # Attach trace store -> subsequent escalations persist harness state.
            sink.attach_trace_store(store)
            assert sink.approval_state_enabled is True
            eid = sink.escalate(
                {"request_id": "req-attached-1", "task_signature": "sig-att-1"},
                "REVIEWER_ESCALATE",
                selected_role="architect_general",
            )
            assert store.count(request_id="req-attached-1") == 1
            updated = sink.update_downstream_outcome(
                "req-attached-1",
                DownstreamOutcome.REVERTED,
                actor="human:op",
                note="superseded by replan",
            )
            assert updated.escalation_id == eid
            assert updated.downstream_outcome == DownstreamOutcome.REVERTED

    def test_default_inert_parity_and_mock_sink_safety(self, tmp_path: Path) -> None:
        """Without attaching a trace store, review_service & EscalationSink stay byte-identical."""
        db = tmp_path / "events.sqlite"
        mock_sink = MagicMock()
        mock_sink.escalate.return_value = "esc-mock-1"
        svc = ArchitectReviewService(
            _StubPrimitives(),
            trace_sink=lambda _ev: None,
        )
        assert svc.escalation_trace_store is None
        with pytest.raises(ValueError, match="no escalation trace store"):
            svc.update_downstream_outcome("req-none", DownstreamOutcome.APPROVED)

        # Mock sink only receives the legacy (subject, reason, options) kwargs.
        svc.apply_protected_action_gate(
            _review(ReviewDecision.APPROVE),
            {"action_type": "deploy"},
            escalation_sink=mock_sink,
        )
        mock_sink.escalate.assert_called_once()
        _, kwargs = mock_sink.escalate.call_args
        assert set(kwargs.keys()) == {"subject", "reason", "options"}

        # Plain EscalationSink without opt-in writes 0 approval_record rows.
        with EscalationSink(db) as plain_sink:
            svc.apply_verifier_disagreement(
                _review(ReviewDecision.APPROVE),
                {"report_id": "R-plain", "checks": [_conclusive_check("fail")]},
                escalation_sink=plain_sink,
            )
            assert len(plain_sink.open_escalations()) == 1
            assert count_escalation_approvals(db) == 0

    def test_direct_review_service_escalate_stub_with_attached_store(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "events.sqlite"
        with EscalationTraceStore(db) as store:
            svc = ArchitectReviewService(_StubPrimitives(), trace_sink=lambda _ev: None)
            svc.attach_escalation_trace_store(store)
            rev = _review(ReviewDecision.ESCALATE, subtask_id="S-direct", score=0.4, confidence=0.35)
            out = svc.escalate(
                rev,
                reason="ambiguous_spec",
                session_id="sess-direct",
                request_id="req-direct-esc",
                task_signature="task-direct-esc",
            )
            assert out is rev
            rows = store.get_by_request_id("req-direct-esc")
            assert len(rows) == 1
            assert rows[0].trigger_reason == "ambiguous_spec"
            assert rows[0].uncertainty_score == pytest.approx(0.65)
            assert rows[0].behavior_signature is not None

    def test_direct_hg2_and_hg3_builder_roundtrip_json(self, tmp_path: Path) -> None:
        db = tmp_path / "events.sqlite"
        hg2 = build_hg2_escalation_record(
            request_id="req-b-hg2",
            task_signature="sig-b-hg2",
            selected_role="architect_critic",
            selected_model="qwen3-27b-critic",
            original_decision="approve",
            disagreement_dict={
                "disagreement_event": FA_CANDIDATE,
                "disposition": "escalate",
                "conflicting_conclusive_checks": [{"check_id": "pytest-1", "outcome": "fail"}],
            },
            trigger_reason=VERIFIER_DISAGREEMENT_ESCALATION_REASON,
            quality_score=0.88,
            reviewer_confidence=0.90,
        )
        hg3 = build_hg3_escalation_record(
            request_id="req-b-hg3",
            task_signature="sig-b-hg3",
            selected_role="architect_critic",
            selected_model="qwen3-27b-critic",
            original_decision="approve",
            protected_assessment_dict={
                "matched_classes": ["db_migrations"],
                "contract_digest": "sha256:test",
                "matches": [{"protected_class": "db_migrations", "trigger_kind": "sql"}],
            },
            quality_score=0.92,
            reviewer_confidence=0.95,
        )
        with EscalationTraceStore(db) as store:
            s2 = store.record(hg2)
            s3 = store.record(hg3)
            # Round-trip through JSON serialization cleanly.
            assert EscalationApprovalRecord.from_dict(json.loads(json.dumps(s2.to_dict()))) == s2
            assert EscalationApprovalRecord.from_dict(json.loads(json.dumps(s3.to_dict()))) == s3
