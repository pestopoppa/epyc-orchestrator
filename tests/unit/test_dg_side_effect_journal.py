"""Unit tests for D-g durable uncertain external side-effect journal."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.features import reset_features
from src.repl_environment.context import _ContextMixin
from src.session import (
    ActionState,
    DuplicateSideEffectError,
    ProbeResult,
    ReconciliationPolicy,
    ResolutionDecision,
    SideEffectConflictError,
    SideEffectJournal,
    SQLiteSessionStore,
    Session,
    UncertainSideEffectError,
    compute_idempotency_key,
    hash_normalized_args,
    normalize_args,
)


@pytest.fixture(autouse=True)
def _reset_feature_singleton():
    reset_features()
    yield
    reset_features()


def test_canonical_args_hash_and_conflict_detection(tmp_path):
    db = tmp_path / "journal.db"
    j = SideEffectJournal(db)

    h1 = hash_normalized_args({"b": 2, "a": [1, 2]})
    h2 = hash_normalized_args({"a": [1, 2], "b": 2})
    assert h1 == h2
    assert len(h1) == 64
    assert normalize_args(None) == "{}"

    j.prepare(
        session_id="sess-1",
        tool="create_ticket",
        args={"a": 1, "b": 2},
        action_id="act-1",
        idempotency_key="idem-1",
    )
    with pytest.raises(SideEffectConflictError):
        j.prepare(
            session_id="sess-1",
            tool="create_ticket",
            args={"a": 999, "b": 2},
            action_id="act-1",
            idempotency_key="idem-1",
        )


def test_fixture_1_crash_before_dispatch_prepared_resume_and_abort(tmp_path):
    """Fixture 1: crash before dispatch (`prepared` -> safe to resume/abort without duplicate)."""
    db = tmp_path / "f1.db"
    j1 = SideEffectJournal(db)

    prep = j1.prepare(
        session_id="sess-f1",
        tool="post_webhook",
        args={"url": "https://example.invalid/hook", "payload": {"k": 1}},
        action_id="act-f1-resume",
        idempotency_key="idem-f1-resume",
        reconciliation_policy=ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
    )
    assert prep.state == ActionState.PREPARED
    assert prep.attempt_number == 1
    assert prep.created_at.endswith("+00:00")
    assert prep.updated_at.endswith("+00:00")

    # Simulate process crash & restart before dispatch ever occurred
    j2 = SideEffectJournal(db)
    gate = j2.resume_gate("sess-f1")
    assert gate.allowed is True
    assert len(gate.uncertain_actions) == 0
    assert len(gate.prepared_actions) == 1
    assert gate.prepared_actions[0].action_id == "act-f1-resume"
    assert gate.records[0].outcome == "safe_to_resume"

    # Resuming execution runs the external side effect exactly once
    calls = []

    def do_call():
        calls.append("executed")
        return {"status": "ok", "id": "wh_1"}

    res = j2.execute_action(
        session_id="sess-f1",
        tool="post_webhook",
        args={"url": "https://example.invalid/hook", "payload": {"k": 1}},
        fn=do_call,
        action_id="act-f1-resume",
        idempotency_key="idem-f1-resume",
        result_ref_fn=lambda r: r["id"],
    )
    assert res.executed is True
    assert res.deduplicated is False
    assert res.entry.state == ActionState.CONFIRMED
    assert res.entry.attempt_number == 1
    assert res.entry.result_ref == "wh_1"
    assert len(calls) == 1

    with pytest.raises(DuplicateSideEffectError):
        j2.prepare(
            session_id="sess-f1",
            tool="post_webhook",
            args={"url": "https://example.invalid/hook", "payload": {"k": 1}},
            action_id="act-f1-resume",
            idempotency_key="idem-f1-resume",
        )

    # Also verify aborting a prepared action after crash never dispatches it
    j2.prepare(
        session_id="sess-f1",
        tool="post_webhook",
        args={"url": "https://example.invalid/hook", "payload": {"k": 2}},
        action_id="act-f1-abort",
        idempotency_key="idem-f1-abort",
    )
    j3 = SideEffectJournal(db)
    abort_gate = j3.reconcile_pending("sess-f1", abort_prepared=True)
    assert abort_gate.allowed is True
    assert len(abort_gate.reconciled_actions) == 1
    assert abort_gate.reconciled_actions[0].resolution == ResolutionDecision.ABORTED_UNSENT.value
    assert [e.state for e in j3.get_history("act-f1-abort")] == [
        ActionState.PREPARED,
        ActionState.RECONCILED,
    ]


def test_fixture_2_crash_after_dispatch_before_effect_completes(tmp_path):
    """Fixture 2: crash after dispatch before effect completes (`dispatched` -> `uncertain` -> probed/resolved)."""
    db = tmp_path / "f2.db"
    j1 = SideEffectJournal(db)

    j1.prepare(
        session_id="sess-f2",
        tool="deploy_artifact",
        args={"artifact": "v1"},
        action_id="act-f2",
        idempotency_key="idem-f2",
        reconciliation_policy=ReconciliationPolicy.PROBE,
    )
    disp = j1.mark_dispatched("act-f2")
    assert disp.state == ActionState.DISPATCHED

    # Simulated crash before remote side effect took place
    j2 = SideEffectJournal(db)

    # First, without a probe or with an inconclusive probe, resume must NOT allow blind replay
    inconclusive_gate = j2.resume_gate(
        "sess-f2",
        probes={"deploy_artifact": lambda _e: ProbeResult(observed=None, evidence_ref="probe:timeout")},
    )
    assert inconclusive_gate.allowed is False
    assert len(inconclusive_gate.uncertain_actions) == 1
    assert inconclusive_gate.uncertain_actions[0].state == ActionState.UNCERTAIN

    with pytest.raises(UncertainSideEffectError):
        j2.execute_action(
            session_id="sess-f2",
            tool="deploy_artifact",
            args={"artifact": "v1"},
            fn=lambda: "should-not-run",
            action_id="act-f2",
            idempotency_key="idem-f2",
            reconciliation_policy=ReconciliationPolicy.PROBE,
        )

    # Now probe observes effect did NOT happen externally
    external_executions = 0

    def probe_absent(entry):
        assert entry.state == ActionState.UNCERTAIN
        return ProbeResult(observed=False, evidence_ref="probe:not_deployed")

    gate = j2.reconcile_pending("sess-f2", probes={"deploy_artifact": probe_absent})
    assert gate.allowed is True
    assert len(gate.reconciled_actions) == 1
    assert gate.reconciled_actions[0].resolution == ResolutionDecision.ABSENT_EXTERNAL_SAFE_TO_RETRY.value

    # Original uncertain row is retained untouched alongside appended reconciled row
    hist = j2.get_history("act-f2")
    assert [h.state for h in hist] == [
        ActionState.PREPARED,
        ActionState.DISPATCHED,
        ActionState.UNCERTAIN,
        ActionState.RECONCILED,
    ]
    assert hist[2].evidence_ref == "crash_recovery:dispatched_without_confirmation"
    assert hist[3].evidence_ref == "probe:not_deployed"

    # Now explicit retry proceeds as attempt_number=2 and confirms
    def run_deploy():
        nonlocal external_executions
        external_executions += 1
        return "deployed_ok"

    res = j2.execute_action(
        session_id="sess-f2",
        tool="deploy_artifact",
        args={"artifact": "v1"},
        fn=run_deploy,
        action_id="act-f2",
        idempotency_key="idem-f2",
        reconciliation_policy=ReconciliationPolicy.PROBE,
        result_ref_fn=lambda r: r,
    )
    assert res.executed is True
    assert res.entry.state == ActionState.CONFIRMED
    assert res.entry.attempt_number == 2
    assert external_executions == 1


def test_fixture_3_crash_after_external_effect_before_confirmation_zero_double_exec(tmp_path):
    """Fixture 3: crash after external effect succeeded, before confirmation recorded -> probe detects -> reconciled, 0 double execution."""
    db = tmp_path / "f3.db"
    j1 = SideEffectJournal(db)
    external_store: list[dict[str, str]] = []

    j1.prepare(
        session_id="sess-f3",
        tool="charge_once",
        args={"order_id": "ord-42", "amount": 100},
        action_id="act-f3",
        idempotency_key="idem-f3",
        reconciliation_policy=ReconciliationPolicy.PROBE,
    )
    j1.mark_dispatched("act-f3")
    # External effect executes and succeeds, then process crashes BEFORE j1.confirm()!
    external_store.append({"idempotency_key": "idem-f3", "tx_id": "tx_9001"})

    # Restart after crash
    j2 = SideEffectJournal(db)

    def probe_external(entry):
        hit = next((x for x in external_store if x["idempotency_key"] == entry.idempotency_key), None)
        if hit:
            return ProbeResult(
                observed=True,
                result_ref=hit["tx_id"],
                evidence_ref="external_ledger:tx_9001",
            )
        return ProbeResult(observed=False)

    gate = j2.resume_gate("sess-f3", probes={"charge_once": probe_external})
    assert gate.allowed is True
    assert len(gate.uncertain_actions) == 0
    assert len(gate.reconciled_actions) == 1
    assert gate.reconciled_actions[0].state == ActionState.RECONCILED
    assert gate.reconciled_actions[0].resolution == ResolutionDecision.CONFIRMED_EXTERNAL.value
    assert gate.reconciled_actions[0].result_ref == "tx_9001"
    assert gate.reconciled_actions[0].evidence_ref == "external_ledger:tx_9001"

    hist = j2.get_history("act-f3")
    assert [h.state for h in hist] == [
        ActionState.PREPARED,
        ActionState.DISPATCHED,
        ActionState.UNCERTAIN,
        ActionState.RECONCILED,
    ]

    # Re-issuing execute_action must deduplicate with ZERO double execution
    res = j2.execute_action(
        session_id="sess-f3",
        tool="charge_once",
        args={"order_id": "ord-42", "amount": 100},
        fn=lambda: external_store.append({"idempotency_key": "idem-f3", "tx_id": "tx_DUP"}),
        action_id="act-f3",
        idempotency_key="idem-f3",
        reconciliation_policy=ReconciliationPolicy.PROBE,
    )
    assert res.executed is False
    assert res.deduplicated is True
    assert res.entry.result_ref == "tx_9001"
    assert len(external_store) == 1


def test_fixture_4_duplicate_callback_delivery_preserves_original_evidence(tmp_path):
    """Fixture 4: duplicate callback delivery deduplicates and preserves original terminal evidence."""
    db = tmp_path / "f4.db"
    j = SideEffectJournal(db)

    j.prepare(
        session_id="sess-f4",
        tool="send_email",
        args={"to": "user@example.com"},
        action_id="act-f4",
        idempotency_key="idem-f4",
    )
    j.mark_dispatched("act-f4")

    first = j.confirm(
        "act-f4",
        result_ref="msg_001",
        evidence_ref="smtp_250_ok",
        callback_id="cb-1",
    )
    assert first.deduplicated is False
    assert first.conflict is False
    assert first.entry.state == ActionState.CONFIRMED

    # Duplicate confirm callback arrives with different callback_id / payload
    dup_confirm = j.confirm(
        "act-f4",
        result_ref="msg_999_overwrite_attempt",
        evidence_ref="smtp_dup",
        callback_id="cb-2",
    )
    assert dup_confirm.deduplicated is True
    assert dup_confirm.conflict is False
    assert dup_confirm.entry == first.entry
    assert dup_confirm.entry.result_ref == "msg_001"
    assert dup_confirm.entry.evidence_ref == "smtp_250_ok"
    assert dup_confirm.entry.metadata["callback_id"] == "cb-1"

    # Conflicting late fail callback also preserves original terminal evidence
    dup_fail = j.fail("act-f4", evidence_ref="late_timeout", error="timeout")
    assert dup_fail.deduplicated is True
    assert dup_fail.conflict is True
    assert dup_fail.entry == first.entry

    hist = j.get_history("act-f4")
    assert len(hist) == 3
    assert [h.state for h in hist] == [
        ActionState.PREPARED,
        ActionState.DISPATCHED,
        ActionState.CONFIRMED,
    ]


def test_fixture_5_non_idempotent_mutating_tool_refuses_blind_replay_and_retains_uncertain(tmp_path):
    """Fixture 5: non-idempotent mutating tool refuses blind replay on `uncertain` and retains original row."""
    db = tmp_path / "f5.db"
    j1 = SideEffectJournal(db)

    j1.prepare(
        session_id="sess-f5",
        tool="mutate_balance",
        args={"account": "acct-1", "delta": -50},
        action_id="act-f5-skip",
        idempotency_key="idem-f5-skip",
        reconciliation_policy=ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
    )
    j1.mark_dispatched("act-f5-skip")

    # Also test a second non-idempotent action that will be explicitly resolved as retry
    j1.prepare(
        session_id="sess-f5",
        tool="mutate_balance",
        args={"account": "acct-2", "delta": -25},
        action_id="act-f5-retry",
        idempotency_key="idem-f5-retry",
        reconciliation_policy=ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
    )
    j1.mark_dispatched("act-f5-retry")

    # Simulate crash & restart
    j2 = SideEffectJournal(db)
    # Even if allow_safe_idempotent_retry=True and a probe dict is passed,
    # REQUIRE_EXPLICIT_RESOLUTION must NEVER blindly replay or auto-reconcile!
    gate = j2.resume_gate(
        "sess-f5",
        probes={"mutate_balance": lambda _e: ProbeResult(observed=False)},
        allow_safe_idempotent_retry=True,
    )
    assert gate.allowed is False
    assert {e.action_id for e in gate.uncertain_actions} == {"act-f5-skip", "act-f5-retry"}

    allowed, reason = j2.can_dispatch("act-f5-skip")
    assert allowed is False
    assert reason == "uncertain_requires_reconciliation"

    invocations = 0
    with pytest.raises(UncertainSideEffectError):
        j2.execute_action(
            session_id="sess-f5",
            tool="mutate_balance",
            args={"account": "acct-1", "delta": -50},
            fn=lambda: invocations + 1,
            action_id="act-f5-skip",
            idempotency_key="idem-f5-skip",
            reconciliation_policy=ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
        )
    with pytest.raises(UncertainSideEffectError):
        j2.prepare(
            session_id="sess-f5",
            tool="mutate_balance",
            args={"account": "acct-1", "delta": -50},
            action_id="act-f5-skip",
            idempotency_key="idem-f5-skip",
        )
    assert invocations == 0

    # Snapshot original uncertain rows before explicit resolution
    orig_skip_uncertain = j2.get_latest("act-f5-skip")
    orig_retry_uncertain = j2.get_latest("act-f5-retry")
    assert orig_skip_uncertain is not None and orig_skip_uncertain.state == ActionState.UNCERTAIN
    assert orig_retry_uncertain is not None and orig_retry_uncertain.state == ActionState.UNCERTAIN

    # Explicit SKIP resolution appends `reconciled` and retains original `uncertain` row untouched
    rec_skip = j2.resolve_uncertain(
        "act-f5-skip",
        decision=ResolutionDecision.SKIP,
        evidence_ref="operator:manual_skip",
        operator="alice",
    )
    assert rec_skip.state == ActionState.RECONCILED
    assert rec_skip.resolution == "skip"
    skip_hist = j2.get_history("act-f5-skip")
    assert [h.state for h in skip_hist] == [
        ActionState.PREPARED,
        ActionState.DISPATCHED,
        ActionState.UNCERTAIN,
        ActionState.RECONCILED,
    ]
    assert skip_hist[2] == orig_skip_uncertain

    # After SKIP, execute_action deduplicates and does not run
    skip_exec = j2.execute_action(
        session_id="sess-f5",
        tool="mutate_balance",
        args={"account": "acct-1", "delta": -50},
        fn=lambda: "should-not-run",
        action_id="act-f5-skip",
        idempotency_key="idem-f5-skip",
    )
    assert skip_exec.executed is False
    assert skip_exec.deduplicated is True

    # Explicit RETRY resolution appends `reconciled`, retains `uncertain`, then allows attempt 2
    rec_retry = j2.resolve_uncertain(
        "act-f5-retry",
        decision=ResolutionDecision.RETRY,
        evidence_ref="operator:manual_retry_ok",
        operator="alice",
    )
    assert rec_retry.state == ActionState.RECONCILED
    assert rec_retry.resolution == "retry"
    retry_hist = j2.get_history("act-f5-retry")
    assert retry_hist[2] == orig_retry_uncertain
    assert retry_hist[3] == rec_retry

    retry_exec = j2.execute_action(
        session_id="sess-f5",
        tool="mutate_balance",
        args={"account": "acct-2", "delta": -25},
        fn=lambda: "applied_attempt_2",
        action_id="act-f5-retry",
        idempotency_key="idem-f5-retry",
        reconciliation_policy=ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
        result_ref_fn=lambda r: r,
    )
    assert retry_exec.executed is True
    assert retry_exec.entry.state == ActionState.CONFIRMED
    assert retry_exec.entry.attempt_number == 2
    assert retry_exec.entry.result_ref == "applied_attempt_2"

    # Resume gate now passes cleanly
    final_gate = j2.resume_gate("sess-f5")
    assert final_gate.allowed is True


def test_sqlite_session_store_resume_gate_flag_gated(tmp_path, monkeypatch):
    """Integration with SQLiteSessionStore.build_resume_context behind ORCHESTRATOR_SIDE_EFFECT_JOURNAL."""
    db_path = tmp_path / "sessions.db"
    emb_path = tmp_path / "session_embeddings.npy"
    store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path, embedding_dim=8)
    sess = Session.create(name="dg-resume-test")
    store.create_session(sess)

    store.side_effects.prepare(
        session_id=sess.id,
        tool="external_mutate",
        args={"x": 1},
        action_id="act-sess-1",
    )
    store.side_effects.mark_dispatched("act-sess-1")

    # Flag off (default): build_resume_context unchanged, no side-effect warning
    reset_features()
    ctx_off = store.build_resume_context(sess.id)
    assert ctx_off is not None
    assert not any("Uncertain external side effect" in w for w in ctx_off.warnings)

    # Flag on: build_resume_context runs resume_gate -> marks uncertain & warns
    monkeypatch.setenv("ORCHESTRATOR_SIDE_EFFECT_JOURNAL", "1")
    reset_features()
    ctx_on = store.build_resume_context(sess.id)
    assert ctx_on is not None
    assert any("act-sess-1" in w and "Uncertain external side effect" in w for w in ctx_on.warnings)
    assert store.side_effects.get_latest("act-sess-1").state == ActionState.UNCERTAIN

    # Lease fencing check when enforce_fence=True
    lease = store.leases.acquire(sess.id, label="worker-1")
    with pytest.raises(Exception):
        store.side_effects.prepare(
            session_id=sess.id,
            tool="external_mutate",
            args={"x": 2},
            action_id="act-fenced",
            fencing_token=lease.fencing_token + 99,
            enforce_fence=True,
        )
    ok_entry = store.side_effects.prepare(
        session_id=sess.id,
        tool="external_mutate",
        args={"x": 2},
        action_id="act-fenced",
        fencing_token=lease.fencing_token,
        enforce_fence=True,
    )
    assert ok_entry.fencing_token == lease.fencing_token
    store.leases.release(lease)
    store.close()


def test_repl_invoke_tool_integration_behind_flag(tmp_path, monkeypatch):
    """Integration with _ContextMixin._invoke_tool write-bucket tools when flag is enabled."""
    db_path = tmp_path / "repl_journal.db"
    journal = SideEffectJournal(db_path)

    class Env(_ContextMixin):
        def __init__(self):
            self.session_id = "sess-repl"
            self.task_id = "task-repl"
            self._side_effect_journal = journal
            self._side_effect_scope_key = "turn-1"
            self.tool_registry = SimpleNamespace(
                _tools={
                    "write_file_tool": SimpleNamespace(side_effects=["modifies_files"]),
                }
            )
            self._tool_invocations = 0
            self.calls = 0

        def _dispatch_tool(self, name, **kw):
            self.calls += 1
            return f"ok:{kw['path']}"

    monkeypatch.setenv("ORCHESTRATOR_SIDE_EFFECT_JOURNAL", "1")
    reset_features()
    env = Env()

    assert env._invoke_tool("write_file_tool", path="a.txt") == "ok:a.txt"
    assert env.calls == 1
    # Duplicate call in same scope deduplicates without re-executing
    assert "DUPLICATE_WRITE_SKIPPED" in env._invoke_tool("write_file_tool", path="a.txt")
    assert env.calls == 1

    # Simulate an unconfirmed crash for turn-2 and verify _invoke_tool refuses blind replay
    env._side_effect_scope_key = "turn-2"
    args_hash = hash_normalized_args({"path": "b.txt"})
    idemp = compute_idempotency_key("sess-repl", "write_file_tool", args_hash, scope_key="turn-2")
    journal.prepare(
        session_id="sess-repl",
        tool="write_file_tool",
        args={"path": "b.txt"},
        idempotency_key=idemp,
        reconciliation_policy=ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
    )
    journal.mark_dispatched(idemp)

    with pytest.raises(UncertainSideEffectError):
        env._invoke_tool("write_file_tool", path="b.txt")
    assert env.calls == 1

    # Verify JSON roundtrip on JournalEntry
    latest = journal.get_latest(idemp)
    assert latest is not None
    encoded = json.dumps(latest.to_dict())
    assert idemp in encoded
