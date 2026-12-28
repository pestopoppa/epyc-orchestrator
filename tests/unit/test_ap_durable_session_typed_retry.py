"""Deterministic replay of AutoPilot worker dispatches and event streams."""

from functools import partial

import pytest

from scripts.autopilot import state_store
from scripts.autopilot.typed_retry import (
    FailureClass,
    ProgressTracker,
    RetryDecision,
    RetryPolicy,
    classify_failure,
    commit_step_effect,
)


class SimulatedCrash(BaseException):
    pass


def test_dispatch_intent_precedes_worker_and_survives_crash(tmp_path):
    path = tmp_path / "state.json"
    initial = {"trial_counter": 4}
    state_store.save_state(path, initial)
    policy = RetryPolicy()
    dispatched = []

    def crash_before_worker(record):
        assert state_store.get_resumable_session(path, "job") == record
        assert dispatched == []
        raise SimulatedCrash

    with pytest.raises(SimulatedCrash):
        policy.dispatch(path, "job", "session-a", crash_before_worker)

    # A legacy whole-file save can still be carrying a pre-dispatch snapshot.
    state_store.save_state(path, initial)
    resumed = RetryPolicy().dispatch(path, "job", "session-b", dispatched.append)
    assert dispatched == [resumed]
    assert resumed["job_id"] == "job"
    assert resumed["session_id"] == "session-a"
    assert resumed["attempt"] == 1
    assert resumed["last_progress_ts"] > 0


def test_failed_intent_write_never_launches_worker(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    state_store.save_state(path, {"trial_counter": 4})

    def fail_write(*args, **kwargs):
        raise SimulatedCrash

    monkeypatch.setattr(state_store, "atomic_write_json", fail_write)
    with pytest.raises(SimulatedCrash):
        RetryPolicy().dispatch(path, "job", "session-a", pytest.fail)

    assert state_store.load_state(path, dict) == {"trial_counter": 4}
    assert state_store.get_resumable_session(path, "job") is None


def test_effect_receipt_and_step_survive_crash_after_checkpoint(tmp_path):
    path = tmp_path / "state.json"
    published = []
    state_store.record_dispatch_intent(path, "job", "session-a")

    with pytest.raises(SimulatedCrash):
        assert commit_step_effect(path, "job", "step-a", "artifact", published.append)
        raise SimulatedCrash

    state_store.record_dispatch_intent(path, "job", "session-b")
    assert state_store.has_committed_output(path, "job", "artifact")
    assert not commit_step_effect(path, "job", "step-a", "different-key", published.append)
    assert not commit_step_effect(path, "job", "step-b", "artifact", published.append)
    assert published == [("job", "artifact")]
    record = state_store.get_resumable_session(path, "job")
    assert record["completed_steps"] == ["step-a", "step-b"]
    assert record["output_dedup_keys"] == ["artifact"]


def test_idempotent_destination_closes_crash_gap_before_receipt(tmp_path):
    path = tmp_path / "state.json"
    state_store.record_dispatch_intent(path, "job", "session-a")
    external_receipts = set()
    applied = []

    def publish(key):
        if key not in external_receipts:
            applied.append(key)
            external_receipts.add(key)
            raise SimulatedCrash

    with pytest.raises(SimulatedCrash):
        commit_step_effect(path, "job", "step-a", "artifact", publish)

    assert not state_store.has_committed_output(path, "job", "artifact")
    assert state_store.get_resumable_session(path, "job")["completed_steps"] == []
    state_store.record_dispatch_intent(path, "job", "session-b")
    assert commit_step_effect(path, "job", "step-a", "artifact", publish)
    assert state_store.has_committed_output(path, "job", "artifact")
    assert applied == [("job", "artifact")]


@pytest.mark.parametrize(
    ("signal", "category", "first_decision", "second_decision"),
    [
        ("Too many requests", FailureClass.RATE_LIMIT, RetryDecision(2), RetryDecision(3)),
        (
            "Maximum context length exceeded",
            FailureClass.CONTEXT_PRESSURE,
            RetryDecision(compact_context=True),
            RetryDecision(compact_context=True),
        ),
        (ConnectionResetError(), FailureClass.PROVIDER_NETWORK, RetryDecision(2), RetryDecision(3)),
        ("Stream frozen", FailureClass.OUTPUT_STALL, RetryDecision(), RetryDecision()),
        ("Invalid API key", FailureClass.TERMINAL_SETUP, None, None),
        ("Approval required", FailureClass.HUMAN_BLOCK, None, None),
    ],
)
def test_classification_and_retry_limits(signal, category, first_decision, second_decision):
    assert set(FailureClass) == {
        "rate_limit",
        "context_pressure",
        "provider_network",
        "output_stall",
        "terminal_setup",
        "human_block",
    }
    assert classify_failure(signal) is category
    assert classify_failure(category.value) is category
    policy = RetryPolicy(max_attempts=3, initial_delay=2, max_delay=3)
    assert policy.decide(category, 1) == first_decision
    assert policy.decide(category, 2) == second_decision
    assert policy.decide(category, 3) is None


@pytest.mark.parametrize("failure", [FailureClass.TERMINAL_SETUP, FailureClass.HUMAN_BLOCK])
def test_terminal_failures_never_advance_or_launch(tmp_path, failure):
    path = tmp_path / "state.json"
    record = state_store.record_dispatch_intent(path, "job", "session")
    assert (
        RetryPolicy().dispatch(
            path, "job", "other-session", pytest.fail, failed_attempt=(1, failure), wait=pytest.fail
        )
        is None
    )
    assert state_store.get_resumable_session(path, "job") == record


def test_retry_budget_and_compaction_mode_survive_restart(tmp_path):
    path = tmp_path / "state.json"
    launched = []
    delays = []
    policy = RetryPolicy(max_attempts=3)
    policy.dispatch(path, "job", "session-a", launched.append)
    policy.dispatch(
        path,
        "job",
        "session-b",
        launched.append,
        failed_attempt=(1, FailureClass.RATE_LIMIT),
        wait=delays.append,
    )

    def crash_before_compaction(record):
        assert record["compact_context"]
        assert state_store.get_resumable_session(path, "job") == record
        raise SimulatedCrash

    with pytest.raises(SimulatedCrash):
        policy.dispatch(
            path,
            "job",
            "session-b",
            crash_before_compaction,
            failed_attempt=(2, FailureClass.CONTEXT_PRESSURE),
        )

    policy = RetryPolicy(max_attempts=3)
    replayed = policy.dispatch(path, "job", "session-c", launched.append)
    assert replayed["compact_context"]
    assert [record["attempt"] for record in launched] == [1, 2, 3]
    assert {record["session_id"] for record in launched} == {"session-a"}
    assert delays == [10]
    assert (
        policy.dispatch(
            path, "job", "session-c", pytest.fail, failed_attempt=(3, FailureClass.OUTPUT_STALL)
        )
        is None
    )
    with pytest.raises(state_store.StaleDispatchAttemptError):
        policy.dispatch(
            path, "job", "session-c", pytest.fail, failed_attempt=(2, FailureClass.OUTPUT_STALL)
        )


def test_heartbeat_and_output_stream_then_freeze(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    now = 0
    monkeypatch.setattr(state_store, "time", lambda: now)
    state_store.record_dispatch_intent(path, "job", "session-a")
    tracker = ProgressTracker(
        10, clock=lambda: now, on_progress=partial(state_store.mark_dispatch_progress, path, "job")
    )

    for timestamp in range(9, 100, 9):
        now = timestamp
        assert tracker.poll() is None
        tracker.tool_heartbeat()

    now = 108
    tracker.output_progress(1)
    now = 117
    tracker.output_progress(1)
    assert tracker.poll() is None
    now = 118
    assert tracker.poll() is FailureClass.OUTPUT_STALL
    assert state_store.get_resumable_session(path, "job")["last_progress_ts"] == 108


@pytest.mark.parametrize(
    "latch",
    [
        {"paused": True, "pause_owner": "operator", "pause_token": "lease"},
        {"paused": False, "_dispatch_deficiency": "skip_loop", "consecutive_skip_actions": 4},
        {"paused": False, "_meta_halt_reason": "meta_loop", "consecutive_meta_actions": 4},
        {"paused": False, "pause_owner": "autopilot_halt", "pause_token": "lease"},
    ],
)
def test_latch_survives_crash_resume_and_retry(tmp_path, latch):
    path = tmp_path / "state.json"

    def crash(record):
        raise SimulatedCrash

    with pytest.raises(SimulatedCrash):
        RetryPolicy().dispatch(path, "job", "session-a", crash)
    state_store.save_state(path, {**state_store.load_state(path, dict), **latch})
    # An in-flight worker may still finish a checkpoint.
    state_store.mark_step_completed(path, "job", "step-a")
    expected = state_store.load_state(path, dict)

    for failure in (None, (1, FailureClass.OUTPUT_STALL), (1, FailureClass.CONTEXT_PRESSURE)):
        with pytest.raises(state_store.DispatchBlockedError):
            RetryPolicy().dispatch(path, "job", "session-b", pytest.fail, failed_attempt=failure)
        assert state_store.load_state(path, dict) == expected
    assert state_store.get_resumable_session(path, "job")["session_id"] == "session-a"


def test_pause_during_backoff_prevents_retry(tmp_path):
    path = tmp_path / "state.json"
    original = state_store.record_dispatch_intent(path, "job", "session-a")

    def pause(delay):
        assert delay == 10
        assert state_store.claim_dispatch_pause_state(path, "operator")[0] is False

    with pytest.raises(state_store.DispatchBlockedError):
        RetryPolicy().dispatch(
            path,
            "job",
            "session-b",
            pytest.fail,
            failed_attempt=(1, FailureClass.PROVIDER_NETWORK),
            wait=pause,
        )

    assert state_store.get_resumable_session(path, "job") == original
    state = state_store.load_state(path, dict)
    assert state["paused"] is True
    assert state["pause_owner"] == "operator"
    assert state["pause_token"]
