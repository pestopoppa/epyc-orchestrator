"""Resume telemetry across the production checkpoint boundary."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from src.api.routes.chat_pipeline.repl_executor import (
    _restore_session_globals,
    _save_session_checkpoint,
)
from src.features import Features, reset_features, set_features
from src.repl_environment import REPLEnvironment
from src.session import (
    Checkpoint,
    Finding,
    FindingSource,
    Session,
    SessionPersister,
    SQLiteSessionStore,
)
from src.session.dc1_resume_telemetry import DC1_TELEMETRY_PATH_ENV, render_code_log_preamble


@pytest.fixture
def session(tmp_path, monkeypatch):
    log_path = tmp_path / "resume.jsonl"
    monkeypatch.setenv(DC1_TELEMETRY_PATH_ENV, str(log_path))
    store = SQLiteSessionStore(
        db_path=tmp_path / "sessions.db", embeddings_path=tmp_path / "embeddings.npy"
    )
    session = Session.create(name="resume measurement")
    store.create_session(session)
    yield store, session, log_path
    reset_features()


def _restore(repl, store, session):
    return _restore_session_globals(
        SimpleNamespace(session_id=session.id),
        SimpleNamespace(task_id="resume-test"),
        repl,
        SimpleNamespace(session_store=store),
        None,
    )


def _save(repl, restored):
    session_id, store, persistence, blocked, tracker = restored
    _save_session_checkpoint(
        session_id=session_id,
        session_store=store,
        session_lease=None,
        lease_blocked=blocked,
        repl=repl,
        turns=1,
        task_id="resume-test",
        session_persistence=persistence,
        resume_telemetry=tracker,
    )
    assert persistence["restore_success"]
    assert persistence["checkpoint_saved"]


def _execute(repl, *cells):
    for cell in cells:
        assert repl.execute(cell).error is None


def _finding(store, session, key, content):
    store.add_finding(
        Finding(key, session.id, content, FindingSource.USER_MARKED, datetime.now(timezone.utc))
    )


def _metrics(row):
    return tuple(
        row[key]
        for key in (
            "prose_preamble_chars",
            "code_log_preamble_chars",
            "rederivation_calls",
            "rederivation_chars",
            "net_code_log_advantage",
        )
    )


def test_multiple_resumes_measure_only_work_after_each_restore(session, tmp_path):
    store, original, log_path = session
    path = tmp_path / "hidden.txt"
    path.write_text("hidden file contents")
    set_features(Features(dc1_resume_preamble_telemetry=True))
    old_grep = "grep('hidden needle')"
    old_read = f"peek(file_path={str(path)!r})"
    visible = "grep('visible needle')"
    new = "grep('new needle')"
    inspect = "type(transient)"
    context = "hidden needle\nvisible needle\nnew needle"
    combined = f"{old_grep}\n{old_read}"

    before = REPLEnvironment(context)
    _execute(before, old_grep, old_read, visible, "transient = 1", inspect, "del transient")
    SessionPersister(store, original.id).save_checkpoint(before, trigger="explicit")
    _finding(store, original, "visible", "The visible needle is already in the summary")
    first = store.build_resume_context(original.id)

    resumed = REPLEnvironment(context)
    restored = _restore(resumed, store, original)
    _execute(resumed, combined, visible, new, "transient = 1", inspect, "del transient")
    _finding(store, original, "hidden", "Later finding with the hidden needle")
    _save(resumed, restored)
    second = store.build_resume_context(original.id)
    assert second.checkpoint.code_log == resumed.get_code_log()
    assert second.context_summary == second.format_for_injection()

    resumed_again = REPLEnvironment(context)
    restored_again = _restore(resumed_again, store, original)
    _execute(resumed_again, old_grep, new, "grep('brand new needle')")
    _save(resumed_again, restored_again)

    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    preambles = [row for row in rows if row["event_type"] == "resume_preamble"]
    measurements = [row for row in rows if row["event_type"] == "post_resume_attribution"]
    assert len(preambles) == len(measurements) == 2
    for row, ctx, calls, chars in zip(
        measurements, (first, second), (3, 1), (len(combined) + len(inspect), len(new)), strict=True
    ):
        prose = len(ctx.context_summary)
        code = len(
            render_code_log_preamble(
                ctx.checkpoint.code_log, code_log_metrics=ctx.checkpoint.code_log_metrics
            )
        )
        assert row["checkpoint_id"] == ctx.checkpoint.id
        assert _metrics(row) == (prose, code, calls, chars, prose + chars - code)


def test_disabled_and_fresh_requests_emit_no_measurement(session):
    store, original, log_path = session
    set_features(Features(dc1_resume_preamble_telemetry=True))
    assert _restore(REPLEnvironment(""), store, original)[-1] is None
    assert not log_path.exists()

    initial = REPLEnvironment("hidden needle")
    _execute(initial, "grep('hidden needle')")
    SessionPersister(store, original.id).save_checkpoint(initial, trigger="explicit")
    set_features(Features(dc1_resume_preamble_telemetry=False))

    resumed = REPLEnvironment("hidden needle")
    restored = _restore(resumed, store, original)
    assert restored[-1] is None
    _execute(resumed, "grep('hidden needle')")
    _save(resumed, restored)
    assert not log_path.exists()
    assert store.get_latest_checkpoint(original.id).code_log == resumed.get_code_log()


def test_legacy_checkpoint_cannot_supply_repeat_evidence(session):
    store, original, log_path = session
    initial = REPLEnvironment("needle")
    _execute(initial, "grep('needle')")
    SessionPersister(store, original.id).save_checkpoint(initial, trigger="explicit")
    payload = store.get_latest_checkpoint(original.id).to_dict()
    del payload["code_log"]
    del payload["code_log_metrics"]
    legacy = Checkpoint.from_dict(payload)
    assert legacy.code_log == []
    set_features(Features(dc1_resume_preamble_telemetry=True))

    resumed = REPLEnvironment("needle")
    restored = _restore(
        resumed,
        SimpleNamespace(get_latest_checkpoint=lambda _: legacy, get_session=store.get_session),
        original,
    )
    _execute(resumed, "grep('needle')")
    with_legacy = restored[-1].record(resumed, "legacy")
    assert with_legacy == (
        with_legacy.prose_preamble_chars,
        0,
        0,
        0,
        with_legacy.prose_preamble_chars,
    )
    assert log_path.exists()


def test_bounded_log_wrap_and_attribution_detail_limit(session, monkeypatch):
    store, original, log_path = session
    monkeypatch.setattr(REPLEnvironment, "CODE_LOG_MAX_STEPS", 60)
    set_features(Features(dc1_resume_preamble_telemetry=True))
    cell = "grep('needle')"
    initial = REPLEnvironment("needle")
    _execute(initial, *([cell] * 60))
    SessionPersister(store, original.id).save_checkpoint(initial, trigger="explicit")

    resumed = REPLEnvironment("needle")
    restored = _restore(resumed, store, original)
    _execute(resumed, *([cell] * 55))
    _save(resumed, restored)
    row = json.loads(log_path.read_text())
    assert row["post_steps_count"] == 55
    assert len(row["attributions"]) == 50
    assert row["rederivation_calls"] == 55
    assert row["rederivation_chars"] == 55 * len(cell)
