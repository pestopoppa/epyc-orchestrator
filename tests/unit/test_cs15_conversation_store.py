"""Unit tests for CS-15: session-keyed conversation store, retention, summary-refresh,
voice x_session_id wiring, and opt-in /v1 x_session_id persistence.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from src.api import app as full_app
from src.api.dependencies import dep_app_state, dep_session_store
from src.api.routes.sessions import router as sessions_router
from src.api.routes.voice import router as voice_router
from src.api.state import get_state, reset_state
from src.features import reset_features
from src.session import (
    ConversationRetentionReport,
    ConversationSemanticState,
    Finding,
    FindingSource,
    Session,
    SessionMessage,
    SQLiteSessionStore,
)
from src.session.lease import StaleFencingToken


@pytest.fixture
def store(tmp_path):
    s = SQLiteSessionStore(
        db_path=tmp_path / "sessions.db",
        embeddings_path=tmp_path / "embeddings.npy",
    )
    yield s
    s.close()


# =============================================================================
# 1. Schema migration (fresh + pre-existing DBs, single canonical table)
# =============================================================================


def test_fresh_db_has_single_canonical_message_table_and_indexes(store, tmp_path):
    with sqlite3.connect(tmp_path / "sessions.db") as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(session_messages)").fetchall()
        }
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }

    assert "session_messages" in tables
    assert "session_conversation_summaries" in tables
    # One canonical conversation table, not two competing tables.
    assert "conversation_turns" not in tables
    assert {
        "id",
        "session_id",
        "turn_id",
        "role",
        "text",
        "spoken_text",
        "display_json",
        "metadata_json",
        "created_at",
        "updated_at",
    }.issubset(cols)
    assert "idx_session_messages_session_created" in indexes
    assert "idx_session_messages_session_turn" in indexes


def test_migration_on_legacy_db_preserves_existing_sessions_and_findings(tmp_path):
    db_path = tmp_path / "legacy.db"
    emb_path = tmp_path / "legacy.npy"
    first_store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
    session = Session.create(name="legacy-session", project="core")
    first_store.create_session(session)
    finding = Finding(
        id="find-1",
        session_id=session.id,
        content="keep this finding",
        source=FindingSource.USER_MARKED,
        created_at=datetime.now(timezone.utc),
    )
    first_store.add_finding(finding)
    first_store.close()

    # Simulate pre-CS-15 DB: drop session_messages & session_conversation_summaries
    # and recreate an older session_messages without metadata_json.
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE session_messages")
        conn.execute("DROP TABLE session_conversation_summaries")
        conn.execute(
            """
            CREATE TABLE session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                turn_id TEXT NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                spoken_text TEXT,
                display_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        ts = datetime(2026, 10, 7, 1, 0, tzinfo=timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO session_messages (
                session_id, turn_id, role, text, spoken_text, display_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (session.id, "legacy-turn", "user", "old turn", None, None, ts, ts),
        )
        conn.commit()

    migrated = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
    try:
        assert migrated.get_session(session.id) is not None
        assert [f.content for f in migrated.get_findings(session.id)] == ["keep this finding"]
        # Pre-existing row survives migration with metadata=None.
        before = migrated.get_conversation_turns(session.id)
        assert len(before) == 1
        assert before[0].turn_id == "legacy-turn"
        assert before[0].metadata is None

        # New row stores metadata cleanly on migrated table.
        added = migrated.append_conversation_turn(
            session.id,
            "assistant",
            "new turn",
            turn_id="migrated-turn",
            spoken_text="new spoken",
            display={"code": "echo ok"},
            metadata={"route": "/v1/voice/turn"},
        )
        assert added.metadata == {"route": "/v1/voice/turn"}
        after = migrated.get_conversation_turns(session.id)
        assert [m.turn_id for m in after] == ["legacy-turn", "migrated-turn"]
        assert after[1].metadata == {"route": "/v1/voice/turn"}
    finally:
        migrated.close()


# =============================================================================
# 2. Multi-turn persistence, pagination & concurrent session isolation
# =============================================================================


def test_conversation_turns_crud_pagination_and_auto_create(store):
    t0 = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=10)
    t2 = t0 + timedelta(seconds=20)
    t3 = t0 + timedelta(seconds=30)

    u1 = store.append_conversation_turn(
        "sess-alpha",
        "user",
        "Compute 6 * 7",
        turn_id="turn-1",
        created_at=t0,
        auto_create_session=True,
    )
    a1 = store.append_conversation_turn(
        "sess-alpha",
        "assistant",
        "The answer is 42.",
        turn_id="turn-1",
        spoken_text="Forty-two.",
        display={"value": 42},
        metadata={"route": "voice"},
        created_at=t1,
    )
    u2 = store.append_conversation_turn(
        "sess-alpha",
        "user",
        "Now add 1",
        turn_id="turn-2",
        created_at=t2,
    )
    a2 = store.append_conversation_turn(
        "sess-alpha",
        "assistant",
        "43.",
        turn_id="turn-2",
        spoken_text="Forty-three.",
        created_at=t3,
    )

    assert isinstance(u1, SessionMessage)
    assert store.get_session("sess-alpha") is not None
    all_turns = store.get_conversation_turns("sess-alpha")
    assert [m.id for m in all_turns] == [u1.id, a1.id, u2.id, a2.id]
    assert a1.to_dict()["display"] == {"value": 42}
    assert a1.to_dict()["metadata"] == {"route": "voice"}

    # after_turn_id skips every row belonging to turn-1 and returns turn-2 in order.
    after_t1 = store.get_conversation_turns("sess-alpha", after_turn_id="turn-1")
    assert [m.id for m in after_t1] == [u2.id, a2.id]
    # Limit with after_turn_id returns forward-paginated slice.
    assert [
        m.id for m in store.get_conversation_turns("sess-alpha", after_turn_id="turn-1", limit=1)
    ] == [u2.id]
    # Unknown after_turn_id fails closed to empty list.
    assert store.get_conversation_turns("sess-alpha", after_turn_id="no-such-turn") == []
    # after_message_id cursor.
    assert [m.id for m in store.get_conversation_turns("sess-alpha", after_message_id=u2.id)] == [
        a2.id
    ]
    # Auto-generated turn_id when omitted.
    auto_row = store.append_conversation_turn("sess-alpha", "user", "auto id")
    assert isinstance(auto_row.turn_id, str) and len(auto_row.turn_id) == 32


def test_concurrent_sessions_are_isolated(store):
    session_ids = [f"concurrent-sess-{idx}" for idx in range(4)]
    for sid in session_ids:
        store.ensure_session(sid)

    def write_worker(sid: str) -> None:
        base = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
        for step in range(10):
            store.append_conversation_turn(
                sid,
                "user" if step % 2 == 0 else "assistant",
                f"{sid}:msg-{step}",
                turn_id=f"{sid}-t{step // 2}",
                created_at=base + timedelta(seconds=step),
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write_worker, session_ids))

    for sid in session_ids:
        rows = store.get_conversation_turns(sid, limit=50)
        assert len(rows) == 10
        assert all(row.session_id == sid for row in rows)
        assert [row.text for row in rows] == [f"{sid}:msg-{step}" for step in range(10)]


# =============================================================================
# 3. Retention policy (count cap, age TTL, combined, lease-aware global sweep)
# =============================================================================


def test_retention_count_cap_prunes_oldest_deterministically(store):
    store.ensure_session("ret-count")
    base = datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)
    for i in range(6):
        store.append_conversation_turn(
            "ret-count",
            "user",
            f"turn-{i}",
            turn_id=f"t-{i}",
            created_at=base + timedelta(minutes=i),
        )

    report = store.enforce_conversation_retention("ret-count", max_turns_per_session=3)
    assert isinstance(report, ConversationRetentionReport)
    assert report.pruned_expired == 0
    assert report.pruned_excess == 3
    assert report.pruned_total == 3
    assert report.sessions_affected == 1
    assert report.remaining_turns == 3
    assert [m.text for m in store.get_conversation_turns("ret-count")] == [
        "turn-3",
        "turn-4",
        "turn-5",
    ]


def test_retention_age_ttl_and_combined_policy(store):
    store.ensure_session("ret-age")
    now = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    ages_days = [15.0, 10.0, 4.0, 3.0, 2.0, 1.0, 0.1]
    for idx, age in enumerate(ages_days):
        store.append_conversation_turn(
            "ret-age",
            "user",
            f"msg-{idx}",
            turn_id=f"t-{idx}",
            created_at=now - timedelta(days=age),
        )

    # 7-day TTL drops ages 15 and 10 (2 expired); max_turns=3 then drops ages 4 and 3 (2 excess).
    report = store.enforce_conversation_retention(
        "ret-age",
        max_turns_per_session=3,
        max_age_days=7.0,
        now=now,
    )
    assert report.pruned_expired == 2
    assert report.pruned_excess == 2
    assert report.pruned_total == 4
    assert report.remaining_turns == 3
    assert [m.text for m in store.get_conversation_turns("ret-age")] == [
        "msg-4",
        "msg-5",
        "msg-6",
    ]


def test_retention_global_sweep_respects_active_leases(store):
    store.ensure_session("s-open")
    store.ensure_session("s-leased")
    base = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)
    for sid in ("s-open", "s-leased"):
        for i in range(5):
            store.append_conversation_turn(
                sid, "user", f"{sid}-{i}", turn_id=f"t-{i}", created_at=base + timedelta(seconds=i)
            )

    lease = store.leases.try_acquire("s-leased", ttl_s=3600)
    assert lease is not None
    try:
        # Unfenced single-session retention on leased session must refuse.
        with pytest.raises(StaleFencingToken):
            store.enforce_conversation_retention("s-leased", max_turns_per_session=2)

        # Global sweep skips leased session instead of bypassing its fence.
        report = store.enforce_conversation_retention(max_turns_per_session=2)
        assert report.skipped_leased_sessions == 1
        assert report.sessions_affected == 1
        assert report.pruned_excess == 3
        assert len(store.get_conversation_turns("s-open")) == 2
        assert len(store.get_conversation_turns("s-leased")) == 5

        # Fenced single-session retention succeeds with valid token.
        fenced = store.enforce_conversation_retention(
            "s-leased", max_turns_per_session=2, fencing_token=lease.fencing_token
        )
        assert fenced.pruned_excess == 3
        assert len(store.get_conversation_turns("s-leased")) == 2
    finally:
        store.leases.release(lease)


def test_store_configured_retention_applies_on_append(tmp_path):
    bounded = SQLiteSessionStore(
        db_path=tmp_path / "bounded.db",
        embeddings_path=tmp_path / "bounded.npy",
        conversation_retention_max_turns=3,
    )
    try:
        bounded.ensure_session("auto-ret")
        base = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        for i in range(6):
            bounded.append_conversation_turn(
                "auto-ret",
                "user",
                f"item-{i}",
                turn_id=f"t-{i}",
                created_at=base + timedelta(seconds=i),
            )
        kept = bounded.get_conversation_turns("auto-ret")
        assert [m.text for m in kept] == ["item-3", "item-4", "item-5"]
    finally:
        bounded.close()


# =============================================================================
# 4. Deterministic summary-refresh (CS-15 / CS-25)
# =============================================================================


def test_refresh_conversation_summary_deterministic_and_compact(store):
    store.ensure_session("cs25-trim")
    base = datetime(2026, 11, 30, 14, 0, tzinfo=timezone.utc)
    for idx in range(10):
        store.append_conversation_turn(
            "cs25-trim",
            "user" if idx % 2 == 0 else "assistant",
            f"Detailed conversation payload number {idx} about EPYC memory bandwidth and latency.",
            turn_id=f"turn-{idx // 2}",
            display={"metric": idx} if idx % 2 == 1 else None,
            created_at=base + timedelta(seconds=idx),
        )

    state_1 = store.refresh_conversation_summary(
        "cs25-trim", max_chars=240, keep_recent_turns=4
    )
    state_2 = store.refresh_conversation_summary(
        "cs25-trim", max_chars=240, keep_recent_turns=4
    )

    assert isinstance(state_1, ConversationSemanticState)
    assert state_1.session_id == "cs25-trim"
    assert state_1.turn_count == 10
    assert state_1.retained_turn_ids == [f"turn-{k}" for k in range(5)]
    assert len(state_1.recent_turns) == 4
    assert [m.text for m in state_1.recent_turns] == [
        f"Detailed conversation payload number {i} about EPYC memory bandwidth and latency."
        for i in range(6, 10)
    ]
    assert state_1.last_turn_id == "turn-4"
    assert state_1.compact_summary
    assert len(state_1.compact_summary) <= 240
    # Strict determinism across repeated refreshes.
    assert state_2.compact_summary == state_1.compact_summary
    assert state_2.retained_turn_ids == state_1.retained_turn_ids
    assert state_2.through_message_id == state_1.through_message_id
    assert state_2.last_turn_id == state_1.last_turn_id

    # Frontier persisted to session_conversation_summaries equals last older turn id
    # so voice/v1 history tail (id > through_message_id) matches recent_turns cleanly.
    persisted = store.get_conversation_summary("cs25-trim")
    assert persisted is not None
    assert persisted.summary == state_1.compact_summary
    all_rows = store.get_conversation_turns("cs25-trim")
    tail_after_frontier = [m for m in all_rows if m.id > persisted.through_message_id]
    assert [m.id for m in tail_after_frontier] == [m.id for m in state_1.recent_turns]


def test_refresh_conversation_summary_retains_prior_state_after_retention_pruning(store):
    store.ensure_session("cs25-pruned")
    base = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    for idx in range(8):
        store.append_conversation_turn(
            "cs25-pruned",
            "user",
            f"topic-marker-{idx}",
            turn_id=f"t-{idx}",
            created_at=base + timedelta(minutes=idx),
        )

    first = store.refresh_conversation_summary(
        "cs25-pruned", max_chars=220, keep_recent_turns=2
    )
    assert "topic-marker-0" in first.compact_summary

    # Prune oldest 4 rows (t-0..t-3); t-4..t-7 remain.
    pruned = store.enforce_conversation_retention("cs25-pruned", max_turns_per_session=4)
    assert pruned.pruned_excess == 4

    after_prune_1 = store.refresh_conversation_summary(
        "cs25-pruned", max_chars=260, keep_recent_turns=2
    )
    after_prune_2 = store.refresh_conversation_summary(
        "cs25-pruned", max_chars=260, keep_recent_turns=2
    )
    assert after_prune_1.compact_summary.startswith("Prior: ")
    assert "Prior: Prior:" not in after_prune_1.compact_summary
    assert len(after_prune_1.compact_summary) <= 260
    assert after_prune_1.compact_summary == after_prune_2.compact_summary


def test_refresh_conversation_summary_empty_session(store):
    store.ensure_session("cs25-empty")
    state = store.refresh_conversation_summary("cs25-empty", max_chars=200, keep_recent_turns=2)
    assert isinstance(state, ConversationSemanticState)
    assert state.turn_count == 0
    assert state.retained_turn_ids == []
    assert state.recent_turns == []
    assert state.last_turn_id is None
    assert state.compact_summary == ""


# =============================================================================
# 5. Voice route x_session_id + summary-refresh + sessions endpoints
# =============================================================================


class _CapturingVoicePrimitives:
    prompts: list[str] = []
    replies: list[str] = []

    def __init__(self, **kwargs):
        pass

    @contextmanager
    def request_context(self, **kwargs):
        yield

    def llm_call(self, prompt, *, role, n_tokens, skip_suffix, on_chunk, enable_thinking):
        type(self).prompts.append(prompt)
        reply = type(self).replies.pop(0) if type(self).replies else "Acknowledged."
        on_chunk(reply)
        return reply


def _make_voice_and_sessions_client(monkeypatch, real_store: SQLiteSessionStore):
    from src import config, llm_primitives
    import src.features as feature_module

    _CapturingVoicePrimitives.prompts = []
    _CapturingVoicePrimitives.replies = []
    monkeypatch.setattr(
        "src.chat_completions_roles.chat_completions_roles", lambda: {"frontdoor"}
    )
    monkeypatch.setattr(
        config,
        "get_config",
        lambda: SimpleNamespace(server_urls=SimpleNamespace(as_dict=lambda: {})),
    )
    monkeypatch.setattr(llm_primitives, "LLMPrimitives", _CapturingVoicePrimitives)
    monkeypatch.setattr(
        feature_module, "features", lambda: SimpleNamespace(voice_turn=True)
    )
    app = FastAPI()
    app.include_router(voice_router, prefix="/v1")
    app.include_router(sessions_router)
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=object(), health_tracker=object(), admission=None
    )
    app.dependency_overrides[dep_session_store] = lambda: real_store
    return TestClient(app)


def test_voice_route_honors_x_session_id_and_summary_refresh_end_to_end(monkeypatch, store):
    store.ensure_session("voice-sess-1")
    client = _make_voice_and_sessions_client(monkeypatch, store)
    _CapturingVoicePrimitives.replies = [
        "Got it, metric units.",
        "Your temperature is 21 degrees Celsius.",
        "Still using metric units.",
    ]

    # Turn 1: header-only X-Session-Id (no session_id in body)
    r1 = client.post(
        "/v1/voice/turn",
        headers={"X-Session-Id": "voice-sess-1"},
        json={"user_request": "Always answer in metric units."},
    )
    assert r1.status_code == 200
    assert "event: done\n" in r1.text

    # Turn 2: body x_session_id only (no session_id in body)
    r2 = client.post(
        "/v1/voice/turn",
        json={
            "x_session_id": "voice-sess-1",
            "user_request": "What is the room temperature?",
        },
    )
    assert r2.status_code == 200
    assert "Always answer in metric units." in _CapturingVoicePrimitives.prompts[1]
    assert "Got it, metric units." in _CapturingVoicePrimitives.prompts[1]

    # Mismatch between body x_session_id and header X-Session-Id -> 400
    r_bad = client.post(
        "/v1/voice/turn",
        headers={"X-Session-Id": "other-session"},
        json={"x_session_id": "voice-sess-1", "user_request": "Hi"},
    )
    assert r_bad.status_code == 400

    # Missing all session identifiers -> 422
    r_missing = client.post("/v1/voice/turn", json={"user_request": "Hi"})
    assert r_missing.status_code == 422

    # Summary-refresh via voice route (keep last 2 messages verbatim, summarize earlier 2).
    r_ref = client.post(
        "/v1/voice/summary-refresh",
        headers={"X-Session-Id": "voice-sess-1"},
        json={"max_chars": 240, "keep_recent_turns": 2},
    )
    assert r_ref.status_code == 200
    ref_payload = r_ref.json()
    assert ref_payload["session_id"] == "voice-sess-1"
    assert ref_payload["turn_count"] == 4
    assert len(ref_payload["recent_turns"]) == 2
    assert len(ref_payload["compact_summary"]) <= 240
    assert "metric" in ref_payload["compact_summary"]

    # Turn 3 prompt receives the persisted compact summary + recent tail.
    r3 = client.post(
        "/v1/voice/turn",
        headers={"X-Session-Id": "voice-sess-1"},
        json={"user_request": "Confirm units."},
    )
    assert r3.status_code == 200
    assert "Conversation summary:" in _CapturingVoicePrimitives.prompts[2]
    assert "What is the room temperature?" in _CapturingVoicePrimitives.prompts[2]

    # Sessions HTTP endpoints expose turns and summary refresh cleanly.
    r_msgs = client.get("/sessions/voice-sess-1/messages", params={"limit": 10})
    assert r_msgs.status_code == 200
    assert r_msgs.json()["count"] == 6

    r_sess_ref = client.post(
        "/sessions/voice-sess-1/summary/refresh",
        params={"max_chars": 180, "keep_recent_turns": 2},
    )
    assert r_sess_ref.status_code == 200
    assert len(r_sess_ref.json()["compact_summary"]) <= 180


# =============================================================================
# 6. /v1/chat/completions opt-in x_session_id persistence & flag-OFF parity
# =============================================================================


@pytest.fixture
def v1_client(monkeypatch, store):
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    monkeypatch.delenv("ORCHESTRATOR_V1_SESSION_STORE", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_V1_SESSION_MAX_TURNS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_V1_SESSION_MAX_AGE_DAYS", raising=False)
    reset_features()
    reset_state()
    get_state()
    full_app.dependency_overrides[dep_session_store] = lambda: store
    try:
        with TestClient(full_app, raise_server_exceptions=False) as client:
            state = get_state()
            state.registry = MagicMock()
            state.session_store = store
            yield client, store
    finally:
        full_app.dependency_overrides.pop(dep_session_store, None)
        reset_features()
        reset_state()


def _install_v1_primitives(monkeypatch, replies: list[str], *, fail: bool = False):
    recorded_prompts: list[str] = []
    primitives = MagicMock()
    primitives.total_tokens_generated = 11

    @contextmanager
    def _req_ctx(**_kwargs):
        yield

    primitives.request_context.side_effect = _req_ctx

    def _llm_call(prompt, *args, **kwargs):
        recorded_prompts.append(prompt)
        if fail:
            raise RuntimeError("synthetic v1 backend failure")
        answer = replies.pop(0) if replies else "ok"
        on_chunk = kwargs.get("on_chunk")
        if callable(on_chunk):
            on_chunk(answer)
        return answer

    primitives.llm_call.side_effect = _llm_call
    import src.llm_primitives as llm_primitives_module

    monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_kw: primitives)
    return primitives, recorded_prompts


def test_v1_flag_off_writes_zero_rows_even_with_x_session_id(monkeypatch, v1_client):
    client, real_store = v1_client
    _install_v1_primitives(monkeypatch, ["first reply"])

    resp = client.post(
        "/v1/chat/completions",
        headers={"X-Session-Id": "v1-off-sess"},
        json={
            "model": "frontdoor",
            "x_disable_repl": True,
            "x_session_id": "v1-off-sess",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "first reply"
    # Flag OFF -> zero session creation and zero writes.
    assert real_store.get_session("v1-off-sess") is None
    assert real_store.get_conversation_turns("v1-off-sess") == []


def test_v1_flag_on_persists_and_recalls_multi_turn_nonstream(monkeypatch, v1_client):
    client, real_store = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_SESSION_STORE", "1")
    _, prompts = _install_v1_primitives(monkeypatch, ["Saved: blue.", "Your color is blue."])

    # Turn 1 with body x_session_id
    r1 = client.post(
        "/v1/chat/completions",
        json={
            "model": "frontdoor",
            "x_disable_repl": True,
            "x_session_id": "v1-on-sess",
            "messages": [{"role": "user", "content": "My favorite color is blue."}],
        },
    )
    assert r1.status_code == 200
    chat_id_1 = r1.json()["id"]
    turns_after_1 = real_store.get_conversation_turns("v1-on-sess")
    assert [(m.role, m.text, m.turn_id) for m in turns_after_1] == [
        ("user", "My favorite color is blue.", chat_id_1),
        ("assistant", "Saved: blue.", chat_id_1),
    ]

    # Turn 2 with header-only X-Session-Id and single follow-up message recalls Turn 1.
    r2 = client.post(
        "/v1/chat/completions",
        headers={"X-Session-Id": "v1-on-sess"},
        json={
            "model": "frontdoor",
            "x_disable_repl": True,
            "messages": [{"role": "user", "content": "What is my favorite color?"}],
        },
    )
    assert r2.status_code == 200
    assert "My favorite color is blue." in prompts[1]
    assert "Saved: blue." in prompts[1]
    assert len(real_store.get_conversation_turns("v1-on-sess")) == 4

    # Body vs header mismatch -> 400 with zero additional writes.
    r_mismatch = client.post(
        "/v1/chat/completions",
        headers={"X-Session-Id": "other-id"},
        json={
            "model": "frontdoor",
            "x_disable_repl": True,
            "x_session_id": "v1-on-sess",
            "messages": [{"role": "user", "content": "mismatch"}],
        },
    )
    assert r_mismatch.status_code == 400
    assert len(real_store.get_conversation_turns("v1-on-sess")) == 4

    # Invalid header -> 422 with zero additional writes.
    r_invalid = client.post(
        "/v1/chat/completions",
        headers={"X-Session-Id": "   bad id with spaces   "},
        json={
            "model": "frontdoor",
            "x_disable_repl": True,
            "messages": [{"role": "user", "content": "bad header"}],
        },
    )
    assert r_invalid.status_code == 422
    assert len(real_store.get_conversation_turns("v1-on-sess")) == 4


def test_v1_flag_on_streaming_persists_completed_and_skips_failed_assistant(
    monkeypatch, v1_client
):
    client, real_store = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_SESSION_STORE", "1")
    _install_v1_primitives(monkeypatch, ["Streamed answer."])

    r_ok = client.post(
        "/v1/chat/completions",
        json={
            "model": "frontdoor",
            "x_disable_repl": True,
            "stream": True,
            "x_session_id": "v1-stream-sess",
            "messages": [{"role": "user", "content": "Stream hello"}],
        },
    )
    assert r_ok.status_code == 200
    assert "Streamed answer." in r_ok.text
    assert "data: [DONE]" in r_ok.text
    rows = real_store.get_conversation_turns("v1-stream-sess")
    assert [(m.role, m.text) for m in rows] == [
        ("user", "Stream hello"),
        ("assistant", "Streamed answer."),
    ]

    # Backend failure on stream -> lease released, no partial assistant turn persisted.
    _install_v1_primitives(monkeypatch, [], fail=True)
    r_fail = client.post(
        "/v1/chat/completions",
        json={
            "model": "frontdoor",
            "x_disable_repl": True,
            "stream": True,
            "x_session_id": "v1-stream-sess",
            "messages": [{"role": "user", "content": "Trigger failure"}],
        },
    )
    assert r_fail.status_code == 200
    assert "backend_error" in r_fail.text
    rows_after_fail = real_store.get_conversation_turns("v1-stream-sess")
    assert [(m.role, m.text) for m in rows_after_fail] == [
        ("user", "Stream hello"),
        ("assistant", "Streamed answer."),
        ("user", "Trigger failure"),
    ]
    # Lease must be released so next turn acquires cleanly.
    lease = real_store.leases.try_acquire("v1-stream-sess", ttl_s=60)
    assert lease is not None
    real_store.leases.release(lease)


def test_v1_flag_on_retention_env_cap_and_no_duplicate_when_client_sends_history(
    monkeypatch, v1_client
):
    client, real_store = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_SESSION_STORE", "1")
    monkeypatch.setenv("ORCHESTRATOR_V1_SESSION_MAX_TURNS", "4")
    _, prompts = _install_v1_primitives(monkeypatch, ["r1", "r2", "r3"])

    for idx in range(2):
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "frontdoor",
                "x_disable_repl": True,
                "x_session_id": "v1-cap-sess",
                "messages": [{"role": "user", "content": f"q-{idx}"}],
            },
        )
        assert r.status_code == 200

    # Turn 3 sends full explicit history -> must not duplicate recalled history.
    r3 = client.post(
        "/v1/chat/completions",
        json={
            "model": "frontdoor",
            "x_disable_repl": True,
            "x_session_id": "v1-cap-sess",
            "messages": [
                {"role": "user", "content": "q-1"},
                {"role": "assistant", "content": "r2"},
                {"role": "user", "content": "q-2"},
            ],
        },
    )
    assert r3.status_code == 200
    assert prompts[2].count("User: q-1") == 1
    # Retention cap = 4 rows keeps newest 4 messages (q-1, r2, q-2, r3).
    kept = real_store.get_conversation_turns("v1-cap-sess")
    assert [(m.role, m.text) for m in kept] == [
        ("user", "q-1"),
        ("assistant", "r2"),
        ("user", "q-2"),
        ("assistant", "r3"),
    ]
