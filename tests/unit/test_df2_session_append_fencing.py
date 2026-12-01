"""D-f2: lease fencing and delete-race audit tests for add_finding / add_tag / add_document.

Verifies:
1. Unleased sessions preserve backwards-compatible unfenced append behavior.
2. Active session leases refuse unfenced, wrong-token, released, and expired
   writes to add_finding, add_tag, and add_document with StaleFencingToken
   (including duplicate tag writes under a stale token).
3. Missing or deleted sessions are rejected atomically inside BEGIN IMMEDIATE
   with ValueError and leave zero orphaned child rows.
4. delete_session cleans up findings, session_documents, session_tags, and
   checkpoints explicitly even without PRAGMA foreign_keys=ON.
5. Multi-process (fork) concurrency races:
   - concurrent delete_session vs add_finding / add_tag / add_document never
     leaves orphaned rows regardless of serialization order.
   - delayed stale lease holder waking after expiry + reclamation is fenced
     off across all three append APIs.
   - concurrent duplicate add_tag calls under a valid lease serialize cleanly
     (exactly one True, rest False).
6. FastAPI /sessions/{id}/findings and /sessions/{id}/tags/{tag} map lease
   conflicts to HTTP 409 and concurrent deletion to HTTP 404.
7. SessionPersister and DocumentCache forward optional fencing_token cleanly.
"""

from __future__ import annotations

import multiprocessing as mp
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import dep_session_store
from src.api.routes.sessions import router
from src.session import (
    Checkpoint,
    DocumentCache,
    Finding,
    FindingSource,
    Session,
    SessionDocument,
    SessionPersister,
    SQLiteSessionStore,
)
from src.session.lease import StaleFencingToken

_CTX = mp.get_context("fork")


@pytest.fixture
def store_and_session(tmp_path: Path):
    db_path = tmp_path / "sessions.db"
    emb_path = tmp_path / "emb.npy"
    store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
    session = Session.create(name="df2-fencing", working_directory=str(tmp_path))
    store.create_session(session)
    yield store, session.id, db_path, emb_path
    store.close()


def _finding(session_id: str, fid: str | None = None, content: str = "key finding") -> Finding:
    return Finding(
        id=fid or str(uuid.uuid4()),
        session_id=session_id,
        content=content,
        source=FindingSource.USER_MARKED,
        created_at=datetime.now(timezone.utc),
        confidence=1.0,
        confirmed=True,
        tags=["df2"],
    )


def _document(session_id: str, did: str | None = None, path: str = "/tmp/doc.pdf") -> SessionDocument:
    return SessionDocument(
        id=did or str(uuid.uuid4()),
        session_id=session_id,
        file_path=path,
        file_hash="sha256:abc123",
        processed_at=datetime.now(timezone.utc),
        total_pages=3,
        cache_path="sessions/doc.db",
    )


def _checkpoint(session_id: str) -> Checkpoint:
    return Checkpoint(
        id=str(uuid.uuid4()),
        session_id=session_id,
        created_at=datetime.now(timezone.utc),
        context_hash="sha256:cp",
        artifacts={},
        execution_count=1,
        exploration_calls=1,
        message_count=1,
        trigger="test",
    )


def _table_count(db_path: Path, table: str, session_id: str) -> int:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE session_id = ?", (session_id,)
        ).fetchone()
        return int(row[0])


# ── fork child helpers ───────────────────────────────────────────────────────


def _race_delete_worker(db_path: Path, emb_path: Path, session_id: str, barrier, out) -> None:
    store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
    try:
        barrier.wait(30)
        deleted = store.delete_session(session_id)
        out.put(("delete", deleted))
    except Exception as exc:  # pragma: no cover - surfaced to parent
        out.put(("delete_err", repr(exc)))
    finally:
        store.close()


def _race_append_worker(
    db_path: Path, emb_path: Path, session_id: str, worker_idx: int, barrier, out
) -> None:
    store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
    try:
        barrier.wait(30)
        outcomes = {}
        for kind, fn in (
            ("finding", lambda: store.add_finding(_finding(session_id))),
            ("document", lambda: store.add_document(_document(session_id))),
            ("tag", lambda: store.add_tag(session_id, f"tag-{worker_idx}")),
        ):
            try:
                fn()
                outcomes[kind] = "landed"
            except ValueError:
                outcomes[kind] = "missing_session"
        out.put(("append", worker_idx, outcomes))
    except Exception as exc:  # pragma: no cover - surfaced to parent
        out.put(("append_err", worker_idx, repr(exc)))
    finally:
        store.close()


def _stale_append_worker(
    db_path: Path, emb_path: Path, session_id: str, ready, go, out
) -> None:
    store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
    try:
        lease = store.leases.try_acquire(session_id, ttl_s=0.25)
        out.put(("token", lease.fencing_token))
        ready.set()
        go.wait(30)
        results = {}
        for kind, fn in (
            ("finding", lambda: store.add_finding(_finding(session_id), fencing_token=lease.fencing_token)),
            ("document", lambda: store.add_document(_document(session_id), fencing_token=lease.fencing_token)),
            ("tag", lambda: store.add_tag(session_id, "stale-tag", fencing_token=lease.fencing_token)),
        ):
            try:
                fn()
                results[kind] = "landed"
            except StaleFencingToken:
                results[kind] = "refused"
        out.put(("results", results))
    finally:
        store.close()


def _duplicate_tag_worker(
    db_path: Path, emb_path: Path, session_id: str, token: int, barrier, out
) -> None:
    store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
    try:
        barrier.wait(30)
        added = store.add_tag(session_id, "shared-tag", fencing_token=token)
        out.put(("ok", added))
    except Exception as exc:  # pragma: no cover - surfaced to parent
        out.put(("err", repr(exc)))
    finally:
        store.close()


# ── unit contract tests ──────────────────────────────────────────────────────


def test_unleased_appends_remain_backwards_compatible(store_and_session):
    store, sid, _, _ = store_and_session
    f = store.add_finding(_finding(sid))
    d = store.add_document(_document(sid))
    assert store.add_tag(sid, "alpha") is True
    assert store.add_tag(sid, "alpha") is False

    assert [x.id for x in store.get_findings(sid)] == [f.id]
    assert [x.id for x in store.get_documents(sid)] == [d.id]
    assert store.get_session(sid).tags == ["alpha"]


def test_active_lease_fences_finding_document_and_tag_writes(store_and_session):
    store, sid, db_path, _ = store_and_session
    lease = store.leases.try_acquire(sid, ttl_s=30.0)

    # First land one tag with the live token to prove duplicate-tag under a stale
    # or unfenced caller raises StaleFencingToken rather than returning False.
    assert store.add_tag(sid, "existing", fencing_token=lease.fencing_token) is True

    for bad_token in (None, lease.fencing_token + 1):
        with pytest.raises(StaleFencingToken):
            store.add_finding(_finding(sid), fencing_token=bad_token)
        with pytest.raises(StaleFencingToken):
            store.add_document(_document(sid), fencing_token=bad_token)
        with pytest.raises(StaleFencingToken):
            store.add_tag(sid, "new-tag", fencing_token=bad_token)
        with pytest.raises(StaleFencingToken):
            store.add_tag(sid, "existing", fencing_token=bad_token)

    assert _table_count(db_path, "findings", sid) == 0
    assert _table_count(db_path, "session_documents", sid) == 0
    assert _table_count(db_path, "session_tags", sid) == 1

    # Live fencing token succeeds across all three append APIs.
    store.add_finding(_finding(sid), fencing_token=lease.fencing_token)
    store.add_document(_document(sid), fencing_token=lease.fencing_token)
    assert store.add_tag(sid, "existing", fencing_token=lease.fencing_token) is False
    assert store.add_tag(sid, "second", fencing_token=lease.fencing_token) is True

    assert _table_count(db_path, "findings", sid) == 1
    assert _table_count(db_path, "session_documents", sid) == 1
    assert _table_count(db_path, "session_tags", sid) == 2

    # Released token cannot be reused.
    store.leases.release(lease)
    with pytest.raises(StaleFencingToken):
        store.add_finding(_finding(sid), fencing_token=lease.fencing_token)
    with pytest.raises(StaleFencingToken):
        store.add_document(_document(sid), fencing_token=lease.fencing_token)
    with pytest.raises(StaleFencingToken):
        store.add_tag(sid, "after-release", fencing_token=lease.fencing_token)

    # Unfenced caller works again once lease is released.
    store.add_tag(sid, "post-release-unfenced")
    assert _table_count(db_path, "session_tags", sid) == 3


def test_expired_lease_token_is_refused(store_and_session):
    store, sid, db_path, _ = store_and_session
    lease = store.leases.try_acquire(sid, ttl_s=0.15)
    time.sleep(0.22)

    with pytest.raises(StaleFencingToken):
        store.add_finding(_finding(sid), fencing_token=lease.fencing_token)
    with pytest.raises(StaleFencingToken):
        store.add_document(_document(sid), fencing_token=lease.fencing_token)
    with pytest.raises(StaleFencingToken):
        store.add_tag(sid, "expired", fencing_token=lease.fencing_token)

    assert _table_count(db_path, "findings", sid) == 0
    assert _table_count(db_path, "session_documents", sid) == 0
    assert _table_count(db_path, "session_tags", sid) == 0


def test_missing_or_deleted_session_refuses_appends_without_orphans(store_and_session):
    store, sid, db_path, _ = store_and_session
    ghost_id = "missing-session-id"

    for target_id in (ghost_id,):
        with pytest.raises(ValueError, match="does not exist"):
            store.add_finding(_finding(target_id))
        with pytest.raises(ValueError, match="does not exist"):
            store.add_document(_document(target_id))
        with pytest.raises(ValueError, match="does not exist"):
            store.add_tag(target_id, "orphan")
        assert _table_count(db_path, "findings", target_id) == 0
        assert _table_count(db_path, "session_documents", target_id) == 0
        assert _table_count(db_path, "session_tags", target_id) == 0

    # Populate child tables then delete session -> zero child orphans left behind.
    store.add_finding(_finding(sid))
    store.add_document(_document(sid))
    store.add_tag(sid, "will-delete")
    store.save_checkpoint(_checkpoint(sid))
    assert store.delete_session(sid) is True

    for table in ("findings", "session_documents", "session_tags", "checkpoints"):
        assert _table_count(db_path, table, sid) == 0

    with pytest.raises(ValueError, match="does not exist"):
        store.add_finding(_finding(sid))
    with pytest.raises(ValueError, match="does not exist"):
        store.add_document(_document(sid))
    with pytest.raises(ValueError, match="does not exist"):
        store.add_tag(sid, "after-delete")

    for table in ("findings", "session_documents", "session_tags"):
        assert _table_count(db_path, table, sid) == 0


# ── multi-process concurrency races ──────────────────────────────────────────


def test_multiprocess_delete_vs_appends_leaves_zero_orphans(tmp_path: Path):
    db_path = tmp_path / "race.db"
    emb_path = tmp_path / "race.npy"
    store = SQLiteSessionStore(db_path=db_path, embeddings_path=emb_path)
    try:
        for iteration in range(6):
            session = Session.create(name=f"race-{iteration}", working_directory=str(tmp_path))
            store.create_session(session)
            sid = session.id

            n_appenders = 4
            barrier = _CTX.Barrier(1 + n_appenders)
            out = _CTX.Queue()
            del_proc = _CTX.Process(
                target=_race_delete_worker,
                args=(db_path, tmp_path / f"emb_del_{iteration}.npy", sid, barrier, out),
            )
            app_procs = [
                _CTX.Process(
                    target=_race_append_worker,
                    args=(
                        db_path,
                        tmp_path / f"emb_app_{iteration}_{idx}.npy",
                        sid,
                        idx,
                        barrier,
                        out,
                    ),
                )
                for idx in range(n_appenders)
            ]
            del_proc.start()
            for p in app_procs:
                p.start()

            events = [out.get(timeout=30) for _ in range(1 + n_appenders)]
            del_proc.join(30)
            for p in app_procs:
                p.join(30)
                assert p.exitcode == 0
            assert del_proc.exitcode == 0

            assert ("delete", True) in events
            for ev in events:
                assert not str(ev[0]).endswith("_err"), events

            # Regardless of interleaving order, deleted session leaves 0 orphans.
            assert store.get_session(sid) is None
            for table in ("findings", "session_documents", "session_tags"):
                assert _table_count(db_path, table, sid) == 0
    finally:
        store.close()


def test_multiprocess_delayed_stale_writer_cannot_append_findings_docs_or_tags(
    store_and_session, tmp_path: Path
):
    store, sid, db_path, _ = store_and_session
    ready, go, out = _CTX.Event(), _CTX.Event(), _CTX.Queue()
    proc = _CTX.Process(
        target=_stale_append_worker,
        args=(db_path, tmp_path / "emb_stale.npy", sid, ready, go, out),
    )
    proc.start()
    assert ready.wait(30)
    kind, stale_token = out.get(timeout=30)
    assert kind == "token"

    time.sleep(0.32)
    fresh = store.leases.try_acquire(sid, ttl_s=30.0)
    assert fresh.fencing_token == stale_token + 1

    go.set()
    res_kind, results = out.get(timeout=30)
    proc.join(30)
    assert proc.exitcode == 0
    assert res_kind == "results"
    assert results == {"finding": "refused", "document": "refused", "tag": "refused"}

    assert _table_count(db_path, "findings", sid) == 0
    assert _table_count(db_path, "session_documents", sid) == 0
    assert _table_count(db_path, "session_tags", sid) == 0

    store.add_finding(_finding(sid), fencing_token=fresh.fencing_token)
    store.add_document(_document(sid), fencing_token=fresh.fencing_token)
    assert store.add_tag(sid, "fresh-tag", fencing_token=fresh.fencing_token) is True
    store.leases.release(fresh)


def test_multiprocess_concurrent_duplicate_add_tag_serializes_cleanly(
    store_and_session, tmp_path: Path
):
    store, sid, db_path, _ = store_and_session
    lease = store.leases.try_acquire(sid, ttl_s=30.0)
    workers = 6
    barrier = _CTX.Barrier(workers)
    out = _CTX.Queue()
    procs = [
        _CTX.Process(
            target=_duplicate_tag_worker,
            args=(db_path, tmp_path / f"emb_tag_{i}.npy", sid, lease.fencing_token, barrier, out),
        )
        for i in range(workers)
    ]
    for p in procs:
        p.start()
    results = [out.get(timeout=30) for _ in range(workers)]
    for p in procs:
        p.join(30)
        assert p.exitcode == 0

    assert all(r[0] == "ok" for r in results), results
    assert sum(1 for _, added in results if added) == 1
    assert _table_count(db_path, "session_tags", sid) == 1
    store.leases.release(lease)


# ── API & helper forwarding integration ──────────────────────────────────────


def test_sessions_api_finding_and_tag_map_lease_conflict_to_409_and_delete_to_404(
    store_and_session,
):
    store, sid, _, _ = store_and_session
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[dep_session_store] = lambda: store

    lease = store.leases.try_acquire(sid, ttl_s=30.0)
    with TestClient(app) as client:
        assert (
            client.post(f"/sessions/{sid}/findings", json={"content": "blocked", "tags": []}).status_code
            == 409
        )
        assert client.post(f"/sessions/{sid}/tags/blocked").status_code == 409

        store.leases.release(lease)
        assert (
            client.post(f"/sessions/{sid}/findings", json={"content": "allowed", "tags": []}).status_code
            == 200
        )
        assert client.post(f"/sessions/{sid}/tags/allowed").status_code == 200

        store.delete_session(sid)
        assert (
            client.post(f"/sessions/{sid}/findings", json={"content": "gone", "tags": []}).status_code
            == 404
        )
        assert client.post(f"/sessions/{sid}/tags/gone").status_code == 404


def test_persister_and_document_cache_forward_fencing_token(
    store_and_session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, sid, db_path, _ = store_and_session
    lease = store.leases.try_acquire(sid, ttl_s=30.0)

    class _FakeRepl:
        context = "ctx"
        timed_out = False

        def checkpoint(self):
            return {"artifacts": {}, "execution_count": 1, "exploration_calls": 0}

        def get_findings(self):
            return [
                {
                    "id": "f-sync-1",
                    "content": "synced finding",
                    "timestamp": time.time(),
                    "source": {},
                    "tags": ["sync"],
                }
            ]

        def clear_findings(self):
            self.cleared = True

    persister = SessionPersister(store, sid)
    with pytest.raises(StaleFencingToken):
        persister.save_checkpoint(_FakeRepl())

    cp = persister.save_checkpoint(_FakeRepl(), fencing_token=lease.fencing_token)
    assert cp.session_id == sid
    assert _table_count(db_path, "findings", sid) == 1

    import src.session.document_cache as dc_mod

    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(dc_mod, "SESSION_STATE_DIR", sessions_dir)

    src_file = tmp_path / "sample.txt"
    src_file.write_text("hello world")
    cache = DocumentCache(sid, session_store=store)
    fake_result = SimpleNamespace(
        total_pages=1,
        to_cache_dict=lambda: {"total_pages": 1, "pages": [], "sections": []},
    )
    with pytest.raises(StaleFencingToken):
        cache.cache_result(src_file, fake_result)
    cache.cache_result(src_file, fake_result, fencing_token=lease.fencing_token)
    assert _table_count(db_path, "session_documents", sid) == 1
    store.leases.release(lease)
