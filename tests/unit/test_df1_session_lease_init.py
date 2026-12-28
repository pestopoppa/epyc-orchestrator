"""Regression coverage for session leases on workers with no /sessions traffic."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import src.api as api
from src.api.dependencies import dep_app_state, dep_session_store
from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import repl_executor
from src.api.state import AppState
from src.features import Features
from src.session import SQLiteSessionStore
from src.session.lease import SessionLeaseHeld, SessionLeaseManager


@pytest.fixture
def stores(monkeypatch, tmp_path):
    opened = []

    def open_store():
        store = SQLiteSessionStore(tmp_path / "sessions.db", tmp_path / "embeddings.npy")
        opened.append(store)
        return store

    monkeypatch.setattr("src.session.SQLiteSessionStore", open_store)
    yield opened
    for store in opened:
        store.close()


@pytest.mark.parametrize("override", [None, dep_session_store, dep_app_state])
async def test_lifespan_initializes_session_store(stores, monkeypatch, override):
    state = AppState()
    monkeypatch.setattr(api, "get_state", lambda: state)
    monkeypatch.setattr(api, "features", lambda: Features(mock_mode=True, tools=False, memrl=False))
    monkeypatch.setattr(api, "load_optional_imports", lambda: None)
    monkeypatch.setattr(api, "shutdown_scoring", lambda: None)
    monkeypatch.setattr("src.runtime.config_attestation.publish_config_attestation", Mock())
    monkeypatch.setattr("src.runtime.config_attestation.remove_config_attestation", Mock())
    monkeypatch.setattr("src.runtime.cpu_region_lock.sweep_stale_region_lock_payloads", lambda: 0)
    monkeypatch.setattr("src.runtime.instance_topology.get_instance_regions", dict)
    monkeypatch.setattr("src.llm_primitives.LLMPrimitives", lambda **_: SimpleNamespace(_backends={}))
    monkeypatch.setattr(api, "get_progress_logger_class", lambda: None)
    monkeypatch.setattr("src.prompt_builders.tool_picker.set_shadow_primitives", Mock())
    monkeypatch.setattr("src.prompt_builders.tool_selector.wire_default_providers", lambda **_: {})
    app = api.create_app(run_lifespan=True)
    if override is not None:
        app.dependency_overrides[override] = AppState if override is dep_app_state else lambda: None

    assert state.session_store is None
    async with app.router.lifespan_context(app):
        if override is None:
            assert isinstance(state.session_store, SQLiteSessionStore)
            assert stores == [state.session_store]
        else:
            assert state.session_store is None
            assert not stores


async def test_unwarmed_repl_workers_serialize_session_access(stores, monkeypatch):
    first, second = AppState(), AppState()
    request = ChatRequest(prompt="hello", session_id="shared-session")
    entered = asyncio.Event()
    release = asyncio.Event()
    contended = asyncio.Event()
    loop = asyncio.get_running_loop()
    try_acquire = SessionLeaseManager.try_acquire

    def observe_contention(self, *args, **kwargs):
        try:
            return try_acquire(self, *args, **kwargs)
        except SessionLeaseHeld:
            loop.call_soon_threadsafe(contended.set)
            raise

    async def execute_body(request, routing, primitives, state, start_time, role, lease):
        assert lease is not None and lease.token is not None
        row = state.session_store.leases.get(request.session_id)
        assert row.is_live(time.time())
        assert row.fencing_token == lease.token
        if state is first:
            entered.set()
            await release.wait()
        return lease.token

    monkeypatch.setenv("ORCHESTRATOR_SESSION_LEASE_WAIT_S", "10")
    monkeypatch.setattr(SessionLeaseManager, "try_acquire", observe_contention)
    monkeypatch.setattr(repl_executor, "_execute_repl_body", execute_body)

    async def execute(state):
        routing = SimpleNamespace(task_id="test")
        return await repl_executor._execute_repl(request, routing, None, state, 0, None)

    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        first_turn = group.create_task(execute(first))
        await entered.wait()
        second_turn = group.create_task(execute(second))
        await contended.wait()
        assert not second_turn.done()
        assert len(stores) == 2
        assert first.session_store is not second.session_store
        release.set()

    assert second_turn.result() == first_turn.result() + 1
    assert not second.session_store.leases.get(request.session_id).is_live(time.time())


@pytest.mark.parametrize("store", [None, Mock(spec=[])])
async def test_repl_respects_injected_session_store(stores, monkeypatch, store):
    state = AppState(session_store=store)
    monkeypatch.setattr(repl_executor, "get_or_init_session_store", Mock(return_value=store))
    body = AsyncMock()
    monkeypatch.setattr(repl_executor, "_execute_repl_body", body)

    request = ChatRequest(prompt="hello", session_id="test-session")
    await repl_executor._execute_repl(request, SimpleNamespace(task_id="test"), None, state, 0, None)

    assert state.session_store is store
    assert body.await_args.args[-1] is None
    assert not stores
