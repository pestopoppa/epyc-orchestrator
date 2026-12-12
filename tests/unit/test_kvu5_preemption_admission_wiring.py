"""Offline owner-bound preemption at the shared pool admission boundary."""

import asyncio
from dataclasses import replace
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from src.scheduling.kv_pool_admission import SharedKVPoolAdmission
from src.scheduling.kv_preemption import (
    Attempt,
    AttemptRegistry,
    NativeDrainWitness,
    PreemptionCoordinator,
)

URL = "http://offline:9999"


@pytest.fixture
def owner_loop():
    loop = asyncio.new_event_loop()
    ready = Event()

    def run():
        asyncio.set_event_loop(loop)
        loop.call_soon(ready.set)
        loop.run_forever()

    thread = Thread(target=run)
    thread.start()
    ready.wait()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def setup_pool(monkeypatch, loop, *, enabled=True, mode="none", verified=True):
    monkeypatch.setattr("src.features.features", lambda: SimpleNamespace(kv_pool_preemption=enabled))
    registry = AttemptRegistry(verify_drain=lambda _: verified)
    calls = []

    async def cancel(command):
        calls.append(("cancel", command.victim.request_id))
        return NativeDrainWitness(command.victim.attempt_id, URL, command.server_task_id,
                                  command.nonce, "terminal", "a" * 64)

    async def save(slot, filename):
        calls.append(("save", slot, filename))
        if mode == "error":
            raise OSError("save failed")
        if mode == "timeout":
            await asyncio.sleep(10)

    coordinator = PreemptionCoordinator(
        registry, cancel_fn=cancel, slot_save_fn=save if mode != "none" else None,
        save_timeout=0.001, save_target=lambda victim: (7, f"{victim.attempt_id}.bin"))
    pool = SharedKVPoolAdmission(
        occupancy=lambda _: None, cross_process=False, cross_process_reserve=False,
        preemption_coordinator=coordinator, preemption_loop=loop)
    return pool, registry, coordinator, calls


def add(pool, registry, name, *, priority=0, sequence=10, preemptions=0):
    ticket = pool.acquire(URL, 40, 100, timeout_s=0)
    assert ticket is not None
    attempt = Attempt(name, f"request-{name}", f"owner-{name}", URL, priority, sequence,
                      preemptions=preemptions, cancellable=True, replayable=True,
                      output_uncommitted_verified=True, server_task_id=f"task-{name}")
    registry.register(attempt)
    pool.bind_preemption_attempt(attempt, ticket)
    return ticket, attempt


def pop(coordinator, loop):
    return asyncio.run_coroutine_threadsafe(coordinator.pop_requeue(), loop).result(timeout=2)


def test_flag_off_preserves_wait_refusal_and_never_calls_coordinator(monkeypatch, owner_loop):
    pool, registry, coordinator, calls = setup_pool(monkeypatch, owner_loop, enabled=False)
    ticket, _ = add(pool, registry, "a")
    assert pool.acquire(URL, 80, 100, timeout_s=0, request_id="high", priority=10) is None
    assert calls == []
    assert pop(coordinator, owner_loop) is None
    assert pool.get_status()[URL]["reserved_tokens"] == 40
    pool.release(URL, ticket)


@pytest.mark.parametrize("mode", ["none", "success", "error", "timeout"])
def test_shortage_selects_youngest_lowest_priority_and_requeues_once(monkeypatch, owner_loop, mode):
    pool, registry, coordinator, calls = setup_pool(monkeypatch, owner_loop, mode=mode)
    old_ticket, old = add(pool, registry, "old", priority=-1, sequence=5)
    _, young = add(pool, registry, "young", priority=-1, sequence=7)
    waiter = pool.acquire(URL, 60, 100, timeout_s=0, request_id="high", priority=10)
    assert waiter is not None
    assert [c for c in calls if c[0] == "cancel"] == [("cancel", young.request_id)]
    assert [c for c in calls if c[0] == "save"] == (
        [] if mode == "none" else [("save", 7, "young.bin")])
    victim = pop(coordinator, owner_loop)
    assert victim.request_id == young.request_id
    assert not pool._preempt_shortage(URL, "high", 10, waiter)
    assert pop(coordinator, owner_loop) is None
    pool.release(URL, waiter)
    registry.finish(old.attempt_id, old.owner_id)
    pool.release(URL, old_ticket)
    retry_ticket = pool.acquire(URL, 40, 100, timeout_s=0)
    retry = replace(young, attempt_id="retry", preemptions=1)
    registry.register(retry)
    pool.bind_preemption_attempt(retry, retry_ticket)
    assert pool.acquire(URL, 80, 100, timeout_s=0, request_id="higher", priority=100) is None
    assert len([c for c in calls if c[0] == "cancel"]) == 1
    pool.release(URL, retry_ticket)


def test_unverified_drain_keeps_reservation_and_never_requeues(monkeypatch, owner_loop):
    pool, registry, coordinator, calls = setup_pool(monkeypatch, owner_loop, verified=False)
    ticket, _ = add(pool, registry, "a")
    assert pool.acquire(URL, 80, 100, timeout_s=0, request_id="high", priority=10) is None
    assert calls == [("cancel", "request-a")]
    assert pool.get_status()[URL]["reserved_tokens"] == 40
    assert pop(coordinator, owner_loop) is None
    pool.release(URL, ticket)


def test_no_shortage_equal_younger_waiter_or_committed_output_does_not_preempt(monkeypatch, owner_loop):
    pool, registry, coordinator, calls = setup_pool(monkeypatch, owner_loop)
    ticket, attempt = add(pool, registry, "a")
    small = pool.acquire(URL, 10, 100, timeout_s=0, request_id="small", priority=10)
    pool.release(URL, small)
    assert pool.acquire(URL, 80, 100, timeout_s=0, request_id="equal", priority=0,
                        queue_sequence=20) is None
    assert registry.commit_output(attempt.attempt_id, attempt.owner_id)
    assert pool.acquire(URL, 80, 100, timeout_s=0, request_id="high", priority=10) is None
    assert calls == []
    assert pop(coordinator, owner_loop) is None
    pool.release(URL, ticket)


def test_flag_registration_defaults():
    from src.features import Features, _FEATURE_REGISTRY

    spec = next(s for s in _FEATURE_REGISTRY if s.name == "kv_pool_preemption")
    assert (spec.default_test, spec.default_prod, spec.env_var) == (False, False, "KV_POOL_PREEMPTION")
    assert not Features().kv_pool_preemption


def test_flag_off_waits_until_normal_release(monkeypatch, owner_loop):
    pool, registry, coordinator, calls = setup_pool(monkeypatch, owner_loop, enabled=False)
    ticket, attempt = add(pool, registry, "a")
    waiting = Event()
    result = []

    def waiter():
        def cancel_check():
            waiting.set()
            return False

        result.append(pool.acquire(URL, 80, 100, timeout_s=2, poll_s=0.001,
                                   cancel_check=cancel_check, request_id="high", priority=10))

    thread = Thread(target=waiter)
    thread.start()
    try:
        assert waiting.wait(timeout=2)
        assert result == []
        registry.finish(attempt.attempt_id, attempt.owner_id)
        pool.release(URL, ticket)
        thread.join(timeout=3)
        assert not thread.is_alive()
        assert result[0] is not None
        assert calls == []
        assert pop(coordinator, owner_loop) is None
        pool.release(URL, result[0])
    finally:
        pool.release(URL, ticket)
        thread.join(timeout=3)


def test_unbound_registry_entry_is_never_cancelled(monkeypatch, owner_loop):
    pool, registry, coordinator, calls = setup_pool(monkeypatch, owner_loop)
    ticket = pool.acquire(URL, 40, 100, timeout_s=0)
    registry.register(Attempt("foreign", "foreign-request", "foreign-owner", URL, -10, 0,
                              cancellable=True, replayable=True,
                              output_uncommitted_verified=True, server_task_id="foreign-task"))
    assert pool.acquire(URL, 80, 100, timeout_s=0, request_id="high", priority=10) is None
    assert calls == []
    assert pop(coordinator, owner_loop) is None
    pool.release(URL, ticket)
