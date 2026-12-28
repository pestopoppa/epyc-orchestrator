"""Deterministic ownership and dispatch replay for the paged cache reference model."""

import asyncio
from types import SimpleNamespace

import pytest

from src.backends.protocol import InferenceRequest
from src.backends.round_robin import RoundRobinBackend
from src.inference.prefix_cache import CachingBackend
from src.proactive_delegation.paged_tail_cow import (
    PartialGDNRestoreError,
    ReplayRow,
    SiblingFanoutReplay,
    StalePageTableGenerationError,
    TailCoWPagePool,
    WholeGDNCheckpointGuard,
)
from src.proactive_delegation.prefix_grouping import PrefixGroupedStepExecutor, StepExecutor


@pytest.mark.parametrize("prefix", [b"abc", b"abcd", b"abcde"])
def test_shared_tail_isolation_at_page_boundaries(prefix):
    pool = TailCoWPagePool(page_size=4, max_pages=8)
    parent = pool.open(0, "parent", prefix)
    left = pool.fork(parent, 1, "left")
    right = pool.fork(parent, 2, "right")
    shared = pool.page_ids(parent)
    assert pool.page_ids(left) == pool.page_ids(right) == shared

    updated = pool.write_tail(1, left, b"x", overwrite=True)
    assert pool.page_ids(updated)[:-1] == shared[:-1]
    assert pool.page_ids(updated)[-1] != shared[-1]
    appended = pool.write_tail(2, right, b"y")
    if len(prefix) % 4 == 0:
        assert pool.page_ids(appended)[:-1] == shared
    else:
        assert pool.page_ids(appended)[-1] != shared[-1]
    assert pool.read(parent) == prefix
    assert pool.read(updated) == prefix[:-1] + b"x"
    assert pool.read(appended) == prefix + b"y"
    for slot, old in [(1, left), (2, right)]:
        with pytest.raises(StalePageTableGenerationError):
            pool.read(old)
        with pytest.raises(StalePageTableGenerationError):
            pool.write_tail(slot, old, b"z")


def test_failed_allocation_keeps_tables_and_retries_after_eviction():
    pool = TailCoWPagePool(page_size=4, max_pages=2)
    parent = pool.open(0, "parent", b"abc")
    child = pool.fork(parent, 1, "child")
    blocker = pool.open(2, "blocker", b"q")
    shared = pool.page_ids(parent)
    with pytest.raises(MemoryError):
        pool.write_tail(1, child, b"x")
    with pytest.raises(MemoryError):
        pool.open(1, "replacement", b"new")
    assert pool.page_ids(parent) == pool.page_ids(child) == shared
    assert pool.read(child) == b"abc"
    pool.evict(2, blocker)
    updated = pool.write_tail(1, child, b"x")
    assert updated.generation == child.generation + 1
    assert pool.read(updated) == b"abcx"
    assert pool.read(parent) == b"abc"
    pool.evict(1, updated)
    replacement = pool.open(1, "child", b"new")
    assert replacement.generation > updated.generation
    with pytest.raises(StalePageTableGenerationError):
        pool.evict(1, updated)
    assert pool.read(replacement) == b"new"


@pytest.mark.parametrize(
    "invalid",
    [
        {"matrix": b"ab"},
        {"matrix": b"a", "history": b"cd"},
        {"matrix": b"ab", "history": b"cd", "extra": b"x"},
        {"matrix": bytearray(b"ab"), "history": b"cd"},
    ],
)
def test_whole_gdn_restore_is_atomic(invalid):
    initial = {"matrix": b"12", "history": b"34"}
    guard = WholeGDNCheckpointGuard(initial)
    with pytest.raises(PartialGDNRestoreError):
        guard.restore(invalid)
    assert guard.snapshot() == initial
    checkpoint = {"matrix": b"ab", "history": b"cd"}
    guard.restore(checkpoint)
    checkpoint["history"] = b"xx"
    assert guard.snapshot() == {"matrix": b"ab", "history": b"cd"}


@pytest.mark.asyncio
async def test_grouped_dispatch_replays_by_identity_after_cancel_and_slot_replacement(monkeypatch):
    endpoint = "http://replay"
    role = "worker_general"
    pool = TailCoWPagePool(page_size=4, max_pages=4)
    parent = pool.open(0, "parent", b"abc")
    replay = SiblingFanoutReplay({endpoint: pool})
    for slot, name in enumerate(("left", "right"), start=1):
        replay.rows[name] = ReplayRow(endpoint, slot, pool.fork(parent, slot, name))
    retired = replay.rows["left"]
    entered = asyncio.Event()
    parked = asyncio.Event()
    calls = []

    class ReplayServer:
        config = SimpleNamespace(base_url=endpoint, num_slots=2)

        def infer(self, role_config, request):
            name = request.prompt
            calls.append(name)
            replay.write(name, endpoint, name[:1].encode())
            return pool.read(replay.rows[name].table)

    caching = CachingBackend(ReplayServer())
    monkeypatch.setattr(caching, "_pin_slots_enabled", lambda: False)
    monkeypatch.setattr(caching, "_prefix_index_pin", lambda request: None)
    backend = RoundRobinBackend([caching], role=role)

    def init(self):
        self.burst_worker_roles = {role}
        self.primitives = SimpleNamespace(_backends={role: backend}, server_urls={role: endpoint})
        self.reviews_skipped = 0

    async def execute_wave(self, task_ir, wave, role_mapping, failed_steps):
        return [await self._execute_step(task_ir, step, role) for step in wave.steps]

    async def execute_step(self, task_ir, step, role):
        name = step["id"]
        if name == "left":
            entered.set()
            await parked.wait()
        request = InferenceRequest(prompt=name, max_tokens=1)
        return self.primitives._backends[role].infer(None, request)

    monkeypatch.setattr(StepExecutor, "__init__", init)
    monkeypatch.setattr(StepExecutor, "_execute_wave", execute_wave)
    monkeypatch.setattr(StepExecutor, "_execute_step", execute_step)
    monkeypatch.setattr(
        StepExecutor, "_build_step_prompt", lambda self, task_ir, step: "shared prompt"
    )
    executor = PrefixGroupedStepExecutor(freshness_verifier=replay.dispatch)

    def run(*names):
        wave = SimpleNamespace(steps=[{"id": name} for name in names])
        return executor._execute_wave({}, wave, {"worker": role}, set())

    first = asyncio.create_task(run("right", "left"))
    await entered.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    replay.cancel("left")
    replacement = pool.fork(parent, 1, "replacement")
    replay.rows["replacement"] = ReplayRow(endpoint, 1, replacement)
    replay.rows["left"] = retired
    with pytest.raises(StalePageTableGenerationError):
        await run("left")
    assert calls == ["right"]

    assert await run("replacement", "right") == [b"abcr", b"abcrr"]
    assert calls == ["right", "replacement", "right"]
    assert pool.read(parent) == b"abc"
    assert pool.read(replay.rows["replacement"].table) == b"abcr"
    state = {"matrix": b"ab", "history": b"cd"}
    guard = WholeGDNCheckpointGuard(state)
    with pytest.raises(StalePageTableGenerationError):
        replay.restore("left", endpoint, guard, {"matrix": b"12", "history": b"34"})
    with pytest.raises(PartialGDNRestoreError):
        replay.restore("right", endpoint, guard, {"matrix": b"12"})
    assert guard.snapshot() == state
    replay.restore("right", endpoint, guard, {"matrix": b"12", "history": b"34"})
    assert guard.snapshot() == {"matrix": b"12", "history": b"34"}
