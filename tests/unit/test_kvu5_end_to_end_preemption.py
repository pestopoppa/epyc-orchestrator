"""Offline caller -> admission -> transport capability -> retry integration.

The fake native transport owns real test tasks and separate drain receipts;
these tests do not certify llama-server's currently missing capability adapter.
"""

import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from src.config import reset_config
from src.features import Features
from src.llm_primitives import LLMPrimitives
from src.model_server import InferenceResult
from src.scheduling.kv_pool_admission import SharedKVPoolAdmission
from src.scheduling.kv_preemption import NativeAttemptCallbacks, NativeDrainWitness

URL = "http://offline:9999"


class NativeTransport:
    """Cancel native work separately from the caller waiting on its response."""

    def __init__(self, *, save=False, stream=False, verified=True, cancel_output=False, supported=True, cancellable=True, replayable=True):
        self.cancellable = cancellable
        self.replayable = replayable
        self.cancel_output = cancel_output
        self.supported = supported
        self.save = save
        self.stream = stream
        self.verified = verified
        self.started = {name: Event() for name in ("old", "young", "higher", "retry")}
        self.go = {name: Event() for name in ("old", "young", "higher", "retry")}
        self.requests = []
        self.events = []
        self.receipts = {}
        self.lock = Lock()
        self.pool = None

    def infer(self, role_config, request):
        return self._infer(request)

    def infer_stream_text(self, role_config, request, on_chunk=None):
        return self._infer(request, on_chunk)

    def _infer(self, request, on_chunk=None):
        name = request.prompt.split(":")[0]
        count = getattr(request, "preemptions", 0)
        retry = name == "young" and count > 0
        key = "retry" if retry else name
        cancelled = Event()
        stopped = Event()
        with self.lock:
            self.requests.append(request)

        async def cancel(command):
            self.events.append(("cancel", name))
            cancelled.set()
            self.go[key].set()
            assert await asyncio.to_thread(stopped.wait, 2)
            # Native worker has stopped; caller has not yet released its lease.
            assert self.pool.in_flight_tokens(URL) >= 30
            self.events.append(("drained", name))
            witness = NativeDrainWitness(
                command.victim.attempt_id, URL, command.server_task_id,
                command.nonce, "terminal", "a" * 64,
            )
            self.receipts[command.nonce] = witness
            return witness

        def verify(witness):
            self.events.append(("verified", name))
            return self.verified and self.receipts.get(witness.cancel_nonce) is witness

        register = getattr(request, "register_preemption_attempt", None)
        if register is not None and self.supported:
            register(NativeAttemptCallbacks(
                f"native-{name}-{count}", cancel, verify,
                slot_id=7 if self.save else None,
                save_filename="young.bin" if self.save else None,
                cancellable=self.cancellable, replayable=self.replayable,
            ))
        if self.stream and on_chunk:
            on_chunk(f"{name}:")
        if key in self.started:
            self.started[key].set()
            assert self.go[key].wait(timeout=8), f"test task {key} never released"
        stopped.set()
        if cancelled.is_set() and not self.cancel_output:
            raise RuntimeError("native task cancelled")
        if on_chunk and not self.stream:
            on_chunk(f"answer-{name}")
        return InferenceResult(
            role="coder", output=f"answer-{name}", tokens_generated=1,
            generation_speed=1, elapsed_time=0.01, success=True,
        )

    def release_all(self):
        for event in self.go.values():
            event.set()


@pytest.fixture
def harness(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_PATHS_TMP_DIR", str(tmp_path))
    monkeypatch.setenv("ORCHESTRATOR_KV_POOL_LONG_PREFILL_TOKENS", "0")
    monkeypatch.setenv("ORCHESTRATOR_KV_POOL_WAIT_S", "3")
    monkeypatch.delenv("INFERENCE_TAP_FILE", raising=False)
    monkeypatch.setattr("src.inference_tap._read_sentinel", lambda: "")
    monkeypatch.setattr("src.inference_tap._sentinel_cache", ("", 0.0))
    monkeypatch.setattr("src.inference_lock.inference_lock", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr("src.llm_primitives.inference._prefill_allowance", lambda *a: None)
    monkeypatch.setattr("src.backends.context_limits.estimate_tokens_conservative", lambda _: 20)
    limit = SimpleNamespace(shared_pool=True, pool_tokens=100, per_request_n_ctx=10000)
    resolver = SimpleNamespace(limit_for_url=lambda _: limit)
    monkeypatch.setattr("src.backends.context_limits.get_context_limit_resolver", lambda: resolver)
    reset_config()
    pool = SharedKVPoolAdmission(
        occupancy=lambda _: None, cross_process=False, cross_process_reserve=False,
    )
    monkeypatch.setattr("src.scheduling.kv_pool_admission.get_shared_pool_admission", lambda: pool)
    flags = replace(Features(), kv_pool_preemption=True)
    monkeypatch.setattr("src.features.features", lambda: flags)
    prims = LLMPrimitives(mock_mode=False, server_urls={"coder": URL}, health_tracker=Mock())
    prims.admission_controller = None
    transports = []
    executor = ThreadPoolExecutor(max_workers=6)

    def make(**kwargs):
        transport = NativeTransport(**kwargs)
        transport.pool = pool
        transports.append(transport)
        return transport

    def call(transport, name, priority="background", sink=None, tokens=10):
        with prims.request_context(priority=priority, on_chunk=sink):
            return prims._call_caching_backend(transport, name + ":prompt", "coder", n_tokens=tokens)

    yield SimpleNamespace(
        pool=pool, flags=flags, prims=prims, make=make, call=call, executor=executor,
    )
    for transport in transports:
        transport.release_all()
    executor.shutdown(wait=True)
    if pool._caller_preemption_runtime is not None:
        pool._caller_preemption_runtime.close()
    reset_config()


@pytest.mark.parametrize("cancel_output", [False, True])
@pytest.mark.parametrize("mode", ["none", "success", "error", "timeout"])
def test_caller_shortage_native_drain_save_retry_and_starvation_cap(harness, monkeypatch, mode, cancel_output):
    h = harness
    backend = h.make(save=mode != "none", cancel_output=cancel_output)
    saves = []
    original_client = httpx.AsyncClient

    async def handle(request):
        saves.append((request.method, str(request.url), request.content))
        backend.events.append(("save", "young"))
        if mode == "timeout":
            await asyncio.sleep(10)
        return httpx.Response(500 if mode == "error" else 200, json={"n_saved": 20})

    monkeypatch.setattr(httpx, "AsyncClient", lambda: original_client(transport=httpx.MockTransport(handle)))
    old = h.executor.submit(h.call, backend, "old")
    assert backend.started["old"].wait(2)
    exposed = []
    young = h.executor.submit(h.call, backend, "young", "background", exposed.append)
    assert backend.started["young"].wait(2)
    higher = h.executor.submit(h.call, backend, "higher", "interactive")
    assert backend.started["higher"].wait(2)
    runtime = h.pool._caller_preemption_runtime
    runtime.coordinator._save_timeout = 0.01
    assert h.call(backend, "high", "interactive", tokens=20) == "answer-high"
    assert backend.started["retry"].wait(2)
    assert [(kind, name) for kind, name in backend.events if kind == "cancel"] == [("cancel", "young")]
    assert backend.events[-3:] == [("cancel", "young"), ("drained", "young"), ("verified", "young")]
    assert saves == ([] if mode == "none" else [
        ("POST", URL + "/slots/7?action=save", b'{"filename":"young.bin"}'),
    ])
    attempts = [r for r in backend.requests if r.prompt.startswith("young:")]
    assert len(attempts) == 2
    assert attempts[0].inference_request_id == attempts[1].inference_request_id
    assert attempts[0].queue_sequence == attempts[1].queue_sequence
    assert [r.preemptions for r in attempts] == [0, 1]
    assert asyncio.run_coroutine_threadsafe(runtime.coordinator.pop_requeue(), runtime.loop).result(2) is None
    # Remove other eligible victims. The retried victim owns 30/100 tokens.
    backend.go["old"].set()
    backend.go["higher"].set()
    assert old.result(2) == "answer-old"
    assert higher.result(2) == "answer-higher"
    # max_preemptions=1 protects it even from a later high priority request.
    assert h.pool.acquire(URL, 80, 100, timeout_s=0, request_id="new-high", priority=99) is None
    assert len([e for e in backend.events if e[0] == "cancel"]) == 1
    backend.go["retry"].set()
    assert young.result(2) == "answer-young"
    assert exposed == ["answer-young"]
    assert h.pool.in_flight_tokens(URL) == 0
    assert runtime._owners == {}


def test_flag_off_has_no_callbacks_runtime_metadata_or_output_changes(harness):
    h = harness
    h.flags.kv_pool_preemption = False
    backend = h.make()
    # Avoid a synthetic streaming interface in this comparison.
    first = h.call(backend, "plain")
    baseline_request = backend.requests[-1]
    assert first.encode() == b"answer-plain"
    assert h.pool._caller_preemption_runtime is None
    assert not hasattr(baseline_request, "register_preemption_attempt")
    assert not hasattr(baseline_request, "preemptions")
    ticket = h.pool.acquire(URL, 80, 100, timeout_s=0)
    assert h.pool.acquire(URL, 40, 100, timeout_s=0, request_id="high", priority=10) is None
    h.pool.release(URL, ticket)
    assert backend.events == []
    h.flags.kv_pool_preemption = True
    assert h.call(backend, "plain").encode() == first.encode()


def test_stream_output_commits_before_sink_and_is_never_preempted(harness):
    h = harness
    backend = h.make(stream=True)
    exposed = []

    def sink(content):
        runtime = h.pool._caller_preemption_runtime
        owner = next(iter(runtime._owners.values()))
        entry = runtime.registry._entries[owner.attempt.attempt_id]
        assert entry.output_committed
        exposed.append(content)

    old = h.executor.submit(h.call, backend, "old", "background", sink)
    assert backend.started["old"].wait(2)
    assert exposed == ["old:"]
    assert h.pool.acquire(URL, 80, 100, timeout_s=0, request_id="high", priority=99) is None
    assert backend.events == []
    backend.go["old"].set()
    assert old.result(2) == "answer-old"


def test_request_specific_retry_consumption_cannot_steal_another_call(harness):
    runtime = harness.pool.caller_preemption_runtime()
    from src.scheduling.kv_preemption import Victim

    a = Victim("high", "a", "request-a", "owner-a", URL)
    b = Victim("high2", "b", "request-b", "owner-b", URL)

    async def consume():
        runtime.coordinator._queued = {a.request_id: a, b.request_id: b}
        assert await runtime.coordinator.pop_requeue("missing") is None
        assert await runtime.coordinator.pop_requeue(b.request_id) == b
        assert await runtime.coordinator.pop_requeue(b.request_id) is None
        assert await runtime.coordinator.pop_requeue(a.request_id) == a
        assert await runtime.coordinator.pop_requeue() is None

    asyncio.run_coroutine_threadsafe(consume(), runtime.loop).result(2)


def test_unverified_native_receipt_retains_capacity_and_exposes_no_retry(harness):
    h = harness
    backend = h.make(verified=False)
    young = h.executor.submit(h.call, backend, "young")
    assert backend.started["young"].wait(2)
    runtime = h.pool._caller_preemption_runtime
    assert h.pool.acquire(URL, 80, 100, timeout_s=0, request_id="high", priority=99) is None
    assert h.pool.in_flight_tokens(URL) == 30
    assert asyncio.run_coroutine_threadsafe(runtime.coordinator.pop_requeue(), runtime.loop).result(2) is None
    with pytest.raises(RuntimeError, match="drain unverified; reservation retained"):
        young.result(8)
    assert len(backend.requests) == 1
    assert h.pool.in_flight_tokens(URL) == 30
    # The fake native task is stopped, but no verified proof was accepted.
    ticket = next(iter(h.pool._inflight[URL]))
    h.pool.release(URL, ticket, success=False)


def test_unsupported_transport_remains_ineligible(harness):
    h = harness
    backend = h.make(supported=False)
    old = h.executor.submit(h.call, backend, "old")
    assert backend.started["old"].wait(2)
    assert h.pool.acquire(URL, 80, 100, timeout_s=0, request_id="high", priority=99) is None
    assert backend.events == []
    assert h.pool._caller_preemption_runtime._owners == {}
    backend.go["old"].set()
    assert old.result(2) == "answer-old"


@pytest.mark.parametrize("capability", ["cancellable", "replayable"])
def test_transport_capability_opt_out_prevents_selection(harness, capability):
    h = harness
    backend = h.make(**{capability: False})
    old = h.executor.submit(h.call, backend, "old")
    assert backend.started["old"].wait(2)
    assert h.pool.acquire(URL, 80, 100, timeout_s=0, request_id="high", priority=99) is None
    assert backend.events == []
    backend.go["old"].set()
    assert old.result(2) == "answer-old"


def test_flag_off_request_and_output_match_original_caller(harness, monkeypatch):
    import json

    from src.llm_primitives.inference import InferenceMixin

    h = harness
    h.flags.kv_pool_preemption = False
    monkeypatch.setattr("src.llm_primitives.inference.uuid.uuid4", lambda: SimpleNamespace(hex="a" * 32))
    backend = h.make()
    actual = h.call(backend, "plain")
    with h.prims.request_context(priority="background", on_chunk=None):
        expected = InferenceMixin._call_caching_backend.__wrapped__(
            h.prims, backend, "plain:prompt", "coder", n_tokens=10,
        )
    assert actual.encode() == expected.encode()
    assert json.dumps(vars(backend.requests[0]), sort_keys=True) == json.dumps(
        vars(backend.requests[1]), sort_keys=True,
    )
    assert h.pool._caller_preemption_runtime is None
