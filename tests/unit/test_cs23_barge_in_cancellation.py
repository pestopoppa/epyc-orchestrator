"""CS-23 — Ordered 3-stage barge-in cancellation chain and simulated-overlap latency harness.

Verifies all CS-23 requirements across real ``VoiceController``, ``CascadeBackend``,
``VoiceTurnSseClient``, ``QwenTtsHttpSynthesizer``, real FastAPI ``POST /v1/voice/turn``,
real ``SQLiteSessionStore`` (with ``HeldSessionLease``), and real ``LLMPrimitives ->
CachingBackend -> LlamaServerBackend`` (backed by deterministic ``httpx.MockTransport``):

  1. Explicit 3-stage cancellation order:
       Stage 1: ``stop_queued_audio`` (immediate silence on playback queue)
       Stage 2: ``cancel_interlocutor_and_vocoder`` (concurrent non-blocking cancel
                of active generation AND vocoder/TTS synthesis)
       Stage 3: ``cancel_orchestrator_call`` (cancel downstream ``/v1/voice/turn``)
     with monotonic per-stage timestamps (``audio_stopped_ms``,
     ``interlocutor_vocoder_stopped_ms``, ``orchestrator_cancelled_ms``,
     ``total_cancel_ms``) and ``stage_order`` proof.
  2. CS-18 retain/cancel policy and zero circuit-breaker false trips:
       ``RetainCancelChoice.RETAIN`` leaves the turn untouched; ``CANCEL`` never
       trips ``_InterlocutorCircuit`` or ``BackendHealthTracker`` or triggers
       degraded-mode cascade fallback.
  3. Graceful partial-stage failure handling:
       Errors or timeouts in any stage are isolated so all remaining stages still
       execute in order and turn state is released cleanly.
  4. Deterministic simulated-overlap cancel-latency harness (N=25 trials):
       Active audio queue + streaming generation + streaming vocoder + active
       orchestrator ``/v1/voice/turn`` SSE call simultaneously in flight; asserts
       strict 1->2->3 ordering, zero leaked tasks/leases/threads, zero false
       circuit trips, and sub-50 ms p50/p95/max cancel latency.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import json
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable

from fastapi import FastAPI
import httpx
import pytest

from src.api.dependencies import dep_app_state, dep_session_store
from src.api.health_tracker import BackendHealthTracker
from src.api.routes import voice as voice_route
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.features import reset_features
from src.inference.prefix_cache import CachingBackend, PrefixRouter
from src.llm_primitives import LLMPrimitives
from src.llm_primitives.config import LLMPrimitivesConfig
from src.session import SQLiteSessionStore
from src.voice import (
    BARGE_IN_STAGE_ORDER,
    BargeInCancellationChain,
    BargeInLatencySummary,
    BargeInResult,
    CascadeBackend,
    STAGE_CANCEL_INTERLOCUTOR_AND_VOCODER,
    STAGE_CANCEL_ORCHESTRATOR_CALL,
    STAGE_STOP_QUEUED_AUDIO,
    VoiceController,
    VoiceEvent,
    VoiceTurn,
    summarize_barge_in_latencies,
)
from src.voice.contracts import RetainCancelChoice
from src.voice.http_clients import QwenTtsHttpSynthesizer, VoiceTurnSseClient


# ── Helpers for deterministic streaming and live ASGI SSE bridging ───────────


class _ActiveAudioQueue:
    """In-memory playback queue holding buffered PCM frames for an active turn."""

    def __init__(self, trace: list[tuple[str, float]] | None = None) -> None:
        self._lock = threading.Lock()
        self.buffers: dict[tuple[str, str], list[bytes]] = {}
        self.stop_calls: list[tuple[str, str]] = []
        self._trace = trace

    def enqueue(self, session_id: str, turn_id: str, frame: bytes) -> None:
        with self._lock:
            self.buffers.setdefault((session_id, turn_id), []).append(frame)

    def pending_frames(self, session_id: str, turn_id: str) -> int:
        with self._lock:
            return len(self.buffers.get((session_id, turn_id), ()))

    def stop_queued_audio(self, session_id: str, turn_id: str) -> None:
        with self._lock:
            self.stop_calls.append((session_id, turn_id))
            self.buffers.pop((session_id, turn_id), None)
            if self._trace is not None:
                self._trace.append(("stop_queued_audio", time.perf_counter()))


class _StreamingMockLlmSSE(httpx.SyncByteStream):
    """Deterministic llama-server SSE stream that aborts immediately on close()."""

    def __init__(self, chunks: list[str], *, inter_chunk_delay_s: float = 0.005) -> None:
        self._chunks = list(chunks)
        self._delay_s = inter_chunk_delay_s
        self.closed = False
        self.done_event = threading.Event()
        self.emitted = 0

    def __iter__(self):
        try:
            for idx, chunk in enumerate(self._chunks):
                if idx > 0 and self._delay_s > 0:
                    time.sleep(self._delay_s)
                if self.closed:
                    return
                self.emitted += 1
                payload = {"content": chunk, "stop": False}
                yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")
            stop_payload = {
                "content": "",
                "stop": True,
                "stop_type": "eos",
                "tokens_predicted": len(self._chunks),
                "tokens_evaluated": 8,
                "timings": {
                    "prompt_n": 8,
                    "cache_n": 0,
                    "prompt_ms": 0.5,
                    "predicted_n": len(self._chunks),
                    "predicted_ms": 2.0,
                    "predicted_per_second": 500.0,
                },
            }
            yield f"data: {json.dumps(stop_payload)}\n\n".encode("utf-8")
        finally:
            self.done_event.set()

    def close(self) -> None:
        self.closed = True


class _StreamingMockPcm(httpx.SyncByteStream):
    """Deterministic Qwen TTS PCM byte stream supporting mid-stream cancellation."""

    def __init__(self, chunk_count: int = 24, *, inter_chunk_delay_s: float = 0.004) -> None:
        self._chunk_count = chunk_count
        self._delay_s = inter_chunk_delay_s
        self.closed = False
        self.emitted = 0

    def __iter__(self):
        for idx in range(self._chunk_count):
            if idx > 0 and self._delay_s > 0:
                time.sleep(self._delay_s)
            if self.closed:
                return
            self.emitted += 1
            yield b"\x11\x00" * 160

    def close(self) -> None:
        self.closed = True


class _AsgiLoopRunner:
    """Dedicated asyncio event loop thread for live ASGI streaming over sync httpx."""

    def __init__(self) -> None:
        self._ready = threading.Event()
        self.loop: asyncio.AbstractEventLoop | None = None
        self._thread = threading.Thread(
            target=self._run, name="cs23-asgi-loop", daemon=True
        )
        self._thread.start()
        assert self._ready.wait(timeout=2.0)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop
        self._ready.set()
        loop.run_forever()
        pending = asyncio.all_tasks(loop)
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()

    def active_tasks(self) -> set[asyncio.Task[Any]]:
        assert self.loop is not None
        fut = asyncio.run_coroutine_threadsafe(self._snapshot_tasks(), self.loop)
        return fut.result(timeout=2.0)

    @staticmethod
    async def _snapshot_tasks() -> set[asyncio.Task[Any]]:
        current = asyncio.current_task()
        return {t for t in asyncio.all_tasks() if t is not current and not t.done()}

    def close(self) -> None:
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=2.0)


class _AsgiSyncByteStream(httpx.SyncByteStream):
    """SyncByteStream backed by a live ASGI response queue + disconnect event."""

    def __init__(
        self,
        chunk_queue: queue.Queue[tuple[str, Any]],
        loop: asyncio.AbstractEventLoop,
        disconnect_event: asyncio.Event,
        completion_future: Any,
    ) -> None:
        self._queue = chunk_queue
        self._loop = loop
        self._disconnect_event = disconnect_event
        self._completion_future = completion_future
        self.closed = False

    def __iter__(self):
        while True:
            kind, payload = self._queue.get(timeout=5.0)
            if kind == "chunk":
                if self.closed:
                    return
                yield payload
            elif kind == "eof":
                return
            elif kind == "error":
                raise payload

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._loop.call_soon_threadsafe(self._disconnect_event.set)
            self._queue.put(("eof", None))
        # Wait for the ASGI handler (including worker drain & SQLite lease release)
        self._completion_future.result(timeout=3.0)


class _AsgiStreamingTransport(httpx.BaseTransport):
    """Bridge sync httpx.Client.stream() to a live FastAPI ASGI application."""

    def __init__(self, app: FastAPI, runner: _AsgiLoopRunner) -> None:
        self._app = app
        self._runner = runner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        assert self._runner.loop is not None
        raw_body = request.read()
        req_headers = [
            (k.lower().encode("ascii"), v.encode("utf-8"))
            for k, v in request.headers.items()
        ]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "scheme": "http",
            "path": request.url.path,
            "raw_path": request.url.path.encode("ascii"),
            "query_string": request.url.query,
            "headers": req_headers,
            "client": ("127.0.0.1", 52300),
            "server": ("127.0.0.1", 8000),
        }
        chunk_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        started = threading.Event()
        meta: dict[str, Any] = {}
        disconnect_holder: list[asyncio.Event] = []

        async def driver() -> None:
            sent_body = False
            disconnect_event = asyncio.Event()
            disconnect_holder.append(disconnect_event)
            started.set()

            async def receive() -> dict[str, Any]:
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                await disconnect_event.wait()
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                msg_type = message["type"]
                if msg_type == "http.response.start":
                    meta["status"] = int(message["status"])
                    meta["headers"] = [
                        (k.decode("latin1"), v.decode("latin1"))
                        for k, v in message.get("headers", [])
                    ]
                    chunk_queue.put(("start", None))
                elif msg_type == "http.response.body":
                    body = message.get("body", b"")
                    if body:
                        chunk_queue.put(("chunk", body))
                    if not message.get("more_body", False):
                        chunk_queue.put(("eof", None))

            try:
                await self._app(scope, receive, send)
            except BaseException as exc:
                chunk_queue.put(("error", exc))
                chunk_queue.put(("eof", None))
                raise

        future = asyncio.run_coroutine_threadsafe(driver(), self._runner.loop)
        assert started.wait(timeout=2.0)
        kind, payload = chunk_queue.get(timeout=5.0)
        if kind == "error":
            future.result(timeout=2.0)
            raise payload
        assert kind == "start"
        stream = _AsgiSyncByteStream(
            chunk_queue, self._runner.loop, disconnect_holder[0], future
        )
        return httpx.Response(
            meta["status"], headers=meta["headers"], stream=stream
        )


def _stub_local_locks_and_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.scheduling import contention_gate

    admit_decision = SimpleNamespace(
        admitted=True,
        decision="admit",
        waited_s=0.0,
        blocking_roles=[],
        reason="cs23_test_admit",
    )
    monkeypatch.setattr(
        contention_gate,
        "get_gate",
        lambda: SimpleNamespace(admit=lambda *_a, **_kw: admit_decision),
    )
    monkeypatch.setattr(
        "src.inference_lock.inference_lock",
        lambda *_a, **_kw: nullcontext(),
    )
    monkeypatch.setattr(
        "src.runtime.cpu_region_lock.cpu_region_lock_for_instance",
        lambda *_a, **_kw: nullcontext(),
    )
    monkeypatch.setattr("src.inference_tap.is_active", lambda: False)


def _build_streaming_primitives(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    role: str = "architect_critic",
) -> LLMPrimitives:
    _stub_local_locks_and_gate(monkeypatch)
    server_url = "http://127.0.0.1:18083"
    llama_backend = LlamaServerBackend(
        ServerConfig(base_url=server_url, timeout=30, num_slots=2)
    )
    llama_backend.client.close()
    llama_backend.client = httpx.Client(
        base_url=server_url,
        transport=httpx.MockTransport(handler),
        timeout=30.0,
    )
    caching_backend = CachingBackend(llama_backend, PrefixRouter(num_slots=2))
    prims = LLMPrimitives(
        mock_mode=False,
        config=LLMPrimitivesConfig(output_cap=8192),
    )
    prims.server_urls = {role: server_url}
    prims._backends[role] = caching_backend
    return prims


def _build_voice_app(
    monkeypatch: pytest.MonkeyPatch,
    store: SQLiteSessionStore,
    primitives_factory: Callable[..., Any],
) -> FastAPI:
    import src.llm_primitives as lp_mod

    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    reset_features()
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: set())
    monkeypatch.setattr(lp_mod, "LLMPrimitives", primitives_factory)

    app = FastAPI()
    app.include_router(voice_route.router, prefix="/v1")

    @app.get("/health")
    def _health() -> dict[str, str]:
        return {"status": "ok"}
    registry_stub = SimpleNamespace(
        get_role=lambda role: None,
        get_role_defaults=lambda role: (2048, 0.0, None),
    )
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=registry_stub, health_tracker=None, admission=None
    )
    app.dependency_overrides[dep_session_store] = lambda: store
    return app


@pytest.fixture
def real_store(tmp_path):
    store = SQLiteSessionStore(
        db_path=tmp_path / "cs23_sessions.db",
        embeddings_path=tmp_path / "cs23_embeddings.npy",
    )
    yield store
    store.close()


# ── 1. Explicit 3-stage ordering & non-blocking Stage 2 ──────────────────────


def test_barge_in_chain_strict_3_stage_order_and_monotonic_timestamps():
    trace: list[str] = []
    chain = BargeInCancellationChain()

    result = chain.execute(
        session_id="sess-order",
        turn_id="turn-order",
        stop_queued_audio=lambda: trace.append(STAGE_STOP_QUEUED_AUDIO),
        cancel_generation=lambda: trace.append("cancel_generation"),
        cancel_vocoder=lambda: trace.append("cancel_vocoder"),
        cancel_orchestrator_call=lambda: trace.append(STAGE_CANCEL_ORCHESTRATOR_CALL),
    )

    assert trace[0] == STAGE_STOP_QUEUED_AUDIO
    assert set(trace[1:3]) == {"cancel_generation", "cancel_vocoder"}
    assert trace[3] == STAGE_CANCEL_ORCHESTRATOR_CALL
    assert result.stage_order == BARGE_IN_STAGE_ORDER
    assert result.stage_order == (
        STAGE_STOP_QUEUED_AUDIO,
        STAGE_CANCEL_INTERLOCUTOR_AND_VOCODER,
        STAGE_CANCEL_ORCHESTRATOR_CALL,
    )
    assert result.has_strict_stage_order() is True
    assert result.completed_cleanly is True
    assert result.partial_failure is False
    assert result.circuit_tripped is False
    assert 0.0 <= result.audio_stopped_ms <= result.interlocutor_vocoder_stopped_ms
    assert result.interlocutor_vocoder_stopped_ms <= result.orchestrator_cancelled_ms
    assert result.orchestrator_cancelled_ms <= result.total_cancel_ms
    assert set(result.stage_durations_ms) == set(BARGE_IN_STAGE_ORDER)


def test_stage2_generation_and_vocoder_cancel_concurrently_without_blocking():
    """Prove Stage 2 hooks cannot deadlock or serialize against each other."""
    gen_entered = threading.Event()
    voc_entered = threading.Event()
    trace: list[str] = []

    def cancel_gen() -> None:
        gen_entered.set()
        assert voc_entered.wait(timeout=1.0), "vocoder did not start concurrently!"
        time.sleep(0.01)
        trace.append("gen_done")

    def cancel_voc() -> None:
        voc_entered.set()
        assert gen_entered.wait(timeout=1.0), "generation did not start concurrently!"
        time.sleep(0.01)
        trace.append("voc_done")

    result = BargeInCancellationChain().execute(
        session_id="s-conc",
        turn_id="t-conc",
        stop_queued_audio=lambda: trace.append("audio_done"),
        cancel_generation=cancel_gen,
        cancel_vocoder=cancel_voc,
        cancel_orchestrator_call=lambda: trace.append("orch_done"),
    )

    assert result.completed_cleanly is True
    assert result.has_strict_stage_order() is True
    assert trace[0] == "audio_done"
    assert set(trace[1:3]) == {"gen_done", "voc_done"}
    assert trace[3] == "orch_done"
    # Parallel 10ms + 10ms should finish well below 20ms sequential sum (plus overhead)
    assert result.total_cancel_ms < 45.0


def test_cascade_backend_stage2_and_stage3_hooks_are_explicit_and_non_blocking():
    gen_ready = threading.Event()
    voc_ready = threading.Event()
    calls: list[str] = []

    class _VoiceTurn:
        def stream_turn(self, *_a, **_kw):
            yield VoiceEvent("text_delta", "ok")
            yield VoiceEvent("end")

        def inject(self, text: str) -> None:
            pass

        def cancel_generation(self) -> None:
            gen_ready.set()
            assert voc_ready.wait(timeout=1.0)
            calls.append("cancel_generation")

        def cancel_orchestrator(self) -> None:
            calls.append("cancel_orchestrator")

        def health(self) -> bool:
            return True

    class _Synth:
        def stream_pcm(self, *_a, **_kw):
            yield b"\x00\x01"

        def cancel(self) -> None:
            voc_ready.set()
            assert gen_ready.wait(timeout=1.0)
            calls.append("cancel_vocoder")

        def health(self) -> bool:
            return True

    cascade = CascadeBackend(
        SimpleNamespace(transcribe=lambda *_a, **_kw: "hi", health=lambda: True),
        _VoiceTurn(),
        _Synth(),
        tts_text_normalization=False,
        tts_respell=False,
    )
    cascade.cancel_interlocutor_and_vocoder()
    cascade.cancel_orchestrator_call()
    assert set(calls[:2]) == {"cancel_generation", "cancel_vocoder"}
    assert calls[2] == "cancel_orchestrator"


# ── 2. Partial-stage failures & Stage 2 timeout isolation ────────────────────


@pytest.mark.parametrize(
    ("fail_stage", "expected_error_key"),
    [
        ("audio", STAGE_STOP_QUEUED_AUDIO),
        ("generation", "generation"),
        ("vocoder", "vocoder"),
        ("orchestrator", STAGE_CANCEL_ORCHESTRATOR_CALL),
    ],
)
def test_partial_stage_failure_proceeds_through_remaining_stages_and_releases_turn(
    fail_stage: str, expected_error_key: str
):
    executed: list[str] = []
    audio_queue = _ActiveAudioQueue()

    if fail_stage == "audio":
        def stop_audio(sid: str, tid: str) -> None:
            executed.append("audio")
            raise RuntimeError("audio device reset error")
        audio_queue.stop_queued_audio = stop_audio  # type: ignore[method-assign]
    else:
        orig_stop = audio_queue.stop_queued_audio

        def stop_audio(sid: str, tid: str) -> None:
            executed.append("audio")
            orig_stop(sid, tid)

        audio_queue.stop_queued_audio = stop_audio  # type: ignore[method-assign]

    class _PartialFailInterlocutor:
        def respond(self, turn: VoiceTurn):
            yield VoiceEvent("text_delta", "streaming")
            yield VoiceEvent("text_delta", "should-be-suppressed")
            yield VoiceEvent("end")

        def inject(self, text: str) -> None:
            pass

        def cancel_generation(self) -> None:
            executed.append("generation")
            if fail_stage == "generation":
                raise RuntimeError("gen abort error")

        def cancel_vocoder(self) -> None:
            executed.append("vocoder")
            if fail_stage == "vocoder":
                raise RuntimeError("vocoder reset error")

        def cancel_orchestrator(self) -> None:
            executed.append("orchestrator")
            if fail_stage == "orchestrator":
                raise RuntimeError("orchestrator close error")

        def health(self) -> bool:
            return True

    cascade = CascadeBackend(
        SimpleNamespace(transcribe=lambda *_a, **_kw: "t", health=lambda: True),
        SimpleNamespace(
            stream_turn=lambda *_a, **_kw: iter(()),
            inject=lambda _t: None,
            cancel_generation=lambda: None,
            cancel_orchestrator=lambda: None,
            health=lambda: True,
        ),
        SimpleNamespace(stream_pcm=lambda *_a, **_kw: iter(()), cancel=lambda: None, health=lambda: True),
        tts_text_normalization=False,
        tts_respell=False,
    )
    controller = VoiceController(
        cascade,
        audio_queue,
        _PartialFailInterlocutor(),
        interlocutor_languages=frozenset({"en"}),
    )

    stream = controller.respond(VoiceTurn("t-fail", "s-fail", b"", language="en"))
    assert next(stream) == VoiceEvent("text_delta", "streaming")

    result = controller.barge_in("s-fail", "t-fail")

    assert executed[0] == "audio"
    assert set(executed[1:3]) == {"generation", "vocoder"}
    assert executed[3] == "orchestrator"
    assert result.partial_failure is True
    assert result.completed_cleanly is False
    assert result.turn_released is True
    assert expected_error_key in result.stage_errors
    assert result.has_strict_stage_order() is True
    assert list(stream) == []
    assert controller.has_active_turn is False
    assert controller.telemetry()["barge_in_partial_failures"] == 1

    # Next turn must be admitted cleanly with no leaked active state.
    next_stream = controller.respond(VoiceTurn("t-next", "s-fail", b"", language="en"))
    assert next(next_stream) == VoiceEvent("text_delta", "streaming")
    next_stream.close()


def test_stage2_timeout_isolates_wedged_hook_and_still_cancels_orchestrator():
    unblock_wedged = threading.Event()
    trace: list[str] = []

    def wedged_gen() -> None:
        unblock_wedged.wait(timeout=1.0)

    try:
        result = BargeInCancellationChain(stage2_timeout_s=0.015).execute(
            session_id="s-timeout",
            turn_id="t-timeout",
            stop_queued_audio=lambda: trace.append("audio"),
            cancel_generation=wedged_gen,
            cancel_vocoder=lambda: trace.append("vocoder"),
            cancel_orchestrator_call=lambda: trace.append("orchestrator"),
        )
        assert trace == ["audio", "vocoder", "orchestrator"]
        assert result.partial_failure is True
        assert "generation" in result.stage_errors
        assert "timed out" in result.stage_errors["generation"]
        assert result.has_strict_stage_order() is True
        assert result.total_cancel_ms < 45.0
    finally:
        unblock_wedged.set()


# ── 3. CS-18 retain vs cancel policy & zero circuit-breaker false trips ──────


def test_barge_in_cs18_retain_and_cancel_never_trip_circuit_breakers():
    tracker = BackendHealthTracker(failure_threshold=1, cooldown_s=60.0)
    calls: list[str] = []

    class _InterruptibleInterlocutor:
        def respond(self, turn: VoiceTurn):
            yield VoiceEvent("text_delta", "first")
            yield VoiceEvent("error", "cancelled-by-barge-in")

        def inject(self, text: str) -> None:
            pass

        def cancel_generation(self) -> None:
            calls.append("cancel_generation")

        def cancel_vocoder(self) -> None:
            calls.append("cancel_vocoder")

        def cancel_orchestrator(self) -> None:
            calls.append("cancel_orchestrator")

        def health(self) -> bool:
            return True

    audio_queue = _ActiveAudioQueue()
    cascade = CascadeBackend(
        SimpleNamespace(transcribe=lambda *_a, **_kw: "t", health=lambda: True),
        SimpleNamespace(
            stream_turn=lambda *_a, **_kw: iter(()),
            inject=lambda _t: None,
            cancel_generation=lambda: None,
            cancel_orchestrator=lambda: None,
            health=lambda: True,
        ),
        SimpleNamespace(stream_pcm=lambda *_a, **_kw: iter(()), cancel=lambda: None, health=lambda: True),
        tts_text_normalization=False,
        tts_respell=False,
    )
    controller = VoiceController(
        cascade,
        audio_queue,
        _InterruptibleInterlocutor(),
        interlocutor_languages=frozenset({"en"}),
        interlocutor_failure_threshold=1,
        health_tracker=tracker,
    )

    # CS-18 RETAIN (backchannel): no cancellation hooks run, stream completes normally.
    s_retain = controller.respond(VoiceTurn("t-ret", "s-18", b"", language="en"))
    assert next(s_retain) == VoiceEvent("text_delta", "first")
    retain_res = controller.barge_in("s-18", "t-ret", choice=RetainCancelChoice.RETAIN)
    assert retain_res.retained is True
    assert retain_res.stage_order == ()
    assert calls == []
    assert audio_queue.stop_calls == []
    assert next(s_retain) == VoiceEvent("error", "cancelled-by-barge-in")
    s_retain.close()

    # Reset tracker after natural backend error so we isolate barge-in CANCEL behavior.
    controller.reset_interlocutor_circuit()
    tracker.reset()

    # CS-18 CANCEL (barge-in): even with threshold=1 and post-cancel error event,
    # circuit remains closed and degraded=False.
    s_cancel = controller.respond(VoiceTurn("t-can", "s-18", b"", language="en"))
    assert next(s_cancel) == VoiceEvent("text_delta", "first")
    cancel_res = controller.barge_in("s-18", "t-can", choice=RetainCancelChoice.CANCEL)
    assert cancel_res.retained is False
    assert cancel_res.circuit_tripped is False
    assert cancel_res.has_strict_stage_order() is True
    assert list(s_cancel) == []
    assert controller.health_status()["circuit_state"] == "closed"
    assert controller.health_status()["circuit_failure_count"] == 0
    assert controller.health_status()["degraded"] is False
    assert tracker.is_available("voice:interlocutor") is True


def test_idle_barge_in_stops_only_audio_queue_and_never_touches_other_turn():
    calls: list[str] = []

    class _LiveInterlocutor:
        def respond(self, turn: VoiceTurn):
            yield VoiceEvent("text_delta", "one")
            yield VoiceEvent("text_delta", "two")
            yield VoiceEvent("end")

        def inject(self, text: str) -> None:
            pass

        def cancel_generation(self) -> None:
            calls.append("cancel_generation")

        def cancel_vocoder(self) -> None:
            calls.append("cancel_vocoder")

        def cancel_orchestrator(self) -> None:
            calls.append("cancel_orchestrator")

        def health(self) -> bool:
            return True

    audio_queue = _ActiveAudioQueue()
    audio_queue.enqueue("other-s", "other-t", b"\x01\x00")
    cascade = CascadeBackend(
        SimpleNamespace(transcribe=lambda *_a, **_kw: "t", health=lambda: True),
        SimpleNamespace(
            stream_turn=lambda *_a, **_kw: iter(()),
            inject=lambda _t: None,
            cancel_generation=lambda: None,
            cancel_orchestrator=lambda: None,
            health=lambda: True,
        ),
        SimpleNamespace(stream_pcm=lambda *_a, **_kw: iter(()), cancel=lambda: None, health=lambda: True),
        tts_text_normalization=False,
        tts_respell=False,
    )
    controller = VoiceController(
        cascade,
        audio_queue,
        _LiveInterlocutor(),
        interlocutor_languages=frozenset({"en"}),
    )

    active = controller.respond(VoiceTurn("t-live", "s-live", b"", language="en"))
    assert next(active) == VoiceEvent("text_delta", "one")

    idle_res = controller.barge_in("other-s", "other-t")
    assert idle_res.had_active_turn is False
    assert idle_res.stage_order == (STAGE_STOP_QUEUED_AUDIO,)
    assert idle_res.has_strict_stage_order() is True
    assert audio_queue.pending_frames("other-s", "other-t") == 0
    assert calls == []
    assert list(active) == [VoiceEvent("text_delta", "two"), VoiceEvent("end")]


# ── 4. Simulated-Overlap Cancel-Latency Harness (N=25) ───────────────────────


def run_simulated_overlap_barge_in_benchmark(
    store: SQLiteSessionStore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    trials: int = 25,
) -> tuple[BargeInLatencySummary, dict[str, Any]]:
    """Run N simulated-overlap barge-ins across all 4 active subsystems."""
    results: list[BargeInResult] = []
    lease_release_latencies_ms: list[float] = []
    runner = _AsgiLoopRunner()
    baseline_tasks = runner.active_tasks()
    tracker = BackendHealthTracker(failure_threshold=1, cooldown_s=60.0)

    active_llm_streams: list[_StreamingMockLlmSSE] = []

    def llm_handler(_req: httpx.Request) -> httpx.Response:
        stream = _StreamingMockLlmSSE(
            [f"chunk-{i} " for i in range(40)],
            inter_chunk_delay_s=0.005,
        )
        active_llm_streams.append(stream)
        return httpx.Response(200, stream=stream)

    prims = _build_streaming_primitives(monkeypatch, llm_handler)
    app = _build_voice_app(monkeypatch, store, lambda **_kw: prims)

    def tts_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(
            200,
            headers={"content-type": "audio/pcm"},
            stream=_StreamingMockPcm(chunk_count=24, inter_chunk_delay_s=0.004),
        )

    asgi_transport = _AsgiStreamingTransport(app, runner)
    orchestrator_http = httpx.Client(transport=asgi_transport, timeout=10.0)
    tts_http = httpx.Client(transport=httpx.MockTransport(tts_handler), timeout=10.0)
    sse_client = VoiceTurnSseClient(orchestrator_http)
    tts_synth = QwenTtsHttpSynthesizer(tts_http)

    trace_lock = threading.Lock()
    stage_traces: list[tuple[str, float]] = []
    audio_queue = _ActiveAudioQueue(trace=stage_traces)

    class _OverlapInterlocutor:
        def __init__(self) -> None:
            self._gen_cancelled = threading.Event()
            self.active_pcm_stream: Any = None
            self.active_sse_stream: Any = None

        def reset_turn(self) -> None:
            self._gen_cancelled.clear()
            self.active_pcm_stream = None
            self.active_sse_stream = None

        def respond(self, turn: VoiceTurn):
            # 1) Start live orchestrator /v1/voice/turn SSE call (holding real SQLite lease)
            self.active_sse_stream = iter(
                sse_client.stream_turn(
                    f"Simulated overlap turn {turn.turn_id}",
                    session_id=turn.session_id,
                    turn_id=turn.turn_id,
                )
            )
            first_sse = next(self.active_sse_stream)
            assert first_sse.kind == "text_delta"

            # 2) Start live streaming vocoder PCM synthesis
            self.active_pcm_stream = iter(
                tts_synth.stream_pcm("Speaking overlap response for barge in test.")
            )
            first_pcm = next(self.active_pcm_stream)
            assert isinstance(first_pcm, bytes) and len(first_pcm) > 0

            # 3) Yield active generation + audio output while all 4 subsystems are live
            yield VoiceEvent("text_delta", "active-generation-delta")
            yield VoiceEvent("audio_chunk", first_pcm)
            for idx in range(32):
                if self._gen_cancelled.is_set():
                    return
                time.sleep(0.002)
                yield VoiceEvent("text_delta", f"gen-{idx}")
            yield VoiceEvent("end")

        def inject(self, text: str) -> None:
            pass

        def cancel_generation(self) -> None:
            self._gen_cancelled.set()
            with trace_lock:
                stage_traces.append(("cancel_generation", time.perf_counter()))

        def cancel_vocoder(self) -> None:
            tts_synth.cancel()
            with trace_lock:
                stage_traces.append(("cancel_vocoder", time.perf_counter()))

        def cancel_orchestrator(self) -> None:
            sse_client.cancel_orchestrator()
            with trace_lock:
                stage_traces.append(("cancel_orchestrator_call", time.perf_counter()))

        def health(self) -> bool:
            return True

    interlocutor = _OverlapInterlocutor()
    cascade = CascadeBackend(
        SimpleNamespace(transcribe=lambda *_a, **_kw: "t", health=lambda: True),
        sse_client,
        tts_synth,
        tts_text_normalization=False,
        tts_respell=False,
    )
    controller = VoiceController(
        cascade,
        audio_queue,
        interlocutor,
        interlocutor_languages=frozenset({"en"}),
        interlocutor_failure_threshold=1,
        health_tracker=tracker,
    )

    try:
        # Warm process-local lazy imports and mtime-cached stack_priors lookups once
        # before recording the N=25 steady-state overlap trials.
        warmup_sid = "cs23-overlap-warmup"
        store.ensure_session(warmup_sid)
        interlocutor.reset_turn()
        warmup_stream = controller.respond(
            VoiceTurn("cs23-warmup-turn", warmup_sid, b"", language="en")
        )
        assert next(warmup_stream).kind == "text_delta"
        assert next(warmup_stream).kind == "audio_chunk"
        controller.barge_in(warmup_sid, "cs23-warmup-turn")
        if interlocutor.active_pcm_stream is not None:
            list(interlocutor.active_pcm_stream)
        if interlocutor.active_sse_stream is not None:
            list(interlocutor.active_sse_stream)
        assert list(warmup_stream) == []
        results.clear()
        lease_release_latencies_ms.clear()
        stage_traces.clear()

        for idx in range(trials):
            sid = f"cs23-overlap-sess-{idx}"
            tid = f"cs23-overlap-turn-{idx}"
            store.ensure_session(sid)
            interlocutor.reset_turn()
            stage_traces.clear()

            # Pre-populate active audio playback queue for this turn.
            for frame_idx in range(4):
                audio_queue.enqueue(sid, tid, bytes([frame_idx + 1]) * 320)
            assert audio_queue.pending_frames(sid, tid) == 4

            stream = controller.respond(VoiceTurn(tid, sid, b"", language="en"))
            ev1 = next(stream)
            ev2 = next(stream)
            assert ev1.kind == "text_delta"
            assert ev2.kind == "audio_chunk"

            # All 4 subsystems are now simultaneously active:
            # 1) audio_queue has 4 queued frames
            # 2) interlocutor generation is mid-stream
            # 3) QwenTtsHttpSynthesizer is mid-stream
            # 4) VoiceTurnSseClient -> FastAPI /v1/voice/turn -> SQLite lease is live
            barge_t0 = time.perf_counter()
            result = controller.barge_in(sid, tid)

            # Drain/close client handles so underlying HTTP responses & ASGI task complete.
            if interlocutor.active_pcm_stream is not None:
                list(interlocutor.active_pcm_stream)
            if interlocutor.active_sse_stream is not None:
                list(interlocutor.active_sse_stream)
            assert list(stream) == []
            lease_done_ms = (time.perf_counter() - barge_t0) * 1000.0
            lease_release_latencies_ms.append(lease_done_ms)

            # Verify strict 1 -> 2 -> 3 trace ordering
            assert len(stage_traces) == 4
            assert stage_traces[0][0] == "stop_queued_audio"
            assert {stage_traces[1][0], stage_traces[2][0]} == {
                "cancel_generation",
                "cancel_vocoder",
            }
            assert stage_traces[3][0] == "cancel_orchestrator_call"
            assert stage_traces[0][1] <= stage_traces[1][1]
            assert stage_traces[0][1] <= stage_traces[2][1]
            assert stage_traces[1][1] <= stage_traces[3][1]
            assert stage_traces[2][1] <= stage_traces[3][1]

            # Verify clean release of audio queue, streams, SQLite leases, and no false circuit trips
            assert audio_queue.pending_frames(sid, tid) == 0
            assert controller.has_active_turn is False
            assert result.has_strict_stage_order() is True
            assert result.completed_cleanly is True
            assert result.turn_released is True
            assert result.circuit_tripped is False
            assert result.total_cancel_ms < 50.0
            assert lease_done_ms < 50.0
            assert active_llm_streams[-1].done_event.wait(timeout=1.0)
            assert active_llm_streams[-1].closed is True

            # Real SQLite store: zero active leases & zero assistant messages persisted
            lease_rec = store.leases.get(sid)
            assert lease_rec is not None and lease_rec.released_at is not None
            assert not lease_rec.is_live(time.time())
            assistant_rows = [
                m for m in store.get_conversation_turns(sid) if m.role == "assistant"
            ]
            assert assistant_rows == []

            # Circuit breaker untouched
            assert controller.health_status()["circuit_state"] == "closed"
            assert controller.health_status()["degraded"] is False
            assert tracker.is_available("voice:interlocutor") is True

            results.append(result)

        # Verify zero leaked asyncio tasks across all N trials
        assert runner.active_tasks() == baseline_tasks
    finally:
        orchestrator_http.close()
        tts_http.close()
        runner.close()
        reset_features()

    summary = summarize_barge_in_latencies(results)
    sorted_lease = sorted(lease_release_latencies_ms)
    lease_summary = {
        "p50_ms": round(sorted_lease[max(1, (50 * len(sorted_lease) + 99) // 100) - 1], 4),
        "p95_ms": round(sorted_lease[max(1, (95 * len(sorted_lease) + 99) // 100) - 1], 4),
        "max_ms": round(sorted_lease[-1], 4),
        "min_ms": round(sorted_lease[0], 4),
    }
    return summary, lease_summary


def test_cs23_simulated_overlap_barge_in_latency_n25_under_50ms(
    monkeypatch: pytest.MonkeyPatch, real_store: SQLiteSessionStore
):
    summary, lease_summary = run_simulated_overlap_barge_in_benchmark(
        real_store, monkeypatch, trials=25
    )

    assert summary.count == 25
    assert summary.all_ordered is True
    assert summary.all_clean is True
    assert summary.p50_ms < 50.0
    assert summary.p95_ms < 50.0
    assert summary.max_ms < 50.0
    assert lease_summary["max_ms"] < 50.0


def test_cs23_cascade_backend_simulated_overlap_barge_in_clean_release(
    monkeypatch: pytest.MonkeyPatch, real_store: SQLiteSessionStore
):
    """Also verify barge-in during active CascadeBackend PCM playback over live ASGI SSE."""
    runner = _AsgiLoopRunner()
    baseline_tasks = runner.active_tasks()
    sid = "cs23-cascade-overlap"
    tid = "cs23-cascade-turn-1"
    real_store.ensure_session(sid)

    def llm_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_StreamingMockLlmSSE(["cascade ", "spoken ", "answer."], inter_chunk_delay_s=0.0),
        )

    prims = _build_streaming_primitives(monkeypatch, llm_handler)
    app = _build_voice_app(monkeypatch, real_store, lambda **_kw: prims)

    def tts_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(
            200,
            headers={"content-type": "audio/pcm"},
            stream=_StreamingMockPcm(chunk_count=30, inter_chunk_delay_s=0.004),
        )

    orchestrator_http = httpx.Client(
        transport=_AsgiStreamingTransport(app, runner), timeout=10.0
    )
    tts_http = httpx.Client(transport=httpx.MockTransport(tts_handler), timeout=10.0)
    audio_queue = _ActiveAudioQueue()
    cascade = CascadeBackend(
        SimpleNamespace(transcribe=lambda *_a, **_kw: "hi", health=lambda: True),
        VoiceTurnSseClient(orchestrator_http),
        QwenTtsHttpSynthesizer(tts_http),
        tts_text_normalization=False,
        tts_respell=False,
    )
    controller = VoiceController(cascade, audio_queue)

    try:
        audio_queue.enqueue(sid, tid, b"\x02\x00" * 160)
        stream = controller.respond(VoiceTurn(tid, sid, b"", transcript="hello", language="en"))
        events_before: list[VoiceEvent] = []
        for ev in stream:
            events_before.append(ev)
            if ev.kind == "audio_chunk":
                break
        assert events_before[-1].kind == "audio_chunk"

        result = controller.barge_in(sid, tid)
        assert list(stream) == []
        assert result.has_strict_stage_order() is True
        assert result.completed_cleanly is True
        assert result.total_cancel_ms < 50.0
        assert audio_queue.pending_frames(sid, tid) == 0
        assert controller.has_active_turn is False
        assert runner.active_tasks() == baseline_tasks
    finally:
        orchestrator_http.close()
        tts_http.close()
        runner.close()
        reset_features()
