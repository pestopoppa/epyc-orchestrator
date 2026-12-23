"""CS-14 — End-to-end real token streaming verification (unit + async ASGI integration).

Proves end-to-end streaming through the real production stack:
  LlamaServerBackend (httpx.MockTransport chunked SyncByteStream)
    -> CachingBackend.infer_stream_text
    -> LLMPrimitives._call_caching_backend (_on_chunk_guarded / _on_chunk_tap / _cancel_only)
    -> _real_call_single -> _real_call_impl -> _real_call
    -> _llm_call_impl / chat_completion_call -> llm_call
    -> async Queue + loop.call_soon_threadsafe bridge
    -> FastAPI StreamingResponse (ASGI live send() boundary)

Covers:
  1. Chunk-sink threading via both explicit ``on_chunk`` and ``ContextVar``
     (``chunk_sink`` / ``request_context(on_chunk=...)``), precedence, reset,
     ``output_cap`` enforcement, and all three ``_call_caching_backend`` closures.
  2. Async queue bridge direct-on-loop and worker-thread ``call_soon_threadsafe``
     delivery, bounded backpressure, immediate cancellation wake-up, and closed-loop
     safety for both ``voice._thread_chunks`` and ``openai_compat._iter_thread_call_chunks``.
  3. End-to-end TTFT < 50 ms AND strict pre-completion arrival (client receives chunk 1
     strictly before backend emits chunk 2 after a 100-120 ms inter-chunk delay, plus
     a deterministic barrier proving zero full-response buffering) for:
       - ``POST /v1/voice/turn``
       - ``POST /v1/chat/completions`` (``x_disable_repl=True``, ``stream=True``)
       - ``POST /v1/chat/completions`` (``x_tool_mode="client"``, ``stream=True``)
  4. Zero post-hoc character replay (both when chunks stream and on zero-chunk legacy
     fallback), inline ``<think>`` streaming filter in ``client_mode``, ``REPL``
     non-streaming rule, error propagation (including real ``LLMPrimitives`` in-band
     ``[ERROR: ...]`` handling on voice & ``/v1``), and disconnect/cancel cleanup.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import json
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock

from fastapi import FastAPI
import httpx
import pytest

from src.api.dependencies import dep_app_state, dep_session_store
from src.api.routes import openai_compat, voice
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.features import reset_features
from src.inference.prefix_cache import CachingBackend, PrefixRouter
from src.llm_primitives import LLMPrimitives
from src.llm_primitives.config import LLMPrimitivesConfig
from src.model_server import InferenceResult


# ── Fake chunked SSE stream & real backend/primitives harness ────────────────


class _DelayedChunkedSSEStream(httpx.SyncByteStream):
    """Deterministic local SSE byte stream with explicit inter-chunk delays and optional barrier."""

    def __init__(
        self,
        chunks: list[str],
        *,
        chat_format: bool = False,
        inter_chunk_delays_s: list[float] | None = None,
        wait_after_first: threading.Event | None = None,
        fail_after_chunk_index: int | None = None,
        fail_exc: Exception | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self._chat_format = chat_format
        self._delays = list(inter_chunk_delays_s or [0.0] * len(chunks))
        self._wait_after_first = wait_after_first
        self._fail_after_chunk_index = fail_after_chunk_index
        self._fail_exc = fail_exc
        self.emit_times: list[float] = []
        self.done_time: float | None = None
        self.closed = False
        self.aborted_early = False

    def __iter__(self):
        try:
            for idx, chunk in enumerate(self._chunks):
                if idx > 0 and idx - 1 < len(self._delays) and self._delays[idx - 1] > 0:
                    time.sleep(self._delays[idx - 1])
                if self.closed:
                    self.aborted_early = True
                    return
                self.emit_times.append(time.perf_counter())
                if self._chat_format:
                    payload = {
                        "id": "chatcmpl-local",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                    }
                else:
                    payload = {"content": chunk, "stop": False}
                yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")

                if idx == 0 and self._wait_after_first is not None:
                    if not self._wait_after_first.wait(timeout=2.0):
                        raise AssertionError(
                            "Client did not receive chunk 1 before barrier timeout "
                            "(streaming is buffered/replayed post-completion!)"
                        )

                if self._fail_after_chunk_index is not None and idx == self._fail_after_chunk_index:
                    raise (self._fail_exc or RuntimeError("synthetic mid-stream failure"))

            if self._chat_format:
                final_payload = {
                    "id": "chatcmpl-local",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": len(self._chunks),
                        "total_tokens": 12 + len(self._chunks),
                    },
                }
                yield f"data: {json.dumps(final_payload)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
            else:
                stop_payload = {
                    "content": "",
                    "stop": True,
                    "stop_type": "eos",
                    "tokens_predicted": len(self._chunks),
                    "tokens_evaluated": 12,
                    "timings": {
                        "prompt_n": 12,
                        "cache_n": 0,
                        "prompt_ms": 1.0,
                        "predicted_n": len(self._chunks),
                        "predicted_ms": 10.0,
                        "predicted_per_second": 100.0,
                    },
                }
                yield f"data: {json.dumps(stop_payload)}\n\n".encode("utf-8")
        finally:
            self.done_time = time.perf_counter()

    def close(self) -> None:
        self.closed = True


def _stub_local_locks_and_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep host flock files and global contention gate untouched in unit tests."""
    from src.scheduling import contention_gate

    admit_decision = SimpleNamespace(
        admitted=True,
        decision="admit",
        waited_s=0.0,
        blocking_roles=[],
        reason="test_admit",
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


def _build_real_streaming_primitives(
    monkeypatch: pytest.MonkeyPatch,
    stream_factory: Callable[[httpx.Request], httpx.Response],
    *,
    role: str = "frontdoor",
    use_chat_completions: bool = False,
    output_cap: int = 8192,
) -> LLMPrimitives:
    """Build a real LLMPrimitives -> CachingBackend -> LlamaServerBackend over MockTransport."""
    _stub_local_locks_and_gate(monkeypatch)
    server_url = "http://127.0.0.1:18080"
    llama_backend = LlamaServerBackend(
        ServerConfig(
            base_url=server_url,
            timeout=30,
            num_slots=2,
            use_chat_completions=use_chat_completions,
        )
    )
    llama_backend.client.close()
    llama_backend.client = httpx.Client(
        base_url=server_url,
        transport=httpx.MockTransport(stream_factory),
        timeout=30.0,
    )
    caching_backend = CachingBackend(llama_backend, PrefixRouter(num_slots=2))
    prims = LLMPrimitives(
        mock_mode=False,
        config=LLMPrimitivesConfig(output_cap=output_cap),
    )
    prims.server_urls = {role: server_url}
    prims._backends[role] = caching_backend
    return prims


# ── Live unbuffered ASGI streaming harness ───────────────────────────────────


async def _asgi_stream_post(
    app: FastAPI,
    path: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    on_body_chunk: Callable[[bytes], bool | None] | None = None,
) -> tuple[int, list[tuple[float, bytes]]]:
    """Invoke a FastAPI ASGI app directly and capture exact per-chunk arrival timestamps.

    Unlike ``httpx.ASGITransport`` (which buffers the whole body before returning),
    driving ``app(scope, receive, send)`` records ``time.perf_counter()`` on every
    ``http.response.body`` event as soon as ``StreamingResponse`` yields it.

    If ``on_body_chunk(raw_bytes)`` returns ``True``, simulates an immediate client
    disconnect (``http.disconnect``).
    """
    raw_body = json.dumps(body).encode("utf-8")
    req_headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(raw_body)).encode("ascii")),
    ]
    for k, v in (headers or {}).items():
        req_headers.append((k.lower().encode("ascii"), v.encode("utf-8")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": req_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    sent_body = False
    disconnect_event = asyncio.Event()
    status_code = 0
    chunks: list[tuple[float, bytes]] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        msg_type = message["type"]
        if msg_type == "http.response.start":
            status_code = int(message["status"])
        elif msg_type == "http.response.body":
            data = message.get("body", b"")
            if data:
                ts = time.perf_counter()
                chunks.append((ts, data))
                if on_body_chunk is not None and on_body_chunk(data):
                    disconnect_event.set()
            if not message.get("more_body", False):
                disconnect_event.set()

    await app(scope, receive, send)
    return status_code, chunks


def _parse_voice_sse_frame(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    text = raw.decode("utf-8")
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        kind = ""
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                kind = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if kind and data is not None:
            events.append((kind, data))
    return events


def _parse_v1_sse_frame(raw: bytes) -> list[str | dict[str, Any]]:
    items: list[str | dict[str, Any]] = []
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            items.append("[DONE]")
        else:
            items.append(json.loads(payload))
    return items


class _MinimalLeaseManager:
    def __init__(self) -> None:
        self.released: list[int] = []
        self.held = False
        self.worker_finished_at_release: list[bool] = []
        self.worker_done_event: threading.Event | None = None

    def acquire(self, session_id: str, *, ttl_s: float, wait_s: float, label: str):
        self.held = True
        return SimpleNamespace(session_id=session_id, fencing_token=42, ttl_s=ttl_s)

    def heartbeat(self, lease):
        return lease

    def release(self, lease) -> None:
        self.released.append(lease.fencing_token)
        self.held = False
        if self.worker_done_event is not None:
            self.worker_finished_at_release.append(self.worker_done_event.is_set())


class _MinimalVoiceStore:
    def __init__(self) -> None:
        self.leases = _MinimalLeaseManager()
        self.messages: list[tuple[str, str, dict[str, Any]]] = []

    def get_session(self, session_id: str):
        return SimpleNamespace(id=session_id)

    def get_conversation_summary(self, session_id: str):
        return None

    def get_messages(self, session_id: str, *, limit: int = 200):
        return []

    def append_message(self, session_id: str, turn_id: str, role: str, text: str, **kwargs):
        self.messages.append((role, text, kwargs))
        return SimpleNamespace(id=len(self.messages))


# ── 1. Unit tests: chunk-sink threading (ContextVar + explicit forwarding) ───


def test_primitives_chunk_sink_contextvar_and_explicit_forwarding(monkeypatch):
    """Both explicit on_chunk and ContextVar chunk_sink flow through the full call chain."""
    streams: list[_DelayedChunkedSSEStream] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        stream = _DelayedChunkedSSEStream(["Alpha ", "Beta ", "Gamma"])
        streams.append(stream)
        return httpx.Response(200, stream=stream)

    prims = _build_real_streaming_primitives(monkeypatch, handler)

    # (a) Explicit on_chunk parameter
    explicit_chunks: list[str] = []
    out_explicit = prims.llm_call("hello", role="frontdoor", skip_suffix=True, on_chunk=explicit_chunks.append)
    assert out_explicit == "Alpha Beta Gamma"
    assert explicit_chunks == ["Alpha ", "Beta ", "Gamma"]

    # (b) ContextVar chunk_sink without passing on_chunk explicitly
    ctx_chunks: list[str] = []
    ctx_sink = ctx_chunks.append
    with prims.chunk_sink(ctx_sink):
        assert prims.get_chunk_sink() is ctx_sink
        out_ctx = prims.llm_call("hello", role="frontdoor", skip_suffix=True)
    assert prims.get_chunk_sink() is None
    assert out_ctx == "Alpha Beta Gamma"
    assert ctx_chunks == ["Alpha ", "Beta ", "Gamma"]

    # (c) request_context(on_chunk=...) binds and resets ContextVar cleanly
    req_ctx_chunks: list[str] = []
    req_ctx_sink = req_ctx_chunks.append
    with prims.request_context(session_id="ses-ctx", on_chunk=req_ctx_sink):
        assert prims.get_chunk_sink() is req_ctx_sink
        out_req = prims.llm_call("hello", role="frontdoor", skip_suffix=True)
    assert prims.get_chunk_sink() is None
    assert out_req == "Alpha Beta Gamma"
    assert req_ctx_chunks == ["Alpha ", "Beta ", "Gamma"]

    # (d) Explicit on_chunk overrides an active ContextVar chunk_sink
    outer_chunks: list[str] = []
    override_chunks: list[str] = []
    with prims.chunk_sink(outer_chunks.append):
        out_override = prims.llm_call(
            "hello", role="frontdoor", skip_suffix=True, on_chunk=override_chunks.append
        )
    assert out_override == "Alpha Beta Gamma"
    assert outer_chunks == []
    assert override_chunks == ["Alpha ", "Beta ", "Gamma"]

    # (e) Direct entry at _real_call and _call_caching_backend resolves ContextVar
    direct_chunks: list[str] = []
    with prims.chunk_sink(direct_chunks.append):
        out_direct = prims._real_call("hello", "frontdoor")
    assert out_direct == "Alpha Beta Gamma"
    assert direct_chunks == ["Alpha ", "Beta ", "Gamma"]

    caching_chunks: list[str] = []
    with prims.chunk_sink(caching_chunks.append):
        out_caching = prims._call_caching_backend(prims._backends["frontdoor"], "hello", "frontdoor")
    assert out_caching == "Alpha Beta Gamma"
    assert caching_chunks == ["Alpha ", "Beta ", "Gamma"]


def test_primitives_chunk_sink_respects_output_cap(monkeypatch):
    """ContextVar-bound chunk sinks enforce the exact same output_cap clipping as explicit on_chunk."""

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_DelayedChunkedSSEStream(["12345", "67890", "ABCDE"]))

    prims = _build_real_streaming_primitives(monkeypatch, handler, output_cap=8)
    received: list[str] = []
    with prims.chunk_sink(received.append):
        out = prims.llm_call("hello", role="frontdoor", skip_suffix=True)

    assert "".join(received) == "12345678"
    assert out.startswith("12345678\n[... truncated at 8 chars")


@pytest.mark.parametrize(
    ("tap_active", "tap_stream_role", "closure_name"),
    [
        (True, True, "_on_chunk_guarded"),
        (True, False, "_on_chunk_tap"),
        (False, False, "_cancel_only"),
    ],
)
def test_call_caching_backend_all_three_closures_forward_chunks_live(
    monkeypatch, tap_active: bool, tap_stream_role: bool, closure_name: str
):
    """All three _call_caching_backend streaming closures forward chunks immediately into the sink."""
    from contextlib import contextmanager

    class _DummyTap:
        def __init__(self) -> None:
            self.chunks: list[str] = []
            self.response: str | None = None

        def write_chunk(self, content: str) -> None:
            self.chunks.append(content)

        def write_response(self, content: str) -> None:
            self.response = content

        def write_timings(self, *_args, **_kwargs) -> None:
            pass

        def set_metadata(self, **_kwargs) -> None:
            pass

    tap = _DummyTap()

    @contextmanager
    def _fake_tap_section(*_args, **_kwargs):
        yield tap

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_DelayedChunkedSSEStream(["one ", "two ", "three"]))

    prims = _build_real_streaming_primitives(monkeypatch, handler)
    monkeypatch.setattr("src.inference_tap.is_active", lambda: tap_active)
    monkeypatch.setattr("src.inference_tap.should_stream_role", lambda _role: tap_stream_role)
    monkeypatch.setattr("src.inference_tap.tap_section", _fake_tap_section)

    seen_closure_names: list[str] = []
    real_backend = prims._backends["frontdoor"]
    orig_stream = real_backend.infer_stream_text

    def spy_stream(role_config, request, on_chunk=None):
        seen_closure_names.append(getattr(on_chunk, "__name__", ""))
        return orig_stream(role_config, request, on_chunk=on_chunk)

    monkeypatch.setattr(real_backend, "infer_stream_text", spy_stream)

    received: list[str] = []
    with prims.chunk_sink(received.append):
        out = prims.llm_call("ping", role="frontdoor", skip_suffix=True)

    assert out == "one two three"
    assert received == ["one ", "two ", "three"]
    assert seen_closure_names == [closure_name]
    if tap_active and tap_stream_role:
        assert tap.chunks == ["one ", "two ", "three"]


# ── 2. Unit tests: async queue bridge mechanics & backpressure ───────────────


def test_async_queue_bridge_backpressure_and_fast_cancel_unblock():
    """Bounded backpressure pauses producer at maxsize and unblocks immediately on aclose()."""

    async def scenario():
        cancelled = threading.Event()
        worker_entered_backpressure = threading.Event()
        worker_exited = threading.Event()
        produced = 0

        def call(on_chunk):
            nonlocal produced
            for i in range(10):
                if i == 2:
                    worker_entered_backpressure.set()
                on_chunk(f"tok-{i} ")
                produced += 1
                if cancelled.is_set():
                    break
            worker_exited.set()
            return "done"

        stream = openai_compat._iter_thread_call_chunks(call, cancel_event=cancelled, maxsize=2)
        first = await anext(stream)
        assert first == ("chunk", "tok-0 ")
        assert worker_entered_backpressure.wait(timeout=1.0)
        t0 = time.perf_counter()
        await stream.aclose()
        close_ms = (time.perf_counter() - t0) * 1000.0
        assert cancelled.is_set()
        assert worker_exited.is_set()
        assert produced < 10
        assert close_ms < 200.0

    asyncio.run(scenario())


def test_async_queue_bridge_non_text_chunk_raises_type_error():
    """Non-string chunks propagate TypeError cleanly through both bridges."""

    async def scenario():
        cancelled_v1 = threading.Event()
        stream_v1 = openai_compat._iter_thread_call_chunks(
            lambda on_chunk: on_chunk(123),  # type: ignore[arg-type]
            cancel_event=cancelled_v1,
        )
        kind, val = await anext(stream_v1)
        assert kind == "error"
        assert isinstance(val, TypeError)
        await stream_v1.aclose()

        cancelled_voice = threading.Event()

        async def never_disconnected():
            return False

        stream_voice = voice._thread_chunks(
            lambda on_chunk: on_chunk(456),  # type: ignore[arg-type]
            cancel_event=cancelled_voice,
            request=SimpleNamespace(is_disconnected=never_disconnected),  # type: ignore[arg-type]
            deadline_s=asyncio.get_running_loop().time() + 2.0,
        )
        kind_v, val_v = await anext(stream_voice)
        assert kind_v == "error"
        assert isinstance(val_v, TypeError)
        await stream_voice.aclose()

    asyncio.run(scenario())


# ── 3. Async ASGI integration: voice route TTFT < 50 ms & pre-completion ─────


def test_voice_route_end_to_end_real_streaming_ttft_under_50ms(monkeypatch):
    """Voice route delivers first SSE token < 50 ms after backend emits it and BEFORE chunk 2."""
    import src.llm_primitives as lp_mod

    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    reset_features()
    client_saw_first = threading.Event()
    active_streams: list[_DelayedChunkedSSEStream] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        stream = _DelayedChunkedSSEStream(
            ["Good ", "morning, ", "operator."],
            inter_chunk_delays_s=[0.12, 0.08],
            wait_after_first=client_saw_first,
        )
        active_streams.append(stream)
        return httpx.Response(200, stream=stream)

    real_prims = _build_real_streaming_primitives(
        monkeypatch, handler, role="architect_critic"
    )
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: set())
    monkeypatch.setattr(lp_mod, "LLMPrimitives", lambda **_kw: real_prims)

    store = _MinimalVoiceStore()
    app = FastAPI()
    app.include_router(voice.router, prefix="/v1")
    registry_stub = SimpleNamespace(
        get_role=lambda role: None,
        get_role_defaults=lambda role: (2048, 0.0, None),
    )
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=registry_stub, health_tracker=None, admission=None
    )
    app.dependency_overrides[dep_session_store] = lambda: store

    first_delta_client_time: list[float] = []

    def on_body(raw: bytes) -> bool:
        for kind, _payload in _parse_voice_sse_frame(raw):
            if kind == "answer.delta" and not first_delta_client_time:
                first_delta_client_time.append(time.perf_counter())
                client_saw_first.set()
        return False

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {"session_id": "ses-voice-cs14", "user_request": "Greet me", "cancel_token": "tok-1"},
                on_body_chunk=on_body,
            )
        )
    finally:
        reset_features()

    assert status == 200
    assert len(active_streams) == 1
    backend_stream = active_streams[0]
    assert len(backend_stream.emit_times) == 3
    assert len(first_delta_client_time) == 1

    ttft_ms = (first_delta_client_time[0] - backend_stream.emit_times[0]) * 1000.0
    assert ttft_ms < 50.0, f"Voice TTFT delta exceeded 50 ms budget: {ttft_ms:.2f} ms"
    assert first_delta_client_time[0] < backend_stream.emit_times[1], (
        "Client must receive chunk 1 strictly before backend emits chunk 2"
    )
    assert backend_stream.done_time is not None
    assert first_delta_client_time[0] < backend_stream.done_time

    events = [evt for _ts, raw in raw_frames for evt in _parse_voice_sse_frame(raw)]
    delta_texts = [payload["text"] for kind, payload in events if kind == "answer.delta"]
    assert delta_texts == ["Good ", "morning, ", "operator."], (
        "Voice deltas must match real backend chunks (no post-hoc character replay)"
    )
    assert events[-1][0] == "done"
    assert events[-1][1]["cancel_token"] == "tok-1"
    assert [payload["sequence"] for _kind, payload in events] == list(range(1, len(events) + 1))
    assert [m[0] for m in store.messages] == ["user", "assistant"]
    assert store.messages[-1][1] == "Good morning, operator."
    assert store.leases.released == [42]


def test_voice_route_real_primitives_inband_error_emits_error_not_spoken_text(monkeypatch):
    """Real LLMPrimitives in-band [ERROR: ...] strings emit event: error and never persist."""
    import src.llm_primitives as lp_mod

    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    reset_features()

    def fail_before_chunk(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("backend down")

    real_prims = _build_real_streaming_primitives(
        monkeypatch, fail_before_chunk, role="architect_critic"
    )
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: set())
    monkeypatch.setattr(lp_mod, "LLMPrimitives", lambda **_kw: real_prims)

    store = _MinimalVoiceStore()
    app = FastAPI()
    app.include_router(voice.router, prefix="/v1")
    registry_stub = SimpleNamespace(
        get_role=lambda role: None,
        get_role_defaults=lambda role: (2048, 0.0, None),
    )
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=registry_stub, health_tracker=None, admission=None
    )
    app.dependency_overrides[dep_session_store] = lambda: store

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {"session_id": "ses-voice-err", "user_request": "Hello"},
            )
        )
    finally:
        reset_features()

    assert status == 200
    events = [evt for _ts, raw in raw_frames for evt in _parse_voice_sse_frame(raw)]
    assert all(kind != "answer.delta" for kind, _p in events)
    assert all(kind != "done" for kind, _p in events)
    assert len(events) == 1
    assert events[0][0] == "error"
    assert events[0][1]["code"] == "generation_failed"
    assert [m[0] for m in store.messages] == ["user"]
    assert store.leases.released == [42]


def test_voice_route_mid_stream_disconnect_cancels_backend_and_drains_worker(monkeypatch):
    """Disconnecting after chunk 1 aborts the backend stream via StopIteration and releases lease."""
    import src.llm_primitives as lp_mod

    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    reset_features()
    active_streams: list[_DelayedChunkedSSEStream] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        stream = _DelayedChunkedSSEStream(
            ["chunk-1 ", "chunk-2 ", "chunk-3 ", "chunk-4"],
            inter_chunk_delays_s=[0.05, 0.05, 0.05],
        )
        active_streams.append(stream)
        return httpx.Response(200, stream=stream)

    real_prims = _build_real_streaming_primitives(
        monkeypatch, handler, role="architect_critic"
    )
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: set())
    monkeypatch.setattr(lp_mod, "LLMPrimitives", lambda **_kw: real_prims)

    store = _MinimalVoiceStore()
    app = FastAPI()
    app.include_router(voice.router, prefix="/v1")
    registry_stub = SimpleNamespace(
        get_role=lambda role: None,
        get_role_defaults=lambda role: (2048, 0.0, None),
    )
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=registry_stub, health_tracker=None, admission=None
    )
    app.dependency_overrides[dep_session_store] = lambda: store

    def disconnect_on_first_delta(raw: bytes) -> bool:
        return any(kind == "answer.delta" for kind, _p in _parse_voice_sse_frame(raw))

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {"session_id": "ses-voice-cancel", "user_request": "Stream long reply"},
                on_body_chunk=disconnect_on_first_delta,
            )
        )
    finally:
        reset_features()

    assert status == 200
    events = [evt for _ts, raw in raw_frames for evt in _parse_voice_sse_frame(raw)]
    assert any(kind == "answer.delta" and payload["text"] == "chunk-1 " for kind, payload in events)
    assert all(kind != "done" for kind, _p in events)
    assert [m[0] for m in store.messages] == ["user"]
    assert store.leases.released == [42]
    assert active_streams[0].closed is True


# ── 4. Async ASGI integration: /v1 disable_repl & client_mode TTFT < 50 ms ──


def _make_v1_app(monkeypatch: pytest.MonkeyPatch, primitives: Any) -> FastAPI:
    import src.llm_primitives as lp_mod

    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    reset_features()
    monkeypatch.setattr(lp_mod, "LLMPrimitives", lambda **_kw: primitives)
    app = FastAPI()
    app.include_router(openai_compat.router, prefix="/v1")
    registry_stub = SimpleNamespace(
        get_role=lambda role: None,
        get_role_defaults=lambda role: (1024, 0.0, None),
    )
    state_stub = SimpleNamespace(
        registry=registry_stub,
        health_tracker=None,
        admission=None,
        tool_registry=None,
        script_registry=None,
        config=None,
        progress_logger=None,
        hybrid_router=None,
        _real_primitives=None,
    )
    app.dependency_overrides[dep_app_state] = lambda: state_stub
    app.dependency_overrides[dep_session_store] = lambda: None
    return app


def test_v1_disable_repl_end_to_end_real_streaming_ttft_under_50ms(monkeypatch):
    """/v1 with x_disable_repl=True delivers chunk 1 < 50 ms after backend emit and BEFORE chunk 2."""
    client_saw_first = threading.Event()
    active_streams: list[_DelayedChunkedSSEStream] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        stream = _DelayedChunkedSSEStream(
            ["First ", "real ", "streamed ", "answer."],
            inter_chunk_delays_s=[0.12, 0.06, 0.06],
            wait_after_first=client_saw_first,
        )
        active_streams.append(stream)
        return httpx.Response(200, stream=stream)

    real_prims = _build_real_streaming_primitives(monkeypatch, handler)
    app = _make_v1_app(monkeypatch, real_prims)

    first_content_client_time: list[float] = []

    def on_body(raw: bytes) -> bool:
        for item in _parse_v1_sse_frame(raw):
            if isinstance(item, dict):
                choices = item.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    if not first_content_client_time:
                        first_content_client_time.append(time.perf_counter())
                        client_saw_first.set()
        return False

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/chat/completions",
                {
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Say hello"}],
                    "x_disable_repl": True,
                    "stream": True,
                },
                on_body_chunk=on_body,
            )
        )
    finally:
        reset_features()

    assert status == 200
    assert len(active_streams) == 1
    backend_stream = active_streams[0]
    assert len(backend_stream.emit_times) == 4
    assert len(first_content_client_time) == 1

    ttft_ms = (first_content_client_time[0] - backend_stream.emit_times[0]) * 1000.0
    assert ttft_ms < 50.0, f"/v1 disable_repl TTFT delta exceeded 50 ms budget: {ttft_ms:.2f} ms"
    assert first_content_client_time[0] < backend_stream.emit_times[1]
    assert backend_stream.done_time is not None
    assert first_content_client_time[0] < backend_stream.done_time

    items = [item for _ts, raw in raw_frames for item in _parse_v1_sse_frame(raw)]
    assert items[-1] == "[DONE]"
    content_deltas = [
        item["choices"][0]["delta"]
        for item in items
        if isinstance(item, dict)
        and (item.get("choices") or [])
        and "content" in (item["choices"][0].get("delta") or {})
    ]
    assert [d["content"] for d in content_deltas] == ["First ", "real ", "streamed ", "answer."]
    assert content_deltas[0]["role"] == "assistant"
    assert all("role" not in d for d in content_deltas[1:])
    finish_chunks = [
        item for item in items
        if isinstance(item, dict)
        and (item.get("choices") or [])
        and item["choices"][0].get("finish_reason") == "stop"
    ]
    assert len(finish_chunks) == 1


def test_v1_client_mode_end_to_end_real_streaming_ttft_under_50ms(monkeypatch):
    """/v1 with x_tool_mode='client' delivers chunk 1 < 50 ms after backend emit and BEFORE chunk 2."""
    client_saw_first = threading.Event()
    active_streams: list[_DelayedChunkedSSEStream] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        stream = _DelayedChunkedSSEStream(
            ["Client ", "mode ", "live."],
            chat_format=True,
            inter_chunk_delays_s=[0.12, 0.08],
            wait_after_first=client_saw_first,
        )
        active_streams.append(stream)
        return httpx.Response(200, stream=stream)

    real_prims = _build_real_streaming_primitives(
        monkeypatch, handler, use_chat_completions=True
    )
    app = _make_v1_app(monkeypatch, real_prims)

    first_content_client_time: list[float] = []

    def on_body(raw: bytes) -> bool:
        for item in _parse_v1_sse_frame(raw):
            if isinstance(item, dict):
                choices = item.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    if not first_content_client_time:
                        first_content_client_time.append(time.perf_counter())
                        client_saw_first.set()
        return False

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/chat/completions",
                {
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Stream in client mode"}],
                    "x_tool_mode": "client",
                    "x_session_id": "ses_cs14_client",
                    "stream": True,
                },
                on_body_chunk=on_body,
            )
        )
    finally:
        reset_features()

    assert status == 200
    assert len(active_streams) == 1
    backend_stream = active_streams[0]
    assert len(backend_stream.emit_times) == 3
    assert len(first_content_client_time) == 1

    ttft_ms = (first_content_client_time[0] - backend_stream.emit_times[0]) * 1000.0
    assert ttft_ms < 50.0, f"/v1 client_mode TTFT delta exceeded 50 ms budget: {ttft_ms:.2f} ms"
    assert first_content_client_time[0] < backend_stream.emit_times[1]
    assert backend_stream.done_time is not None
    assert first_content_client_time[0] < backend_stream.done_time

    items = [item for _ts, raw in raw_frames for item in _parse_v1_sse_frame(raw)]
    assert items[-1] == "[DONE]"
    contents = [
        item["choices"][0]["delta"]["content"]
        for item in items
        if isinstance(item, dict)
        and (item.get("choices") or [])
        and "content" in (item["choices"][0].get("delta") or {})
    ]
    assert contents == ["Client ", "mode ", "live."]


def test_v1_client_mode_streaming_strips_inline_think_without_integrity_error(monkeypatch):
    """Inline <think>...</think> streamed in client_mode is filtered cleanly without 502 error."""

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_DelayedChunkedSSEStream(
                ["<thi", "nk>hidden plan", "</thi", "nk>  Public ", "answer."],
                chat_format=True,
            ),
        )

    real_prims = _build_real_streaming_primitives(
        monkeypatch, handler, use_chat_completions=True
    )
    app = _make_v1_app(monkeypatch, real_prims)

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/chat/completions",
                {
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Think then answer"}],
                    "x_tool_mode": "client",
                    "x_session_id": "ses_cs14_think",
                    "stream": True,
                },
            )
        )
    finally:
        reset_features()

    assert status == 200
    items = [item for _ts, raw in raw_frames for item in _parse_v1_sse_frame(raw)]
    assert items[-1] == "[DONE]"
    assert not any(isinstance(i, dict) and "error" in i for i in items)
    contents = [
        i["choices"][0]["delta"]["content"]
        for i in items
        if isinstance(i, dict)
        and (i.get("choices") or [])
        and "content" in (i["choices"][0].get("delta") or {})
    ]
    reasonings = [
        i["choices"][0]["delta"]["reasoning_content"]
        for i in items
        if isinstance(i, dict)
        and (i.get("choices") or [])
        and "reasoning_content" in (i["choices"][0].get("delta") or {})
    ]
    assert contents == ["Public ", "answer."]
    assert reasonings == ["hidden plan"]


def test_v1_zero_chunk_legacy_backend_emits_single_delta_never_char_replay(monkeypatch):
    """A backend with no streaming API emits one complete delta, never per-character replay."""
    _stub_local_locks_and_gate(monkeypatch)

    class _BatchOnlyBackend:
        def infer(self, role_config, request):
            return InferenceResult(
                role=role_config.name,
                output="Batch only answer without streaming.",
                tokens_generated=6,
                generation_speed=100.0,
                elapsed_time=0.01,
                success=True,
                output_tokens_reported=6,
                output_tokens_source="llama_server:/completion.tokens_predicted",
                prompt_tokens=8,
            )

    prims = LLMPrimitives(mock_mode=False)
    prims.server_urls = {"frontdoor": "http://127.0.0.1:18080"}
    prims._backends["frontdoor"] = _BatchOnlyBackend()
    app = _make_v1_app(monkeypatch, prims)

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/chat/completions",
                {
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "x_disable_repl": True,
                    "stream": True,
                },
            )
        )
    finally:
        reset_features()

    assert status == 200
    items = [item for _ts, raw in raw_frames for item in _parse_v1_sse_frame(raw)]
    contents = [
        i["choices"][0]["delta"]["content"]
        for i in items
        if isinstance(i, dict)
        and (i.get("choices") or [])
        and "content" in (i["choices"][0].get("delta") or {})
    ]
    assert contents == ["Batch only answer without streaming."], (
        "Zero-chunk fallback must emit one single delta, never character-by-character replay"
    )


def test_v1_repl_branch_never_streams_final_code_and_emits_single_final_delta(monkeypatch):
    """REPL branch must NOT pass on_chunk / bind chunk_sink or stream FINAL(...) code."""
    seen_on_chunk: list[Any] = []
    seen_ctx_sink: list[Any] = []

    prims = MagicMock()
    prims.total_tokens_generated = 5
    prims.get_chunk_sink.return_value = None

    def repl_llm_call(prompt, **kwargs):
        seen_on_chunk.append(kwargs.get("on_chunk"))
        seen_ctx_sink.append(prims.get_chunk_sink())
        return 'FINAL("computed repl result")'

    prims.llm_call.side_effect = repl_llm_call
    app = _make_v1_app(monkeypatch, prims)

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/chat/completions",
                {
                    "model": "orchestrator",
                    "messages": [{"role": "user", "content": "Compute result"}],
                    "stream": True,
                },
            )
        )
    finally:
        reset_features()

    assert status == 200
    assert seen_on_chunk == [None]
    assert seen_ctx_sink == [None]
    items = [item for _ts, raw in raw_frames for item in _parse_v1_sse_frame(raw)]
    assert items[-1] == "[DONE]"
    contents = [
        i["choices"][0]["delta"]["content"]
        for i in items
        if isinstance(i, dict)
        and (i.get("choices") or [])
        and "content" in (i["choices"][0].get("delta") or {})
    ]
    assert contents == ["computed repl result"]


def test_v1_disable_repl_mid_stream_error_emits_terminal_error_and_done(monkeypatch):
    """Mid-stream backend failure in /v1 disable_repl emits SSE error event + [DONE]."""

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_DelayedChunkedSSEStream(
                ["partial ", "never-reached"],
                fail_after_chunk_index=0,
                fail_exc=httpx.ReadError("connection dropped"),
            ),
        )

    real_prims = _build_real_streaming_primitives(monkeypatch, handler)
    app = _make_v1_app(monkeypatch, real_prims)

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/chat/completions",
                {
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Trigger mid-stream error"}],
                    "x_disable_repl": True,
                    "stream": True,
                },
            )
        )
    finally:
        reset_features()

    assert status == 200
    items = [item for _ts, raw in raw_frames for item in _parse_v1_sse_frame(raw)]
    assert items[-1] == "[DONE]"
    contents = [
        i["choices"][0]["delta"]["content"]
        for i in items
        if isinstance(i, dict)
        and (i.get("choices") or [])
        and "content" in (i["choices"][0].get("delta") or {})
    ]
    errors = [i["error"] for i in items if isinstance(i, dict) and "error" in i]
    assert contents == ["partial "]
    assert len(errors) == 1
    assert errors[0]["type"] == "backend_error"
    assert errors[0]["code"] == 502


def test_voice_route_real_primitives_mid_stream_error_after_chunk_emits_error_and_does_not_persist(
    monkeypatch,
):
    """Mid-stream failure after chunk 1 on real LLMPrimitives emits error and never persists."""
    import src.llm_primitives as lp_mod

    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    reset_features()

    def fail_mid_stream(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_DelayedChunkedSSEStream(
                ["partial-voice ", "dropped"],
                fail_after_chunk_index=0,
                fail_exc=httpx.ReadError("mid-stream disconnect"),
            ),
        )

    real_prims = _build_real_streaming_primitives(
        monkeypatch, fail_mid_stream, role="architect_critic"
    )
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: set())
    monkeypatch.setattr(lp_mod, "LLMPrimitives", lambda **_kw: real_prims)

    store = _MinimalVoiceStore()
    app = FastAPI()
    app.include_router(voice.router, prefix="/v1")
    registry_stub = SimpleNamespace(
        get_role=lambda role: None,
        get_role_defaults=lambda role: (2048, 0.0, None),
    )
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=registry_stub, health_tracker=None, admission=None
    )
    app.dependency_overrides[dep_session_store] = lambda: store

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {"session_id": "ses-voice-mid-err", "user_request": "Hello"},
            )
        )
    finally:
        reset_features()

    assert status == 200
    events = [evt for _ts, raw in raw_frames for evt in _parse_voice_sse_frame(raw)]
    deltas = [payload["text"] for kind, payload in events if kind == "answer.delta"]
    assert deltas == ["partial-voice "]
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "generation_failed"
    assert all(kind != "done" for kind, _p in events)
    assert [m[0] for m in store.messages] == ["user"]
    assert store.leases.released == [42]


def test_v1_disable_repl_mid_stream_disconnect_cancels_backend_and_clears_trace_keys(monkeypatch):
    """Mid-stream client disconnect on /v1 aborts backend, drains worker, and clears trace keys."""
    active_streams: list[_DelayedChunkedSSEStream] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        stream = _DelayedChunkedSSEStream(
            ["chunk-1 ", "chunk-2 ", "chunk-3 ", "chunk-4"],
            inter_chunk_delays_s=[0.05, 0.05, 0.05],
        )
        active_streams.append(stream)
        return httpx.Response(200, stream=stream)

    real_prims = _build_real_streaming_primitives(monkeypatch, handler)
    app = _make_v1_app(monkeypatch, real_prims)

    def disconnect_after_first_content(raw: bytes) -> bool:
        for item in _parse_v1_sse_frame(raw):
            if isinstance(item, dict):
                choices = item.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    return True
        return False

    try:
        status, raw_frames = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/chat/completions",
                {
                    "model": "frontdoor",
                    "messages": [{"role": "user", "content": "Disconnect test"}],
                    "x_disable_repl": True,
                    "x_session_id": "ses_v1_cancel",
                    "stream": True,
                },
                on_body_chunk=disconnect_after_first_content,
            )
        )
    finally:
        reset_features()

    assert status == 200
    items = [item for _ts, raw in raw_frames for item in _parse_v1_sse_frame(raw)]
    contents = [
        i["choices"][0]["delta"]["content"]
        for i in items
        if isinstance(i, dict)
        and (i.get("choices") or [])
        and "content" in (i["choices"][0].get("delta") or {})
    ]
    assert contents[:1] == ["chunk-1 "]
    assert "[DONE]" not in items
    assert active_streams[0].closed is True
    assert real_prims.get_request_trace_keys() == {}


def test_async_queue_bridge_direct_on_loop_delivery_without_deadlock(monkeypatch):
    """When invoked on the event-loop thread, both bridges put directly without deadlocking."""

    async def scenario():
        async def run_inline(func, *args, **kwargs):
            return func(*args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", run_inline)

        cancelled_v1 = threading.Event()
        stream_v1 = openai_compat._iter_thread_call_chunks(
            lambda on_chunk: (on_chunk("A"), on_chunk("B")) and "AB",
            cancel_event=cancelled_v1,
        )
        got_v1 = [item async for item in stream_v1]
        assert got_v1 == [("chunk", "A"), ("chunk", "B"), ("result", "AB")]

        cancelled_voice = threading.Event()

        async def never_disconnected():
            return False

        stream_voice = voice._thread_chunks(
            lambda on_chunk: (on_chunk("X"), on_chunk("Y")) and "XY",
            cancel_event=cancelled_voice,
            request=SimpleNamespace(is_disconnected=never_disconnected),  # type: ignore[arg-type]
            deadline_s=asyncio.get_running_loop().time() + 2.0,
        )
        got_voice = [item async for item in stream_voice]
        assert got_voice == [("chunk", "X"), ("chunk", "Y"), ("result", "XY")]

    asyncio.run(scenario())


def test_compositional_sse_boundaries_replay_through_byte_bounded_channel():
    """Chat + voice SSE frames split at arbitrary byte boundaries reassemble exactly."""
    from src.api.streaming_bridge import ByteBoundedChannel

    frames = [b'data: {"c":"a"}\n\n', b'event: voice\ndata: {"c":"b"}\n\n', b"data: [DONE]\n\n"]
    wire = b"".join(frames)

    async def go():
        loop = asyncio.get_running_loop()
        ch = ByteBoundedChannel(loop, threading.Event(), max_buffered=7)

        def prod():
            for i in range(0, len(wire), 5):
                piece = wire[i:i + 5]
                ch.put("data", piece, len(piece), poll_s=0.01)
            ch.put("end", None)

        t = threading.Thread(target=prod)
        t.start()
        got = b""
        while True:
            kind, payload = await ch.get()
            if kind == "end":
                break
            got += payload
        t.join()
        return got

    got = asyncio.run(go())
    assert got == wire and got.endswith(b"data: [DONE]\n\n")
