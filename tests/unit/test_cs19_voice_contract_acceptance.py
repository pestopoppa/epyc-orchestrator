"""CS-19 — Voice-turn contract acceptance test suite.

Verifies all 6 acceptance pillars of the Phase-3 voice-turn contract across
real FastAPI/ASGI, real SQLiteSessionStore (with real SessionLeaseManager),
real LlamaServerBackend -> CachingBackend -> LLMPrimitives streaming pipeline
(backed by deterministic httpx.MockTransport — zero GPU/CPU inference), and
real fastmcp.Client(mcp):

  1. Streaming first-token test:
       End-to-end TTFT at the ``POST /v1/voice/turn`` SSE client boundary is
       < 50 ms after backend token-1 emission AND arrives strictly before
       subsequent delayed tokens (both ``/completion`` and ``/v1/chat/completions``
       lanes, plus inline ``<think>...</think>`` filtering).
  2. Exact-value retention through the contract:
       UUIDs, SHA-256 hex strings, file paths, negative decimals, JSON keys,
       code snippets, and numeric quantities (``391``, ``72``, ``117.8 GB/s``,
       ``$42.50``) survive verbatim across ``text``, ``display``, and
       ``spoken_text`` separation, ``VoiceTurnSseClient`` parsing, SQLite
       round-trip, and Italian TTS normalization protection, while any
       corrupted/truncated protected value fails closed.
  3. Session continuity across turns:
       Multi-turn ``/v1/voice/turn`` with ``x_session_id`` (header & body)
       persists into canonical ``SQLiteSessionStore`` (``session_messages``),
       recalls prior turns on turn 2/3, produces deterministic CS-25
       ``refresh_conversation_summary`` semantic state, injects summary +
       post-frontier tail without duplication, and enforces per-session +
       global lease-aware retention pruning cleanly (including pruning
       sessions whose real SQLite leases were released after voice turns).
  4. Cancel latency:
       Mid-stream client disconnect after chunk 1 propagates cancellation,
       aborts the backend stream, drains the worker thread, and releases the
       real SQLite session lease within tight millisecond bounds with zero
       leaked leases, zero partial assistant rows, and zero lingering asyncio
       tasks (both normal cadence and backpressure-stalled streams).
  5. No regression on ``/v1`` and ``/chat``:
       Full production FastAPI app routes ``/v1/chat/completions``,
       ``/v1/models``, and ``/chat`` remain unaffected regardless of whether
       ``voice_turn`` is OFF (default) or ON, with zero unintended writes to
       ``SQLiteSessionStore``.
  6. MCP ``orchestrator_chat`` unaffected:
       ``fastmcp.Client(mcp)`` verifies ``orchestrator_chat`` schema
       forbids voice-contract fields, rejects undeclared voice arguments,
       dispatches strictly to ``POST /chat`` with canonical ``ChatRequest``
       payload, and behaves identically with voice/session flags OFF or ON.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import json
import statistics
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import Client as FastMcpClient
import httpx
import pytest

from src import mcp_server
from src.api import app as full_app
from src.api.dependencies import dep_app_state, dep_session_store
from src.api.routes import sessions as sessions_route
from src.api.routes import voice as voice_route
from src.api.state import get_state, reset_state
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.features import Features, reset_features
from src.inference.prefix_cache import CachingBackend, PrefixRouter
from src.llm_primitives import LLMPrimitives
from src.llm_primitives.config import LLMPrimitivesConfig
from src.mcp_server import mcp as orchestrator_mcp
from src.session import ConversationSemanticState, SQLiteSessionStore
from src.voice.http_clients import VoiceTurnSseClient
from src.voice.tts_text_normalize import normalize_for_tts


# ── Exact-value acceptance corpus (zero 12-19 consecutive decimal digit runs) ──

EXACT_UUID = "550e8400-e29b-41d4-a716-4466a544b00c"
EXACT_SHA256 = "4a0e6c832bb34cb587de38574e3e163be6b14f6ff598c2e3044a1815e99526d8"
EXACT_FILE_PATH = "/workspace/repos/epyc-orchestrator/src/api/routes/voice.py"
EXACT_NEG_DECIMAL = "-0.0042"
EXACT_JSON_KEYS = '{"through_message_id": 391, "keep_recent_turns": 72}'
EXACT_CODE_SNIPPET = "def compute_bw(gb: float, s: float) -> float: return round(gb / s, 1)"
EXACT_COUNT_A = "391"
EXACT_COUNT_B = "72"
EXACT_BANDWIDTH = "117.8 GB/s"
EXACT_PRICE = "$42.50"

SPOKEN_PROTECTED_VALUES = [
    EXACT_COUNT_A,
    EXACT_COUNT_B,
    EXACT_BANDWIDTH,
    EXACT_PRICE,
    EXACT_NEG_DECIMAL,
]

ALL_EXACT_VALUES = [
    EXACT_UUID,
    EXACT_SHA256,
    EXACT_FILE_PATH,
    EXACT_NEG_DECIMAL,
    EXACT_JSON_KEYS,
    EXACT_CODE_SNIPPET,
    EXACT_COUNT_A,
    EXACT_COUNT_B,
    EXACT_BANDWIDTH,
    EXACT_PRICE,
]


# ── Deterministic streaming backend & live unbuffered ASGI harness ───────────


class _StreamingMockSSE(httpx.SyncByteStream):
    """Deterministic SSE SyncByteStream with timestamps, delays, and barrier control."""

    def __init__(
        self,
        chunks: list[str],
        *,
        chat_format: bool = False,
        inter_chunk_delays_s: list[float] | None = None,
        wait_after_first: threading.Event | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self._chat_format = chat_format
        self._delays = list(inter_chunk_delays_s or [0.0] * len(chunks))
        self._wait_after_first = wait_after_first
        self.emit_times: list[float] = []
        self.emitted_chunks: list[str] = []
        self.done_time: float | None = None
        self.close_time: float | None = None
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
                self.emitted_chunks.append(chunk)
                if self._chat_format:
                    payload = {
                        "id": "chatcmpl-cs19",
                        "object": "chat.completion.chunk",
                        "choices": [
                            {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                        ],
                    }
                else:
                    payload = {"content": chunk, "stop": False}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")

                if idx == 0 and self._wait_after_first is not None:
                    if not self._wait_after_first.wait(timeout=2.0):
                        raise AssertionError(
                            "Client did not receive chunk 1 before barrier timeout "
                            "(streaming appears buffered instead of live!)"
                        )

            if self._chat_format:
                final_payload = {
                    "id": "chatcmpl-cs19",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 16,
                        "completion_tokens": len(self._chunks),
                        "total_tokens": 16 + len(self._chunks),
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
                    "tokens_evaluated": 16,
                    "timings": {
                        "prompt_n": 16,
                        "cache_n": 0,
                        "prompt_ms": 1.0,
                        "predicted_n": len(self._chunks),
                        "predicted_ms": 8.0,
                        "predicted_per_second": 125.0,
                    },
                }
                yield f"data: {json.dumps(stop_payload)}\n\n".encode("utf-8")
        finally:
            self.done_time = time.perf_counter()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.close_time = time.perf_counter()


def _stub_local_locks_and_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep host flock files and global contention gate untouched in unit tests."""
    from src.scheduling import contention_gate

    admit_decision = SimpleNamespace(
        admitted=True,
        decision="admit",
        waited_s=0.0,
        blocking_roles=[],
        reason="cs19_test_admit",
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
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    role: str = "architect_critic",
    use_chat_completions: bool = False,
) -> LLMPrimitives:
    """Build real LLMPrimitives -> CachingBackend -> LlamaServerBackend over MockTransport."""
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
    *,
    chat_roles: set[str] | None = None,
) -> FastAPI:
    """Mount real voice + sessions routers wired to real SQLiteSessionStore."""
    import src.llm_primitives as lp_mod

    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    reset_features()
    monkeypatch.setattr(
        "src.chat_completions_roles.chat_completions_roles",
        lambda: set(chat_roles or ()),
    )
    monkeypatch.setattr(lp_mod, "LLMPrimitives", primitives_factory)

    app = FastAPI()
    app.include_router(voice_route.router, prefix="/v1")
    app.include_router(sessions_route.router)
    registry_stub = SimpleNamespace(
        get_role=lambda role: None,
        get_role_defaults=lambda role: (2048, 0.0, None),
    )
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=registry_stub, health_tracker=None, admission=None
    )
    app.dependency_overrides[dep_session_store] = lambda: store
    return app


def _parse_voice_sse(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.decode("utf-8").split("\n\n"):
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


async def _asgi_stream_post(
    app: FastAPI,
    path: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    on_body_chunk: Callable[[bytes], bool | None] | None = None,
) -> tuple[int, list[tuple[float, bytes]], float | None, float]:
    """Drive FastAPI ASGI directly, capturing live unbuffered chunk timestamps & disconnect timing."""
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
        "client": ("127.0.0.1", 51000),
        "server": ("127.0.0.1", 8000),
    }

    sent_body = False
    disconnect_event = asyncio.Event()
    status_code = 0
    chunks: list[tuple[float, bytes]] = []
    disconnect_ts: float | None = None

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code, disconnect_ts
        msg_type = message["type"]
        if msg_type == "http.response.start":
            status_code = int(message["status"])
        elif msg_type == "http.response.body":
            data = message.get("body", b"")
            if data:
                ts = time.perf_counter()
                chunks.append((ts, data))
                if on_body_chunk is not None and on_body_chunk(data):
                    if disconnect_ts is None:
                        disconnect_ts = time.perf_counter()
                    disconnect_event.set()
            if not message.get("more_body", False):
                disconnect_event.set()

    await app(scope, receive, send)
    finished_ts = time.perf_counter()
    return status_code, chunks, disconnect_ts, finished_ts


@pytest.fixture
def real_store(tmp_path):
    store = SQLiteSessionStore(
        db_path=tmp_path / "cs19_sessions.db",
        embeddings_path=tmp_path / "cs19_embeddings.npy",
    )
    yield store
    store.close()


# =============================================================================
# Pillar 1: Streaming first-token test (< 50 ms TTFT + pre-completion arrival)
# =============================================================================


def measure_voice_streaming_ttft_ms(
    monkeypatch: pytest.MonkeyPatch,
    store: SQLiteSessionStore,
    *,
    trials: int = 5,
    chunk_delays_s: tuple[float, float] = (0.12, 0.08),
) -> dict[str, Any]:
    """Run deterministic multi-trial live ASGI TTFT measurements on /v1/voice/turn."""
    ttft_samples: list[float] = []
    lead_before_chunk2_samples: list[float] = []
    lead_before_done_samples: list[float] = []

    for trial in range(trials):
        sid = f"cs19-ttft-{trial}"
        store.ensure_session(sid)
        client_saw_first = threading.Event()
        active_streams: list[_StreamingMockSSE] = []

        def handler(_req: httpx.Request) -> httpx.Response:
            stream = _StreamingMockSSE(
                ["Live ", "voice ", "streaming."],
                inter_chunk_delays_s=list(chunk_delays_s),
                wait_after_first=client_saw_first,
            )
            active_streams.append(stream)
            return httpx.Response(200, stream=stream)

        prims = _build_real_streaming_primitives(monkeypatch, handler)
        app = _build_voice_app(monkeypatch, store, lambda **_kw: prims)
        first_delta_ts: list[float] = []

        def on_body(raw: bytes) -> bool:
            for kind, _payload in _parse_voice_sse(raw):
                if kind == "answer.delta" and not first_delta_ts:
                    first_delta_ts.append(time.perf_counter())
                    client_saw_first.set()
            return False

        try:
            status, raw_frames, _disc_ts, _done_ts = asyncio.run(
                _asgi_stream_post(
                    app,
                    "/v1/voice/turn",
                    {
                        "x_session_id": sid,
                        "user_request": f"Trial {trial}: greet me live.",
                        "cancel_token": f"tok-ttft-{trial}",
                    },
                    on_body_chunk=on_body,
                )
            )
        finally:
            reset_features()

        assert status == 200
        assert len(active_streams) == 1
        stream = active_streams[0]
        assert len(stream.emit_times) == 3
        assert len(first_delta_ts) == 1
        assert stream.done_time is not None

        ttft_ms = (first_delta_ts[0] - stream.emit_times[0]) * 1000.0
        lead_c2_ms = (stream.emit_times[1] - first_delta_ts[0]) * 1000.0
        lead_done_ms = (stream.done_time - first_delta_ts[0]) * 1000.0
        assert ttft_ms < 50.0, f"Trial {trial} TTFT exceeded 50 ms: {ttft_ms:.4f} ms"
        assert first_delta_ts[0] < stream.emit_times[1]
        assert first_delta_ts[0] < stream.done_time

        events = [evt for _ts, raw in raw_frames for evt in _parse_voice_sse(raw)]
        deltas = [payload["text"] for kind, payload in events if kind == "answer.delta"]
        assert deltas == ["Live ", "voice ", "streaming."]
        assert events[-1][0] == "done"
        assert events[-1][1]["cancel_token"] == f"tok-ttft-{trial}"
        assert [payload["sequence"] for _k, payload in events] == list(range(1, len(events) + 1))

        # Real SQLite persistence & lease release verified on every trial.
        rows = store.get_conversation_turns(sid)
        assert [(r.role, r.text, r.spoken_text) for r in rows] == [
            ("user", f"Trial {trial}: greet me live.", None),
            ("assistant", "Live voice streaming.", "Live voice streaming."),
        ]
        lease_record = store.leases.get(sid)
        assert lease_record is not None and lease_record.released_at is not None

        ttft_samples.append(round(ttft_ms, 4))
        lead_before_chunk2_samples.append(round(lead_c2_ms, 4))
        lead_before_done_samples.append(round(lead_done_ms, 4))

    return {
        "trials": trials,
        "ttft_ms_samples": ttft_samples,
        "ttft_ms_min": round(min(ttft_samples), 4),
        "ttft_ms_median": round(statistics.median(ttft_samples), 4),
        "ttft_ms_max": round(max(ttft_samples), 4),
        "lead_before_chunk2_ms_median": round(statistics.median(lead_before_chunk2_samples), 4),
        "lead_before_done_ms_median": round(statistics.median(lead_before_done_samples), 4),
        "all_under_50ms": all(v < 50.0 for v in ttft_samples),
        "all_before_chunk2": all(v > 0.0 for v in lead_before_chunk2_samples),
    }


def test_p1_voice_streaming_ttft_under_50ms_and_pre_completion_arrival(
    monkeypatch, real_store
):
    """Pillar 1: 5-trial end-to-end voice TTFT < 50 ms & strictly before delayed chunk 2."""
    stats = measure_voice_streaming_ttft_ms(monkeypatch, real_store, trials=5)
    assert stats["all_under_50ms"] is True
    assert stats["all_before_chunk2"] is True
    assert stats["ttft_ms_max"] < 50.0
    assert stats["lead_before_chunk2_ms_median"] >= 100.0


def test_p1_voice_streaming_chat_completions_lane_strips_think_and_keeps_ttft_under_50ms(
    monkeypatch, real_store
):
    """Pillar 1: chat-completions backend lane strips leading <think> and streams chunk 1 < 50 ms."""
    sid = "cs19-ttft-think-chat"
    real_store.ensure_session(sid)
    client_saw_spoken = threading.Event()
    active_streams: list[_StreamingMockSSE] = []

    class _ThinkThenSpokenSSE(_StreamingMockSSE):
        """Emit <think> chunks immediately, then spoken chunk 1 -> barrier -> delayed chunk 2."""

        def __iter__(self):
            try:
                for idx, chunk in enumerate(self._chunks):
                    if idx == 3:
                        time.sleep(0.11)
                    if self.closed:
                        self.aborted_early = True
                        return
                    self.emit_times.append(time.perf_counter())
                    self.emitted_chunks.append(chunk)
                    payload = {
                        "id": "chatcmpl-cs19-think",
                        "object": "chat.completion.chunk",
                        "choices": [
                            {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                    if idx == 2:
                        assert client_saw_spoken.wait(timeout=2.0), (
                            "First spoken chunk after </think> was not streamed live!"
                        )
                final_payload = {
                    "id": "chatcmpl-cs19-think",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final_payload)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
            finally:
                self.done_time = time.perf_counter()

    def handler(_req: httpx.Request) -> httpx.Response:
        stream = _ThinkThenSpokenSSE(
            ["<think>internal reasoning", "</think>  ", "Spoken ", "tail."],
            chat_format=True,
        )
        active_streams.append(stream)
        return httpx.Response(200, stream=stream)

    prims = _build_real_streaming_primitives(
        monkeypatch, handler, use_chat_completions=True
    )
    app = _build_voice_app(
        monkeypatch, real_store, lambda **_kw: prims, chat_roles={"architect_critic"}
    )
    first_spoken_ts: list[float] = []

    def on_body(raw: bytes) -> bool:
        for kind, payload in _parse_voice_sse(raw):
            if kind == "answer.delta" and payload.get("text"):
                if not first_spoken_ts:
                    first_spoken_ts.append(time.perf_counter())
                    client_saw_spoken.set()
        return False

    try:
        status, raw_frames, _disc_ts, _done_ts = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {"session_id": sid, "user_request": "Think then answer concisely."},
                on_body_chunk=on_body,
            )
        )
    finally:
        reset_features()

    assert status == 200
    stream = active_streams[0]
    assert len(first_spoken_ts) == 1
    ttft_ms = (first_spoken_ts[0] - stream.emit_times[2]) * 1000.0
    assert ttft_ms < 50.0, f"Post-think voice TTFT exceeded 50 ms: {ttft_ms:.4f} ms"
    assert first_spoken_ts[0] < stream.emit_times[3]

    events = [evt for _ts, raw in raw_frames for evt in _parse_voice_sse(raw)]
    deltas = [payload["text"] for kind, payload in events if kind == "answer.delta"]
    assert deltas == ["Spoken ", "tail."]
    assert all("internal reasoning" not in text for text in deltas)
    rows = real_store.get_conversation_turns(sid)
    assert rows[-1].text == "Spoken tail."
    assert rows[-1].spoken_text == "Spoken tail."


# =============================================================================
# Pillar 2: Exact-value retention through the contract
# =============================================================================


def test_p2_exact_value_retention_spoken_and_display_separation(monkeypatch, real_store):
    """Pillar 2: exact technical values survive spoken/display separation, SSE client, and SQLite."""
    sid = "cs19-exact-sep"
    real_store.ensure_session(sid)

    spoken_text = (
        f"Benchmarks logged {EXACT_COUNT_A} passing tests across {EXACT_COUNT_B} checks "
        f"at {EXACT_BANDWIDTH}, delta {EXACT_NEG_DECIMAL}, cost {EXACT_PRICE}. "
        "Exact hash, path, JSON, and code are on screen."
    )
    display_payload = {
        "uuid": EXACT_UUID,
        "sha256": EXACT_SHA256,
        "file_path": EXACT_FILE_PATH,
        "delta": EXACT_NEG_DECIMAL,
        "json_config": json.loads(EXACT_JSON_KEYS),
        "json_literal": EXACT_JSON_KEYS,
        "code": EXACT_CODE_SNIPPET,
        "metrics": {
            "passed": int(EXACT_COUNT_A),
            "checks": int(EXACT_COUNT_B),
            "bandwidth": EXACT_BANDWIDTH,
            "price": EXACT_PRICE,
        },
    }
    structured_json = json.dumps(
        {"spoken_text": spoken_text, "display_payload": display_payload},
        ensure_ascii=False,
    )
    # Split across arbitrary chunk boundaries (mid-UUID, mid-SHA, mid-price) to prove
    # streaming reassembly never corrupts or truncates exact values.
    split_chunks = [
        structured_json[:37],
        structured_json[37:119],
        structured_json[119:211],
        structured_json[211:],
    ]

    captured_prompts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_prompts.append(body.get("prompt", ""))
        return httpx.Response(200, stream=_StreamingMockSSE(split_chunks))

    prims = _build_real_streaming_primitives(monkeypatch, handler)
    app = _build_voice_app(monkeypatch, real_store, lambda **_kw: prims)

    try:
        status, raw_frames, _disc_ts, _done_ts = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {
                    "x_session_id": sid,
                    "user_request": "Report exact benchmark metrics and artifact details.",
                    "response_goal": "spoken",
                    "include_display": True,
                    "must_preserve": SPOKEN_PROTECTED_VALUES,
                    "cancel_token": "tok-exact-sep",
                },
            )
        )
    finally:
        reset_features()

    assert status == 200
    assert len(captured_prompts) == 1
    for protected in SPOKEN_PROTECTED_VALUES:
        assert protected in captured_prompts[0]

    raw_sse_bytes = b"".join(raw for _ts, raw in raw_frames)
    events = _parse_voice_sse(raw_sse_bytes)
    delta_text = "".join(p["text"] for k, p in events if k == "answer.delta")
    display_events = [p["payload"] for k, p in events if k == "display"]
    preserve_events = [p["values"] for k, p in events if k == "preserve"]

    # Spoken text stays clean (no raw SHA/UUID/file-path/code/markdown) while keeping
    # every protected spoken numeric quantity verbatim.
    assert delta_text == spoken_text
    for val in SPOKEN_PROTECTED_VALUES:
        assert val in delta_text
    assert EXACT_SHA256 not in delta_text
    assert EXACT_UUID not in delta_text
    assert EXACT_FILE_PATH not in delta_text
    assert EXACT_CODE_SNIPPET not in delta_text
    assert "```" not in delta_text

    # Display payload preserves every exact technical symbol/number verbatim.
    assert display_events == [display_payload]
    assert display_events[0]["uuid"] == EXACT_UUID
    assert display_events[0]["sha256"] == EXACT_SHA256
    assert display_events[0]["file_path"] == EXACT_FILE_PATH
    assert display_events[0]["delta"] == EXACT_NEG_DECIMAL
    assert display_events[0]["json_literal"] == EXACT_JSON_KEYS
    assert display_events[0]["json_config"] == {"through_message_id": 391, "keep_recent_turns": 72}
    assert display_events[0]["code"] == EXACT_CODE_SNIPPET
    assert display_events[0]["metrics"]["bandwidth"] == EXACT_BANDWIDTH
    assert display_events[0]["metrics"]["price"] == EXACT_PRICE
    assert preserve_events == [SPOKEN_PROTECTED_VALUES]
    assert events[-1][0] == "done"

    # SQLite round-trip preserves exact text / spoken_text / display separation.
    rows = real_store.get_conversation_turns(sid)
    assert len(rows) == 2
    assistant_row = rows[1]
    assert assistant_row.role == "assistant"
    assert assistant_row.text == spoken_text
    assert assistant_row.spoken_text == spoken_text
    assert assistant_row.display == display_payload

    # VoiceTurnSseClient parses the exact SSE byte stream with zero value loss.
    def sse_transport(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=raw_sse_bytes,
        )

    with httpx.Client(transport=httpx.MockTransport(sse_transport)) as http_client:
        sse_client = VoiceTurnSseClient(http_client)
        parsed = list(
            sse_client.stream_turn(
                "Report exact benchmark metrics and artifact details.",
                session_id=sid,
                turn_id="tok-exact-sep",
                include_display=True,
                must_preserve=tuple(SPOKEN_PROTECTED_VALUES),
            )
        )
    assert any(evt.kind == "text_delta" and evt.payload == spoken_text for evt in parsed)
    assert any(evt.kind == "display" and evt.payload == display_payload for evt in parsed)
    assert any(
        evt.kind == "preserve" and evt.payload == tuple(SPOKEN_PROTECTED_VALUES) for evt in parsed
    )
    assert parsed[-1].kind == "end"


def test_p2_exact_value_retention_verbatim_display_goal_and_tts_norm(monkeypatch, real_store):
    """Pillar 2: verbatim mode, display-only goal, and Italian TTS normalization preserve exact values."""
    full_exact_report = (
        f"uuid={EXACT_UUID}\n"
        f"sha256={EXACT_SHA256}\n"
        f"path={EXACT_FILE_PATH}\n"
        f"delta={EXACT_NEG_DECIMAL}\n"
        f"json={EXACT_JSON_KEYS}\n"
        f"code={EXACT_CODE_SNIPPET}\n"
        f"stats={EXACT_COUNT_A}/{EXACT_COUNT_B} bw={EXACT_BANDWIDTH} price={EXACT_PRICE}"
    )

    # (a) response_mode="verbatim" with all 10 exact technical artifacts
    sid_verbatim = "cs19-exact-verbatim"
    real_store.ensure_session(sid_verbatim)

    def handler(_req: httpx.Request) -> httpx.Response:
        mid = len(full_exact_report) // 2
        return httpx.Response(
            200,
            stream=_StreamingMockSSE([full_exact_report[:mid], full_exact_report[mid:]]),
        )

    prims_v = _build_real_streaming_primitives(monkeypatch, handler)
    app_v = _build_voice_app(monkeypatch, real_store, lambda **_kw: prims_v)
    try:
        st_v, frames_v, _, _ = asyncio.run(
            _asgi_stream_post(
                app_v,
                "/v1/voice/turn",
                {
                    "session_id": sid_verbatim,
                    "user_request": "Repeat the exact artifact manifest verbatim.",
                    "response_mode": "verbatim",
                    "must_preserve": ALL_EXACT_VALUES,
                },
            )
        )
    finally:
        reset_features()

    assert st_v == 200
    events_v = [e for _ts, raw in frames_v for e in _parse_voice_sse(raw)]
    text_v = "".join(p["text"] for k, p in events_v if k == "answer.delta")
    assert text_v == full_exact_report
    for expected in ALL_EXACT_VALUES:
        assert expected in text_v
    assert [p["values"] for k, p in events_v if k == "preserve"] == [ALL_EXACT_VALUES]
    row_v = real_store.get_conversation_turns(sid_verbatim)[-1]
    assert row_v.text == full_exact_report
    assert row_v.spoken_text == full_exact_report
    assert row_v.display is None

    # (b) response_goal="display" -> zero answer.delta, spoken_text=None, display={"text": ...}
    sid_display = "cs19-exact-display"
    real_store.ensure_session(sid_display)
    prims_d = _build_real_streaming_primitives(monkeypatch, handler)
    app_d = _build_voice_app(monkeypatch, real_store, lambda **_kw: prims_d)
    try:
        st_d, frames_d, _, _ = asyncio.run(
            _asgi_stream_post(
                app_d,
                "/v1/voice/turn",
                {
                    "session_id": sid_display,
                    "user_request": "Show exact artifact manifest on screen.",
                    "response_goal": "display",
                    "must_preserve": ALL_EXACT_VALUES,
                },
            )
        )
    finally:
        reset_features()

    assert st_d == 200
    events_d = [e for _ts, raw in frames_d for e in _parse_voice_sse(raw)]
    assert all(k != "answer.delta" for k, _p in events_d)
    disp_payloads = [p["payload"] for k, p in events_d if k == "display"]
    assert disp_payloads == [{"text": full_exact_report}]
    row_d = real_store.get_conversation_turns(sid_display)[-1]
    assert row_d.text == full_exact_report
    assert row_d.spoken_text is None
    assert row_d.display == {"text": full_exact_report}

    # (c) Italian TTS normalizer respects must_preserve for exact technical values
    it_sentence = (
        f"Nel 2026 il valore protetto resta {EXACT_BANDWIDTH}, {EXACT_PRICE}, "
        f"{EXACT_NEG_DECIMAL}, {EXACT_COUNT_A} e {EXACT_COUNT_B} per {EXACT_UUID}."
    )
    normalized = normalize_for_tts(
        it_sentence,
        "it",
        must_preserve=[*SPOKEN_PROTECTED_VALUES, EXACT_UUID],
    )
    # Unprotected year normalizes to Italian words while every protected token stays verbatim.
    assert "duemila ventisei" in normalized
    for val in (*SPOKEN_PROTECTED_VALUES, EXACT_UUID):
        assert val in normalized


@pytest.mark.parametrize(
    ("protected", "corrupted_reply"),
    [
        (EXACT_BANDWIDTH, "Measured bandwidth is 118 GB/s."),
        (EXACT_PRICE, "Total invoice amount is $42.5 today."),
        (EXACT_NEG_DECIMAL, "Residual drift is 0.0042 units."),
        (EXACT_SHA256, f"Digest is {EXACT_SHA256[:-1]}."),
        (EXACT_UUID, f"Identifier is {EXACT_UUID[:-1]}d."),
    ],
)
def test_p2_corrupted_or_truncated_protected_value_fails_closed(
    monkeypatch, real_store, protected: str, corrupted_reply: str
):
    """Pillar 2: any corrupted/truncated protected value fails closed with zero assistant persistence."""
    sid = f"cs19-corrupt-{abs(hash(protected)) % 10000}"
    real_store.ensure_session(sid)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_StreamingMockSSE([corrupted_reply]))

    prims = _build_real_streaming_primitives(monkeypatch, handler)
    app = _build_voice_app(monkeypatch, real_store, lambda **_kw: prims)
    try:
        status, raw_frames, _, _ = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {
                    "session_id": sid,
                    "user_request": "State the exact protected value.",
                    "must_preserve": [protected],
                },
            )
        )
    finally:
        reset_features()

    assert status == 200
    events = [e for _ts, raw in raw_frames for e in _parse_voice_sse(raw)]
    assert [k for k, _p in events] == ["error"]
    assert events[0][1]["code"] == "generation_failed"
    rows = real_store.get_conversation_turns(sid)
    assert [r.role for r in rows] == ["user"]
    lease_rec = real_store.leases.get(sid)
    assert lease_rec is not None and lease_rec.released_at is not None


# =============================================================================
# Pillar 3: Session continuity across turns, summary-refresh & retention
# =============================================================================


def test_p3_multi_turn_session_continuity_recall_summary_refresh_and_retention(
    monkeypatch, real_store
):
    """Pillar 3: multi-turn x_session_id persistence, recall, CS-25 summary-refresh & retention."""
    sid = "cs19-continuity-sess"
    other_leased_sid = "cs19-active-lease-sess"
    real_store.ensure_session(sid)
    real_store.ensure_session(other_leased_sid)

    captured_prompts: list[str] = []
    scripted_replies = [
        "Noted: target throughput is 117.8 GB/s on DDR5-5600.",
        "Confirmed: your baseline is 117.8 GB/s with 391 tests.",
        "Logged budget of $42.50 for run 72.",
        "Recalled summary plus run 72 at $42.50.",
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content.decode("utf-8"))
        captured_prompts.append(payload.get("prompt", ""))
        reply = scripted_replies.pop(0)
        return httpx.Response(200, stream=_StreamingMockSSE([reply[:16], reply[16:]]))

    prims = _build_real_streaming_primitives(monkeypatch, handler)
    app = _build_voice_app(monkeypatch, real_store, lambda **_kw: prims)

    try:
        with TestClient(app) as client:
            # Turn 1: X-Session-Id header only
            r1 = client.post(
                "/v1/voice/turn",
                headers={"X-Session-Id": sid},
                json={"user_request": "Remember target throughput 117.8 GB/s on DDR5-5600."},
            )
            assert r1.status_code == 200
            assert "event: done\n" in r1.text

            # Turn 2: body x_session_id only — must recall Turn 1 verbatim
            r2 = client.post(
                "/v1/voice/turn",
                json={
                    "x_session_id": sid,
                    "user_request": "Confirm baseline throughput and 391 tests.",
                },
            )
            assert r2.status_code == 200
            assert "Remember target throughput 117.8 GB/s on DDR5-5600." in captured_prompts[1]
            assert "Noted: target throughput is 117.8 GB/s on DDR5-5600." in captured_prompts[1]

            # Turn 3: matching header + body x_session_id — recalls Turns 1 & 2
            r3 = client.post(
                "/v1/voice/turn",
                headers={"X-Session-Id": sid},
                json={
                    "x_session_id": sid,
                    "user_request": "Record budget $42.50 for run 72.",
                },
            )
            assert r3.status_code == 200
            assert "Remember target throughput 117.8 GB/s" in captured_prompts[2]
            assert "Confirmed: your baseline is 117.8 GB/s with 391 tests." in captured_prompts[2]

            # Conflicting header vs body x_session_id rejected with 400 and zero DB writes
            r_conflict = client.post(
                "/v1/voice/turn",
                headers={"X-Session-Id": "wrong-session"},
                json={"x_session_id": sid, "user_request": "Should be rejected"},
            )
            assert r_conflict.status_code == 400

            rows_after_3 = real_store.get_conversation_turns(sid)
            assert len(rows_after_3) == 6
            assert [r.role for r in rows_after_3] == [
                "user",
                "assistant",
                "user",
                "assistant",
                "user",
                "assistant",
            ]
            # Each user/assistant pair shares one turn_id and has UTC timestamps
            assert rows_after_3[0].turn_id == rows_after_3[1].turn_id
            assert rows_after_3[2].turn_id == rows_after_3[3].turn_id
            assert rows_after_3[4].turn_id == rows_after_3[5].turn_id
            assert all(r.created_at.tzinfo is not None for r in rows_after_3)

            # Deterministic CS-25 summary-refresh via POST /v1/voice/summary-refresh
            ref_1 = client.post(
                "/v1/voice/summary-refresh",
                headers={"X-Session-Id": sid},
                json={"max_chars": 260, "keep_recent_turns": 2},
            )
            assert ref_1.status_code == 200
            sem_1 = ref_1.json()
            assert sem_1["session_id"] == sid
            assert sem_1["turn_count"] == 6
            assert len(sem_1["retained_turn_ids"]) == 3
            assert len(sem_1["recent_turns"]) == 2
            assert len(sem_1["compact_summary"]) <= 260
            assert sem_1["through_message_id"] == rows_after_3[3].id
            assert sem_1["last_turn_id"] == rows_after_3[-1].turn_id

            # Repeat call is byte-identical (deterministic, no double-nested Prior:)
            ref_2 = client.post(
                "/v1/voice/summary-refresh",
                json={"x_session_id": sid, "max_chars": 260, "keep_recent_turns": 2},
            )
            assert ref_2.status_code == 200
            sem_2 = ref_2.json()
            assert sem_2["compact_summary"] == sem_1["compact_summary"]
            assert sem_2["through_message_id"] == sem_1["through_message_id"]
            assert "Prior: Prior:" not in sem_2["compact_summary"]

            # Turn 4 prompt gets Conversation summary + ONLY post-frontier Turn 3 tail
            r4 = client.post(
                "/v1/voice/turn",
                headers={"X-Session-Id": sid},
                json={"user_request": "What is our latest run and budget?"},
            )
            assert r4.status_code == 200
            assert "Conversation summary:\n" in captured_prompts[3]
            assert sem_1["compact_summary"] in captured_prompts[3]
            assert "user: Record budget $42.50 for run 72." in captured_prompts[3]
            assert "assistant: Logged budget of $42.50 for run 72." in captured_prompts[3]
            # Summarized Turn 1 raw line must NOT be duplicated below the summary.
            assert (
                "user: Remember target throughput 117.8 GB/s on DDR5-5600."
                not in captured_prompts[3]
            )
    finally:
        reset_features()

    # Verify canonical SQLite has all 8 rows across 4 turns before retention
    assert len(real_store.get_conversation_turns(sid)) == 8

    # Seed another session with an ACTIVE live lease and 6 messages to test global sweep
    base_ts = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    for idx in range(6):
        real_store.append_conversation_turn(
            other_leased_sid,
            "user",
            f"leased-msg-{idx}",
            turn_id=f"lt-{idx}",
            created_at=base_ts + timedelta(seconds=idx),
        )

    live_lease = real_store.leases.try_acquire(other_leased_sid, ttl_s=300)
    assert live_lease is not None
    try:
        # Global retention sweep MUST prune `sid` (its real voice-turn lease was RELEASED,
        # exercising the released_at IS NULL fix in sqlite_store.py) while skipping the
        # actively leased `other_leased_sid`.
        report = real_store.enforce_conversation_retention(
            session_id=None, max_turns_per_session=4
        )
        assert report.skipped_leased_sessions == 1
        assert report.sessions_affected == 1
        assert report.pruned_excess == 4
        kept_sid = real_store.get_conversation_turns(sid)
        assert len(kept_sid) == 4
        assert [m.text for m in kept_sid] == [
            "Record budget $42.50 for run 72.",
            "Logged budget of $42.50 for run 72.",
            "What is our latest run and budget?",
            "Recalled summary plus run 72 at $42.50.",
        ]
        # Actively leased session remained untouched.
        assert len(real_store.get_conversation_turns(other_leased_sid)) == 6
    finally:
        real_store.leases.release(live_lease)

    # Age-TTL retention on released `other_leased_sid` expires all old rows cleanly.
    ttl_report = real_store.enforce_conversation_retention(
        other_leased_sid,
        max_age_days=5.0,
        now=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
    )
    assert ttl_report.pruned_expired == 6
    assert real_store.get_conversation_turns(other_leased_sid) == []

    # Post-pruning deterministic summary refresh preserves prior semantic history cleanly.
    post_prune_state = real_store.refresh_conversation_summary(
        sid, max_chars=300, keep_recent_turns=2
    )
    assert isinstance(post_prune_state, ConversationSemanticState)
    assert post_prune_state.compact_summary.startswith("Prior: ")
    assert len(post_prune_state.compact_summary) <= 300
    assert len(post_prune_state.recent_turns) == 2


# =============================================================================
# Pillar 4: Cancel latency (disconnect -> cancel propagation -> worker stop -> lease release)
# =============================================================================


def measure_voice_cancel_latency_ms(
    monkeypatch: pytest.MonkeyPatch,
    store: SQLiteSessionStore,
    *,
    trials: int = 5,
    total_chunks: int = 40,
    inter_chunk_delay_s: float = 0.005,
) -> dict[str, Any]:
    """Measure mid-stream client disconnect cancel propagation and total release latency."""
    orig_drain = voice_route._drain_thread_task
    orig_release = store.leases.release

    propagation_samples: list[float] = []
    total_cancel_samples: list[float] = []
    emitted_counts: list[int] = []

    for trial in range(trials):
        sid = f"cs19-cancel-{trial}"
        store.ensure_session(sid)
        active_streams: list[_StreamingMockSSE] = []
        cancel_set_ts: list[float] = []
        lease_released_ts: list[float] = []
        worker_done_at_release: list[bool] = []

        def handler(_req: httpx.Request) -> httpx.Response:
            stream = _StreamingMockSSE(
                [f"tok-{i} " for i in range(total_chunks)],
                inter_chunk_delays_s=[inter_chunk_delay_s] * (total_chunks - 1),
            )
            active_streams.append(stream)
            return httpx.Response(200, stream=stream)

        async def instrumented_drain(task: asyncio.Task, cancel_event: threading.Event) -> None:
            if cancel_event.is_set() and not cancel_set_ts:
                cancel_set_ts.append(time.perf_counter())
            await orig_drain(task, cancel_event)

        def instrumented_release(lease):
            if active_streams:
                worker_done_at_release.append(active_streams[0].done_time is not None)
            result = orig_release(lease)
            lease_released_ts.append(time.perf_counter())
            return result

        monkeypatch.setattr(voice_route, "_drain_thread_task", instrumented_drain)
        monkeypatch.setattr(store.leases, "release", instrumented_release)

        prims = _build_real_streaming_primitives(monkeypatch, handler)
        app = _build_voice_app(monkeypatch, store, lambda **_kw: prims)

        def disconnect_after_first_delta(raw: bytes) -> bool:
            return any(kind == "answer.delta" for kind, _p in _parse_voice_sse(raw))

        async def run_and_check_tasks():
            current = asyncio.current_task()
            tasks_before = {t for t in asyncio.all_tasks() if t is not current and not t.done()}
            result = await _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {
                    "x_session_id": sid,
                    "user_request": f"Trial {trial}: stream a long answer.",
                    "cancel_token": f"tok-cancel-{trial}",
                },
                on_body_chunk=disconnect_after_first_delta,
            )
            # Yield one loop tick so cancelled helper tasks finalize cleanly.
            await asyncio.sleep(0)
            tasks_after = {t for t in asyncio.all_tasks() if t is not current and not t.done()}
            return result, tasks_before, tasks_after

        try:
            (status, raw_frames, disconnect_ts, finished_ts), tasks_before, tasks_after = (
                asyncio.run(run_and_check_tasks())
            )
        finally:
            monkeypatch.setattr(voice_route, "_drain_thread_task", orig_drain)
            monkeypatch.setattr(store.leases, "release", orig_release)
            reset_features()

        assert status == 200
        assert disconnect_ts is not None
        assert len(active_streams) == 1
        stream = active_streams[0]
        assert stream.closed is True
        assert stream.done_time is not None
        assert len(stream.emit_times) < total_chunks
        assert len(stream.emit_times) <= 4
        assert len(cancel_set_ts) == 1
        assert len(lease_released_ts) == 1
        assert worker_done_at_release == [True], (
            "Session lease must never be released before the worker thread exits"
        )
        assert tasks_after == tasks_before, f"Lingering asyncio tasks detected: {tasks_after}"

        prop_ms = max(0.0, (cancel_set_ts[0] - disconnect_ts) * 1000.0)
        total_ms = max(0.0, (max(lease_released_ts[0], finished_ts) - disconnect_ts) * 1000.0)
        assert prop_ms < 25.0, f"Cancel propagation exceeded 25 ms: {prop_ms:.4f} ms"
        assert total_ms < 50.0, f"Total cancel-to-lease-release exceeded 50 ms: {total_ms:.4f} ms"

        # Verify zero partial assistant row persisted and lease is released in SQLite.
        events = [e for _ts, raw in raw_frames for e in _parse_voice_sse(raw)]
        assert any(k == "answer.delta" and p["text"] == "tok-0 " for k, p in events)
        assert all(k != "done" for k, _p in events)
        rows = store.get_conversation_turns(sid)
        assert [r.role for r in rows] == ["user"]
        lease_rec = store.leases.get(sid)
        assert lease_rec is not None and lease_rec.released_at is not None
        assert not lease_rec.is_live(time.time())

        # Immediate follow-up turn on the SAME session succeeds (zero leaked lease / no 409).
        prims_next = _build_real_streaming_primitives(
            monkeypatch, lambda _req: httpx.Response(200, stream=_StreamingMockSSE(["Recovered."]))
        )
        app_next = _build_voice_app(monkeypatch, store, lambda **_kw: prims_next)
        try:
            st_next, frames_next, _, _ = asyncio.run(
                _asgi_stream_post(
                    app_next,
                    "/v1/voice/turn",
                    {"x_session_id": sid, "user_request": "Follow-up after cancel"},
                )
            )
        finally:
            reset_features()
        assert st_next == 200
        next_events = [e for _ts, raw in frames_next for e in _parse_voice_sse(raw)]
        assert next_events[-1][0] == "done"

        propagation_samples.append(round(prop_ms, 4))
        total_cancel_samples.append(round(total_ms, 4))
        emitted_counts.append(len(stream.emit_times))

    return {
        "trials": trials,
        "total_backend_chunks_if_uncancelled": total_chunks,
        "inter_chunk_delay_ms": round(inter_chunk_delay_s * 1000.0, 4),
        "chunks_emitted_before_abort_samples": emitted_counts,
        "cancel_propagation_ms_samples": propagation_samples,
        "cancel_propagation_ms_min": round(min(propagation_samples), 4),
        "cancel_propagation_ms_median": round(statistics.median(propagation_samples), 4),
        "cancel_propagation_ms_max": round(max(propagation_samples), 4),
        "cancel_to_lease_release_ms_samples": total_cancel_samples,
        "cancel_to_lease_release_ms_min": round(min(total_cancel_samples), 4),
        "cancel_to_lease_release_ms_median": round(statistics.median(total_cancel_samples), 4),
        "cancel_to_lease_release_ms_max": round(max(total_cancel_samples), 4),
        "zero_leaked_leases": True,
        "zero_lingering_tasks": True,
    }


def test_p4_voice_mid_stream_cancel_latency_worker_stop_and_zero_lease_leak(
    monkeypatch, real_store
):
    """Pillar 4: 5-trial mid-stream cancel latency, worker drain, zero lease/task leaks."""
    stats = measure_voice_cancel_latency_ms(monkeypatch, real_store, trials=5)
    assert stats["cancel_propagation_ms_max"] < 25.0
    assert stats["cancel_to_lease_release_ms_max"] < 50.0
    assert max(stats["chunks_emitted_before_abort_samples"]) <= 4
    assert stats["zero_leaked_leases"] is True
    assert stats["zero_lingering_tasks"] is True


def test_p4_voice_cancel_under_backpressure_unblocks_worker_and_releases_lease(
    monkeypatch, real_store
):
    """Pillar 4: client abort while producer saturates maxsize=16 unblocks worker immediately."""
    sid = "cs19-cancel-backpressure"
    real_store.ensure_session(sid)
    active_streams: list[_StreamingMockSSE] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        # 64 zero-delay chunks saturate `_thread_chunks(maxsize=16)` backpressure.
        stream = _StreamingMockSSE([f"bp-{i} " for i in range(64)])
        active_streams.append(stream)
        return httpx.Response(200, stream=stream)

    prims = _build_real_streaming_primitives(monkeypatch, handler)
    app = _build_voice_app(monkeypatch, real_store, lambda **_kw: prims)

    def disconnect_first(raw: bytes) -> bool:
        return any(k == "answer.delta" for k, _p in _parse_voice_sse(raw))

    try:
        status, _frames, disconnect_ts, finished_ts = asyncio.run(
            _asgi_stream_post(
                app,
                "/v1/voice/turn",
                {"x_session_id": sid, "user_request": "Flood chunks under backpressure"},
                on_body_chunk=disconnect_first,
            )
        )
    finally:
        reset_features()

    assert status == 200
    assert disconnect_ts is not None
    cancel_ms = (finished_ts - disconnect_ts) * 1000.0
    assert cancel_ms < 50.0, f"Backpressure cancel took too long: {cancel_ms:.4f} ms"
    assert active_streams[0].closed is True
    assert active_streams[0].done_time is not None
    lease_rec = real_store.leases.get(sid)
    assert lease_rec is not None and lease_rec.released_at is not None
    assert [r.role for r in real_store.get_conversation_turns(sid)] == ["user"]


# =============================================================================
# Pillar 5: No regression on /v1 and /chat
# =============================================================================


@pytest.mark.parametrize("voice_enabled", [False, True])
def test_p5_v1_and_chat_routes_unaffected_with_voice_flag_toggled(
    monkeypatch, real_store, voice_enabled: bool
):
    """Pillar 5: /v1/models, /v1/chat/completions, and /chat stay intact with voice_turn OFF/ON."""
    assert Features().voice_turn is False

    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    monkeypatch.delenv("ORCHESTRATOR_V1_SESSION_STORE", raising=False)
    if voice_enabled:
        monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    else:
        monkeypatch.delenv("ORCHESTRATOR_VOICE_TURN", raising=False)
    reset_features()
    reset_state()
    get_state()

    prims = MagicMock()
    prims.total_tokens_generated = 9
    prims.request_context.side_effect = lambda **_kw: nullcontext()

    def _fake_llm_call(_prompt, *args, **kwargs):
        on_chunk = kwargs.get("on_chunk")
        if callable(on_chunk):
            on_chunk("Hello ")
            on_chunk("from v1.")
        return "Hello from v1."

    prims.llm_call.side_effect = _fake_llm_call

    import src.llm_primitives as lp_mod

    monkeypatch.setattr(lp_mod, "LLMPrimitives", lambda **_kw: prims)
    full_app.dependency_overrides[dep_session_store] = lambda: real_store
    try:
        with TestClient(full_app, raise_server_exceptions=False) as client:
            state = get_state()
            state.registry = MagicMock()
            state.session_store = real_store

            # Voice route gate honors voice_turn flag cleanly.
            r_voice_probe = client.post(
                "/v1/voice/turn",
                json={"session_id": "nonexistent-probe", "user_request": "Ping"},
            )
            assert r_voice_probe.status_code == 404

            # GET /v1/models unaffected
            r_models = client.get("/v1/models")
            assert r_models.status_code == 200
            assert r_models.json()["object"] == "list"

            # POST /v1/chat/completions non-streaming unaffected (flag OFF -> zero store writes)
            r_v1 = client.post(
                "/v1/chat/completions",
                headers={"X-Session-Id": "v1-noreg-sess"},
                json={
                    "model": "frontdoor",
                    "x_disable_repl": True,
                    "x_session_id": "v1-noreg-sess",
                    "messages": [{"role": "user", "content": "Say hi"}],
                },
            )
            assert r_v1.status_code == 200
            v1_data = r_v1.json()
            assert v1_data["object"] == "chat.completion"
            assert v1_data["choices"][0]["message"]["content"] == "Hello from v1."

            # POST /v1/chat/completions streaming unaffected
            r_v1_stream = client.post(
                "/v1/chat/completions",
                json={
                    "model": "frontdoor",
                    "x_disable_repl": True,
                    "stream": True,
                    "messages": [{"role": "user", "content": "Stream hi"}],
                },
            )
            assert r_v1_stream.status_code == 200
            assert "Hello " in r_v1_stream.text
            assert "from v1." in r_v1_stream.text
            assert "data: [DONE]" in r_v1_stream.text

            # POST /chat unaffected (mock_mode path exercises full ChatRequest -> ChatResponse)
            r_chat = client.post(
                "/chat",
                json={
                    "prompt": "Ping /chat contract",
                    "mock_mode": True,
                    "real_mode": False,
                    "session_id": "chat-noreg-sess",
                },
            )
            assert r_chat.status_code == 200
            chat_data = r_chat.json()
            assert "answer" in chat_data
            assert "routed_to" in chat_data
            assert "mode" in chat_data

            # Neither /v1 (default flag OFF) nor /chat writes to SQLiteSessionStore.
            assert real_store.get_session("v1-noreg-sess") is None
            assert real_store.get_conversation_turns("v1-noreg-sess") == []
            assert real_store.get_conversation_turns("chat-noreg-sess") == []
    finally:
        full_app.dependency_overrides.pop(dep_session_store, None)
        reset_features()
        reset_state()


# =============================================================================
# Pillar 6: MCP orchestrator_chat unaffected
# =============================================================================


def test_p6_mcp_orchestrator_chat_schema_forbids_voice_fields_and_preserves_contract():
    """Pillar 6: MCP orchestrator_chat inputSchema is unchanged and rejects voice fields."""
    expected_params = {
        "prompt",
        "context",
        "force_role",
        "force_mode",
        "timeout_s",
        "session_id",
    }
    forbidden_voice_params = {
        "response_goal",
        "include_display",
        "response_mode",
        "must_preserve",
        "max_spoken_seconds",
        "cancel_token",
        "x_session_id",
        "ctx",
    }

    async def scenario():
        async with FastMcpClient(orchestrator_mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert "orchestrator_chat" in tools
            schema = tools["orchestrator_chat"].inputSchema
            props = set(schema.get("properties", {}).keys())
            assert props == expected_params
            assert props.isdisjoint(forbidden_voice_params)
            assert schema.get("required") == ["prompt"]
            assert schema.get("additionalProperties") is False
            assert schema["properties"]["timeout_s"]["type"] == "integer"
            assert schema["properties"]["session_id"]["type"] == "string"

            # Undeclared voice contract arguments must be refused, never silently dropped.
            refused = []
            for bad_args in (
                {"prompt": "hi", "response_mode": "verbatim"},
                {"prompt": "hi", "must_preserve": ["391"]},
                {"prompt": "hi", "x_session_id": "ses-voice"},
                {"prompt": "hi", "include_display": True},
            ):
                res = await client.call_tool(
                    "orchestrator_chat", bad_args, raise_on_error=False
                )
                refused.append(res)
            return refused

    refused_results = asyncio.run(scenario())
    assert all(res.is_error for res in refused_results)


@pytest.mark.parametrize(
    ("voice_flag", "v1_store_flag"),
    [("0", "0"), ("1", "1")],
)
def test_p6_mcp_orchestrator_chat_dispatch_path_and_behavior_unaffected_by_voice_flags(
    monkeypatch, voice_flag: str, v1_store_flag: str
):
    """Pillar 6: orchestrator_chat always POSTs to /chat with exact payload regardless of voice flags."""
    monkeypatch.setenv("ORCHESTRATOR_CLAUDE_CODE_MCP_CHAT", "1")
    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", voice_flag)
    monkeypatch.setenv("ORCHESTRATOR_V1_SESSION_STORE", v1_store_flag)
    monkeypatch.setenv("ORCHESTRATOR_API_URL", "http://127.0.0.1:18000")
    monkeypatch.setattr(mcp_server, "_ORCHESTRATOR_API_URL", None)
    reset_features()

    captured_requests: list[tuple[str, str, dict[str, Any]]] = []
    orig_async_client = httpx.AsyncClient

    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((request.method, str(request.url), body))
        return httpx.Response(
            200,
            json={
                "answer": f"Computed {EXACT_COUNT_A} at {EXACT_BANDWIDTH}.",
                "routed_to": "frontdoor",
                "routing_strategy": "rules",
                "mode": "direct",
                "elapsed_seconds": 0.4,
            },
        )

    def patched_async_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(mock_handler)
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_async_client)

    async def scenario():
        async with FastMcpClient(orchestrator_mcp) as client:
            return await client.call_tool(
                "orchestrator_chat",
                {
                    "prompt": "Report exact count and bandwidth",
                    "context": "acceptance-check",
                    "force_role": "frontdoor",
                    "force_mode": "direct",
                    "timeout_s": 45,
                    "session_id": "mcp-ses-19",
                },
                raise_on_error=False,
            )

    try:
        result = asyncio.run(scenario())
    finally:
        monkeypatch.setattr(mcp_server, "_ORCHESTRATOR_API_URL", None)
        reset_features()

    assert not result.is_error
    text_out = result.content[0].text
    assert f"Computed {EXACT_COUNT_A} at {EXACT_BANDWIDTH}." in text_out
    assert "[Routing: role=frontdoor, strategy=rules, mode=direct, elapsed=0.4s]" in text_out

    assert len(captured_requests) == 1
    method, url, payload = captured_requests[0]
    assert method == "POST"
    assert url == "http://127.0.0.1:18000/chat"
    assert "/v1/voice/turn" not in url
    assert "/v1/chat/completions" not in url
    assert payload["prompt"] == "Report exact count and bandwidth"
    assert payload["context"] == "acceptance-check"
    assert payload["force_role"] == "frontdoor"
    assert payload["force_mode"] == "direct"
    assert payload["timeout_s"] == 45
    assert payload["session_id"] == "mcp-ses-19"
    assert payload["real_mode"] is True
    assert payload["mock_mode"] is False
    assert isinstance(payload["client_deadline_unix_s"], float)
    for voice_key in ("response_goal", "include_display", "response_mode", "must_preserve", "x_session_id"):
        assert voice_key not in payload

    # Disabled flag stays fail-closed without issuing any HTTP request.
    monkeypatch.setenv("ORCHESTRATOR_CLAUDE_CODE_MCP_CHAT", "0")
    disabled_out = asyncio.run(mcp_server.orchestrator_chat("Should stay disabled"))
    assert "ORCHESTRATOR_CLAUDE_CODE_MCP_CHAT" in disabled_out
    assert len(captured_requests) == 1
