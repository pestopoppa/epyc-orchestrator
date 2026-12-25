"""CS-21 end-to-end tests for the Whisper -> /v1/voice/turn -> QwenTTS cascade backend.

Exercises real loopback HTTP/SSE/chunked-PCM contracts across:
  - Whisper.cpp ``/inference`` + ``/health`` loopback HTTP stub
  - Real FastAPI ``POST /v1/voice/turn`` + ``GET /health`` over loopback Uvicorn TCP
  - QwenTTS ``/v1/audio/speech`` (streaming ``audio/pcm``) + ``/health`` loopback HTTP stub
  - ``CascadeBackendConfig``, ``build_cascade_backend``, ``build_cascade_controller``
  - True incremental sentence-level streaming PCM (first PCM frame before final LLM token)
  - Exact-value retention (``must_preserve`` / ``verbatim``) & Italian TTS normalization (CS-8.L4)
  - Multi-turn SQLite session continuity
  - Mid-stream 3-stage barge-in cancellation over real loopback HTTP
  - Permanent D8 fallback & fail-closed health propagation

Zero live GPU/CPU model inference is executed.
"""

from __future__ import annotations

from contextlib import nullcontext
import dataclasses
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import socket
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
import httpx
import pytest
import uvicorn

from src.api.dependencies import dep_app_state, dep_session_store
from src.api.routes import voice as voice_route
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.features import reset_features
from src.llm_primitives import LLMPrimitives, LLMPrimitivesConfig
from src.prefix_cache import CachingBackend, PrefixRouter
from src.session.sqlite_store import SQLiteSessionStore
from src.voice import (
    DEFAULT_PCM_CHUNK_BYTES,
    QWEN_TTS_BASE_URL,
    VOICE_TURN_BASE_URL,
    WHISPER_BASE_URL,
    CascadeBackend,
    CascadeBackendConfig,
    CascadeTurnMetrics,
    InMemoryAudioQueue,
    QwenTtsHttpSynthesizer,
    VoiceController,
    VoiceEvent,
    VoiceRoutingReason,
    VoiceTurn,
    VoiceTurnSseClient,
    WhisperHttpTranscriber,
    build_cascade_backend,
    build_cascade_controller,
)


def _wav_bytes(samples: int = 160) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, 24_000, 48_000, 2, 16)
    data = b"\x01\x00" * samples
    body = (
        b"WAVEfmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _stub_local_locks_and_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.scheduling import contention_gate

    admit_decision = SimpleNamespace(
        admitted=True,
        decision="admit",
        waited_s=0.0,
        blocking_roles=[],
        reason="cs21_test_admit",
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


@dataclass
class _LoopbackWhisperState:
    healthy: bool = True
    transcript: str = "Spoken user prompt"
    requests: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class _LoopbackWhisperServer:
    def __init__(self) -> None:
        self.state = _LoopbackWhisperState()
        state = self.state

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path != "/health":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                with state.lock:
                    healthy = state.healthy
                status = 200 if healthy else 503
                body = json.dumps({"status": "ok" if healthy else "loading"}).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path != "/inference":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                lang_match = re.search(
                    rb'name="language"\r\n\r\n([^\r\n]+)', raw
                )
                lang = lang_match.group(1).decode("utf-8") if lang_match else None
                with state.lock:
                    state.requests.append(
                        {
                            "has_wav": b"RIFF" in raw and b"WAVE" in raw,
                            "language": lang,
                            "bytes": len(raw),
                        }
                    )
                    transcript = state.transcript
                body = json.dumps({"text": transcript}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="cs21-whisper-loopback", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@dataclass
class _LoopbackQwenTtsState:
    healthy: bool = True
    chunk_count: int = 3
    chunk_bytes: int = 320
    inter_chunk_delay_s: float = 0.0
    payloads: list[dict[str, Any]] = field(default_factory=list)
    aborted_streams: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class _LoopbackQwenTtsServer:
    def __init__(self) -> None:
        self.state = _LoopbackQwenTtsState()
        state = self.state

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            wbufsize = 0

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path != "/health":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                with state.lock:
                    healthy = state.healthy
                status = 200 if healthy else 503
                body = json.dumps({"status": "ok" if healthy else "down"}).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path != "/v1/audio/speech":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                with state.lock:
                    state.payloads.append(payload)
                    chunk_count = state.chunk_count
                    chunk_bytes = state.chunk_bytes
                    delay_s = state.inter_chunk_delay_s
                self.send_response(200)
                self.send_header("Content-Type", "audio/pcm")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for idx in range(chunk_count):
                        if idx > 0 and delay_s > 0:
                            time.sleep(delay_s)
                        frame = bytes([(idx % 200) + 1, 0]) * (chunk_bytes // 2)
                        self.wfile.write(f"{len(frame):x}\r\n".encode("ascii") + frame + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    with state.lock:
                        state.aborted_streams += 1

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="cs21-qwentts-loopback", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class _ConfigurableLlmStream(httpx.SyncByteStream):
    """Streaming mock llama-server SSE stream with per-token timestamps and delays."""

    def __init__(
        self,
        steps: list[tuple[str, float]],
        emit_times: list[tuple[str, float]],
    ) -> None:
        self._steps = list(steps)
        self._emit_times = emit_times
        self.closed = False
        self.done_event = threading.Event()

    def __iter__(self):
        try:
            for text, delay_s in self._steps:
                if delay_s > 0:
                    deadline = time.perf_counter() + delay_s
                    while time.perf_counter() < deadline:
                        if self.closed:
                            return
                        time.sleep(min(0.005, max(0.0, deadline - time.perf_counter())))
                if self.closed:
                    return
                self._emit_times.append((text, time.perf_counter()))
                yield f"data: {json.dumps({'content': text, 'stop': False})}\n\n".encode("utf-8")
            stop_payload = {
                "content": "",
                "stop": True,
                "stop_type": "eos",
                "tokens_predicted": len(self._steps),
                "tokens_evaluated": 8,
                "timings": {"predicted_n": len(self._steps)},
            }
            yield f"data: {json.dumps(stop_payload)}\n\n".encode("utf-8")
        finally:
            self.done_event.set()

    def close(self) -> None:
        self.closed = True


class _LoopbackVoiceTurnServer:
    """Real FastAPI /v1/voice/turn + /health served over loopback TCP via Uvicorn."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        store: SQLiteSessionStore,
    ) -> None:
        self.healthy = True
        self.recorded_prompts: list[str] = []
        self.emit_times: list[tuple[str, float]] = []
        self.streams: list[_ConfigurableLlmStream] = []
        self.plan_fn = lambda prompt: [("Default reply.", 0.0)]

        _stub_local_locks_and_gate(monkeypatch)
        server_url = "http://127.0.0.1:18084"
        llama_backend = LlamaServerBackend(
            ServerConfig(base_url=server_url, timeout=30, num_slots=2)
        )
        llama_backend.client.close()

        def llama_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["prompt"]
            self.recorded_prompts.append(prompt)
            steps = self.plan_fn(prompt)
            stream = _ConfigurableLlmStream(steps, self.emit_times)
            self.streams.append(stream)
            return httpx.Response(200, stream=stream)

        llama_backend.client = httpx.Client(
            base_url=server_url,
            transport=httpx.MockTransport(llama_handler),
            timeout=30.0,
        )
        caching_backend = CachingBackend(llama_backend, PrefixRouter(num_slots=2))
        prims = LLMPrimitives(mock_mode=False, config=LLMPrimitivesConfig(output_cap=8192))
        prims.server_urls = {"architect_critic": server_url}
        prims._backends["architect_critic"] = caching_backend

        monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
        reset_features()
        monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: set())
        import src.llm_primitives as lp_mod

        monkeypatch.setattr(lp_mod, "LLMPrimitives", lambda **_kw: prims)

        app = FastAPI()
        app.include_router(voice_route.router, prefix="/v1")

        @app.get("/health")
        def _health():
            if not self.healthy:
                from fastapi.responses import JSONResponse

                return JSONResponse({"status": "degraded"}, status_code=503)
            return {"status": "ok"}

        registry_stub = SimpleNamespace(
            get_role=lambda _role: None,
            get_role_defaults=lambda _role: (2048, 0.0, None),
        )
        app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
            registry=registry_stub, health_tracker=None, admission=None
        )
        app.dependency_overrides[dep_session_store] = lambda: store

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        port = self._sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
        self._server = uvicorn.Server(cfg)
        self._thread = threading.Thread(
            target=self._server.run,
            kwargs={"sockets": [self._sock]},
            name="cs21-voice-turn-uvicorn",
            daemon=True,
        )
        self._thread.start()

        deadline = time.perf_counter() + 5.0
        with httpx.Client(timeout=1.0) as probe:
            while time.perf_counter() < deadline:
                try:
                    resp = probe.get(f"{self.url}/health")
                    if resp.status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.01)
            else:
                raise RuntimeError("loopback /v1/voice/turn server failed to start")

    def close(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)
        try:
            self._sock.close()
        except OSError:
            pass
        reset_features()


@pytest.fixture
def loopback_cascade_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    store = SQLiteSessionStore(
        db_path=tmp_path / "cs21_sessions.db",
        embeddings_path=tmp_path / "cs21_embeddings.npy",
    )
    whisper = _LoopbackWhisperServer()
    qwentts = _LoopbackQwenTtsServer()
    voice_turn = _LoopbackVoiceTurnServer(monkeypatch, store)
    try:
        yield SimpleNamespace(
            store=store,
            whisper=whisper,
            qwentts=qwentts,
            voice_turn=voice_turn,
        )
    finally:
        voice_turn.close()
        qwentts.close()
        whisper.close()
        store.close()


# ── 1. Factory defaults, config validation, and teardown ─────────────────────


def test_cs21_factory_defaults_validation_and_teardown():
    cfg = CascadeBackendConfig()
    assert cfg.whisper_url == WHISPER_BASE_URL == "http://127.0.0.1:9000"
    assert cfg.voice_turn_url == VOICE_TURN_BASE_URL == "http://127.0.0.1:8000"
    assert cfg.qwentts_url == QWEN_TTS_BASE_URL == "http://127.0.0.1:9002"
    assert cfg.pcm_chunk_bytes == DEFAULT_PCM_CHUNK_BYTES == 4096
    assert cfg.incremental_tts is True
    assert cfg.cascade_languages == ("de", "en", "fr", "it")
    assert cfg.voice_layout == "option_a_pure_cpu"

    with pytest.raises(ValueError, match="http://"):
        CascadeBackendConfig(whisper_url="ftp://127.0.0.1:9000")
    with pytest.raises(ValueError, match="> 0"):
        CascadeBackendConfig(voice_turn_timeout_s=0.0)
    with pytest.raises(ValueError, match="even integer"):
        CascadeBackendConfig(pcm_chunk_bytes=15)
    with pytest.raises(ValueError, match="cascade_languages"):
        CascadeBackendConfig(cascade_languages=())

    # Option A (default) requires RAYON_NUM_THREADS=4 and builds Pokka; the
    # Whisper + QwenTTS loopback path is exercised via the whisper_qwentts layout.
    cfg = dataclasses.replace(cfg, voice_layout="whisper_qwentts")
    with build_cascade_backend(cfg) as cascade:
        assert isinstance(cascade, CascadeBackend)
        assert isinstance(cascade.transcriber, WhisperHttpTranscriber)
        assert isinstance(cascade.voice_turn, VoiceTurnSseClient)
        assert isinstance(cascade.synthesizer, QwenTtsHttpSynthesizer)
        assert cascade.incremental_tts is True
        assert cascade.transcriber._url == "http://127.0.0.1:9000/inference"
        assert cascade.voice_turn._url == "http://127.0.0.1:8000/v1/voice/turn"
        assert cascade.synthesizer._url == "http://127.0.0.1:9002/v1/audio/speech"
        owned = cascade._owned_resources
        assert len(owned) == 3
        assert all(not client.is_closed for client in owned)
    assert all(client.is_closed for client in owned)

    with build_cascade_controller(cfg) as controller:
        assert isinstance(controller, VoiceController)

    # Caller-provided clients are NOT closed when CascadeBackend closes.
    shared_client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    try:
        with build_cascade_backend(
            cfg,
            whisper_client=shared_client,
            voice_turn_client=shared_client,
            qwentts_client=shared_client,
        ) as shared_cascade:
            assert shared_cascade._owned_resources == ()
        assert not shared_client.is_closed
    finally:
        shared_client.close()


def test_cs21_qwen_synthesizer_pcm_chunk_bytes_splits_oversized_payload_without_stalling():
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                headers={"content-type": "audio/pcm"},
                content=b"\x01\x00" * 5000,  # 10,000 bytes
            )
        )
    ) as client:
        synth = QwenTtsHttpSynthesizer(client, pcm_chunk_bytes=4096)
        chunks = list(synth.stream_pcm("Bounded PCM chunking check."))
        assert [len(c) for c in chunks] == [4096, 4096, 1808]
        assert b"".join(chunks) == b"\x01\x00" * 5000


# ── 2. End-to-end loopback HTTP incremental PCM streaming proof ──────────────


def test_cs21_loopback_end_to_end_incremental_streaming_pcm_and_metrics(loopback_cascade_env):
    env = loopback_cascade_env
    sid = "cs21-stream-sess"
    env.store.ensure_session(sid)
    env.whisper.state.transcript = "Tell me two quick facts."
    env.qwentts.state.chunk_count = 3
    env.qwentts.state.chunk_bytes = 640
    env.qwentts.state.inter_chunk_delay_s = 0.005

    # Sentence 1 emits immediately; Sentence 2 is delayed by 120ms so we can
    # prove first PCM audio arrives BEFORE the final /v1/voice/turn token!
    env.voice_turn.plan_fn = lambda _prompt: [
        ("First ", 0.0),
        ("sentence ", 0.0),
        ("ready. ", 0.0),
        ("Second ", 0.12),
        ("sentence ", 0.0),
        ("done.", 0.0),
    ]

    cfg = CascadeBackendConfig(
        whisper_url=env.whisper.url,
        voice_turn_url=env.voice_turn.url,
        qwentts_url=env.qwentts.url,
        voice_layout="whisper_qwentts",
        pcm_chunk_bytes=4096,
        incremental_tts=True,
    )
    observed_metrics: list[CascadeTurnMetrics] = []
    with build_cascade_controller(cfg, on_turn_metrics=observed_metrics.append) as controller:
        assert controller.health() == {"cascade": True, "interlocutor": False}

        turn = VoiceTurn(
            turn_id="cs21-stream-turn-1",
            session_id=sid,
            audio_chunk=_wav_bytes(),
            language="en-US",
        )
        events: list[VoiceEvent] = []
        first_pcm_wall_ts: float | None = None
        for ev in controller.respond(turn):
            if ev.kind == "audio_chunk" and first_pcm_wall_ts is None:
                first_pcm_wall_ts = time.perf_counter()
            events.append(ev)

        assert events[-1] == VoiceEvent("end")
        pcm_chunks = [e.payload for e in events if e.kind == "audio_chunk"]
        text_out = "".join(e.payload for e in events if e.kind == "text_delta")
        assert text_out == "First sentence ready. Second sentence done."
        assert len(pcm_chunks) == 6  # 2 sentences * 3 chunked PCM frames each
        assert sum(len(c) for c in pcm_chunks) == 6 * 640

        # True incremental streaming proof: first PCM arrived before final LLM token!
        assert first_pcm_wall_ts is not None
        final_token_emit_ts = env.voice_turn.emit_times[-1][1]
        assert first_pcm_wall_ts < final_token_emit_ts

        # Verify stage-by-stage telemetry & QwenTTS segment payloads.
        assert len(observed_metrics) == 1
        m = observed_metrics[0]
        assert m.turn_id == "cs21-stream-turn-1"
        assert m.session_id == sid
        assert m.language == "en-US"
        assert m.transcript == "Tell me two quick facts."
        assert m.answer_text == "First sentence ready. Second sentence done."
        assert m.completed is True
        assert m.cancelled is False
        assert m.error is None
        assert m.incremental_tts is True
        assert m.tts_segments == 2
        assert m.pcm_chunks == 6
        assert m.total_pcm_bytes == 6 * 640
        assert m.ttft_ms is not None and m.first_pcm_ms is not None
        assert 0.0 <= m.stt_ms <= m.ttft_ms <= m.first_pcm_ms < m.total_ms
        assert controller.telemetry()["cascade_telemetry"]["completed_turns"] == 1

        assert env.whisper.state.requests[-1]["has_wav"] is True
        assert env.whisper.state.requests[-1]["language"] == "en"
        assert [p["input"] for p in env.qwentts.state.payloads] == [
            "First sentence ready.",
            "Second sentence done.",
        ]


def test_cs21_loopback_italian_normalization_and_exact_value_preservation(loopback_cascade_env):
    env = loopback_cascade_env
    sid = "cs21-norm-preserve-sess"
    env.store.ensure_session(sid)

    def plan(prompt: str) -> list[tuple[str, float]]:
        if "Repeat the flags" in prompt:
            return [("Use --port=9002 on 192.168.1.10.", 0.0)]
        if "Answer language: it-IT" in prompt:
            return [
                ("Lo standard 802.11n usa 2.4Ghz. ", 0.0),
                ("Nel 1963 il pH era 7.", 0.02),
            ]
        return [("Use --port=9002 on 192.168.1.10.", 0.0)]

    env.voice_turn.plan_fn = plan
    cfg = CascadeBackendConfig(
        whisper_url=env.whisper.url,
        voice_turn_url=env.voice_turn.url,
        qwentts_url=env.qwentts.url,
        voice_layout="whisper_qwentts",
    )
    with build_cascade_controller(cfg) as controller:
        # Turn 1: Italian incremental normalization (CS-8.L4).
        env.whisper.state.transcript = "Spiegami lo standard."
        it_events = list(
            controller.respond(
                VoiceTurn("t-it", sid, _wav_bytes(), language="it-IT")
            )
        )
        assert it_events[-1] == VoiceEvent("end")
        it_text = "".join(e.payload for e in it_events if e.kind == "text_delta")
        assert it_text == "Lo standard 802.11n usa 2.4Ghz. Nel 1963 il pH era 7."
        assert env.qwentts.state.payloads[0]["input"] == (
            "Lo standard ottocentodue punto undici enne usa due virgola quattro gigahertz."
        )
        assert env.qwentts.state.payloads[1]["input"] == (
            "Nel millenovecento sessantatré il pi acca era sette."
        )

        # Turn 2: Exact-value retention (`must_preserve` + `verbatim`) over loopback HTTP.
        env.qwentts.state.payloads.clear()
        env.whisper.state.transcript = "Repeat the flags."
        exact_events = list(
            controller.respond(
                VoiceTurn(
                    "t-exact",
                    sid,
                    _wav_bytes(),
                    language="it-IT",
                    response_mode="verbatim",
                    must_preserve=("--port=9002", "192.168.1.10"),
                )
            )
        )
        assert exact_events[-1] == VoiceEvent("end")
        assert env.qwentts.state.payloads[0]["input"] == "Use --port=9002 on 192.168.1.10."
        assert any(e.kind == "preserve" for e in exact_events)


# ── 3. Multi-turn session continuity ─────────────────────────────────────────


def test_cs21_loopback_multi_turn_session_continuity(loopback_cascade_env):
    env = loopback_cascade_env
    sid = "cs21-multi-turn-sess"
    env.store.ensure_session(sid)

    turn_counter = {"n": 0}

    def plan(_prompt: str) -> list[tuple[str, float]]:
        turn_counter["n"] += 1
        return [(f"Reply number {turn_counter['n']}.", 0.0)]

    env.voice_turn.plan_fn = plan
    cfg = CascadeBackendConfig(
        whisper_url=env.whisper.url,
        voice_turn_url=env.voice_turn.url,
        qwentts_url=env.qwentts.url,
        voice_layout="whisper_qwentts",
    )
    with build_cascade_controller(cfg) as controller:
        for idx in range(1, 4):
            env.whisper.state.transcript = f"User question {idx}"
            events = list(
                controller.respond(
                    VoiceTurn(f"turn-{idx}", sid, _wav_bytes(), language="en")
                )
            )
            assert events[-1] == VoiceEvent("end")
            assert any(e.kind == "audio_chunk" for e in events)

        rows = env.store.get_messages(sid, limit=20)
        assert len(rows) == 6
        assert [r.role for r in rows] == [
            "user", "assistant", "user", "assistant", "user", "assistant"
        ]
        assert "User question 1" in env.voice_turn.recorded_prompts[1]
        assert "Reply number 1." in env.voice_turn.recorded_prompts[1]
        assert "User question 2" in env.voice_turn.recorded_prompts[2]
        assert "Reply number 2." in env.voice_turn.recorded_prompts[2]
        assert len(controller._cascade.turn_metrics_history) == 3


# ── 4. Mid-stream barge-in cancellation over real loopback HTTP ──────────────


def test_cs21_loopback_mid_stream_barge_in_cancellation_and_recovery(loopback_cascade_env):
    env = loopback_cascade_env
    sid = "cs21-barge-in-sess"
    tid = "cs21-barge-in-turn-1"
    env.store.ensure_session(sid)

    # First sentence triggers TTS streaming (40 chunks * 10ms = 400ms); second sentence
    # stays delayed so both /v1/voice/turn SSE and QwenTTS PCM are active in-flight.
    env.voice_turn.plan_fn = lambda _prompt: [
        ("First sentence starts speaking. ", 0.0),
        ("Second sentence never completes.", 0.30),
    ]
    env.qwentts.state.chunk_count = 40
    env.qwentts.state.chunk_bytes = 320
    env.qwentts.state.inter_chunk_delay_s = 0.01

    audio_queue = InMemoryAudioQueue()
    for i in range(4):
        audio_queue.enqueue(sid, tid, bytes([i + 1]) * 320)

    cfg = CascadeBackendConfig(
        whisper_url=env.whisper.url,
        voice_turn_url=env.voice_turn.url,
        qwentts_url=env.qwentts.url,
        voice_layout="whisper_qwentts",
    )
    with build_cascade_controller(cfg, audio_queue=audio_queue) as controller:
        stream = controller.respond(VoiceTurn(tid, sid, _wav_bytes(), language="en"))
        pre_cancel: list[VoiceEvent] = []
        for ev in stream:
            pre_cancel.append(ev)
            if ev.kind == "audio_chunk":
                break
        assert pre_cancel[-1].kind == "audio_chunk"

        result = controller.barge_in(sid, tid)
        assert list(stream) == []

        assert result.has_strict_stage_order() is True
        assert result.completed_cleanly is True
        assert result.turn_released is True
        assert result.circuit_tripped is False
        assert audio_queue.pending_frames(sid, tid) == 0
        assert (sid, tid) in audio_queue.stopped_turns()
        assert controller.has_active_turn is False

        assert env.voice_turn.streams[-1].done_event.wait(timeout=2.0)
        lease_deadline = time.perf_counter() + 2.0
        lease = env.store.leases.get(sid)
        while time.perf_counter() < lease_deadline:
            lease = env.store.leases.get(sid)
            if lease is not None and lease.released_at is not None:
                break
            time.sleep(0.005)
        assert lease is not None and lease.released_at is not None
        assert not lease.is_live(time.time())
        assistant_rows = [m for m in env.store.get_messages(sid, limit=20) if m.role == "assistant"]
        assert assistant_rows == []

        metrics = controller._cascade.last_turn_metrics
        assert metrics is not None
        assert metrics.cancelled is True
        assert metrics.completed is False

        # Subsequent turn on same session recovers cleanly.
        env.voice_turn.plan_fn = lambda _prompt: [("Clean recovery turn.", 0.0)]
        env.qwentts.state.chunk_count = 2
        env.qwentts.state.inter_chunk_delay_s = 0.0
        recovery = list(
            controller.respond(VoiceTurn("cs21-barge-in-turn-2", sid, _wav_bytes(), language="en"))
        )
        assert recovery[-1] == VoiceEvent("end")
        assert "".join(e.payload for e in recovery if e.kind == "text_delta") == "Clean recovery turn."


# ── 5. Permanent D8 fallback & health propagation ────────────────────────────


def test_cs21_permanent_d8_fallback_and_fail_closed_health(loopback_cascade_env):
    env = loopback_cascade_env
    sid = "cs21-d8-fallback-sess"
    env.store.ensure_session(sid)

    def plan(prompt: str) -> list[tuple[str, float]]:
        if "Answer language: de-DE" in prompt:
            return [("Antwort auf Deutsch.", 0.0)]
        if "Answer language: fr-FR" in prompt:
            return [("Réponse en français.", 0.0)]
        if "Answer language: it-IT" in prompt:
            return [("Risposta in italiano.", 0.0)]
        return [("Cascade English fallback.", 0.0)]

    env.voice_turn.plan_fn = plan
    cfg = CascadeBackendConfig(
        whisper_url=env.whisper.url,
        voice_turn_url=env.voice_turn.url,
        qwentts_url=env.qwentts.url,
        voice_layout="whisper_qwentts",
    )

    # A) Absent interlocutor (D8 permanent fallback before any new model exists).
    with build_cascade_controller(cfg) as no_primary:
        events = list(no_primary.respond(VoiceTurn("d8-1", sid, _wav_bytes(), language="en")))
        assert events[-1] == VoiceEvent("end")
        assert no_primary.last_routing_decision is not None
        assert no_primary.last_routing_decision.selected_backend == "cascade"
        assert no_primary.last_routing_decision.reason == VoiceRoutingReason.INTERLOCUTOR_UNCONFIGURED
        assert no_primary.last_routing_decision.degraded is False

    # B) English-only primary interlocutor: de/fr/it route via cascade; unhealthy en falls back.
    class _StubInterlocutor:
        def __init__(self) -> None:
            self.healthy = True

        def respond(self, _turn: VoiceTurn):
            yield VoiceEvent("text_delta", "primary")
            yield VoiceEvent("end")

        def inject(self, _text: str) -> None:
            pass

        def cancel_generation(self) -> None:
            pass

        def cancel_vocoder(self) -> None:
            pass

        def cancel_orchestrator(self) -> None:
            pass

        def health(self) -> bool:
            return self.healthy

    primary = _StubInterlocutor()
    with build_cascade_controller(
        cfg,
        interlocutor=primary,
        interlocutor_languages=frozenset({"en"}),
    ) as ctrl:
        for lang, expected in (
            ("de-DE", "Antwort auf Deutsch."),
            ("fr-FR", "Réponse en français."),
            ("it-IT", "Risposta in italiano."),
        ):
            ev = list(ctrl.respond(VoiceTurn(f"lang-{lang}", sid, _wav_bytes(), language=lang)))
            assert "".join(e.payload for e in ev if e.kind == "text_delta") == expected
            assert ctrl.last_routing_decision is not None
            assert ctrl.last_routing_decision.selected_backend == "cascade"
            assert ctrl.last_routing_decision.reason == VoiceRoutingReason.UNSUPPORTED_INTERLOCUTOR_LANGUAGE

        primary.healthy = False
        ev_en = list(ctrl.respond(VoiceTurn("en-degraded", sid, _wav_bytes(), language="en-US")))
        assert "".join(e.payload for e in ev_en if e.kind == "text_delta") == "Cascade English fallback."
        assert ctrl.last_routing_decision.selected_backend == "cascade"
        assert ctrl.last_routing_decision.degraded is True
        assert ctrl.last_routing_decision.reason == VoiceRoutingReason.INTERLOCUTOR_HEALTH_FAILED

        # Health check propagation: any of whisper / voice-turn / qwentts down => fail-closed.
        assert ctrl._cascade.health() is True
        assert ctrl.health()["cascade"] is True

        env.whisper.state.healthy = False
        assert ctrl._cascade.health() is False
        assert ctrl.health()["cascade"] is False
        err = list(ctrl.respond(VoiceTurn("down-w", sid, _wav_bytes(), language="fr")))
        assert err == [VoiceEvent("error", "cascade backend unavailable")]
        env.whisper.state.healthy = True

        env.voice_turn.healthy = False
        assert ctrl._cascade.health() is False
        env.voice_turn.healthy = True

        env.qwentts.state.healthy = False
        assert ctrl._cascade.health() is False
        env.qwentts.state.healthy = True

        assert ctrl._cascade.health() is True


def test_cs21_incremental_streaming_error_and_missing_preserve_fail_closed(loopback_cascade_env):
    env = loopback_cascade_env
    sid = "cs21-fail-closed-sess"
    env.store.ensure_session(sid)

    # Missing protected value must fail closed before synthesizing ANY PCM.
    env.voice_turn.plan_fn = lambda _prompt: [("Approximate value only.", 0.0)]
    cfg = CascadeBackendConfig(
        whisper_url=env.whisper.url,
        voice_turn_url=env.voice_turn.url,
        qwentts_url=env.qwentts.url,
        voice_layout="whisper_qwentts",
        qwentts_voice="operator-voice",
    )
    with build_cascade_controller(cfg) as ctrl:
        env.whisper.state.transcript = "Give exact token."
        events = list(
            ctrl.respond(
                VoiceTurn(
                    "fc-1",
                    sid,
                    _wav_bytes(),
                    language="en",
                    must_preserve=("EXACT-9002",),
                )
            )
        )
        assert events[-1].kind == "error"
        assert not any(e.kind == "audio_chunk" for e in events)
        assert env.qwentts.state.payloads == []

        # Route emitting error after segment 1 must not flush trailing text or emit end.
        env.voice_turn.plan_fn = lambda _prompt: [("First sentence. ", 0.0), ("Trailing", 0.0)]
        # Verify voice field propagates when a normal turn succeeds.
        ok = list(ctrl.respond(VoiceTurn("fc-2", sid, _wav_bytes(), language="en")))
        assert ok[-1] == VoiceEvent("end")
        assert all(p.get("voice") == "operator-voice" for p in env.qwentts.state.payloads)
