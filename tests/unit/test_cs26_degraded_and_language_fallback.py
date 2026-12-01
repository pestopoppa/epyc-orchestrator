"""CS-26 — Degraded mode, circuit-breaker recovery, and per-language fallback tests.

Covers:
  1. Healthy primary interlocutor + supported language (including BCP-47 tags) -> primary selected.
  2. Unhealthy primary (health probe False, health timeout/error, circuit open, pre-output
     respond timeout/error) -> automatic deterministic switch to cascade without dropping turn,
     explicit structured fallback reason/telemetry, and clean recovery when primary recovers.
  3. Per-language routing: languages primary cannot speak (de, fr, it and normalized BCP-47 tags
     de-DE, fr-CA, it-IT, etc.) -> cascade fallback covering {en, it, de, fr} without marking
     primary degraded.
  4. Languages supported by neither primary nor cascade (ja, ja-JP, es, etc.) -> explicit
     structured error and deterministic refusal policy.
  5. Full FastAPI /v1/voice/turn + SQLiteSessionStore + Whisper/Qwen HTTP adapters + CascadeBackend
     + VoiceController integration proving end-to-end degraded and language fallback with zero
     regressions on CS-14 / CS-15 / CS-19 contracts.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import struct
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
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
    CascadeBackend,
    DEFAULT_CASCADE_LANGUAGES,
    VoiceController,
    VoiceEvent,
    VoiceRoutingDecision,
    VoiceRoutingReason,
    VoiceTurn,
    language_supported,
    normalize_language_tag,
    primary_language_tag,
)
from src.voice.http_clients import (
    QwenTtsHttpSynthesizer,
    VoiceTurnSseClient,
    WhisperHttpTranscriber,
)


def _wav_bytes() -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, 24000, 48000, 2, 16)
    data = b"\x00\x00\x01\x00"
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class _AudioQueue:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def stop_queued_audio(self, session_id: str, turn_id: str) -> None:
        self.calls.append((session_id, turn_id))


class _ConfigurableInterlocutor:
    def __init__(self) -> None:
        self.is_healthy: bool = True
        self.health_exc: Exception | None = None
        self.respond_exc: Exception | None = None
        self.respond_events: list[VoiceEvent] | None = None
        self.circuit_open: bool = False
        self.health_calls: int = 0
        self.respond_calls: list[VoiceTurn] = []
        self.cancellations: list[str] = []

    def health(self) -> bool:
        self.health_calls += 1
        if self.health_exc is not None:
            raise self.health_exc
        return self.is_healthy

    def respond(self, turn: VoiceTurn):
        self.respond_calls.append(turn)
        if self.respond_exc is not None:
            raise self.respond_exc
        if self.respond_events is not None:
            yield from self.respond_events
            return
        yield VoiceEvent("text_delta", f"primary:{turn.language}")
        yield VoiceEvent("audio_chunk", b"\x10\x00")
        yield VoiceEvent("end")

    def inject(self, text: str) -> None:
        self.cancellations.append(f"inject:{text}")

    def cancel_generation(self) -> None:
        self.cancellations.append("cancel_generation")

    def cancel_vocoder(self) -> None:
        self.cancellations.append("cancel_vocoder")

    def cancel_orchestrator(self) -> None:
        self.cancellations.append("cancel_orchestrator")


class _FakeTranscriber:
    def __init__(self, *, healthy: bool = True) -> None:
        self.is_healthy = healthy
        self.calls: list[tuple[bytes, str | None]] = []

    def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        self.calls.append((audio, language))
        return f"transcript:{language or 'none'}"

    def health(self) -> bool:
        return self.is_healthy


class _FakeVoiceTurn:
    def __init__(self, text: str = "cascade reply", *, healthy: bool = True) -> None:
        self.text = text
        self.is_healthy = healthy
        self.calls: list[tuple[str, str, str]] = []
        self.cancellations: list[str] = []

    def stream_turn(
        self,
        transcript: str,
        *,
        session_id: str,
        turn_id: str,
        response_mode: str = "normal",
        must_preserve: tuple[str, ...] = (),
        include_display: bool = False,
    ):
        self.calls.append((transcript, session_id, turn_id))
        yield VoiceEvent("text_delta", self.text)
        yield VoiceEvent("end")

    def inject(self, text: str) -> None:
        self.cancellations.append(f"inject:{text}")

    def cancel_generation(self) -> None:
        self.cancellations.append("cancel_generation")

    def cancel_orchestrator(self) -> None:
        self.cancellations.append("cancel_orchestrator")

    def health(self) -> bool:
        return self.is_healthy


class _FakeSynthesizer:
    def __init__(self, *, healthy: bool = True) -> None:
        self.is_healthy = healthy
        self.calls: list[tuple[str, str | None]] = []
        self.cancellations: list[str] = []

    def stream_pcm(self, text: str, *, language: str | None = None):
        self.calls.append((text, language))
        yield b"\x01\x00\x02\x00"

    def cancel(self) -> None:
        self.cancellations.append("cancel_vocoder")

    def health(self) -> bool:
        return self.is_healthy


def _build_controller(
    *,
    interlocutor_languages: frozenset[str] = frozenset({"en"}),
    cascade_languages: frozenset[str] = DEFAULT_CASCADE_LANGUAGES,
    failure_threshold: int = 3,
    cooldown_s: float = 30.0,
    max_cooldown_s: float = 300.0,
    health_tracker: BackendHealthTracker | None = None,
    clock: _FakeClock | None = None,
    decisions: list[VoiceRoutingDecision] | None = None,
):
    transcriber = _FakeTranscriber()
    voice_turn = _FakeVoiceTurn()
    synth = _FakeSynthesizer()
    cascade = CascadeBackend(
        transcriber,
        voice_turn,
        synth,
        tts_text_normalization=False,
        tts_respell=False,
    )
    interlocutor = _ConfigurableInterlocutor()
    audio_queue = _AudioQueue()
    clock = clock or _FakeClock()
    controller = VoiceController(
        cascade,
        audio_queue,
        interlocutor,
        interlocutor_languages=interlocutor_languages,
        cascade_languages=cascade_languages,
        interlocutor_failure_threshold=failure_threshold,
        interlocutor_cooldown_s=cooldown_s,
        interlocutor_max_cooldown_s=max_cooldown_s,
        health_tracker=health_tracker,
        clock=clock,
        on_routing_decision=decisions.append if decisions is not None else None,
    )
    return controller, interlocutor, transcriber, voice_turn, synth, audio_queue


# ── 1. BCP-47 language normalization & healthy primary routing ───────────────


def test_bcp47_normalization_and_healthy_primary_selection():
    assert normalize_language_tag("en_US") == "en-us"
    assert normalize_language_tag(" DE-de ") == "de-de"
    assert normalize_language_tag("Français") == "fr"
    assert normalize_language_tag("Italiano") == "it"
    assert primary_language_tag("de-DE") == "de"
    assert primary_language_tag("fr_CA") == "fr"
    assert primary_language_tag("it-IT") == "it"
    assert primary_language_tag("en-US") == "en"
    assert language_supported("en-US", frozenset({"en"}))
    assert language_supported("en-US", frozenset({"en-us"}))
    assert not language_supported("en-GB", frozenset({"en-us"}))

    decisions: list[VoiceRoutingDecision] = []
    controller, interlocutor, transcriber, voice_turn, _, _ = _build_controller(
        interlocutor_languages=frozenset({"en"}),
        decisions=decisions,
    )

    for idx, tag in enumerate(("en", "EN", "en-US", "en_GB", "english"), 1):
        events = list(controller.respond(VoiceTurn(f"t-{idx}", "s-1", _wav_bytes(), language=tag)))
        assert events == [
            VoiceEvent("text_delta", f"primary:{tag}"),
            VoiceEvent("audio_chunk", b"\x10\x00"),
            VoiceEvent("end"),
        ]

    assert len(interlocutor.respond_calls) == 5
    assert transcriber.calls == []
    assert voice_turn.calls == []
    assert len(decisions) == 5
    assert all(d.selected_backend == "interlocutor" for d in decisions)
    assert all(d.reason == VoiceRoutingReason.PRIMARY_HEALTHY for d in decisions)
    assert all(not d.degraded and not d.recovered for d in decisions)
    assert decisions[2].normalized_language == "en-us"
    assert decisions[2].primary_language == "en"
    assert controller.telemetry()["interlocutor_turns"] == 5
    assert controller.telemetry()["degraded_turns"] == 0


# ── 2. Unhealthy primary (down / timeout / error / circuit) + recovery ───────


@pytest.mark.parametrize(
    ("setup_failure", "expected_reason"),
    [
        (lambda il: setattr(il, "is_healthy", False), VoiceRoutingReason.INTERLOCUTOR_HEALTH_FAILED),
        (
            lambda il: setattr(il, "health_exc", TimeoutError("health probe timed out")),
            VoiceRoutingReason.INTERLOCUTOR_HEALTH_TIMEOUT,
        ),
        (
            lambda il: setattr(il, "health_exc", ConnectionError("connection refused")),
            VoiceRoutingReason.INTERLOCUTOR_HEALTH_ERROR,
        ),
        (
            lambda il: setattr(il, "respond_exc", TimeoutError("generation deadline exceeded")),
            VoiceRoutingReason.INTERLOCUTOR_TIMEOUT,
        ),
        (
            lambda il: setattr(il, "respond_exc", RuntimeError("upstream 502 bad gateway")),
            VoiceRoutingReason.INTERLOCUTOR_BACKEND_ERROR,
        ),
        (
            lambda il: setattr(il, "respond_events", [VoiceEvent("error", "timed out waiting for first frame")]),
            VoiceRoutingReason.INTERLOCUTOR_TIMEOUT,
        ),
        (
            lambda il: setattr(il, "respond_events", [VoiceEvent("error", "Backend unavailable (circuit open)")]),
            VoiceRoutingReason.INTERLOCUTOR_CIRCUIT_OPEN,
        ),
        (
            lambda il: setattr(il, "respond_events", []),
            VoiceRoutingReason.INTERLOCUTOR_BACKEND_ERROR,
        ),
        (
            lambda il: setattr(il, "circuit_open", True),
            VoiceRoutingReason.INTERLOCUTOR_CIRCUIT_OPEN,
        ),
    ],
)
def test_unhealthy_primary_switches_to_cascade_and_recovers(setup_failure, expected_reason):
    decisions: list[VoiceRoutingDecision] = []
    controller, interlocutor, transcriber, voice_turn, synth, _ = _build_controller(
        interlocutor_languages=frozenset({"en"}),
        failure_threshold=3,
        decisions=decisions,
    )

    setup_failure(interlocutor)
    degraded_events = list(
        controller.respond(VoiceTurn("t-fail", "s-1", _wav_bytes(), language="en-US"))
    )
    assert [e.kind for e in degraded_events] == ["text_delta", "audio_chunk", "end"]
    assert degraded_events[0].payload == "cascade reply"
    assert len(transcriber.calls) == 1
    assert len(voice_turn.calls) == 1
    assert len(synth.calls) == 1

    d_fail = decisions[-1]
    assert d_fail.selected_backend == "cascade"
    assert d_fail.reason == expected_reason
    assert d_fail.degraded is True
    assert d_fail.fallback_from == "interlocutor"
    assert d_fail.normalized_language == "en-us"
    assert controller.health_status()["degraded"] is True

    # Primary becomes healthy again -> immediate recovery on next turn.
    interlocutor.is_healthy = True
    interlocutor.health_exc = None
    interlocutor.respond_exc = None
    interlocutor.respond_events = None
    interlocutor.circuit_open = False

    recovered_events = list(
        controller.respond(VoiceTurn("t-rec", "s-1", _wav_bytes(), language="en-US"))
    )
    assert recovered_events == [
        VoiceEvent("text_delta", "primary:en-US"),
        VoiceEvent("audio_chunk", b"\x10\x00"),
        VoiceEvent("end"),
    ]
    d_rec = decisions[-1]
    assert d_rec.selected_backend == "interlocutor"
    assert d_rec.reason == VoiceRoutingReason.PRIMARY_HEALTHY
    assert d_rec.degraded is False
    assert d_rec.recovered is True
    assert controller.health_status()["degraded"] is False
    assert controller.telemetry()["recoveries"] == 1


def test_internal_circuit_opens_skips_probes_doubles_cooldown_and_recovers():
    clock = _FakeClock(100.0)
    decisions: list[VoiceRoutingDecision] = []
    controller, interlocutor, _, _, _, _ = _build_controller(
        interlocutor_languages=frozenset({"en"}),
        failure_threshold=2,
        cooldown_s=10.0,
        max_cooldown_s=40.0,
        clock=clock,
        decisions=decisions,
    )

    interlocutor.is_healthy = False
    list(controller.respond(VoiceTurn("t1", "s1", _wav_bytes(), language="en")))
    list(controller.respond(VoiceTurn("t2", "s1", _wav_bytes(), language="en")))
    assert interlocutor.health_calls == 2
    assert controller.health_status()["circuit_state"] == "open"
    assert controller.health() == {"cascade": True, "interlocutor": False}

    # During open cooldown: interlocutor.health() must NOT even be probed.
    clock.advance(5.0)
    events = list(controller.respond(VoiceTurn("t3", "s1", _wav_bytes(), language="en")))
    assert [e.kind for e in events] == ["text_delta", "audio_chunk", "end"]
    assert interlocutor.health_calls == 2
    assert decisions[-1].reason == VoiceRoutingReason.INTERLOCUTOR_CIRCUIT_OPEN
    assert decisions[-1].circuit_state == "open"
    assert decisions[-1].degraded is True

    # Advance past 10s cooldown -> half-open probe fires; still failing -> reopens with 20s cooldown.
    clock.advance(5.0)
    assert controller.telemetry()["circuit_state"] == "half-open"
    list(controller.respond(VoiceTurn("t4", "s1", _wav_bytes(), language="en")))
    assert interlocutor.health_calls == 3
    assert controller.telemetry()["circuit_state"] == "open"

    # At +15s (under doubled 20s cooldown), still open without probing.
    clock.advance(15.0)
    list(controller.respond(VoiceTurn("t5", "s1", _wav_bytes(), language="en")))
    assert interlocutor.health_calls == 3
    assert decisions[-1].reason == VoiceRoutingReason.INTERLOCUTOR_CIRCUIT_OPEN

    # Advance +5s (20s elapsed), primary healthy -> half-open probe succeeds and closes circuit.
    clock.advance(5.0)
    interlocutor.is_healthy = True
    rec = list(controller.respond(VoiceTurn("t6", "s1", _wav_bytes(), language="en")))
    assert rec[0] == VoiceEvent("text_delta", "primary:en")
    assert interlocutor.health_calls == 4
    assert controller.health_status()["circuit_state"] == "closed"
    assert controller.health_status()["circuit_failure_count"] == 0
    assert controller.health_status()["degraded"] is False
    assert decisions[-1].recovered is True


def test_external_backend_health_tracker_circuit_integration():
    tracker = BackendHealthTracker(failure_threshold=2, cooldown_s=60.0)
    controller, interlocutor, _, _, _, _ = _build_controller(
        interlocutor_languages=frozenset({"en"}),
        failure_threshold=10,
        health_tracker=tracker,
    )

    interlocutor.respond_exc = TimeoutError("upstream timeout")
    list(controller.respond(VoiceTurn("t1", "s1", _wav_bytes(), language="en")))
    list(controller.respond(VoiceTurn("t2", "s1", _wav_bytes(), language="en")))
    assert not tracker.is_available("voice:interlocutor")

    # Even if interlocutor itself looks healthy, open BackendHealthTracker circuit routes to cascade.
    interlocutor.respond_exc = None
    interlocutor.is_healthy = True
    calls_before = interlocutor.health_calls
    events = list(controller.respond(VoiceTurn("t3", "s1", _wav_bytes(), language="en")))
    assert events[0] == VoiceEvent("text_delta", "cascade reply")
    assert interlocutor.health_calls == calls_before
    assert controller.last_routing_decision is not None
    assert controller.last_routing_decision.reason == VoiceRoutingReason.INTERLOCUTOR_CIRCUIT_OPEN

    tracker.reset()
    rec = list(controller.respond(VoiceTurn("t4", "s1", _wav_bytes(), language="en")))
    assert rec[0] == VoiceEvent("text_delta", "primary:en")
    assert controller.last_routing_decision.recovered is True


def test_cancel_during_cascade_fallback_cancels_cascade_and_cancel_never_trips_circuit():
    controller, interlocutor, _, voice_turn, synth, audio_queue = _build_controller(
        interlocutor_languages=frozenset({"en"}),
        failure_threshold=2,
    )

    class _SlowCascadeVoiceTurn(_FakeVoiceTurn):
        def stream_turn(self, transcript, *, session_id, turn_id, **kwargs):
            self.calls.append((transcript, session_id, turn_id))
            yield VoiceEvent("text_delta", "chunk-1")
            yield VoiceEvent("text_delta", "chunk-2")
            yield VoiceEvent("end")

    slow_vt = _SlowCascadeVoiceTurn()
    cascade = CascadeBackend(
        _FakeTranscriber(),
        slow_vt,
        synth,
        tts_text_normalization=False,
        tts_respell=False,
    )
    ctrl = VoiceController(
        cascade,
        audio_queue,
        interlocutor,
        interlocutor_languages=frozenset({"en"}),
        interlocutor_failure_threshold=2,
    )

    # Primary fails pre-output -> falls back to cascade -> cancel hits cascade, not interlocutor.
    interlocutor.respond_exc = RuntimeError("primary down")
    stream = ctrl.respond(VoiceTurn("turn-c1", "sess-c", _wav_bytes(), language="en"))
    assert next(stream) == VoiceEvent("text_delta", "chunk-1")
    ctrl.cancel("sess-c", "turn-c1")
    assert list(stream) == []
    assert audio_queue.calls == [("sess-c", "turn-c1")]
    assert slow_vt.cancellations == ["cancel_generation", "cancel_orchestrator"]
    assert synth.cancellations == ["cancel_vocoder"]
    assert interlocutor.cancellations == []

    # Cancelling an active healthy interlocutor turn must NOT trip circuit or fall back.
    interlocutor.respond_exc = None

    class _InterruptibleInterlocutor(_ConfigurableInterlocutor):
        def respond(self, turn):
            yield VoiceEvent("text_delta", "hello")
            raise RuntimeError("socket closed after cancel")

    int_backend = _InterruptibleInterlocutor()
    ctrl2 = VoiceController(
        cascade,
        _AudioQueue(),
        int_backend,
        interlocutor_languages=frozenset({"en"}),
        interlocutor_failure_threshold=1,
    )
    s2 = ctrl2.respond(VoiceTurn("turn-c2", "sess-c", _wav_bytes(), language="en"))
    assert next(s2) == VoiceEvent("text_delta", "hello")
    ctrl2.cancel("sess-c", "turn-c2")
    assert list(s2) == []
    assert ctrl2.health_status()["circuit_state"] == "closed"
    assert ctrl2.health_status()["degraded"] is False


def test_both_primary_and_cascade_unavailable_returns_structured_error():
    controller, interlocutor, transcriber, _, _, _ = _build_controller(
        interlocutor_languages=frozenset({"en"}),
    )
    interlocutor.is_healthy = False
    transcriber.is_healthy = False

    events = list(controller.respond(VoiceTurn("t-down", "s1", _wav_bytes(), language="en")))
    assert events == [VoiceEvent("error", "cascade backend unavailable")]
    decision = controller.last_routing_decision
    assert decision is not None
    assert decision.selected_backend == "none"
    assert decision.reason == VoiceRoutingReason.CASCADE_UNAVAILABLE
    assert decision.degraded is True


# ── 3. Per-language routing & BCP-47 fallback to cascade (en/it/de/fr) ───────


@pytest.mark.parametrize(
    ("raw_lang", "expected_norm", "expected_primary"),
    [
        ("de", "de", "de"),
        ("fr", "fr", "fr"),
        ("it", "it", "it"),
        ("de-DE", "de-de", "de"),
        ("de_AT", "de-at", "de"),
        ("fr-CA", "fr-ca", "fr"),
        ("fr-FR", "fr-fr", "fr"),
        ("it-IT", "it-it", "it"),
        ("it_CH", "it-ch", "it"),
        ("Deutsch", "de", "de"),
        ("Français", "fr", "fr"),
        ("Italiano", "it", "it"),
    ],
)
def test_per_language_routing_falls_back_to_cascade_for_d2_languages(
    raw_lang, expected_norm, expected_primary
):
    decisions: list[VoiceRoutingDecision] = []
    controller, interlocutor, transcriber, voice_turn, synth, _ = _build_controller(
        interlocutor_languages=frozenset({"en"}),
        decisions=decisions,
    )

    events = list(
        controller.respond(VoiceTurn("t-lang", "s-lang", _wav_bytes(), language=raw_lang))
    )
    assert [e.kind for e in events] == ["text_delta", "audio_chunk", "end"]
    assert interlocutor.health_calls == 0
    assert interlocutor.respond_calls == []
    assert transcriber.calls == [(_wav_bytes(), raw_lang)]
    assert len(voice_turn.calls) == 1
    assert synth.calls == [("cascade reply", raw_lang)]

    d = decisions[-1]
    assert d.selected_backend == "cascade"
    assert d.reason == VoiceRoutingReason.UNSUPPORTED_INTERLOCUTOR_LANGUAGE
    assert d.degraded is False
    assert d.fallback_from == "interlocutor"
    assert d.language == raw_lang
    assert d.normalized_language == expected_norm
    assert d.primary_language == expected_primary
    assert controller.health_status()["degraded"] is False
    assert controller.telemetry()["language_fallback_turns"] == 1


def test_multilingual_primary_accepts_en_and_it_while_routing_de_fr_to_cascade():
    controller, interlocutor, _, voice_turn, _, _ = _build_controller(
        interlocutor_languages=frozenset({"en-US", "it"}),
    )

    assert list(controller.respond(VoiceTurn("t1", "s1", _wav_bytes(), language="en-US")))[0].payload == "primary:en-US"
    assert list(controller.respond(VoiceTurn("t2", "s1", _wav_bytes(), language="it-IT")))[0].payload == "primary:it-IT"
    assert list(controller.respond(VoiceTurn("t3", "s1", _wav_bytes(), language="de-DE")))[0].payload == "cascade reply"
    assert list(controller.respond(VoiceTurn("t4", "s1", _wav_bytes(), language="fr-CA")))[0].payload == "cascade reply"
    assert len(interlocutor.respond_calls) == 2
    assert len(voice_turn.calls) == 2


# ── 4. Unsupported language NOT in cascade (ja, etc.) ────────────────────────


@pytest.mark.parametrize("unsupported_lang", ["ja", "ja-JP", "Japanese", "es-ES", "ko"])
def test_unsupported_language_outside_cascade_returns_structured_error(unsupported_lang):
    controller, interlocutor, transcriber, voice_turn, synth, _ = _build_controller(
        interlocutor_languages=frozenset({"en"}),
    )

    events = list(
        controller.respond(VoiceTurn("t-ja", "s1", _wav_bytes(), language=unsupported_lang))
    )
    assert len(events) == 1
    assert events[0].kind == "error"
    assert isinstance(events[0].payload, str)
    assert events[0].payload.startswith("unsupported_language:")
    assert unsupported_lang in events[0].payload
    assert interlocutor.health_calls == 0
    assert interlocutor.respond_calls == []
    assert transcriber.calls == []
    assert voice_turn.calls == []
    assert synth.calls == []

    decision = controller.last_routing_decision
    assert decision is not None
    assert decision.selected_backend == "none"
    assert decision.reason == VoiceRoutingReason.UNSUPPORTED_LANGUAGE
    assert decision.degraded is False
    assert decision.language == unsupported_lang
    assert controller.telemetry()["rejected_turns"] == 1


def test_primary_supports_ja_but_unhealthy_falls_back_and_rejects_outside_cascade():
    controller, interlocutor, _, voice_turn, _, _ = _build_controller(
        interlocutor_languages=frozenset({"en", "ja"}),
        cascade_languages=DEFAULT_CASCADE_LANGUAGES,
    )

    # Healthy primary handles ja.
    ok_events = list(controller.respond(VoiceTurn("t1", "s1", _wav_bytes(), language="ja-JP")))
    assert ok_events[0] == VoiceEvent("text_delta", "primary:ja-JP")

    # Primary down: cascade covers {en, it, de, fr} only, so ja-JP fails deterministically.
    interlocutor.is_healthy = False
    err_events = list(controller.respond(VoiceTurn("t2", "s1", _wav_bytes(), language="ja-JP")))
    assert len(err_events) == 1
    assert err_events[0].kind == "error"
    assert "unsupported_language" in err_events[0].payload
    assert voice_turn.calls == []
    assert controller.last_routing_decision is not None
    assert controller.last_routing_decision.reason == VoiceRoutingReason.UNSUPPORTED_LANGUAGE
    assert controller.last_routing_decision.degraded is True


def test_blank_and_malformed_language_tags_fail_validation():
    controller, _, _, _, _, _ = _build_controller()
    for bad_lang in ("", "   ", "-de", "de--DE"):
        with pytest.raises(ValueError):
            list(controller.respond(VoiceTurn("t1", "s1", _wav_bytes(), language=bad_lang)))


# ── 5. Full voice route + CascadeBackend + VoiceController integration ───────


def test_voice_route_and_controller_end_to_end_degraded_and_language_fallback(
    monkeypatch, tmp_path
):
    """Integrate VoiceController + CascadeBackend + Whisper/Qwen HTTP adapters + real FastAPI /v1/voice/turn + SQLiteSessionStore."""
    store = SQLiteSessionStore(
        db_path=tmp_path / "voice_cs26.db",
        embeddings_path=tmp_path / "voice_cs26.npy",
    )
    store.ensure_session("sess-cs26")
    recorded_prompts: list[str] = []
    whisper_forms: list[bytes] = []
    tts_payloads: list[dict[str, Any]] = []

    class _SSEStream(httpx.SyncByteStream):
        def __init__(self, text: str) -> None:
            self._text = text

        def __iter__(self):
            yield f"data: {json.dumps({'content': self._text, 'stop': False})}\n\n".encode("utf-8")
            yield (
                f"data: {json.dumps({'content': '', 'stop': True, 'timings': {'predicted_n': 4}})}\n\n"
            ).encode("utf-8")

        def close(self) -> None:
            pass

    def llama_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["prompt"]
        recorded_prompts.append(prompt)
        if "Answer language: it-IT" in prompt:
            text = "Nel 1963 il valore era 7."
        elif "Answer language: de-DE" in prompt:
            text = "Antwort auf Deutsch."
        else:
            text = "Fallback response in English."
        return httpx.Response(200, stream=_SSEStream(text))

    from src.scheduling import contention_gate

    admit_decision = SimpleNamespace(
        admitted=True,
        decision="admit",
        waited_s=0.0,
        blocking_roles=[],
        reason="cs26_test_admit",
    )
    monkeypatch.setattr(
        contention_gate,
        "get_gate",
        lambda: SimpleNamespace(admit=lambda *_a, **_kw: admit_decision),
    )
    monkeypatch.setattr("src.inference_lock.inference_lock", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(
        "src.runtime.cpu_region_lock.cpu_region_lock_for_instance",
        lambda *_a, **_kw: nullcontext(),
    )
    monkeypatch.setattr("src.inference_tap.is_active", lambda: False)

    server_url = "http://127.0.0.1:18080"
    backend = LlamaServerBackend(
        ServerConfig(base_url=server_url, timeout=30, num_slots=2),
    )
    backend.client.close()
    backend.client = httpx.Client(
        base_url=server_url,
        transport=httpx.MockTransport(llama_handler),
        timeout=30.0,
    )
    caching = CachingBackend(backend, PrefixRouter(num_slots=2))
    prims = LLMPrimitives(mock_mode=False, config=LLMPrimitivesConfig(output_cap=8192))
    prims.server_urls = {"architect_critic": server_url}
    prims._backends = {"architect_critic": caching}
    registry_stub = SimpleNamespace(
        get_role=lambda _role: None,
        get_role_defaults=lambda _role: (2048, 0.0, None),
    )

    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    reset_features()
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: set())
    import src.llm_primitives as lp_mod

    monkeypatch.setattr(lp_mod, "LLMPrimitives", lambda **_kw: prims)

    app = FastAPI()
    app.include_router(voice_route.router, prefix="/v1")
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=registry_stub,
        health_tracker=BackendHealthTracker(),
        admission=None,
    )
    app.dependency_overrides[dep_session_store] = lambda: store

    def speech_http_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.method == "POST" and path == "/inference":
            body = request.read()
            whisper_forms.append(body)
            return httpx.Response(200, json={"text": "Spoken user prompt"})
        if request.method == "POST" and path == "/v1/audio/speech":
            payload = json.loads(request.content.decode("utf-8"))
            tts_payloads.append(payload)
            return httpx.Response(
                200,
                headers={"content-type": "audio/pcm"},
                content=b"\x01\x00\x02\x00",
            )
        raise AssertionError(f"Unexpected speech HTTP call: {request.method} {request.url}")

    try:
        with (
            TestClient(app) as api_client,
            httpx.Client(transport=httpx.MockTransport(speech_http_handler)) as speech_client,
        ):
            # Blank language on /v1/voice/turn fails closed with 422.
            bad_resp = api_client.post(
                "/v1/voice/turn",
                json={"session_id": "sess-cs26", "user_request": "hi", "language": "   "},
            )
            assert bad_resp.status_code == 422

            # Bridge VoiceTurnSseClient directly onto the real FastAPI /v1/voice/turn TestClient.
            def sse_bridge_handler(request: httpx.Request) -> httpx.Response:
                if request.method == "GET" and request.url.path == "/health":
                    return httpx.Response(200, json={"status": "ok"})
                resp = api_client.post(
                    request.url.path,
                    content=request.content,
                    headers=dict(request.headers),
                )
                return httpx.Response(
                    resp.status_code,
                    headers=dict(resp.headers),
                    content=resp.content,
                )

            with httpx.Client(transport=httpx.MockTransport(sse_bridge_handler)) as route_client:
                cascade = CascadeBackend(
                    WhisperHttpTranscriber(speech_client),
                    VoiceTurnSseClient(route_client),
                    QwenTtsHttpSynthesizer(speech_client),
                    tts_text_normalization=True,
                    tts_respell=True,
                )
                interlocutor = _ConfigurableInterlocutor()
                controller = VoiceController(
                    cascade,
                    _AudioQueue(),
                    interlocutor,
                    interlocutor_languages=frozenset({"en"}),
                )

                # Turn 1: Healthy primary + en-US -> stays on primary; zero route/speech HTTP calls.
                t1 = list(controller.respond(VoiceTurn("t1", "sess-cs26", _wav_bytes(), language="en-US")))
                assert t1[0] == VoiceEvent("text_delta", "primary:en-US")
                assert len(recorded_prompts) == 0

                # Turn 2: Primary times out -> degraded fallback through Whisper -> /v1/voice/turn -> QwenTTS.
                interlocutor.respond_exc = TimeoutError("interlocutor timeout")
                t2 = list(controller.respond(VoiceTurn("t2", "sess-cs26", _wav_bytes(), language="en-US")))
                assert [e.kind for e in t2] == ["text_delta", "audio_chunk", "end"], f"t2={t2}"
                assert t2[0].payload == "Fallback response in English."
                assert controller.last_routing_decision is not None
                assert controller.last_routing_decision.reason == VoiceRoutingReason.INTERLOCUTOR_TIMEOUT
                assert controller.last_routing_decision.degraded is True
                assert b"en" in whisper_forms[-1]
                assert "Answer language: en-US" in recorded_prompts[-1]
                assert tts_payloads[-1]["input"] == "Fallback response in English."

                # Turn 3: Primary recovers, but language is de-DE -> language fallback to cascade.
                interlocutor.respond_exc = None
                t3 = list(controller.respond(VoiceTurn("t3", "sess-cs26", _wav_bytes(), language="de-DE")))
                assert t3[0].payload == "Antwort auf Deutsch."
                assert controller.last_routing_decision.reason == VoiceRoutingReason.UNSUPPORTED_INTERLOCUTOR_LANGUAGE
                assert controller.last_routing_decision.degraded is False
                assert b"de" in whisper_forms[-1]
                assert "Answer language: de-DE" in recorded_prompts[-1]

                # Turn 4: it-IT -> language fallback to cascade + Italian TTS normalization runs!
                t4 = list(controller.respond(VoiceTurn("t4", "sess-cs26", _wav_bytes(), language="it-IT")))
                assert t4[0].payload == "Nel 1963 il valore era 7."
                assert tts_payloads[-1]["input"] == "Nel millenovecento sessantatré il valore era sette."

                # Turn 5: ja-JP -> rejected deterministically without touching route/whisper/qwen/SQLite.
                prompts_before = len(recorded_prompts)
                t5 = list(controller.respond(VoiceTurn("t5", "sess-cs26", _wav_bytes(), language="ja-JP")))
                assert len(t5) == 1 and t5[0].kind == "error"
                assert "unsupported_language" in t5[0].payload
                assert len(recorded_prompts) == prompts_before

                # Turn 6: en-US again -> primary recovers cleanly.
                t6 = list(controller.respond(VoiceTurn("t6", "sess-cs26", _wav_bytes(), language="en-US")))
                assert t6[0] == VoiceEvent("text_delta", "primary:en-US")
                assert controller.last_routing_decision.recovered is True
                assert controller.last_routing_decision.degraded is False

                # SQLite persisted the 3 cascade turns (6 messages: user + assistant each).
                rows = store.get_messages("sess-cs26", limit=50)
                assert len(rows) == 6
                assert [r.role for r in rows] == [
                    "user", "assistant", "user", "assistant", "user", "assistant"
                ]
                assert rows[0].turn_id == rows[1].turn_id
                assert rows[2].turn_id == rows[3].turn_id
                assert rows[4].turn_id == rows[5].turn_id
                assert len({rows[0].turn_id, rows[2].turn_id, rows[4].turn_id}) == 3
                assert rows[1].spoken_text == "Fallback response in English."
                assert rows[3].spoken_text == "Antwort auf Deutsch."
                assert rows[5].spoken_text == "Nel 1963 il valore era 7."
    finally:
        backend.client.close()
        store.close()
        reset_features()
