"""Injected whisper → voice-turn → qwentts cascade backend contract."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import threading
from typing import Protocol

from src.voice.barge_in import run_concurrent_stage2
from src.voice.contracts import VoiceEvent, VoiceTurn
from src.voice.tts_text_normalize import normalize_for_tts


MAX_ROUTE_EVENTS = 4096
MAX_ANSWER_CHARACTERS = 262_144


class Transcriber(Protocol):
    def transcribe(self, audio: bytes, *, language: str | None = None) -> str: ...
    def health(self) -> bool: ...


class VoiceTurnService(Protocol):
    def stream_turn(
        self, transcript: str, *, session_id: str, turn_id: str,
        response_mode: str, must_preserve: tuple[str, ...], include_display: bool = False,
    ) -> Iterable[VoiceEvent]: ...
    def inject(self, text: str) -> None: ...
    def cancel_generation(self) -> None: ...
    def cancel_orchestrator(self) -> None: ...
    def health(self) -> bool: ...


class SpeechSynthesizer(Protocol):
    def stream_pcm(self, text: str, *, language: str | None = None) -> Iterable[bytes]: ...
    def cancel(self) -> None: ...
    def health(self) -> bool: ...


class CascadeBackend:
    """Compose existing service boundaries; concrete clients are caller supplied."""

    def __init__(
        self,
        transcriber: Transcriber,
        voice_turn: VoiceTurnService,
        synthesizer: SpeechSynthesizer,
        *,
        tts_text_normalization: bool | None = None,
        tts_respell: bool | None = None,
        tts_language: str | None = None,
    ) -> None:
        """``tts_text_normalization`` rewrites numbers, units and letter acronyms into words
        (Italian only, ``src.voice.tts_text_normalize``) on the text handed to the synthesizer.
        The language is the turn's ``language``, else ``tts_language`` (the language the TTS
        server was launched for; the pinned Qwen TTS HTTP contract carries none). Off, the
        synthesizer receives the route's answer string unchanged.

        CS-8.L4 (operator, 2026-10-23): both Italian steps (normalizer, ``tts_text_normalization``;
        stress/proper-noun respelling, ``tts_respell``) are ON by default on the live path. ``None``
        resolves from the ``tts_it_normalize`` / ``tts_it_respell`` feature flags; kill-switches
        ``ORCHESTRATOR_TTS_IT_NORMALIZE=0`` and ``ORCHESTRATOR_TTS_IT_RESPELL=0``. Both are
        language-gated: non-Italian text is never touched.
        """
        if tts_text_normalization is None or tts_respell is None:
            from src.features import features as _features

            flags = _features()
            if tts_text_normalization is None:
                tts_text_normalization = flags.tts_it_normalize
            if tts_respell is None:
                tts_respell = flags.tts_it_respell
        if not isinstance(tts_text_normalization, bool):
            raise TypeError("tts_text_normalization must be a bool")
        if not isinstance(tts_respell, bool):
            raise TypeError("tts_respell must be a bool")
        if tts_language is not None and (not isinstance(tts_language, str) or not tts_language.strip()):
            raise ValueError("tts_language must be None or a non-empty string")
        self._transcriber = transcriber
        self._voice_turn = voice_turn
        self._synthesizer = synthesizer
        self._tts_text_normalization = tts_text_normalization
        self._tts_respell = tts_respell
        self._tts_language = tts_language
        self._turn_lock = threading.Lock()
        self._active_cancel_events: list[threading.Event] = []

    def ingest(self, audio_chunk: bytes) -> str:
        if not isinstance(audio_chunk, bytes):
            raise TypeError("audio_chunk must be bytes")
        return self._transcriber.transcribe(audio_chunk)

    def respond(self, turn: VoiceTurn) -> Iterator[VoiceEvent]:
        cancel_event = threading.Event()
        with self._turn_lock:
            self._active_cancel_events.append(cancel_event)
        try:
            yield from self._respond_with_cancel(turn, cancel_event)
        finally:
            with self._turn_lock:
                if cancel_event in self._active_cancel_events:
                    self._active_cancel_events.remove(cancel_event)

    def _respond_with_cancel(
        self, turn: VoiceTurn, cancel_event: threading.Event
    ) -> Iterator[VoiceEvent]:
        # An explicitly empty transcript is valid and must not trigger a second
        # transcription. Only None means that the route must transcribe audio.
        if cancel_event.is_set():
            return
        transcript = (
            turn.transcript
            if turn.transcript is not None
            else self._transcriber.transcribe(turn.audio_chunk, language=turn.language)
        )
        if cancel_event.is_set():
            return
        answer_parts: list[str] = []
        buffered_events: list[VoiceEvent] = []
        validate_before_emit = turn.response_mode == "verbatim" or bool(turn.must_preserve)
        answer_size = 0
        terminal_seen = False
        route_failed = False
        route_kwargs = {
            "session_id": turn.session_id,
            "turn_id": turn.turn_id,
            "response_mode": turn.response_mode,
            "must_preserve": turn.must_preserve,
        }
        if turn.include_display:
            route_kwargs["include_display"] = True
        if turn.language is not None and getattr(self._voice_turn, "supports_language_param", False):
            route_kwargs["language"] = turn.language
        route_stream = iter(self._voice_turn.stream_turn(transcript, **route_kwargs))
        try:
            for index, event in enumerate(route_stream):
                if cancel_event.is_set():
                    return
                if index >= MAX_ROUTE_EVENTS:
                    yield VoiceEvent("error", "voice-turn stream exceeded event limit")
                    return
                if (
                    not isinstance(event, VoiceEvent)
                    or not isinstance(event.kind, str)
                    or event.kind not in {
                        "text_delta", "display", "preserve", "tool_call", "end", "error"
                    }
                ):
                    yield VoiceEvent("error", "voice-turn stream emitted malformed event")
                    return
                if event.kind == "text_delta" and isinstance(event.payload, str):
                    answer_size += len(event.payload)
                    if answer_size > MAX_ANSWER_CHARACTERS:
                        yield VoiceEvent("error", "voice-turn answer exceeded size limit")
                        return
                    answer_parts.append(event.payload)
                    if validate_before_emit:
                        buffered_events.append(event)
                    else:
                        yield event
                elif event.kind == "text_delta":
                    yield VoiceEvent("error", "voice-turn emitted malformed text event")
                    return
                elif event.kind in {"display", "preserve", "tool_call"}:
                    if event.kind == "display" and not isinstance(event.payload, dict):
                        yield VoiceEvent("error", "voice-turn emitted malformed display event")
                        return
                    if event.kind == "preserve" and not (
                        isinstance(event.payload, (tuple, list))
                        and all(isinstance(item, str) for item in event.payload)
                    ):
                        yield VoiceEvent("error", "voice-turn emitted malformed preserve event")
                        return
                    if event.kind == "tool_call" and not isinstance(event.payload, dict):
                        yield VoiceEvent("error", "voice-turn emitted malformed tool event")
                        return
                    if validate_before_emit:
                        buffered_events.append(event)
                    else:
                        yield event
                elif event.kind == "error":
                    if event.payload is not None and not isinstance(event.payload, str):
                        yield VoiceEvent("error", "voice-turn emitted malformed error event")
                        return
                    yield event
                    terminal_seen = True
                    route_failed = True
                    break
                elif event.kind == "end":
                    if event.payload is not None:
                        yield VoiceEvent("error", "voice-turn emitted malformed end event")
                        return
                    terminal_seen = True
                    break
        finally:
            close_route = getattr(route_stream, "close", None)
            if callable(close_route):
                try:
                    close_route()
                except Exception:
                    pass
        if cancel_event.is_set():
            return
        if not terminal_seen:
            # Exhausting the route stream without a terminal marker is an error;
            # never synthesize a potentially incomplete answer.
            yield VoiceEvent("error", "voice-turn stream ended without terminal event")
            return
        if route_failed:
            return
        answer = "".join(answer_parts)
        if not answer.strip():
            yield VoiceEvent("error", "voice-turn stream contained no speakable text")
            return
        if any(value not in answer for value in turn.must_preserve):
            yield VoiceEvent("error", "voice-turn stream omitted a protected value")
            return
        # must_preserve is checked on the route's own text above; normalization only changes
        # how the synthesizer is asked to say it.
        speech_text = answer
        if turn.response_mode != "verbatim" and (self._tts_text_normalization or self._tts_respell):
            try:
                speech_text = normalize_for_tts(
                    answer,
                    turn.language if turn.language is not None else self._tts_language,
                    normalize=self._tts_text_normalization,
                    respell=self._tts_respell,
                    must_preserve=turn.must_preserve,
                )
            except (TypeError, ValueError):
                yield VoiceEvent("error", "speech text could not preserve exact protected values")
                return
        if cancel_event.is_set():
            return
        if validate_before_emit:
            yield from buffered_events
        pcm_stream = (
            self._synthesizer.stream_pcm(speech_text, language=turn.language)
            if getattr(self._synthesizer, "supports_language_param", True)
            else self._synthesizer.stream_pcm(speech_text)
        )
        try:
            for index, chunk in enumerate(pcm_stream):
                if cancel_event.is_set():
                    return
                if index >= MAX_ROUTE_EVENTS:
                    yield VoiceEvent("error", "speech backend exceeded chunk limit")
                    return
                if not isinstance(chunk, bytes):
                    yield VoiceEvent("error", "speech backend emitted non-byte PCM")
                    return
                yield VoiceEvent("audio_chunk", chunk)
        finally:
            close_pcm = getattr(pcm_stream, "close", None)
            if callable(close_pcm):
                try:
                    close_pcm()
                except Exception:
                    pass
        if cancel_event.is_set():
            return
        yield VoiceEvent("end")

    def _signal_active_turns(self) -> None:
        with self._turn_lock:
            for event in self._active_cancel_events:
                event.set()

    def inject(self, text: str) -> None:
        self._voice_turn.inject(text)

    def cancel_generation(self) -> None:
        self._signal_active_turns()
        self._voice_turn.cancel_generation()

    def cancel_vocoder(self) -> None:
        self._signal_active_turns()
        self._synthesizer.cancel()

    def cancel_interlocutor_and_vocoder(
        self,
        *,
        concurrent: bool = True,
        timeout_s: float | None = None,
    ) -> None:
        """Cancel active voice-turn generation and TTS vocoder without blocking on each other."""
        self._signal_active_turns()
        if concurrent:
            errors = run_concurrent_stage2(
                self.cancel_generation,
                self.cancel_vocoder,
                timeout_s=timeout_s,
            )
            if errors:
                raise RuntimeError(
                    "stage 2 cancellation incomplete: " + "; ".join(errors.values())
                )
            return
        seq_errors: list[Exception] = []
        for fn in (self.cancel_generation, self.cancel_vocoder):
            try:
                fn()
            except Exception as exc:
                seq_errors.append(exc)
        if seq_errors:
            raise RuntimeError(
                "stage 2 cancellation incomplete: " + "; ".join(map(str, seq_errors))
            ) from seq_errors[0]

    def cancel_orchestrator(self) -> None:
        self._signal_active_turns()
        self._voice_turn.cancel_orchestrator()

    def cancel_orchestrator_call(self) -> None:
        """Stage-3 barge-in alias for cancelling the downstream orchestrator call."""
        self.cancel_orchestrator()

    def health(self) -> bool:
        for component in (self._transcriber, self._voice_turn, self._synthesizer):
            try:
                if not component.health():
                    return False
            except Exception:
                return False
        return True
