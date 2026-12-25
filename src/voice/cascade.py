"""Injected whisper → voice-turn → qwentts cascade backend contract."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Protocol

from src.voice.barge_in import run_concurrent_stage2
from src.voice.contracts import VoiceEvent, VoiceTurn
from src.voice.tts_text_normalize import normalize_for_tts


MAX_ROUTE_EVENTS = 4096
MAX_ANSWER_CHARACTERS = 262_144
MAX_METRICS_HISTORY = 256
DEFAULT_CLAUSE_FLUSH_CHARS = 96

_SENTENCE_BREAK_RE = re.compile(r"(?:[.!?…]+(?=\s)|(?:\r?\n)+)")
_CLAUSE_BREAK_RE = re.compile(r"[;:,](?=\s)")
_ABBREV_END_RE = re.compile(
    r"(?:^|\s)(?:[A-Za-z]|[Dd]r|[Mm]r|[Mm]s|[Ss]r|[Jj]r|[Pp]rof|[Ss]ig|[Vv]s|e\.g|i\.e)\.$"
)


@dataclass(frozen=True)
class CascadeTurnMetrics:
    """Per-turn stage latencies and streaming PCM telemetry for ``CascadeBackend``."""

    turn_id: str
    session_id: str
    language: str | None
    transcript: str | None
    answer_text: str
    stt_ms: float
    ttft_ms: float | None
    first_pcm_ms: float | None
    total_ms: float
    total_pcm_bytes: int
    pcm_chunks: int
    tts_segments: int
    incremental_tts: bool
    completed: bool
    cancelled: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "language": self.language,
            "transcript": self.transcript,
            "answer_text": self.answer_text,
            "stt_ms": self.stt_ms,
            "ttft_ms": self.ttft_ms,
            "first_pcm_ms": self.first_pcm_ms,
            "total_ms": self.total_ms,
            "total_pcm_bytes": self.total_pcm_bytes,
            "pcm_chunks": self.pcm_chunks,
            "tts_segments": self.tts_segments,
            "incremental_tts": self.incremental_tts,
            "completed": self.completed,
            "cancelled": self.cancelled,
            "error": self.error,
        }


def _extract_speakable_segment(
    buffer: str,
    *,
    clause_flush_chars: int = DEFAULT_CLAUSE_FLUSH_CHARS,
) -> tuple[str | None, str]:
    """Extract the leading complete sentence (or long clause) from ``buffer``."""
    if not buffer or not buffer.strip():
        return None, buffer
    for match in _SENTENCE_BREAK_RE.finditer(buffer):
        candidate = buffer[: match.end()]
        stripped = candidate.strip()
        if not stripped:
            continue
        if len(stripped) < 4 and stripped.endswith("."):
            continue
        if _ABBREV_END_RE.search(stripped):
            continue
        return stripped, buffer[match.end() :].lstrip()
    if len(buffer.strip()) >= clause_flush_chars:
        for match in _CLAUSE_BREAK_RE.finditer(buffer):
            candidate = buffer[: match.end()]
            stripped = candidate.strip()
            if len(stripped) >= 24:
                return stripped, buffer[match.end() :].lstrip()
    return None, buffer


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
        incremental_tts: bool = False,
        clause_flush_chars: int = DEFAULT_CLAUSE_FLUSH_CHARS,
        clock: Callable[[], float] = time.perf_counter,
        on_turn_metrics: Callable[[CascadeTurnMetrics], None] | None = None,
        owned_resources: Iterable[Any] = (),
        pcm_capture_hook: Callable[[VoiceTurn], None] | None = None,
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
        if not isinstance(incremental_tts, bool):
            raise TypeError("incremental_tts must be a bool")
        if isinstance(clause_flush_chars, bool) or not isinstance(clause_flush_chars, int) or clause_flush_chars < 16:
            raise ValueError("clause_flush_chars must be an integer >= 16")
        self._transcriber = transcriber
        self._voice_turn = voice_turn
        self._synthesizer = synthesizer
        self._tts_text_normalization = tts_text_normalization
        self._tts_respell = tts_respell
        self._tts_language = tts_language
        self._incremental_tts = incremental_tts
        self._clause_flush_chars = clause_flush_chars
        self._clock = clock
        self._on_turn_metrics = on_turn_metrics
        self._owned_resources = tuple(owned_resources)
        self._pcm_capture_hook = pcm_capture_hook
        self._closed = False
        self._turn_lock = threading.Lock()
        self._active_cancel_events: list[threading.Event] = []
        self._metrics_history: deque[CascadeTurnMetrics] = deque(maxlen=MAX_METRICS_HISTORY)
        self._last_metrics: CascadeTurnMetrics | None = None
        self._total_turns = 0
        self._completed_turns = 0
        self._cancelled_turns = 0
        self._failed_turns = 0

    @property
    def transcriber(self) -> Transcriber:
        return self._transcriber

    @property
    def voice_turn(self) -> VoiceTurnService:
        return self._voice_turn

    @property
    def synthesizer(self) -> SpeechSynthesizer:
        return self._synthesizer

    @property
    def incremental_tts(self) -> bool:
        return self._incremental_tts

    @property
    def last_turn_metrics(self) -> CascadeTurnMetrics | None:
        with self._turn_lock:
            return self._last_metrics

    @property
    def turn_metrics_history(self) -> tuple[CascadeTurnMetrics, ...]:
        with self._turn_lock:
            return tuple(self._metrics_history)

    def telemetry(self) -> dict[str, Any]:
        with self._turn_lock:
            return {
                "total_turns": self._total_turns,
                "completed_turns": self._completed_turns,
                "cancelled_turns": self._cancelled_turns,
                "failed_turns": self._failed_turns,
                "incremental_tts": self._incremental_tts,
                "last_turn_metrics": (
                    self._last_metrics.to_dict() if self._last_metrics is not None else None
                ),
            }

    def close(self) -> None:
        """Close any owned client/transport resources idempotently."""
        with self._turn_lock:
            if self._closed:
                return
            self._closed = True
            resources = self._owned_resources
        for resource in resources:
            close_fn = getattr(resource, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def __enter__(self) -> CascadeBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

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

    def _record_metrics(self, metrics: CascadeTurnMetrics) -> None:
        with self._turn_lock:
            self._total_turns += 1
            if metrics.completed:
                self._completed_turns += 1
            elif metrics.cancelled:
                self._cancelled_turns += 1
            else:
                self._failed_turns += 1
            self._last_metrics = metrics
            self._metrics_history.append(metrics)
            callback = self._on_turn_metrics
        if callback is not None:
            callback(metrics)

    def _prepare_speech_text(
        self,
        text: str,
        *,
        turn: VoiceTurn,
        must_preserve: tuple[str, ...],
    ) -> str:
        if turn.response_mode != "verbatim" and (self._tts_text_normalization or self._tts_respell):
            return normalize_for_tts(
                text,
                turn.language if turn.language is not None else self._tts_language,
                normalize=self._tts_text_normalization,
                respell=self._tts_respell,
                must_preserve=must_preserve,
            )
        return text

    def _emit_pcm_for_text(
        self,
        text: str,
        *,
        turn: VoiceTurn,
        cancel_event: threading.Event,
        must_preserve: tuple[str, ...],
        state: dict[str, Any],
    ) -> Iterator[VoiceEvent]:
        try:
            speech_text = self._prepare_speech_text(text, turn=turn, must_preserve=must_preserve)
        except (TypeError, ValueError):
            state["error"] = "speech text could not preserve exact protected values"
            yield VoiceEvent("error", "speech text could not preserve exact protected values")
            return
        if not speech_text.strip():
            return
        if cancel_event.is_set():
            return
        state["tts_segments"] += 1
        pcm_stream = (
            self._synthesizer.stream_pcm(speech_text, language=turn.language)
            if getattr(self._synthesizer, "supports_language_param", True)
            else self._synthesizer.stream_pcm(speech_text)
        )
        try:
            for chunk in pcm_stream:
                if cancel_event.is_set():
                    return
                if state["pcm_chunks"] >= MAX_ROUTE_EVENTS:
                    state["error"] = "speech backend exceeded chunk limit"
                    yield VoiceEvent("error", "speech backend exceeded chunk limit")
                    return
                if not isinstance(chunk, bytes):
                    state["error"] = "speech backend emitted non-byte PCM"
                    yield VoiceEvent("error", "speech backend emitted non-byte PCM")
                    return
                if state["first_pcm_ts"] is None:
                    state["first_pcm_ts"] = self._clock()
                state["pcm_chunks"] += 1
                state["total_pcm_bytes"] += len(chunk)
                yield VoiceEvent("audio_chunk", chunk)
        finally:
            close_pcm = getattr(pcm_stream, "close", None)
            if callable(close_pcm):
                try:
                    close_pcm()
                except Exception:
                    pass

    def _respond_with_cancel(
        self, turn: VoiceTurn, cancel_event: threading.Event
    ) -> Iterator[VoiceEvent]:
        # An explicitly empty transcript is valid and must not trigger a second
        # transcription. Only None means that the route must transcribe audio.
        turn_t0 = self._clock()
        transcript: str | None = None
        stt_ms = 0.0
        answer_parts: list[str] = []
        state: dict[str, Any] = {
            "first_text_ts": None,
            "first_pcm_ts": None,
            "pcm_chunks": 0,
            "total_pcm_bytes": 0,
            "tts_segments": 0,
            "completed": False,
            "error": None,
        }
        try:
            if cancel_event.is_set():
                return
            if self._pcm_capture_hook is not None:
                self._pcm_capture_hook(turn)
            if turn.transcript is not None:
                transcript = turn.transcript
            else:
                stt_t0 = self._clock()
                transcript = self._transcriber.transcribe(turn.audio_chunk, language=turn.language)
                stt_ms = max(0.0, (self._clock() - stt_t0) * 1000.0)
            if cancel_event.is_set():
                return

            buffered_events: list[VoiceEvent] = []
            validate_before_emit = turn.response_mode == "verbatim" or bool(turn.must_preserve)
            stream_incremental = self._incremental_tts and not validate_before_emit
            pending_speech = ""
            answer_size = 0
            terminal_seen = False
            route_failed = False
            route_kwargs: dict[str, Any] = {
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
                        state["error"] = "voice-turn stream exceeded event limit"
                        yield VoiceEvent("error", "voice-turn stream exceeded event limit")
                        return
                    if (
                        not isinstance(event, VoiceEvent)
                        or not isinstance(event.kind, str)
                        or event.kind not in {
                            "text_delta", "display", "preserve", "tool_call", "end", "error"
                        }
                    ):
                        state["error"] = "voice-turn stream emitted malformed event"
                        yield VoiceEvent("error", "voice-turn stream emitted malformed event")
                        return
                    if event.kind == "text_delta" and isinstance(event.payload, str):
                        answer_size += len(event.payload)
                        if answer_size > MAX_ANSWER_CHARACTERS:
                            state["error"] = "voice-turn answer exceeded size limit"
                            yield VoiceEvent("error", "voice-turn answer exceeded size limit")
                            return
                        if state["first_text_ts"] is None:
                            state["first_text_ts"] = self._clock()
                        answer_parts.append(event.payload)
                        if validate_before_emit:
                            buffered_events.append(event)
                        else:
                            yield event
                            if stream_incremental:
                                pending_speech += event.payload
                                while True:
                                    segment, pending_speech = _extract_speakable_segment(
                                        pending_speech,
                                        clause_flush_chars=self._clause_flush_chars,
                                    )
                                    if segment is None:
                                        break
                                    yield from self._emit_pcm_for_text(
                                        segment,
                                        turn=turn,
                                        cancel_event=cancel_event,
                                        must_preserve=(),
                                        state=state,
                                    )
                                    if cancel_event.is_set() or state["error"] is not None:
                                        return
                    elif event.kind == "text_delta":
                        state["error"] = "voice-turn emitted malformed text event"
                        yield VoiceEvent("error", "voice-turn emitted malformed text event")
                        return
                    elif event.kind in {"display", "preserve", "tool_call"}:
                        if event.kind == "display" and not isinstance(event.payload, dict):
                            state["error"] = "voice-turn emitted malformed display event"
                            yield VoiceEvent("error", "voice-turn emitted malformed display event")
                            return
                        if event.kind == "preserve" and not (
                            isinstance(event.payload, (tuple, list))
                            and all(isinstance(item, str) for item in event.payload)
                        ):
                            state["error"] = "voice-turn emitted malformed preserve event"
                            yield VoiceEvent("error", "voice-turn emitted malformed preserve event")
                            return
                        if event.kind == "tool_call" and not isinstance(event.payload, dict):
                            state["error"] = "voice-turn emitted malformed tool event"
                            yield VoiceEvent("error", "voice-turn emitted malformed tool event")
                            return
                        if validate_before_emit:
                            buffered_events.append(event)
                        else:
                            yield event
                    elif event.kind == "error":
                        if event.payload is not None and not isinstance(event.payload, str):
                            state["error"] = "voice-turn emitted malformed error event"
                            yield VoiceEvent("error", "voice-turn emitted malformed error event")
                            return
                        state["error"] = event.payload or "voice-turn error"
                        yield event
                        terminal_seen = True
                        route_failed = True
                        break
                    elif event.kind == "end":
                        if event.payload is not None:
                            state["error"] = "voice-turn emitted malformed end event"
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
                state["error"] = "voice-turn stream ended without terminal event"
                yield VoiceEvent("error", "voice-turn stream ended without terminal event")
                return
            if route_failed:
                return

            answer = "".join(answer_parts)
            if not answer.strip():
                state["error"] = "voice-turn stream contained no speakable text"
                yield VoiceEvent("error", "voice-turn stream contained no speakable text")
                return
            if any(value not in answer for value in turn.must_preserve):
                state["error"] = "voice-turn stream omitted a protected value"
                yield VoiceEvent("error", "voice-turn stream omitted a protected value")
                return

            if validate_before_emit:
                # must_preserve is checked on the route's own text above; normalization only changes
                # how the synthesizer is asked to say it.
                try:
                    self._prepare_speech_text(
                        answer, turn=turn, must_preserve=turn.must_preserve
                    )
                except (TypeError, ValueError):
                    state["error"] = "speech text could not preserve exact protected values"
                    yield VoiceEvent("error", "speech text could not preserve exact protected values")
                    return
                if cancel_event.is_set():
                    return
                yield from buffered_events
                yield from self._emit_pcm_for_text(
                    answer,
                    turn=turn,
                    cancel_event=cancel_event,
                    must_preserve=turn.must_preserve,
                    state=state,
                )
            elif stream_incremental:
                tail = pending_speech.strip()
                if tail:
                    yield from self._emit_pcm_for_text(
                        tail,
                        turn=turn,
                        cancel_event=cancel_event,
                        must_preserve=(),
                        state=state,
                    )
            else:
                yield from self._emit_pcm_for_text(
                    answer,
                    turn=turn,
                    cancel_event=cancel_event,
                    must_preserve=turn.must_preserve,
                    state=state,
                )

            if cancel_event.is_set() or state["error"] is not None:
                return
            state["completed"] = True
            yield VoiceEvent("end")
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            raise
        finally:
            end_ts = self._clock()
            total_ms = max(0.0, (end_ts - turn_t0) * 1000.0)
            ttft_ms = (
                max(stt_ms, (state["first_text_ts"] - turn_t0) * 1000.0)
                if state["first_text_ts"] is not None
                else None
            )
            first_pcm_ms = (
                max(0.0, (state["first_pcm_ts"] - turn_t0) * 1000.0)
                if state["first_pcm_ts"] is not None
                else None
            )
            self._record_metrics(
                CascadeTurnMetrics(
                    turn_id=turn.turn_id,
                    session_id=turn.session_id,
                    language=turn.language,
                    transcript=transcript,
                    answer_text="".join(answer_parts),
                    stt_ms=round(stt_ms, 4),
                    ttft_ms=round(ttft_ms, 4) if ttft_ms is not None else None,
                    first_pcm_ms=round(first_pcm_ms, 4) if first_pcm_ms is not None else None,
                    total_ms=round(total_ms, 4),
                    total_pcm_bytes=state["total_pcm_bytes"],
                    pcm_chunks=state["pcm_chunks"],
                    tts_segments=state["tts_segments"],
                    incremental_tts=self._incremental_tts,
                    completed=state["completed"],
                    cancelled=cancel_event.is_set(),
                    error=state["error"],
                )
            )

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
