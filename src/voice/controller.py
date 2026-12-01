"""Transport-neutral voice controller with fail-closed cascade and language fallback."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
import logging
import threading
import time
from typing import Any, Protocol

from src.voice.barge_in import (
    BargeInCancellationChain,
    BargeInResult,
)
from src.voice.context_manager import (
    ContextTrimResult,
    ContextTrimStrategy,
    InterlocutorContextManager,
)
from src.voice.contracts import (
    AudioQueue,
    InterlocutorBackend,
    RetainCancelChoice,
    VoiceBackend,
    VoiceEvent,
    VoiceRoutingDecision,
    VoiceRoutingReason,
    VoiceTurn,
)
from src.voice.d5_routing import (
    D5RoutingDecision,
    D5RoutingDecisionLogger,
    D5RoutingPolicy,
    d5_local_response_for_turn,
)
from src.voice.language import (
    DEFAULT_CASCADE_LANGUAGES,
    language_supported,
    normalize_language_tag,
    normalize_supported_languages,
    primary_language_tag,
)
from src.voice.vad import TurnBoundaryEvent, TurnDetector


logger = logging.getLogger(__name__)

MAX_CONTROLLER_EVENTS = 4096
MAX_ROUTING_HISTORY = 256
_EVENT_KINDS = frozenset(
    {"text_delta", "display", "preserve", "audio_chunk", "tool_call", "end", "error"}
)


class _HealthTrackerLike(Protocol):
    def is_available(self, backend_url: str) -> bool: ...
    def record_success(self, backend_url: str) -> None: ...
    def record_failure(self, backend_url: str) -> None: ...


@dataclass
class _ActiveTurn:
    session_id: str
    turn_id: str
    backend_name: str
    backend: InterlocutorBackend | VoiceBackend
    cancelled: bool = False
    stream_done: bool = False
    cleanup_started: bool = False
    cleanup_done: bool = True
    operations_in_flight: int = 0


class _InterlocutorCircuit:
    """Thread-safe circuit breaker for the primary speech interlocutor."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        max_cooldown_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(failure_threshold, bool) or not isinstance(failure_threshold, int) or failure_threshold < 1:
            raise ValueError("interlocutor_failure_threshold must be an integer >= 1")
        if isinstance(cooldown_s, bool) or not isinstance(cooldown_s, (int, float)) or cooldown_s < 0:
            raise ValueError("interlocutor_cooldown_s must be >= 0")
        if isinstance(max_cooldown_s, bool) or not isinstance(max_cooldown_s, (int, float)) or max_cooldown_s < cooldown_s:
            raise ValueError("interlocutor_max_cooldown_s must be >= interlocutor_cooldown_s")
        self._failure_threshold = failure_threshold
        self._base_cooldown_s = float(cooldown_s)
        self._max_cooldown_s = float(max_cooldown_s)
        self._clock = clock
        self._state = "closed"
        self._failure_count = 0
        self._last_failure = 0.0
        self._cooldown_s = float(cooldown_s)

    def check_available(self) -> tuple[bool, str]:
        if self._state == "closed":
            return True, "closed"
        if self._state == "half-open":
            return True, "half-open"
        elapsed = self._clock() - self._last_failure
        if elapsed >= self._cooldown_s:
            self._state = "half-open"
            return True, "half-open"
        return False, "open"

    def record_success(self) -> str:
        self._state = "closed"
        self._failure_count = 0
        self._cooldown_s = self._base_cooldown_s
        return self._state

    def record_failure(self) -> str:
        self._failure_count += 1
        self._last_failure = self._clock()
        if self._state == "half-open":
            self._state = "open"
            self._cooldown_s = min(self._cooldown_s * 2.0, self._max_cooldown_s)
        elif self._state == "closed" and self._failure_count >= self._failure_threshold:
            self._state = "open"
        return self._state

    def current_state(self) -> str:
        if self._state == "open" and (self._clock() - self._last_failure) >= self._cooldown_s:
            return "half-open"
        return self._state

    @property
    def failure_count(self) -> int:
        return self._failure_count

    def reset(self) -> None:
        self._state = "closed"
        self._failure_count = 0
        self._last_failure = 0.0
        self._cooldown_s = self._base_cooldown_s


class VoiceController:
    """Route one active turn to a healthy, language-capable backend.

    Concrete transports and engines are injected. A controller admits one
    active turn at a time; every mutation or cancellation names both session
    and turn so one client cannot take over another client's generation.
    """

    def __init__(
        self,
        cascade: VoiceBackend,
        audio_queue: AudioQueue,
        interlocutor: InterlocutorBackend | None = None,
        *,
        interlocutor_languages: Iterable[str] = frozenset(),
        cascade_languages: Iterable[str] = DEFAULT_CASCADE_LANGUAGES,
        interlocutor_failure_threshold: int = 3,
        interlocutor_cooldown_s: float = 30.0,
        interlocutor_max_cooldown_s: float = 300.0,
        health_tracker: _HealthTrackerLike | None = None,
        interlocutor_key: str = "voice:interlocutor",
        clock: Callable[[], float] = time.monotonic,
        on_routing_decision: Callable[[VoiceRoutingDecision], None] | None = None,
        context_manager: InterlocutorContextManager | None = None,
        barge_in_chain: BargeInCancellationChain | None = None,
        on_barge_in: Callable[[BargeInResult], None] | None = None,
        d5_routing_policy: D5RoutingPolicy | None = None,
        d5_decision_logger: D5RoutingDecisionLogger | None = None,
        d5_local_responder: Callable[[VoiceTurn, D5RoutingDecision], Iterable[VoiceEvent]] | None = None,
        d5_transcribe_missing: bool = True,
        turn_detector: TurnDetector | None = None,
        owns_cascade: bool = False,
    ) -> None:
        if context_manager is not None and not isinstance(
            context_manager, InterlocutorContextManager
        ):
            raise TypeError("context_manager must be an InterlocutorContextManager or None")
        if barge_in_chain is not None and not isinstance(
            barge_in_chain, BargeInCancellationChain
        ):
            raise TypeError("barge_in_chain must be a BargeInCancellationChain or None")
        if d5_routing_policy is not None and not isinstance(
            d5_routing_policy, D5RoutingPolicy
        ):
            raise TypeError("d5_routing_policy must be a D5RoutingPolicy or None")
        if d5_decision_logger is not None and not isinstance(
            d5_decision_logger, D5RoutingDecisionLogger
        ):
            raise TypeError("d5_decision_logger must be a D5RoutingDecisionLogger or None")
        if d5_local_responder is not None and not callable(d5_local_responder):
            raise TypeError("d5_local_responder must be callable or None")
        if not isinstance(d5_transcribe_missing, bool):
            raise TypeError("d5_transcribe_missing must be a bool")
        if turn_detector is not None and not isinstance(turn_detector, TurnDetector):
            raise TypeError("turn_detector must be a TurnDetector or None")
        self._cascade = cascade
        self._audio_queue = audio_queue
        self._interlocutor = interlocutor
        self._owns_cascade = bool(owns_cascade)
        self._interlocutor_languages = normalize_supported_languages(interlocutor_languages)
        self._cascade_languages = normalize_supported_languages(cascade_languages)
        self._health_tracker = health_tracker
        self._interlocutor_key = interlocutor_key
        self._clock = clock
        self._on_routing_decision = on_routing_decision
        self._context_manager = context_manager
        self._barge_in_chain = (
            barge_in_chain
            if barge_in_chain is not None
            else BargeInCancellationChain(clock=clock, concurrent_stage2=True)
        )
        self._on_barge_in = on_barge_in
        self._d5_routing_policy = d5_routing_policy
        self._d5_decision_logger = (
            d5_decision_logger
            if d5_decision_logger is not None
            else (D5RoutingDecisionLogger() if d5_routing_policy is not None else None)
        )
        self._d5_local_responder = d5_local_responder
        self._d5_transcribe_missing = d5_transcribe_missing
        self._turn_detector = turn_detector
        self._circuit = _InterlocutorCircuit(
            failure_threshold=interlocutor_failure_threshold,
            cooldown_s=interlocutor_cooldown_s,
            max_cooldown_s=interlocutor_max_cooldown_s,
            clock=clock,
        )
        self._state_lock = threading.Lock()
        self._active: _ActiveTurn | None = None
        self._degraded_active = False
        self._last_decision: VoiceRoutingDecision | None = None
        self._routing_history: deque[VoiceRoutingDecision] = deque(maxlen=MAX_ROUTING_HISTORY)
        self._total_turns = 0
        self._interlocutor_turns = 0
        self._cascade_turns = 0
        self._local_turns = 0
        self._degraded_turns = 0
        self._language_fallback_turns = 0
        self._rejected_turns = 0
        self._recoveries = 0
        self._reason_counts: dict[str, int] = {}
        self._last_context_trim: ContextTrimResult | None = None
        self._context_trim_count = 0
        self._context_tokens_reclaimed = 0
        self._last_barge_in: BargeInResult | None = None
        self._barge_in_history: deque[BargeInResult] = deque(maxlen=MAX_ROUTING_HISTORY)
        self._barge_in_count = 0
        self._barge_in_retained_count = 0
        self._barge_in_partial_failures = 0
        self._last_vad_event: TurnBoundaryEvent | None = None
        self._vad_detections = 0
        self._vad_semantic_extensions = 0

    @property
    def last_routing_decision(self) -> VoiceRoutingDecision | None:
        with self._state_lock:
            return self._last_decision

    @property
    def last_context_trim(self) -> ContextTrimResult | None:
        with self._state_lock:
            return self._last_context_trim

    @property
    def context_manager(self) -> InterlocutorContextManager | None:
        return self._context_manager

    @property
    def d5_routing_policy(self) -> D5RoutingPolicy | None:
        return self._d5_routing_policy

    @property
    def d5_decision_logger(self) -> D5RoutingDecisionLogger | None:
        return self._d5_decision_logger

    @property
    def d5_routing_decisions(self) -> tuple[D5RoutingDecision, ...]:
        if self._d5_decision_logger is None:
            return ()
        return self._d5_decision_logger.decisions()

    @property
    def last_d5_routing_decision(self) -> D5RoutingDecision | None:
        if self._d5_decision_logger is None:
            return None
        return self._d5_decision_logger.last_decision()

    @property
    def turn_detector(self) -> TurnDetector | None:
        return self._turn_detector

    @property
    def last_vad_event(self) -> TurnBoundaryEvent | None:
        with self._state_lock:
            return self._last_vad_event

    def detect_turn_boundary(
        self,
        pcm_chunks: Iterable[bytes],
        *,
        partial_transcript: str | None = None,
        language: str | None = None,
        partial_transcripts_by_frame: dict[int, str] | None = None,
    ) -> TurnBoundaryEvent:
        """Run streaming VAD / end-of-turn detection using the configured ``TurnDetector``."""
        if self._turn_detector is None:
            raise ValueError("turn_detector is not configured")
        event = self._turn_detector.detect_turn_boundary(
            pcm_chunks,
            partial_transcript=partial_transcript,
            language=language,
            partial_transcripts_by_frame=partial_transcripts_by_frame,
        )
        with self._state_lock:
            self._last_vad_event = event
            if event.boundary_detected:
                self._vad_detections += 1
            if event.semantic_extended:
                self._vad_semantic_extensions += 1
        return event

    def prepare_turn_context(
        self,
        turn: VoiceTurn,
        *,
        strategy: ContextTrimStrategy | str | None = None,
    ) -> tuple[VoiceTurn, ContextTrimResult | None]:
        """Apply optional interlocutor context budgeting to ``turn`` without dispatching."""
        self._validate_turn(turn)
        if self._context_manager is None:
            return turn, None
        return self._context_manager.apply_to_turn(turn, strategy=strategy)

    @property
    def routing_history(self) -> tuple[VoiceRoutingDecision, ...]:
        with self._state_lock:
            return tuple(self._routing_history)

    @property
    def last_barge_in(self) -> BargeInResult | None:
        with self._state_lock:
            return self._last_barge_in

    @property
    def barge_in_history(self) -> tuple[BargeInResult, ...]:
        with self._state_lock:
            return tuple(self._barge_in_history)

    @property
    def has_active_turn(self) -> bool:
        with self._state_lock:
            return self._active is not None

    def reset_interlocutor_circuit(self) -> None:
        with self._state_lock:
            self._circuit.reset()
            self._degraded_active = False

    def ingest(self, audio_chunk: bytes) -> str:
        if not isinstance(audio_chunk, bytes):
            raise TypeError("audio_chunk must be bytes")
        return self._cascade.ingest(audio_chunk)

    def health(self) -> dict[str, bool]:
        cascade_ok = self._safe_health(self._cascade)[0]
        interlocutor_ok = False
        if self._interlocutor is not None and self._is_circuit_not_open():
            interlocutor_ok = self._safe_health(self._interlocutor)[0]
        return {
            "cascade": cascade_ok,
            "interlocutor": interlocutor_ok,
        }

    def health_status(self) -> dict[str, Any]:
        probes = self.health()
        with self._state_lock:
            circuit_state = self._effective_circuit_state_locked()
            failure_count = self._circuit.failure_count
            degraded = self._degraded_active
        return {
            "cascade": probes["cascade"],
            "interlocutor": probes["interlocutor"],
            "interlocutor_configured": self._interlocutor is not None,
            "degraded": degraded,
            "circuit_state": circuit_state,
            "circuit_failure_count": failure_count,
            "interlocutor_languages": sorted(self._interlocutor_languages),
            "cascade_languages": sorted(self._cascade_languages),
        }

    def telemetry(self) -> dict[str, Any]:
        with self._state_lock:
            d5_summary = (
                self._d5_decision_logger.summary()
                if self._d5_decision_logger is not None
                else {
                    "schema": "epyc.voice.d5_routing_decision.v1",
                    "total_decisions": 0,
                    "orchestrator_routes": 0,
                    "local_routes": 0,
                    "policy_mode_counts": {},
                    "reason_counts": {},
                    "jsonl_path": None,
                    "last_decision": None,
                }
            )
            return {
                "total_turns": self._total_turns,
                "interlocutor_turns": self._interlocutor_turns,
                "cascade_turns": self._cascade_turns,
                "local_turns": self._local_turns,
                "degraded_turns": self._degraded_turns,
                "language_fallback_turns": self._language_fallback_turns,
                "rejected_turns": self._rejected_turns,
                "recoveries": self._recoveries,
                "degraded_active": self._degraded_active,
                "circuit_state": self._effective_circuit_state_locked(),
                "circuit_failure_count": self._circuit.failure_count,
                "reason_counts": dict(self._reason_counts),
                "interlocutor_languages": sorted(self._interlocutor_languages),
                "cascade_languages": sorted(self._cascade_languages),
                "last_decision": self._last_decision.to_dict() if self._last_decision is not None else None,
                "context_manager_configured": self._context_manager is not None,
                "context_trim_count": self._context_trim_count,
                "context_tokens_reclaimed": self._context_tokens_reclaimed,
                "last_context_trim": (
                    self._last_context_trim.to_dict()
                    if self._last_context_trim is not None
                    else None
                ),
                "d5_routing": {
                    "configured": self._d5_routing_policy is not None,
                    "policy_mode": (
                        self._d5_routing_policy.policy_mode
                        if self._d5_routing_policy is not None
                        else None
                    ),
                    **d5_summary,
                },
                "barge_in_count": self._barge_in_count,
                "barge_in_retained_count": self._barge_in_retained_count,
                "barge_in_partial_failures": self._barge_in_partial_failures,
                "last_barge_in": (
                    self._last_barge_in.to_dict()
                    if self._last_barge_in is not None
                    else None
                ),
                "vad": {
                    "configured": self._turn_detector is not None,
                    "vad_mode": (
                        self._turn_detector.vad_mode
                        if self._turn_detector is not None
                        else None
                    ),
                    "detections": self._vad_detections,
                    "semantic_extensions": self._vad_semantic_extensions,
                    "last_event": (
                        self._last_vad_event.to_dict()
                        if self._last_vad_event is not None
                        else None
                    ),
                    "detector_telemetry": (
                        self._turn_detector.telemetry()
                        if self._turn_detector is not None
                        else None
                    ),
                },
                "cascade_telemetry": (
                    self._cascade.telemetry()
                    if callable(getattr(self._cascade, "telemetry", None))
                    else None
                ),
            }

    def close(self) -> None:
        """Close owned cascade backend resources idempotently."""
        if self._owns_cascade:
            close_fn = getattr(self._cascade, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> VoiceController:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def respond(self, turn: VoiceTurn) -> Iterator[VoiceEvent]:
        self._validate_turn(turn)
        owner = _ActiveTurn(
            session_id=turn.session_id,
            turn_id=turn.turn_id,
            backend_name="pending",
            backend=self._cascade,
        )
        with self._state_lock:
            busy = self._active is not None
            if not busy:
                self._active = owner
        if busy:
            yield VoiceEvent("error", "another voice turn is already active")
            return

        try:
            normalized_lang: str | None = None
            primary_lang: str | None = None
            if turn.language is not None:
                normalized_lang = normalize_language_tag(turn.language)
                primary_lang = primary_language_tag(turn.language)

            interlocutor_lang_ok = (
                turn.language is not None
                and language_supported(turn.language, self._interlocutor_languages)
            )
            cascade_lang_ok = (
                turn.language is None
                or language_supported(turn.language, self._cascade_languages)
            )

            selection = self._select_initial_backend_with_d5(
                turn,
                normalized_lang=normalized_lang,
                primary_lang=primary_lang,
                interlocutor_lang_ok=interlocutor_lang_ok,
                cascade_lang_ok=cascade_lang_ok,
            )
            turn, action, reason, degraded, error_detail, d5_decision = selection

            if action == "reject_unsupported_language":
                decision = self._record_decision(
                    turn=turn,
                    selected_backend="none",
                    reason=VoiceRoutingReason.UNSUPPORTED_LANGUAGE,
                    degraded=degraded,
                    normalized_lang=normalized_lang,
                    primary_lang=primary_lang,
                    fallback_from="interlocutor" if self._interlocutor is not None else None,
                    error_detail=error_detail,
                )
                yield VoiceEvent("error", f"unsupported_language: {decision.error_detail}")
                return

            if self._context_manager is not None:
                turn, trim_result = self._context_manager.apply_to_turn(turn)
                with self._state_lock:
                    self._last_context_trim = trim_result
                    if trim_result.trimmed:
                        self._context_trim_count += 1
                    self._context_tokens_reclaimed += trim_result.reclaimed_tokens

            if action == "d5_local":
                assert d5_decision is not None
                with self._state_lock:
                    owner.backend_name = "local"
                self._record_decision(
                    turn=turn,
                    selected_backend="local",
                    reason=reason,
                    degraded=False,
                    normalized_lang=normalized_lang,
                    primary_lang=primary_lang,
                )
                yield from self._stream_d5_local(turn, d5_decision, owner)
                return

            if action == "interlocutor":
                assert self._interlocutor is not None
                with self._state_lock:
                    owner.backend = self._interlocutor
                    owner.backend_name = "interlocutor"
                fallback_info: tuple[VoiceRoutingReason, str] | None = None
                interlocutor_result = yield from self._run_interlocutor_turn(
                    turn=turn,
                    owner=owner,
                    normalized_lang=normalized_lang,
                    primary_lang=primary_lang,
                )
                if interlocutor_result is None:
                    return
                fallback_info = interlocutor_result
                reason, error_detail = fallback_info
                degraded = True
                if not cascade_lang_ok:
                    detail = self._unsupported_language_detail(turn.language)
                    decision = self._record_decision(
                        turn=turn,
                        selected_backend="none",
                        reason=VoiceRoutingReason.UNSUPPORTED_LANGUAGE,
                        degraded=True,
                        normalized_lang=normalized_lang,
                        primary_lang=primary_lang,
                        fallback_from="interlocutor",
                        error_detail=detail,
                    )
                    yield VoiceEvent("error", f"unsupported_language: {decision.error_detail}")
                    return

            if not cascade_lang_ok:
                detail = self._unsupported_language_detail(turn.language)
                decision = self._record_decision(
                    turn=turn,
                    selected_backend="none",
                    reason=VoiceRoutingReason.UNSUPPORTED_LANGUAGE,
                    degraded=degraded,
                    normalized_lang=normalized_lang,
                    primary_lang=primary_lang,
                    fallback_from="interlocutor" if self._interlocutor is not None else None,
                    error_detail=detail,
                )
                yield VoiceEvent("error", f"unsupported_language: {decision.error_detail}")
                return

            cascade_ok, cascade_err = self._safe_health(self._cascade)
            if not cascade_ok:
                self._record_decision(
                    turn=turn,
                    selected_backend="none",
                    reason=VoiceRoutingReason.CASCADE_UNAVAILABLE,
                    degraded=True,
                    normalized_lang=normalized_lang,
                    primary_lang=primary_lang,
                    fallback_from="interlocutor" if self._interlocutor is not None else None,
                    error_detail=cascade_err or error_detail,
                )
                yield VoiceEvent("error", "cascade backend unavailable")
                return

            with self._state_lock:
                owner.backend = self._cascade
                owner.backend_name = "cascade"
            self._record_decision(
                turn=turn,
                selected_backend="cascade",
                reason=reason,
                degraded=degraded,
                normalized_lang=normalized_lang,
                primary_lang=primary_lang,
                fallback_from="interlocutor" if self._interlocutor is not None else None,
                error_detail=error_detail,
            )
            yield from self._stream_cascade(self._cascade, turn, owner)
        finally:
            with self._state_lock:
                owner.stream_done = True
                self._retire_if_finished(owner)

    def _select_initial_backend_with_d5(
        self,
        turn: VoiceTurn,
        *,
        normalized_lang: str | None,
        primary_lang: str | None,
        interlocutor_lang_ok: bool,
        cascade_lang_ok: bool,
    ) -> tuple[VoiceTurn, str, VoiceRoutingReason, bool, str | None, D5RoutingDecision | None]:
        if self._d5_routing_policy is None:
            action, reason, degraded, detail = self._select_initial_backend(
                turn,
                normalized_lang=normalized_lang,
                primary_lang=primary_lang,
                interlocutor_lang_ok=interlocutor_lang_ok,
                cascade_lang_ok=cascade_lang_ok,
            )
            return turn, action, reason, degraded, detail, None

        if turn.language is not None and not interlocutor_lang_ok and not cascade_lang_ok:
            return (
                turn,
                "reject_unsupported_language",
                VoiceRoutingReason.UNSUPPORTED_LANGUAGE,
                False,
                self._unsupported_language_detail(turn.language),
                None,
            )

        evaluated_turn = turn
        if (
            evaluated_turn.transcript is None
            and evaluated_turn.audio_chunk
            and self._d5_transcribe_missing
            and getattr(self._d5_routing_policy, "requires_transcript", True)
        ):
            try:
                transcribed = self._cascade.ingest(evaluated_turn.audio_chunk)
                if isinstance(transcribed, str):
                    evaluated_turn = replace(evaluated_turn, transcript=transcribed)
            except Exception:
                pass

        d5_decision = self._d5_routing_policy.evaluate(evaluated_turn)
        if self._d5_decision_logger is not None:
            self._d5_decision_logger.log(d5_decision)
        evaluated_turn = replace(
            evaluated_turn,
            metadata={**evaluated_turn.metadata, "d5_routing": d5_decision.to_dict()},
        )

        if (
            evaluated_turn.response_mode == "verbatim"
            or evaluated_turn.must_preserve
            or evaluated_turn.include_display
        ):
            return (
                evaluated_turn,
                "cascade",
                VoiceRoutingReason.POLICY_REQUIRES_CASCADE,
                False,
                None,
                d5_decision,
            )

        if d5_decision.route_to_orchestrator:
            return (
                evaluated_turn,
                "cascade",
                VoiceRoutingReason.D5_ORCHESTRATOR_REQUIRED,
                False,
                None,
                d5_decision,
            )

        if self._d5_local_responder is not None:
            return (
                evaluated_turn,
                "d5_local",
                VoiceRoutingReason.D5_LOCAL_SOCIAL,
                False,
                None,
                d5_decision,
            )

        if self._interlocutor is not None:
            action, reason, degraded, detail = self._select_initial_backend(
                evaluated_turn,
                normalized_lang=normalized_lang,
                primary_lang=primary_lang,
                interlocutor_lang_ok=interlocutor_lang_ok,
                cascade_lang_ok=cascade_lang_ok,
            )
            return evaluated_turn, action, reason, degraded, detail, d5_decision

        return (
            evaluated_turn,
            "d5_local",
            VoiceRoutingReason.D5_LOCAL_SOCIAL,
            False,
            None,
            d5_decision,
        )

    def _select_initial_backend(
        self,
        turn: VoiceTurn,
        *,
        normalized_lang: str | None,
        primary_lang: str | None,
        interlocutor_lang_ok: bool,
        cascade_lang_ok: bool,
    ) -> tuple[str, VoiceRoutingReason, bool, str | None]:
        if turn.response_mode == "verbatim" or turn.must_preserve or turn.include_display:
            return ("cascade", VoiceRoutingReason.POLICY_REQUIRES_CASCADE, False, None)
        if self._interlocutor is None:
            return ("cascade", VoiceRoutingReason.INTERLOCUTOR_UNCONFIGURED, False, None)
        if turn.language is None:
            return ("cascade", VoiceRoutingReason.LANGUAGE_UNSPECIFIED, False, None)
        if not interlocutor_lang_ok:
            if cascade_lang_ok:
                return ("cascade", VoiceRoutingReason.UNSUPPORTED_INTERLOCUTOR_LANGUAGE, False, None)
            return (
                "reject_unsupported_language",
                VoiceRoutingReason.UNSUPPORTED_LANGUAGE,
                False,
                self._unsupported_language_detail(turn.language),
            )
        if not self._is_circuit_allowing_probe() or self._backend_reports_circuit_open(self._interlocutor):
            self._mark_interlocutor_degraded()
            return (
                "cascade",
                VoiceRoutingReason.INTERLOCUTOR_CIRCUIT_OPEN,
                True,
                "interlocutor circuit is open",
            )

        healthy, probe_error = self._safe_health(self._interlocutor)
        if not healthy:
            if probe_error is not None:
                reason, detail = self._classify_failure(probe_error, during_health=True)
            else:
                reason = VoiceRoutingReason.INTERLOCUTOR_HEALTH_FAILED
                detail = "interlocutor health probe returned false"
            self._record_interlocutor_failure()
            return ("cascade", reason, True, detail)

        return ("interlocutor", VoiceRoutingReason.PRIMARY_HEALTHY, False, None)

    def _run_interlocutor_turn(
        self,
        *,
        turn: VoiceTurn,
        owner: _ActiveTurn,
        normalized_lang: str | None,
        primary_lang: str | None,
    ) -> Iterator[VoiceEvent]:
        """Stream from the primary interlocutor; return fallback info on pre-output failure."""
        assert self._interlocutor is not None
        emitted_content = False
        decision_recorded = False
        iterator = None
        try:
            iterator = iter(self._interlocutor.respond(turn))
            for index, event in enumerate(iterator):
                with self._state_lock:
                    if owner.cancelled:
                        return None
                if index >= MAX_CONTROLLER_EVENTS:
                    with self._state_lock:
                        if owner.cancelled:
                            return None
                    self._record_interlocutor_failure()
                    if not decision_recorded:
                        self._record_decision(
                            turn=turn,
                            selected_backend="interlocutor",
                            reason=VoiceRoutingReason.INTERLOCUTOR_BACKEND_ERROR,
                            degraded=True,
                            normalized_lang=normalized_lang,
                            primary_lang=primary_lang,
                            error_detail="voice backend exceeded event limit",
                        )
                    yield VoiceEvent("error", "voice backend exceeded event limit")
                    return None
                if not self._valid_event(event):
                    with self._state_lock:
                        if owner.cancelled:
                            return None
                    if not decision_recorded:
                        self._record_decision(
                            turn=turn,
                            selected_backend="interlocutor",
                            reason=VoiceRoutingReason.INTERLOCUTOR_BACKEND_ERROR,
                            degraded=True,
                            normalized_lang=normalized_lang,
                            primary_lang=primary_lang,
                            error_detail="voice backend emitted malformed event",
                        )
                    yield VoiceEvent("error", "voice backend emitted malformed event")
                    return None
                if event.kind == "error":
                    with self._state_lock:
                        if owner.cancelled:
                            return None
                    reason, detail = self._classify_failure(
                        event.payload or "interlocutor returned error", during_health=False
                    )
                    self._record_interlocutor_failure()
                    if not emitted_content:
                        return (reason, detail)
                    yield event
                    return None
                if event.kind == "end":
                    with self._state_lock:
                        if owner.cancelled:
                            return None
                    recovered = self._record_interlocutor_success()
                    if not decision_recorded:
                        self._record_decision(
                            turn=turn,
                            selected_backend="interlocutor",
                            reason=VoiceRoutingReason.PRIMARY_HEALTHY,
                            degraded=False,
                            normalized_lang=normalized_lang,
                            primary_lang=primary_lang,
                            recovered=recovered,
                        )
                        decision_recorded = True
                    yield event
                    return None
                if not decision_recorded:
                    recovered = self._record_interlocutor_success()
                    self._record_decision(
                        turn=turn,
                        selected_backend="interlocutor",
                        reason=VoiceRoutingReason.PRIMARY_HEALTHY,
                        degraded=False,
                        normalized_lang=normalized_lang,
                        primary_lang=primary_lang,
                        recovered=recovered,
                    )
                    decision_recorded = True
                emitted_content = True
                yield event

            with self._state_lock:
                if owner.cancelled:
                    return None
            self._record_interlocutor_failure()
            if not emitted_content:
                return (
                    VoiceRoutingReason.INTERLOCUTOR_BACKEND_ERROR,
                    "interlocutor stream ended without terminal event",
                )
            yield VoiceEvent("error", "voice backend ended without terminal event")
            return None
        except Exception as exc:
            with self._state_lock:
                if owner.cancelled:
                    return None
            reason, detail = self._classify_failure(exc, during_health=False)
            self._record_interlocutor_failure()
            if not emitted_content:
                return (reason, detail)
            yield VoiceEvent("error", f"voice backend failed: {type(exc).__name__}")
            return None
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _stream_cascade(
        self, backend: VoiceBackend, turn: VoiceTurn, owner: _ActiveTurn
    ) -> Iterator[VoiceEvent]:
        yield from self._stream_validated_events(lambda: backend.respond(turn), owner)

    def _stream_d5_local(
        self, turn: VoiceTurn, decision: D5RoutingDecision, owner: _ActiveTurn
    ) -> Iterator[VoiceEvent]:
        def _produce() -> Iterable[VoiceEvent]:
            if self._d5_local_responder is not None:
                return self._d5_local_responder(turn, decision)
            return (
                VoiceEvent("text_delta", d5_local_response_for_turn(turn, decision)),
                VoiceEvent("end"),
            )

        yield from self._stream_validated_events(_produce, owner)

    def _stream_validated_events(
        self, producer: Callable[[], Iterable[VoiceEvent]], owner: _ActiveTurn
    ) -> Iterator[VoiceEvent]:
        terminal_seen = False
        iterator = None
        try:
            iterator = iter(producer())
            for index, event in enumerate(iterator):
                with self._state_lock:
                    if owner.cancelled:
                        return
                if index >= MAX_CONTROLLER_EVENTS:
                    yield VoiceEvent("error", "voice backend exceeded event limit")
                    return
                if not self._valid_event(event):
                    yield VoiceEvent("error", "voice backend emitted malformed event")
                    return
                yield event
                if event.kind in {"end", "error"}:
                    terminal_seen = True
                    return
            if not terminal_seen:
                with self._state_lock:
                    if owner.cancelled:
                        return
                yield VoiceEvent("error", "voice backend ended without terminal event")
        except Exception as exc:
            with self._state_lock:
                if owner.cancelled:
                    return
            yield VoiceEvent("error", f"voice backend failed: {type(exc).__name__}")
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _is_circuit_not_open(self) -> bool:
        with self._state_lock:
            if self._circuit.current_state() == "open":
                return False
        if self._health_tracker is not None:
            try:
                if not self._health_tracker.is_available(self._interlocutor_key):
                    return False
            except Exception:
                return False
        return True

    def _is_circuit_allowing_probe(self) -> bool:
        with self._state_lock:
            internal_ok, _ = self._circuit.check_available()
        if not internal_ok:
            return False
        if self._health_tracker is not None:
            try:
                if not self._health_tracker.is_available(self._interlocutor_key):
                    return False
            except Exception:
                return False
        return True

    def _effective_circuit_state_locked(self) -> str:
        if self._interlocutor is None:
            return "unconfigured"
        state = self._circuit.current_state()
        if state == "open":
            return "open"
        if self._health_tracker is not None:
            try:
                if not self._health_tracker.is_available(self._interlocutor_key):
                    return "open"
            except Exception:
                return "open"
        if self._backend_reports_circuit_open(self._interlocutor):
            return "open"
        return state

    @staticmethod
    def _backend_reports_circuit_open(backend: InterlocutorBackend | None) -> bool:
        if backend is None:
            return False
        if getattr(backend, "circuit_open", False):
            return True
        if getattr(backend, "circuit_state", None) == "open":
            return True
        return False

    @staticmethod
    def _safe_health(backend: InterlocutorBackend | VoiceBackend) -> tuple[bool, Exception | None]:
        try:
            return bool(backend.health()), None
        except Exception as exc:
            return False, exc

    @staticmethod
    def _classify_failure(
        error: Exception | str, *, during_health: bool
    ) -> tuple[VoiceRoutingReason, str]:
        if isinstance(error, Exception):
            detail = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
        else:
            detail = str(error)
        detail = detail[:240]
        lowered = detail.casefold()
        if "circuit_open" in lowered or "circuit open" in lowered or "circuit-open" in lowered:
            return VoiceRoutingReason.INTERLOCUTOR_CIRCUIT_OPEN, detail
        if isinstance(error, TimeoutError) or any(
            marker in lowered
            for marker in ("timeout", "timed out", "deadline", "timeouterror")
        ):
            return (
                VoiceRoutingReason.INTERLOCUTOR_HEALTH_TIMEOUT
                if during_health
                else VoiceRoutingReason.INTERLOCUTOR_TIMEOUT,
                detail,
            )
        return (
            VoiceRoutingReason.INTERLOCUTOR_HEALTH_ERROR
            if during_health
            else VoiceRoutingReason.INTERLOCUTOR_BACKEND_ERROR,
            detail,
        )

    def _mark_interlocutor_degraded(self) -> None:
        with self._state_lock:
            self._degraded_active = True

    def _record_interlocutor_failure(self) -> None:
        with self._state_lock:
            self._circuit.record_failure()
            self._degraded_active = True
        if self._health_tracker is not None:
            try:
                self._health_tracker.record_failure(self._interlocutor_key)
            except Exception:
                pass

    def _record_interlocutor_success(self) -> bool:
        with self._state_lock:
            was_degraded = self._degraded_active or self._circuit.current_state() == "half-open"
            self._circuit.record_success()
            self._degraded_active = False
        if self._health_tracker is not None:
            try:
                self._health_tracker.record_success(self._interlocutor_key)
            except Exception:
                pass
        return was_degraded

    def _unsupported_language_detail(self, raw_language: str | None) -> str:
        interlocutor_list = sorted(self._interlocutor_languages)
        cascade_list = sorted(self._cascade_languages)
        return (
            f"language {raw_language!r} is not supported by primary interlocutor "
            f"({interlocutor_list}) or cascade ({cascade_list})"
        )

    def _record_decision(
        self,
        *,
        turn: VoiceTurn,
        selected_backend: str,
        reason: VoiceRoutingReason,
        degraded: bool,
        normalized_lang: str | None,
        primary_lang: str | None,
        recovered: bool = False,
        fallback_from: str | None = None,
        error_detail: str | None = None,
    ) -> VoiceRoutingDecision:
        with self._state_lock:
            circuit_state = self._effective_circuit_state_locked()
            decision = VoiceRoutingDecision(
                turn_id=turn.turn_id,
                session_id=turn.session_id,
                selected_backend=selected_backend,  # type: ignore[arg-type]
                reason=reason,
                degraded=degraded,
                language=turn.language,
                normalized_language=normalized_lang,
                primary_language=primary_lang,
                circuit_state=circuit_state,  # type: ignore[arg-type]
                recovered=recovered,
                fallback_from=fallback_from,  # type: ignore[arg-type]
                error_detail=error_detail,
                timestamp=self._clock(),
            )
            self._total_turns += 1
            if selected_backend == "interlocutor":
                self._interlocutor_turns += 1
            elif selected_backend == "cascade":
                self._cascade_turns += 1
            elif selected_backend == "local":
                self._local_turns += 1
            else:
                self._rejected_turns += 1
            if degraded:
                self._degraded_turns += 1
            if reason == VoiceRoutingReason.UNSUPPORTED_INTERLOCUTOR_LANGUAGE:
                self._language_fallback_turns += 1
            if recovered:
                self._recoveries += 1
            self._reason_counts[reason.value] = self._reason_counts.get(reason.value, 0) + 1
            self._last_decision = decision
            self._routing_history.append(decision)
            callback = self._on_routing_decision

        if degraded:
            logger.warning(
                "voice controller degraded routing turn=%s session=%s backend=%s reason=%s circuit=%s detail=%s",
                turn.turn_id,
                turn.session_id,
                selected_backend,
                reason.value,
                circuit_state,
                error_detail or "",
            )
        elif recovered:
            logger.info(
                "voice controller recovered primary interlocutor turn=%s session=%s",
                turn.turn_id,
                turn.session_id,
            )

        if callback is not None:
            callback(decision)
        return decision

    def inject(self, session_id: str, turn_id: str, text: str) -> None:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        with self._state_lock:
            owner = self._matching_active(session_id, turn_id)
            if owner is None or owner.cancelled:
                raise ValueError("no active matching voice turn")
            owner.operations_in_flight += 1
        try:
            # Backend code is caller supplied and may re-enter cancel/respond.
            # The admission decision is made while locked; the hook runs outside
            # the controller lock, and remains part of this owner's lifecycle.
            owner.backend.inject(text)
        finally:
            with self._state_lock:
                owner.operations_in_flight -= 1
                self._retire_if_finished(owner)

    def cancel(self, session_id: str, turn_id: str) -> None:
        """Cancel only the named turn and attempt every ordered cleanup hook."""
        self._execute_barge_in(
            session_id,
            turn_id,
            concurrent_stage2=False,
            stage2_timeout_s=None,
            raise_on_error=True,
        )

    def barge_in(
        self,
        session_id: str,
        turn_id: str,
        *,
        choice: RetainCancelChoice = RetainCancelChoice.CANCEL,
        raise_on_error: bool = False,
        stage2_timeout_s: float | None = None,
    ) -> BargeInResult:
        """Execute CS-23 ordered barge-in cancellation per CS-18 retain/cancel policy."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if not isinstance(turn_id, str) or not turn_id.strip():
            raise ValueError("turn_id must be a non-empty string")
        if not isinstance(choice, RetainCancelChoice):
            raise TypeError("choice must be a RetainCancelChoice")
        if choice is RetainCancelChoice.RETAIN:
            with self._state_lock:
                owner = self._matching_active(session_id, turn_id)
                if owner is None or owner.cancelled:
                    raise ValueError("no active matching voice turn")
                backend_name = owner.backend_name
            result = BargeInResult(
                session_id=session_id,
                turn_id=turn_id,
                choice=RetainCancelChoice.RETAIN,
                retained=True,
                had_active_turn=True,
                backend_name=backend_name,
                stage_order=(),
                audio_stopped_ms=0.0,
                interlocutor_vocoder_stopped_ms=None,
                orchestrator_cancelled_ms=None,
                total_cancel_ms=0.0,
                completed_cleanly=True,
                turn_released=False,
                circuit_tripped=False,
            )
            self._record_barge_in(result)
            return result
        return self._execute_barge_in(
            session_id,
            turn_id,
            concurrent_stage2=True,
            stage2_timeout_s=stage2_timeout_s,
            raise_on_error=raise_on_error,
        )

    def _execute_barge_in(
        self,
        session_id: str,
        turn_id: str,
        *,
        concurrent_stage2: bool,
        stage2_timeout_s: float | None,
        raise_on_error: bool,
    ) -> BargeInResult:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if not isinstance(turn_id, str) or not turn_id.strip():
            raise ValueError("turn_id must be a non-empty string")
        with self._state_lock:
            owner = self._matching_active(session_id, turn_id)
            if owner is not None:
                owner.operations_in_flight += 1
        try:
            if owner is None:
                result = self._barge_in_chain.execute(
                    session_id=session_id,
                    turn_id=turn_id,
                    stop_queued_audio=lambda: self._audio_queue.stop_queued_audio(
                        session_id, turn_id
                    ),
                    had_active_turn=False,
                    concurrent_stage2=concurrent_stage2,
                    stage2_timeout_s=stage2_timeout_s,
                )
                self._record_barge_in(result)
                if raise_on_error and result.errors:
                    raise RuntimeError(
                        "voice cancellation incomplete: " + "; ".join(result.errors)
                    )
                return result
            return self._cancel_owner(
                owner,
                concurrent_stage2=concurrent_stage2,
                stage2_timeout_s=stage2_timeout_s,
                raise_on_error=raise_on_error,
            )
        finally:
            if owner is not None:
                with self._state_lock:
                    owner.operations_in_flight -= 1
                    self._retire_if_finished(owner)

    def _cancel_owner(
        self,
        owner: _ActiveTurn,
        *,
        concurrent_stage2: bool = False,
        stage2_timeout_s: float | None = None,
        raise_on_error: bool = True,
    ) -> BargeInResult:
        run_cleanup = False
        with self._state_lock:
            backend_name = owner.backend_name
            if self._active is owner and not owner.cleanup_started:
                owner.cancelled = True
                owner.cleanup_started = True
                owner.cleanup_done = False
                run_cleanup = True

        def finish_cleanup() -> bool:
            if not run_cleanup:
                return False
            with self._state_lock:
                owner.cleanup_done = True
                self._retire_if_finished(owner)
            return True

        orchestrator_hook = getattr(
            owner.backend, "cancel_orchestrator_call", owner.backend.cancel_orchestrator
        )
        result = self._barge_in_chain.execute(
            session_id=owner.session_id,
            turn_id=owner.turn_id,
            stop_queued_audio=lambda: self._audio_queue.stop_queued_audio(
                owner.session_id, owner.turn_id
            ),
            cancel_generation=owner.backend.cancel_generation if run_cleanup else None,
            cancel_vocoder=owner.backend.cancel_vocoder if run_cleanup else None,
            cancel_orchestrator_call=orchestrator_hook if run_cleanup else None,
            had_active_turn=run_cleanup,
            backend_name=backend_name,
            concurrent_stage2=concurrent_stage2,
            stage2_timeout_s=stage2_timeout_s,
            on_cleanup_complete=finish_cleanup if run_cleanup else None,
        )
        self._record_barge_in(result)
        if raise_on_error and result.errors:
            raise RuntimeError("voice cancellation incomplete: " + "; ".join(result.errors))
        return result

    def _record_barge_in(self, result: BargeInResult) -> None:
        with self._state_lock:
            self._last_barge_in = result
            self._barge_in_history.append(result)
            if result.retained:
                self._barge_in_retained_count += 1
            else:
                self._barge_in_count += 1
                if result.partial_failure:
                    self._barge_in_partial_failures += 1
            callback = self._on_barge_in
        if callback is not None:
            callback(result)

    def apply_retain_cancel_choice(
        self, session_id: str, turn_id: str, choice: RetainCancelChoice
    ) -> RetainCancelChoice:
        """Apply an explicit typed disposition; language/intent classification is external."""
        if not isinstance(choice, RetainCancelChoice):
            raise TypeError("choice must be a RetainCancelChoice")
        with self._state_lock:
            owner = self._matching_active(session_id, turn_id)
            if owner is None or owner.cancelled:
                raise ValueError("no active matching voice turn")
            if choice is RetainCancelChoice.CANCEL:
                owner.operations_in_flight += 1
        if choice is RetainCancelChoice.CANCEL:
            try:
                self._cancel_owner(
                    owner,
                    concurrent_stage2=False,
                    stage2_timeout_s=None,
                    raise_on_error=True,
                )
            finally:
                with self._state_lock:
                    owner.operations_in_flight -= 1
                    self._retire_if_finished(owner)
        return choice

    def _retire_if_finished(self, owner: _ActiveTurn) -> None:
        if (self._active is owner and owner.stream_done and owner.cleanup_done
                and owner.operations_in_flight == 0):
            self._active = None

    @staticmethod
    def _validate_turn(turn: VoiceTurn) -> None:
        if not isinstance(turn, VoiceTurn):
            raise TypeError("turn must be a VoiceTurn")
        if not isinstance(turn.session_id, str) or not turn.session_id.strip():
            raise ValueError("turn.session_id must be a non-empty string")
        if not isinstance(turn.turn_id, str) or not turn.turn_id.strip():
            raise ValueError("turn.turn_id must be a non-empty string")
        if not isinstance(turn.audio_chunk, bytes):
            raise TypeError("turn.audio_chunk must be bytes")
        if turn.language is not None:
            normalize_language_tag(turn.language)
        if turn.transcript is not None and not isinstance(turn.transcript, str):
            raise TypeError("turn.transcript must be str or None")
        if (not isinstance(turn.conversation_context, tuple)
                or any(not isinstance(item, dict) for item in turn.conversation_context)):
            raise TypeError("turn.conversation_context must be a tuple of dictionaries")
        if not isinstance(turn.metadata, dict):
            raise TypeError("turn.metadata must be a dictionary")
        if (not isinstance(turn.response_mode, str)
                or turn.response_mode not in {"normal", "verbatim"}):
            raise ValueError("turn.response_mode must be normal or verbatim")
        if (not isinstance(turn.must_preserve, tuple)
                or any(not isinstance(item, str) or not item.strip()
                       for item in turn.must_preserve)):
            raise TypeError("turn.must_preserve must be a tuple of non-empty strings")
        if not isinstance(turn.include_display, bool):
            raise TypeError("turn.include_display must be a bool")

    @staticmethod
    def _valid_event(event: VoiceEvent) -> bool:
        if (not isinstance(event, VoiceEvent) or not isinstance(event.kind, str)
                or event.kind not in _EVENT_KINDS):
            return False
        if event.kind in {"text_delta"}:
            return isinstance(event.payload, str)
        if event.kind in {"display", "tool_call"}:
            return isinstance(event.payload, dict)
        if event.kind == "preserve":
            return (isinstance(event.payload, (tuple, list))
                    and all(isinstance(item, str) for item in event.payload))
        if event.kind == "audio_chunk":
            return isinstance(event.payload, bytes)
        if event.kind == "end":
            return event.payload is None
        if event.kind == "error":
            return event.payload is None or isinstance(event.payload, str)
        return False

    def _matching_active(self, session_id: str, turn_id: str) -> _ActiveTurn | None:
        owner = self._active
        if owner is None or owner.session_id != session_id or owner.turn_id != turn_id:
            return None
        return owner
