"""Transport-neutral contracts for the voice-turn controller.

This module contains data shapes and protocols only. It has no audio-device,
model, network, or orchestrator imports, so controller behavior can be checked
with deterministic in-process fakes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Literal, Protocol


VoiceEventKind = Literal[
    "text_delta", "display", "preserve", "audio_chunk", "tool_call", "end", "error"
]


class RetainCancelChoice(str, Enum):
    """Explicit caller-selected disposition for an in-flight turn."""

    RETAIN = "retain"
    CANCEL = "cancel"


class VoiceRoutingReason(str, Enum):
    """Structured reason for voice backend selection or degraded fallback."""

    PRIMARY_HEALTHY = "primary_healthy"
    INTERLOCUTOR_UNCONFIGURED = "interlocutor_unconfigured"
    POLICY_REQUIRES_CASCADE = "policy_requires_cascade"
    LANGUAGE_UNSPECIFIED = "language_unspecified"
    UNSUPPORTED_INTERLOCUTOR_LANGUAGE = "unsupported_interlocutor_language"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    INTERLOCUTOR_HEALTH_FAILED = "interlocutor_health_failed"
    INTERLOCUTOR_HEALTH_TIMEOUT = "interlocutor_health_timeout"
    INTERLOCUTOR_HEALTH_ERROR = "interlocutor_health_error"
    INTERLOCUTOR_CIRCUIT_OPEN = "interlocutor_circuit_open"
    INTERLOCUTOR_TIMEOUT = "interlocutor_timeout"
    INTERLOCUTOR_BACKEND_ERROR = "interlocutor_backend_error"
    CASCADE_UNAVAILABLE = "cascade_unavailable"
    D5_ORCHESTRATOR_REQUIRED = "d5_orchestrator_required"
    D5_LOCAL_SOCIAL = "d5_local_social"


@dataclass(frozen=True)
class VoiceRoutingDecision:
    """Structured per-turn routing and degraded-mode telemetry record."""

    turn_id: str
    session_id: str
    selected_backend: Literal["interlocutor", "cascade", "local", "none"]
    reason: VoiceRoutingReason
    degraded: bool
    language: str | None = None
    normalized_language: str | None = None
    primary_language: str | None = None
    circuit_state: Literal["closed", "open", "half-open", "unconfigured"] = "closed"
    recovered: bool = False
    fallback_from: Literal["interlocutor"] | None = None
    error_detail: str | None = None
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "selected_backend": self.selected_backend,
            "reason": self.reason.value,
            "degraded": self.degraded,
            "language": self.language,
            "normalized_language": self.normalized_language,
            "primary_language": self.primary_language,
            "circuit_state": self.circuit_state,
            "recovered": self.recovered,
            "fallback_from": self.fallback_from,
            "error_detail": self.error_detail,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class VoiceTurn:
    turn_id: str
    session_id: str
    audio_chunk: bytes
    language: str | None = None
    transcript: str | None = None
    conversation_context: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    response_mode: Literal["normal", "verbatim"] = "normal"
    must_preserve: tuple[str, ...] = ()
    include_display: bool = False


@dataclass(frozen=True)
class VoiceEvent:
    kind: VoiceEventKind
    payload: Any = None


class InterlocutorBackend(Protocol):
    def respond(self, turn: VoiceTurn) -> Iterable[VoiceEvent]: ...
    def inject(self, text: str) -> None: ...
    def cancel_generation(self) -> None: ...
    def cancel_vocoder(self) -> None: ...
    def cancel_orchestrator(self) -> None: ...
    def health(self) -> bool: ...


class VoiceBackend(Protocol):
    def ingest(self, audio_chunk: bytes) -> str: ...
    def respond(self, turn: VoiceTurn) -> Iterable[VoiceEvent]: ...
    def cancel_generation(self) -> None: ...
    def cancel_vocoder(self) -> None: ...
    def cancel_orchestrator(self) -> None: ...
    def health(self) -> bool: ...
    def inject(self, text: str) -> None: ...


class AudioQueue(Protocol):
    def stop_queued_audio(self, session_id: str, turn_id: str) -> None: ...
