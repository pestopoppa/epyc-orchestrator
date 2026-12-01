"""Transport-neutral voice controller contracts and injected backends."""

from src.voice.cascade import CascadeBackend
from src.voice.contracts import (
    VoiceEvent,
    VoiceRoutingDecision,
    VoiceRoutingReason,
    VoiceTurn,
)
from src.voice.controller import VoiceController
from src.voice.language import (
    DEFAULT_CASCADE_LANGUAGES,
    language_supported,
    normalize_language_tag,
    primary_language_tag,
)

__all__ = [
    "CascadeBackend",
    "DEFAULT_CASCADE_LANGUAGES",
    "VoiceController",
    "VoiceEvent",
    "VoiceRoutingDecision",
    "VoiceRoutingReason",
    "VoiceTurn",
    "language_supported",
    "normalize_language_tag",
    "primary_language_tag",
]
