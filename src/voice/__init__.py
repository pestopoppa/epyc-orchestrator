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
from src.voice.routing_config import (
    DEFAULT_VOICE_COGNITION_TARGET,
    VOICE_COGNITION_TARGET_ENV,
    VOICE_ROUTING_CONFIG_PATH_ENV,
    VoiceCognitionRoute,
    VoiceRoutingConfig,
    VoiceRoutingConfigError,
    load_voice_routing_config,
    resolve_voice_cognition_target,
)

__all__ = [
    "CascadeBackend",
    "DEFAULT_CASCADE_LANGUAGES",
    "DEFAULT_VOICE_COGNITION_TARGET",
    "VOICE_COGNITION_TARGET_ENV",
    "VOICE_ROUTING_CONFIG_PATH_ENV",
    "VoiceCognitionRoute",
    "VoiceController",
    "VoiceEvent",
    "VoiceRoutingConfig",
    "VoiceRoutingConfigError",
    "VoiceRoutingDecision",
    "VoiceRoutingReason",
    "VoiceTurn",
    "language_supported",
    "load_voice_routing_config",
    "normalize_language_tag",
    "primary_language_tag",
    "resolve_voice_cognition_target",
]
