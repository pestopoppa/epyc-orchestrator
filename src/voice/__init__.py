"""Transport-neutral voice controller contracts and injected backends."""

from src.voice.barge_in import (
    BARGE_IN_STAGE_ORDER,
    STAGE_CANCEL_INTERLOCUTOR_AND_VOCODER,
    STAGE_CANCEL_ORCHESTRATOR_CALL,
    STAGE_STOP_QUEUED_AUDIO,
    BargeInCancellationChain,
    BargeInLatencySummary,
    BargeInResult,
    summarize_barge_in_latencies,
)
from src.voice.cascade import CascadeBackend
from src.voice.context_manager import (
    ContextTrimResult,
    ContextTrimStrategy,
    DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS,
    DEFAULT_INTERLOCUTOR_RESERVE_TOKENS,
    InterlocutorContextBudget,
    InterlocutorContextManager,
    InterlocutorContextTurn,
    estimate_audio_tokens,
    estimate_turn_tokens,
)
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
    "BARGE_IN_STAGE_ORDER",
    "BargeInCancellationChain",
    "BargeInLatencySummary",
    "BargeInResult",
    "CascadeBackend",
    "ContextTrimResult",
    "ContextTrimStrategy",
    "DEFAULT_CASCADE_LANGUAGES",
    "DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS",
    "DEFAULT_INTERLOCUTOR_RESERVE_TOKENS",
    "DEFAULT_VOICE_COGNITION_TARGET",
    "InterlocutorContextBudget",
    "InterlocutorContextManager",
    "InterlocutorContextTurn",
    "STAGE_CANCEL_INTERLOCUTOR_AND_VOCODER",
    "STAGE_CANCEL_ORCHESTRATOR_CALL",
    "STAGE_STOP_QUEUED_AUDIO",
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
    "estimate_audio_tokens",
    "estimate_turn_tokens",
    "language_supported",
    "load_voice_routing_config",
    "normalize_language_tag",
    "primary_language_tag",
    "resolve_voice_cognition_target",
    "summarize_barge_in_latencies",
]
