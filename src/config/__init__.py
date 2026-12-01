"""Centralized configuration for the orchestration system.

This module consolidates all configuration into a single dataclass schema
(``src.config.models``) with environment variable overrides applied via
``src.config.env_overlay.apply_env`` (A3-03).

Usage:
    from src.config import get_config

    # Get config (loads from environment)
    config = get_config()

    # Access nested config
    print(config.llm.output_cap)
    print(config.server_urls.frontdoor)
    print(config.timeouts.for_role("architect_general"))

Environment Variables:
    Settings can be overridden via environment variables with
    ORCHESTRATOR_ prefix and section name:

    ORCHESTRATOR_MOCK_MODE=1
    ORCHESTRATOR_LLM_OUTPUT_CAP=4096
    ORCHESTRATOR_ESCALATION_MAX_RETRIES=3
    ORCHESTRATOR_SERVER_URLS_FRONTDOOR=http://custom:9999
    ORCHESTRATOR_TIMEOUTS_DEFAULT_REQUEST=60
    ORCHESTRATOR_PATHS_PROJECT_ROOT=/custom/path
"""

from __future__ import annotations

from functools import lru_cache

from ..env_parsing import env_bool, env_float, env_int
from ..env_parsing import env_bool as _env_bool
from ..env_parsing import env_float as _env_float
from ..env_parsing import env_int as _env_int
from .env_overlay import SECTION_ENV_PREFIXES, ConfigError, apply_env
from .models import (
    ApiConfig,
    ChatPipelineConfig,
    DelegationConfig,
    EscalationConfigData,
    ExternalAPIConfig,
    ExternalBackendsConfig,
    HealthTrackerConfigData,
    LLMConfig,
    MemRLRetrievalConfigData,
    MonitorConfigData,
    OrchestratorConfigData,
    PathsConfig,
    REPLConfigData,
    ServerConfigData,
    ServerURLsConfig,
    ServicesConfig,
    SessionLifecycleConfigData,
    SessionPersistenceConfigData,
    ThinkHarderConfigData,
    TimeoutsConfig,
    VisionConfig,
    VoiceRoutingConfigData,
    WorkerPoolPathsConfig,
    reset_stack_prior_server_url_cache,
)
from .validation import (
    _env_optional_float,
    _env_str,
    _registry_runtime_value,
    _registry_timeout,
    env_optional_float,
    env_str,
    registry_runtime_value,
    registry_timeout,
    reset_validation_caches,
)


@lru_cache(maxsize=1)
def get_config() -> OrchestratorConfigData:
    """Get the global configuration.

    Builds ``OrchestratorConfigData`` from its dataclass defaults (including
    registry-backed and stack-prior defaults) and overlays environment
    variables for all configured sections.
    """
    return apply_env(OrchestratorConfigData(), "ORCHESTRATOR_")


# The real lru_cache wrapper. ``reset_config`` must clear THIS object, not
# whatever the module-global name ``get_config`` currently points at: tests
# (and callers) legitimately replace ``src.config.get_config`` with a plain
# function, and ``get_config.cache_clear()`` then raised AttributeError.
_get_config_cached = get_config


def reset_config() -> None:
    """Reset the cached configuration.

    Call this if environment variables change during runtime.
    """
    reset_validation_caches()
    reset_stack_prior_server_url_cache()
    _get_config_cached.cache_clear()


# Backwards compatibility alias
Config = OrchestratorConfigData

__all__ = [
    "ApiConfig",
    "ChatPipelineConfig",
    "Config",
    "ConfigError",
    "DelegationConfig",
    "EscalationConfigData",
    "ExternalAPIConfig",
    "ExternalBackendsConfig",
    "HealthTrackerConfigData",
    "LLMConfig",
    "MemRLRetrievalConfigData",
    "MonitorConfigData",
    "OrchestratorConfigData",
    "PathsConfig",
    "REPLConfigData",
    "SECTION_ENV_PREFIXES",
    "ServerConfigData",
    "ServerURLsConfig",
    "ServicesConfig",
    "SessionLifecycleConfigData",
    "SessionPersistenceConfigData",
    "ThinkHarderConfigData",
    "TimeoutsConfig",
    "VisionConfig",
    "VoiceRoutingConfigData",
    "WorkerPoolPathsConfig",
    "_env_bool",
    "_env_float",
    "_env_int",
    "_env_optional_float",
    "_env_str",
    "_registry_runtime_value",
    "_registry_timeout",
    "apply_env",
    "env_bool",
    "env_float",
    "env_int",
    "env_optional_float",
    "env_str",
    "get_config",
    "registry_runtime_value",
    "registry_timeout",
    "reset_config",
]
