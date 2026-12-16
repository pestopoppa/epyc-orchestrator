"""Dataclass-driven environment variable overlay for configuration (A3-03).

Replaces the duplicated Pydantic ``BaseSettings`` layer, ``_load_from_env()``,
and field-by-field mapping in ``src/config/__init__.py`` with a single overlay
that inspects dataclass fields directly.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import types
from pathlib import Path
from typing import Any, Mapping, Union, get_args, get_origin, get_type_hints

logger = logging.getLogger(__name__)


class ConfigError(ValueError):
    """Raised when an environment variable override is malformed or out of bounds."""


# Explicit table of sections overlaid from environment variables.
# Sections NOT listed here (paths, vision, delegation, services, worker_pool,
# api, external_backends) manage their own defaults/env lookups in their
# dataclass default factories.
SECTION_ENV_PREFIXES: dict[str, str] = {
    "llm": "ORCHESTRATOR_LLM_",
    "escalation": "ORCHESTRATOR_ESCALATION_",
    "repl": "ORCHESTRATOR_REPL_",
    "server": "ORCHESTRATOR_SERVER_",
    "monitor": "ORCHESTRATOR_MONITOR_",
    "server_urls": "ORCHESTRATOR_SERVER_URLS_",
    "timeouts": "ORCHESTRATOR_TIMEOUTS_",
    "chat": "ORCHESTRATOR_CHAT_",
    "memrl_retrieval": "ORCHESTRATOR_MEMRL_RETRIEVAL_",
    "think_harder": "ORCHESTRATOR_THINK_HARDER_",
    "session_persistence": "ORCHESTRATOR_SESSION_PERSISTENCE_",
    "session_lifecycle": "ORCHESTRATOR_SESSION_LIFECYCLE_",
    "health_tracker": "ORCHESTRATOR_HEALTH_TRACKER_",
    "voice": "ORCHESTRATOR_VOICE_",
}

# Legacy environment variable fallbacks checked when the canonical variable is unset.
LEGACY_ENV_ALIASES: dict[tuple[str, str], tuple[str, ...]] = {
    ("chat", "try_cheap_first_q_threshold"): (
        "ORCHESTRATOR_CHAT_TRY_CHEAP_FIRST_QUALITY_THRESHOLD",
    ),
    ("memrl_retrieval", "cost_tau"): ("DAR_COST_TAU",),
}

# Inclusive (min, max) bounds for fields that previously used Pydantic Field(ge=..., le=...).
FIELD_BOUNDS: dict[tuple[str, str], tuple[int | float | None, int | float | None]] = {
    ("chat", "reasoning_budget_easy"): (0, 32000),
    ("chat", "reasoning_budget_hard"): (0, 32000),
    ("chat", "generation_max_tokens_easy"): (1, 32768),
    ("chat", "generation_max_tokens_hard"): (1, 32768),
    ("chat", "direct_default_max_tokens"): (1, 32768),
}

_TRUTHY = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSY = frozenset({"0", "false", "f", "no", "n", "off"})

_SCALAR_TYPES = (bool, int, float, str, Path)


def _unwrap_optional(tp: Any) -> tuple[Any, bool]:
    """Return ``(inner_type, is_optional)`` for ``T | None`` / ``Optional[T]``."""
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        args = get_args(tp)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1 and len(non_none) < len(args):
            return non_none[0], True
    return tp, False


def _is_supported_scalar(tp: Any) -> bool:
    inner, _ = _unwrap_optional(tp)
    return inner in _SCALAR_TYPES


def _parse_scalar(raw: Any, tp: Any, env_name: str) -> Any:
    inner, is_optional = _unwrap_optional(tp)
    if raw is None:
        if is_optional:
            return None
        raise ConfigError(f"{env_name}: null value is not allowed for type {inner.__name__}")

    if isinstance(raw, str):
        text = raw.strip()
        if is_optional and text.lower() in {"", "none", "null"}:
            return None
        if inner is bool:
            lowered = text.lower()
            if lowered in _TRUTHY:
                return True
            if lowered in _FALSY:
                return False
            raise ConfigError(f"{env_name}={raw!r}: invalid boolean value")
        if inner is int:
            try:
                return int(text)
            except ValueError as exc:
                raise ConfigError(f"{env_name}={raw!r}: invalid integer value") from exc
        if inner is float:
            try:
                return float(text)
            except ValueError as exc:
                raise ConfigError(f"{env_name}={raw!r}: invalid float value") from exc
        if inner is Path:
            return Path(raw)
        if inner is str:
            return raw
    else:
        # Values coming from JSON section dicts (e.g. ORCHESTRATOR_ESCALATION='{"max_retries": 9}')
        if inner is bool:
            if isinstance(raw, bool):
                return raw
            raise ConfigError(f"{env_name}={raw!r}: invalid boolean value")
        if inner is int:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ConfigError(f"{env_name}={raw!r}: invalid integer value")
            return raw
        if inner is float:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ConfigError(f"{env_name}={raw!r}: invalid float value")
            return float(raw)
        if inner is Path:
            return Path(str(raw))
        if inner is str:
            return str(raw)

    raise ConfigError(f"{env_name}: unsupported config type {tp!r}")


def _check_bounds(section: str, field_name: str, value: Any, env_name: str) -> None:
    if value is None:
        return
    bounds = FIELD_BOUNDS.get((section, field_name))
    if bounds is None:
        return
    lo, hi = bounds
    if lo is not None and value < lo:
        raise ConfigError(f"{env_name}={value!r}: must be >= {lo}")
    if hi is not None and value > hi:
        raise ConfigError(f"{env_name}={value!r}: must be <= {hi}")


class _EnvLookup:
    """Case-insensitive environment lookup matching pydantic-settings semantics."""

    def __init__(self, environ: Mapping[str, str]) -> None:
        self._exact = environ
        self._lower: dict[str, tuple[str, str]] = {}
        for k, v in environ.items():
            self._lower[k.lower()] = (k, v)

    def get(self, name: str) -> tuple[str, str] | None:
        if name in self._exact:
            return name, self._exact[name]
        return self._lower.get(name.lower())


def _apply_section_env(
    section_name: str,
    section_obj: Any,
    prefix: str,
    env: _EnvLookup,
) -> Any:
    hints = get_type_hints(type(section_obj))
    overrides: dict[str, Any] = {}

    # Support JSON-object section overrides (e.g. ORCHESTRATOR_ESCALATION='{"max_retries": 9}')
    # while safely ignoring scalar values like ORCHESTRATOR_REPL=1 (A3-M1).
    section_env_key = f"ORCHESTRATOR_{section_name.upper()}"
    section_hit = env.get(section_env_key)
    json_overrides: dict[str, Any] = {}
    if section_hit is not None:
        actual_key, raw_val = section_hit
        try:
            parsed = json.loads(raw_val)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            json_overrides = parsed
        else:
            logger.warning(
                "Ignoring %s=%r: it names a config section",
                actual_key,
                raw_val,
            )

    for f in dataclasses.fields(section_obj):
        tp = hints.get(f.name)
        if tp is None or not _is_supported_scalar(tp):
            continue

        # 1. JSON section override (lowest precedence among env overrides)
        if f.name in json_overrides:
            parsed_val = _parse_scalar(
                json_overrides[f.name], tp, f"{section_env_key}.{f.name}"
            )
            _check_bounds(section_name, f.name, parsed_val, f"{section_env_key}.{f.name}")
            overrides[f.name] = parsed_val

        # 2. Legacy alias env var (if canonical var is unset)
        canonical_key = f"{prefix}{f.name.upper()}"
        hit = env.get(canonical_key)
        if hit is None:
            for alias_key in LEGACY_ENV_ALIASES.get((section_name, f.name), ()):
                hit = env.get(alias_key)
                if hit is not None:
                    break

        if hit is not None:
            actual_key, raw_val = hit
            parsed_val = _parse_scalar(raw_val, tp, actual_key)
            _check_bounds(section_name, f.name, parsed_val, actual_key)
            overrides[f.name] = parsed_val

    return dataclasses.replace(section_obj, **overrides) if overrides else section_obj


def apply_env(
    root: Any,
    prefix: str = "ORCHESTRATOR_",
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Apply environment variable overrides onto an ``OrchestratorConfigData`` instance."""
    env = _EnvLookup(os.environ if environ is None else environ)
    root_hints = get_type_hints(type(root))
    root_overrides: dict[str, Any] = {}

    for f in dataclasses.fields(root):
        if f.name in SECTION_ENV_PREFIXES:
            section_obj = getattr(root, f.name)
            updated = _apply_section_env(
                f.name, section_obj, SECTION_ENV_PREFIXES[f.name], env
            )
            if updated is not section_obj:
                root_overrides[f.name] = updated
            continue

        tp = root_hints.get(f.name)
        if tp is not None and _is_supported_scalar(tp):
            hit = env.get(f"{prefix}{f.name.upper()}")
            if hit is not None:
                actual_key, raw_val = hit
                root_overrides[f.name] = _parse_scalar(raw_val, tp, actual_key)

    return dataclasses.replace(root, **root_overrides) if root_overrides else root
