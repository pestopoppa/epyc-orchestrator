"""M-27d.1: default-OFF context.source allowlist/exclusion filter helper for episodic retrieval.

CRITICAL CONSTRAINT (memory-program.md:192):
NEVER add a silent retrieval filter for ``eval_or_external`` rows. Filtering is
strictly gated behind ``episodic_source_filter`` (``ORCHESTRATOR_EPISODIC_SOURCE_FILTER``),
which defaults to ``False``. When OFF, every retrieval path runs byte-identically
with zero filtering.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Sequence, TypeVar

from orchestration.repl_memory.distillation.memory_probes import classify_source

T = TypeVar("T")

#: Default exclusion set when ``episodic_source_filter`` is enabled without
#: explicit allowlist/exclusion configuration (excludes ``source="external"`` /
#: ``eval_or_external`` rows for the flagged A/B).
DEFAULT_EXCLUDED_SOURCES: frozenset[str] = frozenset({"external"})


def episodic_source_filter_enabled() -> bool:
    """Return True iff the M-27d.1 retrieval source filter flag is enabled (default False)."""
    try:
        from src.flag_env import episodic_source_filter_on

        return episodic_source_filter_on()
    except Exception:  # pragma: no cover - offline fallback
        for key in (
            "ORCHESTRATOR_EPISODIC_SOURCE_FILTER",
            "ORCHESTRATOR_FEATURE_EPISODIC_SOURCE_FILTER",
        ):
            raw = os.environ.get(key)
            if raw is not None:
                return raw.strip().lower() in {"1", "true", "yes", "on"}
        return False


def _read_env_knob(name: str) -> str | None:
    try:
        from src.flag_env import flag_env

        return flag_env().get(name)
    except Exception:  # pragma: no cover
        return os.environ.get(name)


def parse_source_list(raw: str | None) -> frozenset[str] | None:
    """Parse a comma-separated list of source labels/classes into a normalized set."""
    if raw is None:
        return None
    tokens = {item.strip().lower() for item in raw.split(",") if item.strip()}
    return frozenset(tokens) if tokens else None


def _normalize_sources(values: Iterable[str] | None) -> frozenset[str] | None:
    if values is None:
        return None
    return frozenset(str(v).strip().lower() for v in values if str(v).strip())


def resolve_source_filter_policy(
    *,
    allowed_sources: Iterable[str] | None = None,
    excluded_sources: Iterable[str] | None = None,
) -> tuple[frozenset[str] | None, frozenset[str]]:
    """Resolve effective ``(allowed_sources, excluded_sources)`` for an enabled filter."""
    allowed = (
        _normalize_sources(allowed_sources)
        if allowed_sources is not None
        else parse_source_list(_read_env_knob("ORCHESTRATOR_EPISODIC_ALLOWED_SOURCES"))
    )
    if excluded_sources is not None:
        excluded = _normalize_sources(excluded_sources) or frozenset()
    else:
        env_excl = parse_source_list(_read_env_knob("ORCHESTRATOR_EPISODIC_EXCLUDED_SOURCES"))
        if env_excl is not None:
            excluded = env_excl
        elif allowed is None:
            excluded = DEFAULT_EXCLUDED_SOURCES
        else:
            excluded = frozenset()
    return allowed, excluded


def context_matches_source_filter(
    context: dict[str, Any] | None,
    *,
    allowed_sources: Iterable[str] | None = None,
    excluded_sources: Iterable[str] | None = None,
) -> bool:
    """Return True if ``context`` passes the configured allowlist/exclusion policy.

    Matches against both the raw ``context.source`` value (e.g. ``"external"``,
    ``"seed"``, ``"progress_log"``, ``"legacy"``) and its ``classify_source``
    class (``"eval_or_external"``, ``"seed"``, ``"autopilot"``,
    ``"pre_label_legacy"``, ``"unlabelled"``).
    """
    allowed, excluded = resolve_source_filter_policy(
        allowed_sources=allowed_sources,
        excluded_sources=excluded_sources,
    )
    raw_source = context.get("source") if isinstance(context, dict) else None
    raw_norm = raw_source.strip().lower() if isinstance(raw_source, str) else ""
    source_class = classify_source(raw_source if isinstance(raw_source, str) else None)
    labels = {lbl for lbl in (raw_norm, source_class) if lbl}

    if excluded and (labels & excluded):
        return False
    if allowed is not None:
        return bool(labels & allowed)
    return True


def filter_memories_by_source(
    entries: Sequence[T],
    *,
    allowed_sources: Iterable[str] | None = None,
    excluded_sources: Iterable[str] | None = None,
    enabled: bool | None = None,
) -> list[T]:
    """Filter memory entries by ``context.source`` iff ``episodic_source_filter`` is ON.

    When OFF (the default), returns ``list(entries)`` unchanged with zero filtering.
    """
    is_on = episodic_source_filter_enabled() if enabled is None else bool(enabled)
    if not is_on:
        return list(entries)

    allowed, excluded = resolve_source_filter_policy(
        allowed_sources=allowed_sources,
        excluded_sources=excluded_sources,
    )
    return [
        entry
        for entry in entries
        if context_matches_source_filter(
            getattr(entry, "context", None),
            allowed_sources=allowed,
            excluded_sources=excluded,
        )
    ]
