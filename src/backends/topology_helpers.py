"""Shared topology/URL/flag helpers for backends, primitives, and graph (A2-19, A2-21)."""

from __future__ import annotations

from urllib.parse import urlparse

from src.env_parsing import env_bool


def primary_url(url_str: str | None) -> str:
    """Extract the first concrete HTTP URL from a config URL list (stripping 'full:')."""
    if not url_str:
        return ""
    url = url_str.split(",")[0].strip()
    if url.startswith("full:"):
        url = url[len("full:") :]
    return url


def port_of(url: str | None, *, primary: bool = False) -> int | None:
    """Extract integer TCP port from a backend URL (optionally resolving comma/'full:' lists)."""
    if not url:
        return None
    try:
        target = primary_url(url) if primary else url
        return urlparse(target).port
    except Exception:
        return None


def shape_for_regions(regions: frozenset[str] | set[str] | list[str]) -> str:
    """Map a set of CPU region names (q0..q3) to a canonical serving shape label."""
    rs = set(regions or [])
    if rs == {"q0", "q1", "q2", "q3"}:
        return "full"
    if rs == {"q0", "q1"}:
        return "half0"
    if rs == {"q2", "q3"}:
        return "half1"
    if len(rs) == 1:
        return next(iter(rs))
    return "+".join(sorted(rs)) if rs else "unknown"


def per_region_locks_enabled() -> bool:
    """True when ORCHESTRATOR_PER_REGION_LOCKS is truthy."""
    return env_bool("ORCHESTRATOR_PER_REGION_LOCKS", False)


def frontdoor_trace_enabled() -> bool:
    """True when ORCHESTRATOR_FRONTDOOR_TRACE is truthy."""
    return env_bool("ORCHESTRATOR_FRONTDOOR_TRACE", False)
