"""Centralized path-fallback and REPL env-flag helpers (A4-16, A4-20, A4-21).

Replaces duplicated ``_get_project_root``, ``_get_allowed_file_paths``, and
``_get_canvas_dir`` copies that silently swallowed ``get_config()`` failures
and froze paths at import time. Each fallback logs a WARNING once per process.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from src.env_parsing import env_bool
from src.repl_environment._fence_rules import is_under

_log = logging.getLogger(__name__)
_warned_fallbacks: set[str] = set()


def _warn_once(key: str, msg: str, *args: object) -> None:
    if key not in _warned_fallbacks:
        _warned_fallbacks.add(key)
        _log.warning(msg, *args)


def reset_fallback_warnings() -> None:
    """Reset the log-once tracker (for unit tests)."""
    _warned_fallbacks.clear()


def project_root() -> Path:
    """Return the orchestrator project root from config, warning once on fallback."""
    try:
        from src.config import get_config

        root = get_config().paths.project_root
        if root.exists():
            return root
    except Exception as exc:
        _warn_once(
            "project_root",
            "get_config().paths.project_root failed (%s); falling back to cwd",
            exc,
        )
    return Path(os.getcwd())


def project_root_str() -> str:
    """String form of :func:`project_root`."""
    return str(project_root())


def file_allowlist() -> list[str]:
    """Return allowed file path prefixes from config, warning once on fallback."""
    try:
        from src.config import get_config

        llm_root = str(get_config().paths.llm_root)
    except Exception as exc:
        llm_root = os.environ.get("ORCHESTRATOR_PATHS_LLM_ROOT", "/mnt/raid0/llm")
        _warn_once(
            "file_allowlist",
            "get_config().paths.llm_root failed (%s); falling back to %s",
            exc,
            llm_root,
        )
    prefix = llm_root if llm_root.endswith("/") else f"{llm_root}/"
    return [prefix, "/tmp/"]


def canvas_dir() -> Path:
    """Return the reasoning-canvas directory from config, warning once on fallback."""
    try:
        from src.config import get_config

        return get_config().paths.log_dir / "canvases"
    except Exception as exc:
        fallback = Path.cwd() / "logs" / "canvases"
        _warn_once(
            "canvas_dir",
            "get_config().paths.log_dir failed (%s); falling back to %s",
            exc,
            fallback,
        )
        return fallback


def is_path_under_any(path: str, allowed_roots: list[str]) -> bool:
    """Separator-aware containment check against realpath'd allowed roots."""
    resolved = os.path.realpath(path)
    for root in allowed_roots:
        if is_under(resolved, os.path.realpath(root)):
            return True
    return False


def frecency_enabled() -> bool:
    """Unified parser for ``REPL_FRECENCY`` (A4-16)."""
    return env_bool("REPL_FRECENCY", default=False)
