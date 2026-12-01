"""Stdlib-only canonical path resolution for runtime, config, and registry (A3-14).

This module deliberately imports ONLY from the Python standard library so
low-level runtime primitives (e.g. ``cpu_region_lock``, standalone CLIs) can
resolve ``tmp_dir``, ``llm_root``, ``project_root``, and registry paths without
creating an import cycle into ``src.config``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

_LOGGER = logging.getLogger(__name__)

# Checkout root anchored to __file__ so worktrees read their own control-plane files.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def llm_root() -> Path:
    """Return the LLM storage root (``ORCHESTRATOR_PATHS_LLM_ROOT`` or ``/mnt/raid0/llm``)."""
    raw = os.environ.get("ORCHESTRATOR_PATHS_LLM_ROOT", "").strip()
    return Path(raw) if raw else Path("/mnt/raid0/llm")


def project_root(*, warn_missing_registry: bool = False) -> Path:
    """Return the orchestrator project root (``ORCHESTRATOR_PATHS_PROJECT_ROOT`` or repo root)."""
    raw = os.environ.get("ORCHESTRATOR_PATHS_PROJECT_ROOT")
    if raw is None:
        return _REPO_ROOT
    if warn_missing_registry and not (Path(raw) / "orchestration/model_registry.yaml").is_file():
        _LOGGER.warning(
            "ORCHESTRATOR_PATHS_PROJECT_ROOT=%s has no orchestration/model_registry.yaml",
            raw,
        )
    return Path(raw)


def tmp_dir() -> Path:
    """Return the canonical temporary directory.

    Precedence (single source of truth across config and runtime):
      1. ``ORCHESTRATOR_TMP_DIR`` (explicit runtime / test override)
      2. ``ORCHESTRATOR_PATHS_TMP_DIR`` (configured ``PathsConfig`` override)
      3. ``llm_root() / "tmp"`` (defaults to ``/mnt/raid0/llm/tmp``)
    """
    for env_name in ("ORCHESTRATOR_TMP_DIR", "ORCHESTRATOR_PATHS_TMP_DIR"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            return Path(raw)
    return llm_root() / "tmp"


def lean_registry_path() -> Path:
    """Return the lean model registry YAML path."""
    raw = os.environ.get("ORCHESTRATOR_PATHS_REGISTRY_PATH", "").strip()
    if raw:
        return Path(raw)
    return project_root() / "orchestration" / "model_registry.yaml"


def stack_priors_path() -> Path:
    """Return the generated ``stack_priors.yaml`` path."""
    raw = os.environ.get("ORCHESTRATOR_PATHS_STACK_PRIORS_PATH", "").strip()
    if raw:
        return Path(raw)
    return project_root() / "orchestration" / "derived" / "stack_priors.yaml"
