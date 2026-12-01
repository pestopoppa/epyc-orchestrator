"""Shared placement-queue probe runner primitives (B4-11).

Deduplicates the common skeleton across:
- ``glm_reviewer_capability_probe.py``
- ``migration_probe.py``
- ``screening_tier_runner.py``
- ``shapekeyed_step2_smoke.py``
- ``skill_efficacy_paired_ab.py``
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# RTE-LOG-1: autopilot-launched runners label their requests (explicit caller value wins).
os.environ.setdefault("ORCHESTRATOR_REQUEST_SOURCE", "autopilot")

# Placement-queue transport constants (RM-3 plan discipline).
PLACEMENT_QUEUE_TRANSPORT = "placement_queue"
PLACEMENT_REQUEST_PRIORITY = "background"
PLACEMENT_WORKLOAD_CLASS = "eval_batch"


def transport_summary() -> dict[str, Any]:
    """Return the canonical placement-queue transport descriptor."""
    return {
        "transport": PLACEMENT_QUEUE_TRANSPORT,
        "request_priority": PLACEMENT_REQUEST_PRIORITY,
        "workload_class": PLACEMENT_WORKLOAD_CLASS,
        "uses_chat_endpoint": False,
    }


def env_flag_enabled(name: str) -> bool:
    """True iff env var ``name`` is a truthy flag (matches actions._env_flag_enabled)."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def execution_gate(*env_names: str, execute: bool) -> tuple[bool, str]:
    """Check the double-gate (explicit ``execute`` flag + env var allowlist).

    Returns ``(allowed, reason)``.
    """
    if not execute:
        return False, "dry_run_default"
    for name in env_names:
        if env_flag_enabled(name):
            return True, ""
    joined = " or ".join(f"{n}=1" for n in env_names)
    return False, f"env_gate_disabled (set {joined})"


def append_jsonl(path: Path, row: dict[str, Any]) -> None:  # pragma: no cover
    """Append one compact JSONL row, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def default_tower() -> Any:  # pragma: no cover - inference path
    """Import + construct EvalTower, catching ImportError only (never swallowing runtime errors)."""
    try:
        from scripts.autopilot.eval_tower import EvalTower
    except ImportError:
        from eval_tower import EvalTower  # type: ignore[no-redef]
    return EvalTower()
