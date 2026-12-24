"""Operator probe queue: strictly ``deep_eval`` probes popped by the preplanner."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.routing.effort_controller import VALID_ROUTING_EFFORTS

logger = logging.getLogger(__name__)

ENV_VAR = "AUTOPILOT_OPERATOR_PROBE_QUEUE"
DEFAULT_QUEUE_PATH = Path(__file__).resolve().parents[2] / "orchestration" / "operator_probe_queue.json"


def _resolve_path(queue_path: Path | None) -> Path | None:
    if queue_path is not None:
        return Path(queue_path)
    env = os.environ.get(ENV_VAR)
    if env is not None:
        if env.strip().lower() in ("off", "0", "none"):
            return None
        if env.strip():
            return Path(env)
    return DEFAULT_QUEUE_PATH


def _sanitize(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict) or entry.get("type") != "deep_eval":
        return None
    tier = entry.get("tier")
    if isinstance(tier, bool) or not isinstance(tier, int) or tier not in (1, 2, 3, 4):
        return None
    action: dict[str, Any] = {"type": "deep_eval", "tier": tier}
    if tier == 4:
        action["split"] = "dev"
    elif isinstance(entry.get("split"), str):
        action["split"] = entry["split"]
    if "routing_effort" in entry:
        eff = entry["routing_effort"]
        eff = eff.strip().lower() if isinstance(eff, str) else None
        if eff not in VALID_ROUTING_EFFORTS:
            return None
        action["routing_effort"] = eff
    if isinstance(entry.get("description"), str):
        action["description"] = entry["description"]
    return action


def _persist(path: Path, remaining: list[Any]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as fh:
        json.dump(remaining, fh)
        fh.flush()
        os.fsync(fh.fileno())
        tmp = fh.name
    os.replace(tmp, path)


def pop_operator_probe_action(
    state: Mapping[str, Any],
    *,
    pending_multitier: Any = None,
    queue_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if (
        isinstance(pending_multitier, Mapping)
        and pending_multitier.get("status") in (None, "pending")
    ) or state.get("multitier_rollback_pending"):
        return None
    path = _resolve_path(queue_path)
    if path is None or not path.is_file():
        return None
    try:
        queue = json.loads(path.read_text() or "null")
    except (OSError, ValueError):
        logger.warning("operator probe queue unreadable: %s", path)
        return None
    if not isinstance(queue, list) or not queue:
        return None
    action = None
    while queue and action is None:
        head = queue.pop(0)
        action = _sanitize(head)
        if action is None:
            logger.warning("dropping invalid operator probe entry: %r", head)
    try:
        _persist(path, queue)
    except OSError:
        logger.warning("operator probe queue persist failed: %s", path)
        return None
    if action is None:
        return None
    return action, {"operator_probe_queue": True, "reason": "operator_probe_queue"}
