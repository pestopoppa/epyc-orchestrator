"""TaskIR canonicalization utilities for stable routing and prompt budgets."""

from __future__ import annotations

import json
import re
from typing import Any

from src.constants import TASK_IR_OBJECTIVE_LEN
from src.workload_model import capture_workload_class

MAX_CONTEXT_PREVIEW_LEN = 400
MAX_LIST_ITEMS = 8
MAX_LIST_ITEM_LEN = 120
MAX_SNIPPETS = 4
MAX_SNIPPET_LEN = 180
MAX_PLAN_STEPS = 8
MAX_PLAN_ACTION_LEN = 180
_ROUTING_PREF_PERF_KEYS = ("perf", "performance", "quality", "omega_perf", "w_perf")
_ROUTING_PREF_COST_KEYS = ("cost", "latency", "omega_cost", "w_cost")


def _clean_text(value: Any, limit: int) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _as_string_list(value: Any, *, item_limit: int, max_items: int) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []
    cleaned = [_clean_text(v, item_limit) for v in items if str(v).strip()]
    return cleaned[:max_items]


def _first_float(src: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key not in src:
            continue
        try:
            return float(src[key])
        except (TypeError, ValueError):
            return None
    return None


def _normalize_routing_preferences(value: Any) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    perf = _first_float(value, _ROUTING_PREF_PERF_KEYS)
    cost = _first_float(value, _ROUTING_PREF_COST_KEYS)
    if perf is None and cost is None:
        return None
    if perf is None:
        cost = max(0.0, float(cost))
        perf = max(0.0, 1.0 - cost)
    if cost is None:
        perf = max(0.0, float(perf))
        cost = max(0.0, 1.0 - perf)
    perf = max(0.0, float(perf))
    cost = max(0.0, float(cost))
    total = perf + cost
    if total <= 0.0:
        return None
    return {
        "perf": round(perf / total, 6),
        "cost": round(cost / total, 6),
    }


def canonicalize_task_ir(task_ir: dict[str, Any] | None) -> dict[str, Any]:
    """Return a normalized, bounded TaskIR dictionary."""
    src = task_ir or {}
    task_type = _clean_text(src.get("task_type", "chat"), 40) or "chat"
    priority = _clean_text(src.get("priority", "interactive"), 24) or "interactive"
    workload_class = capture_workload_class(
        {
            **src,
            "task_type": task_type,
            "priority": priority,
        }
    )

    out: dict[str, Any] = {
        "task_type": task_type,
        "workload_class": workload_class,
        "objective": _clean_text(src.get("objective", src.get("prompt", "")), TASK_IR_OBJECTIVE_LEN),
        "priority": priority,
    }

    task_id = _clean_text(src.get("task_id", ""), 64)
    if task_id:
        out["task_id"] = task_id

    corpus_item_id = _clean_text(src.get("corpus_item_id", ""), 64)
    if corpus_item_id:
        out["corpus_item_id"] = corpus_item_id

    context_preview = _clean_text(
        src.get("context_preview", src.get("context", "")),
        MAX_CONTEXT_PREVIEW_LEN,
    )
    if context_preview:
        out["context_preview"] = context_preview

    constraints = _as_string_list(
        src.get("constraints"),
        item_limit=MAX_LIST_ITEM_LEN,
        max_items=MAX_LIST_ITEMS,
    )
    if constraints:
        out["constraints"] = constraints

    invariants = _as_string_list(
        src.get("invariants"),
        item_limit=MAX_LIST_ITEM_LEN,
        max_items=MAX_LIST_ITEMS,
    )
    if invariants:
        out["invariants"] = invariants

    snippets = _as_string_list(
        src.get("retrieval_snippets"),
        item_limit=MAX_SNIPPET_LEN,
        max_items=MAX_SNIPPETS,
    )
    if snippets:
        out["retrieval_snippets"] = snippets

    routing_preferences = _normalize_routing_preferences(src.get("routing_preferences"))
    if routing_preferences:
        out["routing_preferences"] = routing_preferences

    plan = src.get("plan")
    if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
        normalized_steps: list[dict[str, Any]] = []
        for raw in plan["steps"][:MAX_PLAN_STEPS]:
            if not isinstance(raw, dict):
                continue
            step = {
                "id": _clean_text(raw.get("id", ""), 24),
                "actor": _clean_text(raw.get("actor", ""), 24),
                "action": _clean_text(raw.get("action", ""), MAX_PLAN_ACTION_LEN),
                "depends_on": _as_string_list(raw.get("depends_on"), item_limit=24, max_items=4),
                "files": _as_string_list(raw.get("files"), item_limit=160, max_items=8),
            }
            if step["action"]:
                normalized_steps.append(step)
        if normalized_steps:
            out["plan"] = {"steps": normalized_steps}

    return out


def canonicalize_task_ir_json(task_ir: dict[str, Any] | None) -> str:
    """Return deterministic JSON for TaskIR cache/prompt stability."""
    return json.dumps(canonicalize_task_ir(task_ir), sort_keys=True, separators=(",", ":"))
