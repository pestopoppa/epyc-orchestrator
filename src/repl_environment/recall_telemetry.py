"""M-20: Default-off recall()/route_advice() call & answer-side attribution telemetry.

When ``ORCHESTRATOR_RECALL_TELEMETRY != "1"``, every public entry point returns
immediately with zero filesystem I/O, zero state allocation, and zero overhead.

When ``ORCHESTRATOR_RECALL_TELEMETRY == "1"``:
1. ``emit_recall_telemetry(...)`` appends one call record per ``recall()`` /
   ``route_advice()`` invocation and tracks returned hit IDs, key tokens, and
   recommended role on the REPL session state.
2. ``record_recall_answer_attribution(...)`` (and the exception-safe turn/task
   flush hooks) emits an ``answer_attribution`` JSONL record alongside the call
   record capturing ``used_recall_hits``, ``matched_memory_ids``,
   ``token_overlap_ratio``, ``followed_route_advice``, and ``tool_calls_count``.
3. ``summarize_recall_telemetry(path)`` provides a read-only aggregator and
   ``keep`` / ``re-prompt`` / ``remove`` decision table over the JSONL log.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

RECALL_TELEMETRY_ENV = "ORCHESTRATOR_RECALL_TELEMETRY"
RECALL_TELEMETRY_PATH_ENV = "ORCHESTRATOR_RECALL_TELEMETRY_PATH"
RECALL_TELEMETRY_SCHEMA = "epyc.m20.recall_telemetry.v1"

_WRITE_LOCK = threading.Lock()
_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "into",
        "your",
        "have",
        "been",
        "will",
        "are",
        "was",
        "were",
        "not",
        "but",
        "can",
        "all",
        "any",
        "our",
        "out",
        "you",
        "has",
        "had",
        "its",
        "use",
        "used",
        "using",
        "please",
        "task",
        "about",
        "also",
        "just",
        "only",
        "then",
        "than",
        "them",
        "they",
        "what",
        "when",
        "where",
        "which",
        "there",
        "their",
        "would",
        "could",
        "should",
        "unknown",
        "pending",
        "none",
        "true",
        "false",
        "null",
        "status",
        "results",
        "result",
        "action",
        "role",
        "ok",
    }
)


def recall_telemetry_enabled() -> bool:
    """Return True iff ``ORCHESTRATOR_RECALL_TELEMETRY == '1'``."""
    return os.environ.get(RECALL_TELEMETRY_ENV, "0") == "1"


def extract_key_tokens(text: str | None) -> set[str]:
    """Extract normalized lexical key tokens for deterministic overlap scoring."""
    if not text:
        return set()
    return {
        tok
        for tok in _TOKEN_RE.findall(str(text).lower())
        if tok not in _STOP_WORDS
    }


def _unwrap_tool_output(raw_output: str) -> str:
    text = raw_output or ""
    start_marker = "<<<TOOL_OUTPUT>>>"
    end_marker = "<<<END_TOOL_OUTPUT>>>"
    if start_marker in text and end_marker in text:
        start = text.find(start_marker) + len(start_marker)
        end = text.find(end_marker, start)
        if end > start:
            return text[start:end].strip()
    return text


def _normalize_hit_item(item: Mapping[str, Any], *, tool: str, idx: int) -> dict[str, Any]:
    hit_id = item.get("id") or item.get("memory_id") or item.get("hit_id")
    if hit_id is None or str(hit_id).strip() == "":
        hit_id_str = f"{tool}:{idx}"
    else:
        hit_id_str = str(hit_id).strip()

    text_parts = []
    for key in ("task", "objective", "action", "summary", "snippet", "text", "content"):
        val = item.get(key)
        if val:
            text_parts.append(str(val))
    role_val = item.get("role_used") or item.get("role")
    if role_val and str(role_val).strip().lower() not in ("unknown", "none"):
        text_parts.append(str(role_val))

    tokens = sorted(extract_key_tokens(" ".join(text_parts)))
    return {
        "id": hit_id_str,
        "role": str(role_val).strip() if role_val else None,
        "tokens": tokens,
    }


@dataclass
class RecallTelemetryState:
    """Per-REPL session tracker for M-20 recall()/route_advice() calls."""

    call_count: int = 0
    pending_hits: list[dict[str, Any]] = field(default_factory=list)
    recommended_roles: list[str] = field(default_factory=list)
    last_recommended_role: str | None = None
    last_attribution: dict[str, Any] | None = None

    def record_call(
        self,
        *,
        tool: str,
        hit_items: Sequence[Mapping[str, Any]],
        recommended_role: str | None,
    ) -> None:
        self.call_count += 1
        existing_ids = {h["id"] for h in self.pending_hits}
        for idx, raw_hit in enumerate(hit_items):
            norm = _normalize_hit_item(raw_hit, tool=tool, idx=idx)
            if norm["id"] in existing_ids:
                # Merge tokens if same memory id appeared again
                for prev in self.pending_hits:
                    if prev["id"] == norm["id"]:
                        prev["tokens"] = sorted(set(prev["tokens"]) | set(norm["tokens"]))
                        break
            else:
                existing_ids.add(norm["id"])
                self.pending_hits.append(norm)
        if recommended_role:
            rec_str = str(recommended_role).strip()
            if rec_str:
                self.recommended_roles.append(rec_str)
                self.last_recommended_role = rec_str

    @property
    def has_pending(self) -> bool:
        return self.call_count > 0 and (bool(self.pending_hits) or self.last_recommended_role is not None or self.call_count > 0)

    def clear_pending(self) -> None:
        self.call_count = 0
        self.pending_hits.clear()
        self.recommended_roles.clear()
        self.last_recommended_role = None


def _get_or_create_state(repl: Any) -> RecallTelemetryState:
    state = getattr(repl, "_recall_telemetry_state", None)
    if not isinstance(state, RecallTelemetryState):
        state = RecallTelemetryState()
        setattr(repl, "_recall_telemetry_state", state)
    return state


def has_pending_recall_telemetry(repl: Any | None) -> bool:
    """Return True if ``repl`` recorded recall/route_advice calls awaiting attribution."""
    if repl is None or not recall_telemetry_enabled():
        return False
    state = getattr(repl, "_recall_telemetry_state", None)
    return isinstance(state, RecallTelemetryState) and state.call_count > 0


def _write_jsonl_or_log(
    rec: Mapping[str, Any],
    *,
    log_tag: str,
    path: str | Path | None = None,
) -> None:
    target = str(path) if path is not None else os.environ.get(RECALL_TELEMETRY_PATH_ENV)
    line = json.dumps(dict(rec), sort_keys=False)
    if target:
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with _WRITE_LOCK:
            with target_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    else:
        logger.info("%s %s", log_tag, line)


def emit_recall_telemetry(
    tool: str,
    role: str,
    query: str,
    output: str,
    *,
    repl: Any | None = None,
    hit_items: Sequence[Mapping[str, Any]] | None = None,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Log one record per model-initiated recall()/route_advice() call.

    Default OFF (``ORCHESTRATOR_RECALL_TELEMETRY=1`` enables it). Never raises into the REPL.
    """
    if not recall_telemetry_enabled():
        return None
    try:
        raw_json = _unwrap_tool_output(output)
        try:
            payload = json.loads(raw_json)
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}

        hits = payload.get("results", payload.get("similar_tasks", []))
        hits_list = hits if isinstance(hits, list) else []
        recommended_role = payload.get("recommended_role") if tool == "route_advice" else None

        norm_items: list[dict[str, Any]] = []
        if hit_items is not None:
            norm_items = [
                _normalize_hit_item(item, tool=tool, idx=idx)
                for idx, item in enumerate(hit_items)
                if isinstance(item, Mapping)
            ]
        else:
            norm_items = [
                _normalize_hit_item(item, tool=tool, idx=idx)
                for idx, item in enumerate(hits_list)
                if isinstance(item, Mapping)
            ]

        hit_ids = [item["id"] for item in norm_items]
        key_tokens = sorted(
            {tok for item in norm_items for tok in item.get("tokens", [])}
        )[:32]

        rec: dict[str, Any] = {
            "ts": time.time(),
            "schema": RECALL_TELEMETRY_SCHEMA,
            "record_type": "call",
            "tool": tool,
            "role": role,
            "query": (query or "")[:300],
            "status": payload.get("status", payload.get("strategy")),
            "hits": len(hits_list) if isinstance(hits, list) else None,
            "hit_ids": hit_ids,
            "key_tokens": key_tokens,
            "best": payload.get("best_action", payload.get("recommended_role")),
            "recommended_role": recommended_role,
            "confidence": payload.get("confidence"),
        }

        if repl is not None:
            state = _get_or_create_state(repl)
            state.record_call(
                tool=tool,
                hit_items=hit_items if hit_items is not None else [
                    item for item in hits_list if isinstance(item, Mapping)
                ],
                recommended_role=recommended_role,
            )

        _write_jsonl_or_log(rec, log_tag="recall_telemetry", path=path)
        return rec
    except Exception:  # telemetry must never break a REPL call
        logger.debug("recall telemetry failed", exc_info=True)
        return None


def _resolve_tool_calls_count(repl: Any | None, explicit_count: int | None) -> int:
    if explicit_count is not None:
        return max(0, int(explicit_count))
    if repl is None:
        return 0
    invoked = getattr(repl, "_invoked_tools", None)
    invoked_len = len(invoked) if isinstance(invoked, list) else 0
    tool_inv = int(getattr(repl, "_tool_invocations", 0) or 0)
    exp_calls = int(getattr(repl, "_exploration_calls", 0) or 0)
    return max(tool_inv, invoked_len, exp_calls, 0)


def _evaluate_advice_followed(
    *,
    recommended_role: str | None,
    routed_role: str | None,
    role_history: Sequence[str] | None,
) -> bool | None:
    if not recommended_role:
        return None
    rec_norm = str(recommended_role).strip()
    if not rec_norm:
        return None

    if routed_role is not None and str(routed_role).strip():
        return str(routed_role).strip() == rec_norm

    if role_history:
        cleaned = [str(r).strip() for r in role_history if str(r).strip()]
        if not cleaned:
            return None
        targets = cleaned[1:] if len(cleaned) > 1 else cleaned
        return rec_norm in targets

    return None


def record_recall_answer_attribution(
    answer_text: str,
    routed_role: str | None = None,
    *,
    repl: Any | None = None,
    hits: Sequence[Mapping[str, Any]] | None = None,
    recommended_role: str | None = None,
    role_history: Sequence[str] | None = None,
    tool_calls_count: int | None = None,
    role: str | None = None,
    task_id: str | None = None,
    turn: int | None = None,
    path: str | Path | None = None,
    clear_pending: bool = True,
) -> dict[str, Any] | None:
    """Emit an answer-side attribution record for recall()/route_advice() calls.

    Default OFF (``ORCHESTRATOR_RECALL_TELEMETRY=1`` enables it). Returns ``None``
    immediately with zero overhead/I/O when disabled. Never raises.
    """
    if not recall_telemetry_enabled():
        return None
    try:
        state = getattr(repl, "_recall_telemetry_state", None) if repl is not None else None
        has_state = isinstance(state, RecallTelemetryState)

        if hits is not None:
            eval_hits = [
                _normalize_hit_item(item, tool="recall", idx=idx)
                for idx, item in enumerate(hits)
                if isinstance(item, Mapping)
            ]
        elif has_state:
            eval_hits = [dict(h) for h in state.pending_hits]
        else:
            eval_hits = []

        eff_recommended_role = (
            recommended_role
            if recommended_role is not None
            else (state.last_recommended_role if has_state else None)
        )

        # If bound to a REPL that had no recall/route_advice activity and no explicit inputs, skip.
        if (
            repl is not None
            and hits is None
            and recommended_role is None
            and (not has_state or state.call_count == 0)
        ):
            return None

        answer_str = str(answer_text or "")
        answer_lower = answer_str.lower()
        answer_tokens = extract_key_tokens(answer_str)

        matched_memory_ids: list[str] = []
        all_hit_tokens: set[str] = set()
        for hit in eval_hits:
            hit_id = str(hit.get("id") or "")
            hit_tokens = set(hit.get("tokens") or ())
            all_hit_tokens.update(hit_tokens)

            id_matched = len(hit_id) >= 4 and not hit_id.startswith(("recall:", "route_advice:")) and hit_id.lower() in answer_lower
            overlap = hit_tokens & answer_tokens
            if len(hit_tokens) == 1:
                token_matched = len(overlap) == 1
            elif len(hit_tokens) >= 2:
                token_matched = len(overlap) >= 2 or (len(overlap) / len(hit_tokens)) >= 0.30
            else:
                token_matched = False

            if id_matched or token_matched:
                matched_memory_ids.append(hit_id)

        token_overlap_ratio = (
            round(len(all_hit_tokens & answer_tokens) / len(all_hit_tokens), 6)
            if all_hit_tokens
            else 0.0
        )
        followed_route_advice = _evaluate_advice_followed(
            recommended_role=eff_recommended_role,
            routed_role=routed_role,
            role_history=role_history,
        )
        eff_tool_calls = _resolve_tool_calls_count(repl, tool_calls_count)
        eff_role = role if role is not None else (getattr(repl, "role", None) if repl is not None else None)
        eff_task_id = task_id if task_id is not None else (getattr(repl, "task_id", None) if repl is not None else None)

        rec: dict[str, Any] = {
            "ts": time.time(),
            "schema": RECALL_TELEMETRY_SCHEMA,
            "record_type": "answer_attribution",
            "task_id": eff_task_id,
            "turn": turn,
            "role": eff_role,
            "used_recall_hits": bool(matched_memory_ids),
            "matched_memory_ids": matched_memory_ids,
            "token_overlap_ratio": token_overlap_ratio,
            "recommended_role": eff_recommended_role,
            "routed_role": routed_role,
            "followed_route_advice": followed_route_advice,
            "tool_calls_count": eff_tool_calls,
            "evaluated_hit_count": len(eval_hits),
        }

        _write_jsonl_or_log(rec, log_tag="recall_attribution", path=path)

        if has_state:
            state.last_attribution = rec
            if clear_pending:
                state.clear_pending()

        return rec
    except Exception:  # telemetry must never disrupt turn completion
        logger.debug("recall answer attribution failed", exc_info=True)
        return None


def _infer_routed_role(
    *,
    role: str,
    artifacts: Mapping[str, Any] | None,
) -> str:
    if isinstance(artifacts, Mapping):
        if artifacts.get("_escalation_requested") and artifacts.get("_escalation_target"):
            return str(artifacts["_escalation_target"])
        delegations = artifacts.get("_delegations")
        if isinstance(delegations, list) and delegations:
            last = delegations[-1]
            if isinstance(last, Mapping) and last.get("to_role"):
                return str(last["to_role"])
    return str(role)


def maybe_emit_turn_recall_attribution(
    *,
    repl: Any | None,
    answer_text: str,
    role: str,
    artifacts: Mapping[str, Any] | None = None,
    is_final: bool = False,
    task_id: str | None = None,
    turn: int | None = None,
    role_history: Sequence[str] | None = None,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """End-of-turn hook in ``_execute_turn`` for M-20 answer-side attribution."""
    if not recall_telemetry_enabled() or not has_pending_recall_telemetry(repl):
        return None
    escalation_requested = bool(
        isinstance(artifacts, Mapping) and artifacts.get("_escalation_requested")
    )
    if not is_final and not escalation_requested:
        return None
    routed_role = _infer_routed_role(role=role, artifacts=artifacts)
    return record_recall_answer_attribution(
        answer_text,
        routed_role=routed_role,
        repl=repl,
        role_history=role_history,
        role=role,
        task_id=task_id,
        turn=turn,
        path=path,
        clear_pending=True,
    )


def maybe_flush_recall_attribution(
    *,
    repl: Any | None,
    answer_text: str,
    routed_role: str | None = None,
    role_history: Sequence[str] | None = None,
    role: str | None = None,
    task_id: str | None = None,
    turn: int | None = None,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Task-completion fallback flush if pending calls remained unattributed (e.g., max-turns)."""
    if not recall_telemetry_enabled() or not has_pending_recall_telemetry(repl):
        return None
    return record_recall_answer_attribution(
        answer_text,
        routed_role=routed_role,
        repl=repl,
        role_history=role_history,
        role=role,
        task_id=task_id,
        turn=turn,
        path=path,
        clear_pending=True,
    )


def _decide_m20_action(
    *,
    call_count: int,
    hit_rate: float,
    answer_use_rate: float,
    advice_follow_rate: float | None,
) -> tuple[str, str]:
    if call_count <= 0:
        return "remove", "Zero recall()/route_advice() calls observed in telemetry log."

    effective_use = (answer_use_rate >= 0.25) or (
        advice_follow_rate is not None and advice_follow_rate >= 0.50
    )
    if hit_rate >= 0.25 and effective_use:
        return (
            "keep",
            "Tools return hits (>=25%) and answers/routing visibly utilize them.",
        )
    if hit_rate >= 0.25 and not effective_use:
        return (
            "re-prompt",
            "Tools return hits (>=25%) but answers/routing rarely use them; tighten REPL prompting.",
        )
    if effective_use:
        return (
            "re-prompt",
            "Hit rate is low (<25%) despite downstream use; tighten retrieval/query guidance.",
        )
    return (
        "remove",
        "Low hit rate (<25%) and low answer/advice utilization; prune REPL tool surface.",
    )


def summarize_recall_telemetry(path: str | Path) -> dict[str, Any]:
    """Read-only M-20 JSONL aggregator producing the keep/re-prompt/remove decision table."""
    target = Path(path)
    records: list[dict[str, Any]] = []
    malformed_lines = 0
    if target.is_file():
        with target.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    malformed_lines += 1
                    continue
                if isinstance(obj, dict):
                    records.append(obj)

    call_records = [
        r
        for r in records
        if r.get("record_type") == "call"
        or ("record_type" not in r and r.get("tool") in ("recall", "route_advice"))
    ]
    attribution_records = [
        r for r in records if r.get("record_type") == "answer_attribution"
    ]

    call_count = len(call_records)
    recall_calls = [r for r in call_records if r.get("tool") == "recall"]
    route_advice_calls = [r for r in call_records if r.get("tool") == "route_advice"]

    calls_with_hits = sum(
        1 for r in call_records if isinstance(r.get("hits"), (int, float)) and r["hits"] > 0
    )
    hit_rate = round(calls_with_hits / call_count, 6) if call_count > 0 else 0.0

    attribution_count = len(attribution_records)
    used_count = sum(1 for r in attribution_records if r.get("used_recall_hits") is True)
    answer_use_rate = (
        round(used_count / attribution_count, 6) if attribution_count > 0 else 0.0
    )

    advice_eval = [
        r for r in attribution_records if r.get("followed_route_advice") is not None
    ]
    advice_followed = sum(1 for r in advice_eval if r.get("followed_route_advice") is True)
    advice_follow_rate = (
        round(advice_followed / len(advice_eval), 6) if advice_eval else None
    )

    overlap_vals = [
        float(r["token_overlap_ratio"])
        for r in attribution_records
        if isinstance(r.get("token_overlap_ratio"), (int, float))
    ]
    mean_overlap = round(sum(overlap_vals) / len(overlap_vals), 6) if overlap_vals else 0.0

    decision, reason = _decide_m20_action(
        call_count=call_count,
        hit_rate=hit_rate,
        answer_use_rate=answer_use_rate,
        advice_follow_rate=advice_follow_rate,
    )

    per_tool = {}
    for tool_name, subset in (("recall", recall_calls), ("route_advice", route_advice_calls)):
        n = len(subset)
        nonempty = sum(
            1 for r in subset if isinstance(r.get("hits"), (int, float)) and r["hits"] > 0
        )
        per_tool[tool_name] = {
            "call_count": n,
            "hits_nonempty_count": nonempty,
            "hit_rate": round(nonempty / n, 6) if n > 0 else 0.0,
        }

    decision_table = [
        {
            "action": "keep",
            "rule": "call_count > 0 and hit_rate >= 0.25 and (answer_use_rate >= 0.25 or advice_follow_rate >= 0.50)",
            "selected": decision == "keep",
        },
        {
            "action": "re-prompt",
            "rule": "call_count > 0 and ((hit_rate >= 0.25 and low use) or (hit_rate < 0.25 and effective use))",
            "selected": decision == "re-prompt",
        },
        {
            "action": "remove",
            "rule": "call_count == 0 or (hit_rate < 0.25 and answer_use_rate < 0.25 and advice_follow_rate < 0.50)",
            "selected": decision == "remove",
        },
    ]

    return {
        "schema": RECALL_TELEMETRY_SCHEMA,
        "path": str(target),
        "exists": target.is_file(),
        "malformed_lines": malformed_lines,
        "call_count": call_count,
        "recall_call_count": len(recall_calls),
        "route_advice_call_count": len(route_advice_calls),
        "calls_with_hits": calls_with_hits,
        "hit_rate": hit_rate,
        "attribution_count": attribution_count,
        "used_recall_hits_count": used_count,
        "answer_use_rate": answer_use_rate,
        "advice_evaluated_count": len(advice_eval),
        "advice_followed_count": advice_followed,
        "advice_follow_rate": advice_follow_rate,
        "mean_token_overlap_ratio": mean_overlap,
        "per_tool": per_tool,
        "decision": decision,
        "decision_reason": reason,
        "decision_table": decision_table,
    }


def format_recall_summary_table(summary: Mapping[str, Any]) -> str:
    """Format an M-20 summary dict as a compact human-readable decision table."""
    advice_rate = (
        f"{summary['advice_follow_rate']:.3f}"
        if summary.get("advice_follow_rate") is not None
        else "n/a"
    )
    lines = [
        "M-20 Recall/Route-Advice Telemetry Decision Summary",
        f"  path:               {summary.get('path')}",
        f"  call_count:         {summary.get('call_count', 0)}",
        f"  hit_rate:           {summary.get('hit_rate', 0.0):.3f}",
        f"  answer_use_rate:    {summary.get('answer_use_rate', 0.0):.3f}",
        f"  advice_follow_rate: {advice_rate}",
        f"  decision:           {summary.get('decision')} ({summary.get('decision_reason')})",
        "",
        "Decision Table:",
    ]
    for row in summary.get("decision_table", []):
        marker = "*" if row.get("selected") else " "
        lines.append(f"  [{marker}] {row['action']:<10} | {row['rule']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only M-20 recall()/route_advice() telemetry summarizer."
    )
    parser.add_argument("path", type=Path, help="Path to recall telemetry JSONL file.")
    parser.add_argument(
        "--format",
        choices=("json", "table"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)
    summary = summarize_recall_telemetry(args.path)
    if args.format == "table":
        print(format_recall_summary_table(summary))
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
