"""Context-edit API seam: surgical edits on OpenAI-style histories with KV reuse accounting.

Pure functions, no I/O, no global state. Input messages are never mutated.
All op indices refer to the ORIGINAL message list; spans are half-open [start, end).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

REPLACE_TOOL_OUTPUT = "replace_tool_output"
DROP_SPAN = "drop_span"
FOLD_SPAN = "fold_span"
VALID_KINDS = frozenset({REPLACE_TOOL_OUTPUT, DROP_SPAN, FOLD_SPAN})


class ContextEditError(ValueError):
    """Invalid edit op (bad kind, out-of-bounds, overlap, wrong role)."""


@dataclass(frozen=True)
class ContextEditOp:
    kind: str
    start: int
    end: int | None = None  # exclusive; defaults to start+1
    content: str = ""  # replacement text (replace_tool_output) or fold summary
    fold_role: str = "assistant"

    @property
    def stop(self) -> int:
        return self.start + 1 if self.end is None else self.end

    @staticmethod
    def replace_tool_output(index: int, content: str) -> ContextEditOp:
        return ContextEditOp(REPLACE_TOOL_OUTPUT, index, index + 1, content)

    @staticmethod
    def drop_span(start: int, end: int) -> ContextEditOp:
        return ContextEditOp(DROP_SPAN, start, end)

    @staticmethod
    def fold_span(start: int, end: int, summary: str, role: str = "assistant") -> ContextEditOp:
        return ContextEditOp(FOLD_SPAN, start, end, summary, role)


@dataclass(frozen=True)
class ContextEditPlan:
    ops: tuple[ContextEditOp, ...]  # validated, sorted by start, non-overlapping
    total_messages: int
    invalidated_from_index: int  # == total_messages when nothing changes


@dataclass(frozen=True)
class ContextEditResult:
    edited_messages: list[dict[str, Any]]
    preserved_prefix_messages: int
    preserved_prefix_chars: int
    invalidated_from_index: int
    suffix_reusable_messages: int
    estimated_saved_chars: int
    plan: ContextEditPlan = field(repr=False, default=None)  # type: ignore[assignment]


def _chars(msg: dict[str, Any]) -> int:
    c = msg.get("content")
    if c is None:
        return 0
    if isinstance(c, str):
        return len(c)
    return len(json.dumps(c, sort_keys=True, ensure_ascii=False))


def _is_noop(op: ContextEditOp, messages: list[dict[str, Any]]) -> bool:
    if op.kind == REPLACE_TOOL_OUTPUT:
        return messages[op.start].get("content") == op.content
    return op.stop == op.start  # empty span


def plan_context_edits(messages: list[dict[str, Any]], ops: list[ContextEditOp]) -> ContextEditPlan:
    n = len(messages)
    for op in ops:
        if op.kind not in VALID_KINDS:
            raise ContextEditError(f"unknown op kind: {op.kind!r}")
        if not (0 <= op.start <= op.stop <= n):
            raise ContextEditError(f"span [{op.start},{op.stop}) out of bounds for {n} messages")
        if op.kind == REPLACE_TOOL_OUTPUT:
            if op.stop - op.start != 1 or op.start >= n:
                raise ContextEditError("replace_tool_output targets exactly one message")
            if messages[op.start].get("role") != "tool":
                raise ContextEditError(f"message {op.start} is not a tool output")
        elif op.kind == FOLD_SPAN and op.stop == op.start:
            raise ContextEditError("fold_span requires a non-empty span")
    ordered = tuple(sorted(ops, key=lambda o: (o.start, o.stop)))
    prev_stop = 0
    for op in ordered:
        if op.start < prev_stop:
            raise ContextEditError(f"overlapping edit at index {op.start}")
        prev_stop = max(prev_stop, op.stop)
    changing = [op.start for op in ordered if not _is_noop(op, messages)]
    return ContextEditPlan(ordered, n, min(changing) if changing else n)


def apply_context_edits(messages: list[dict[str, Any]], ops: list[ContextEditOp]) -> ContextEditResult:
    plan = plan_context_edits(messages, ops)
    out: list[dict[str, Any]] = []
    cursor = 0
    saved = 0
    last_changed_stop = 0
    for op in plan.ops:
        if _is_noop(op, messages):
            continue
        out.extend(copy.deepcopy(messages[cursor : op.start]))
        old = sum(_chars(m) for m in messages[op.start : op.stop])
        if op.kind == REPLACE_TOOL_OUTPUT:
            new_msg = copy.deepcopy(messages[op.start])
            new_msg["content"] = op.content
            out.append(new_msg)
            new = len(op.content)
        elif op.kind == FOLD_SPAN:
            out.append({"role": op.fold_role, "content": op.content})
            new = len(op.content)
        else:
            new = 0
        saved += old - new
        cursor = op.stop
        last_changed_stop = op.stop
    out.extend(copy.deepcopy(messages[cursor:]))
    idx = plan.invalidated_from_index
    return ContextEditResult(
        edited_messages=out,
        preserved_prefix_messages=idx,
        preserved_prefix_chars=sum(_chars(m) for m in messages[:idx]),
        invalidated_from_index=idx,
        suffix_reusable_messages=(len(messages) - last_changed_stop) if idx < len(messages) else 0,
        estimated_saved_chars=max(0, saved),
        plan=plan,
    )
