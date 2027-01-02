"""Typed tool-call leak/failure detection, deterministic salvage, and offline effort replay.

Failure kinds (``LeakKind``): XML/function calls leaked into visible text, calls buried in
``<think>`` with no visible output, and a silent stop on a tool-required turn. Clean parses
are salvaged with zero extra roundtrips; everything else is retryable (bounded). Default OFF
(``ORCHESTRATOR_TOOL_LEAK_SALVAGE``) so existing behaviour is unchanged.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

ENV_ENABLE = "ORCHESTRATOR_TOOL_LEAK_SALVAGE"
ENV_MAX_RETRIES = "ORCHESTRATOR_TOOL_LEAK_MAX_RETRIES"
MAX_RETRIES_CAP = 3

CORRECTION = (
    "Your previous reply did not contain a valid structured tool call. Reply again using only the "
    "tool-call mechanism with complete, valid JSON arguments; do not put tool calls in text or reasoning."
)

LEAKED_XML = "leaked_xml_tool_call"
THINK_BURIED = "tool_call_in_think"
SILENT_STOP = "silent_stop_tool_required"

_FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_HERMES_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_MARKUP_RE = re.compile(r"<function=|<tool_call>|</?parameter")


def enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "").strip().lower() in {"1", "true", "yes", "on"}


def max_retries() -> int:
    try:
        return max(0, min(MAX_RETRIES_CAP, int(os.environ.get(ENV_MAX_RETRIES, "1"))))
    except ValueError:
        return 1


@dataclass
class LeakFailure:
    kind: str
    salvage: list[dict[str, Any]] | None = None  # clean OpenAI-shape calls, else retry
    cleaned_text: str = ""
    detail: str = ""

    @property
    def salvageable(self) -> bool:
        return bool(self.salvage)


_COUNTERS: Counter[str] = Counter()
_LOCK = threading.Lock()


def record(kind: str, outcome: str) -> None:
    """outcome: detected | salvaged | retried_ok | exhausted."""
    with _LOCK:
        _COUNTERS[f"{kind}.{outcome}"] += 1


def counters() -> dict[str, int]:
    with _LOCK:
        return dict(_COUNTERS)


def reset_counters() -> None:
    with _LOCK:
        _COUNTERS.clear()


def tool_required(chat_payload: dict[str, Any] | None) -> bool:
    """True for tool_choice='required' or a forced {function: ...} choice, with tools present."""
    if not isinstance(chat_payload, dict) or not chat_payload.get("tools"):
        return False
    choice = chat_payload.get("tool_choice")
    return choice == "required" or (isinstance(choice, dict) and bool(choice.get("function")))


def _mk_call(idx: int, name: str, args: Any) -> dict[str, Any]:
    return {
        "id": f"salvaged_{idx}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _coerce(value: str) -> Any:
    try:
        return json.loads(value)
    except ValueError:
        return value


def extract_calls(text: str, allowed: set[str] | None = None) -> tuple[list[dict[str, Any]], bool]:
    """(clean calls, malformed). ``malformed`` is True if markup was present but any call failed
    validation (unknown tool, bad JSON, unterminated), in which case salvage must not be used."""
    calls: list[dict[str, Any]] = []
    bad = False
    for name, body in _FUNC_RE.findall(text):
        if allowed is not None and name not in allowed:
            bad = True
            continue
        calls.append(_mk_call(len(calls), name, {k: _coerce(v) for k, v in _PARAM_RE.findall(body)}))
    for block in _HERMES_RE.findall(text):
        try:
            obj = json.loads(block)
            name, args = obj["name"], obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(name, str) or not isinstance(args, dict) or (allowed is not None and name not in allowed):
                raise ValueError
            calls.append(_mk_call(len(calls), name, args))
        except (ValueError, KeyError, TypeError):
            bad = True
    opened = text.count("<function=") + text.count("<tool_call>")
    closed = text.count("</function>") + text.count("</tool_call>")
    if opened != closed or (opened and not calls):
        bad = True
    return calls, bad


def _strip_markup(text: str) -> str:
    text = _FUNC_RE.sub("", text)
    return _HERMES_RE.sub("", text).strip()


def classify(
    text: str | None,
    tool_calls: list[dict[str, Any]] | None,
    *,
    reasoning: str | None = None,
    finish_reason: str | None = "stop",
    is_tool_required: bool = False,
    allowed_tools: set[str] | None = None,
) -> LeakFailure | None:
    """Typed classifier; None when the turn is fine (calls parsed, or prose is legitimate)."""
    if tool_calls:
        return None
    text = text or ""
    think_blocks = _THINK_RE.findall(text)
    visible = _THINK_RE.sub("", text).strip()
    reasoning_text = "\n".join([reasoning or "", *think_blocks])

    if _MARKUP_RE.search(visible):
        calls, bad = extract_calls(visible, allowed_tools)
        return LeakFailure(LEAKED_XML, None if bad else calls or None, _strip_markup(visible),
                           "malformed" if bad else "clean")
    if _MARKUP_RE.search(reasoning_text) and not visible:
        calls, bad = extract_calls(reasoning_text, allowed_tools)
        return LeakFailure(THINK_BURIED, None if bad else calls or None, "",
                           "malformed" if bad else "clean")
    if is_tool_required and finish_reason in (None, "stop") and (not visible or not _MARKUP_RE.search(visible)):
        return LeakFailure(SILENT_STOP, None, visible, "empty" if not visible else "prose_only")
    return None


def apply_salvage(result: Any, failure: LeakFailure) -> Any:
    """Return a copy of an InferenceResult carrying the salvaged calls (zero extra roundtrip)."""
    import dataclasses

    return dataclasses.replace(result, tool_calls=list(failure.salvage or []), output=failure.cleaned_text)


def classify_result(result: Any, request: Any) -> LeakFailure | None:
    """Classify a successful llama_server InferenceResult against its request payload."""
    if result is None or not getattr(result, "success", False):
        return None
    payload = getattr(request, "chat_payload", None)
    payload = payload if isinstance(payload, dict) else None
    allowed = {
        (t.get("function") or {}).get("name") for t in (payload or {}).get("tools") or [] if isinstance(t, dict)
    } - {None}
    return classify(
        getattr(result, "output", ""),
        getattr(result, "tool_calls", None),
        reasoning=getattr(result, "reasoning_content", None),
        finish_reason=getattr(result, "completion_reason", None) or "stop",
        is_tool_required=tool_required(payload),
        allowed_tools=allowed or None,
    )


# ---- offline trace replay (high vs medium/low) ----------------------------------------------


@dataclass
class TraceTurn:
    expected_tool: str
    expected_args: dict[str, Any]
    by_effort: dict[str, dict[str, Any]]  # effort -> {thinking_tokens, tool, args, stopharm?}
    routine: bool = True
    first_turn: bool = False
    architect: bool = False


@dataclass
class EffortReplay:
    effort: str
    turns: int = 0
    thinking_tokens: int = 0
    correct: int = 0
    stopharm_pairs: list[tuple[int, float, float]] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct / self.turns if self.turns else 0.0


def replay_traces(
    traces: list[TraceTurn], efforts: tuple[str, ...] = ("high", "medium", "low"), *, policy: bool = False
) -> dict[str, Any]:
    """Compare per-effort thinking tokens and tool accuracy. With ``policy`` True, routine non-first,
    non-architect turns use the candidate effort while the rest stay on 'high' (the routing policy).
    Missing effort data for a turn counts as a miss (interrupted episodes stay in the denominator)."""
    out: dict[str, EffortReplay] = {e: EffortReplay(e) for e in efforts}
    for i, t in enumerate(traces):
        base = t.by_effort.get("high", {})
        for e, rep in out.items():
            use = e if (not policy or (t.routine and not t.first_turn and not t.architect)) else "high"
            rec = t.by_effort.get(use, {})
            rep.turns += 1
            rep.thinking_tokens += int(rec.get("thinking_tokens", 0))
            if rec.get("tool") == t.expected_tool and rec.get("args") == t.expected_args:
                rep.correct += 1
            if "stopharm" in rec or "stopharm" in base:
                rep.stopharm_pairs.append((i, float(base.get("stopharm", 0.0)), float(rec.get("stopharm", 0.0))))
    hi = out.get("high")
    summary: dict[str, Any] = {}
    for e, rep in out.items():
        summary[e] = {
            "turns": rep.turns,
            "thinking_tokens": rep.thinking_tokens,
            "accuracy": rep.accuracy,
            "token_savings_vs_high": (1 - rep.thinking_tokens / hi.thinking_tokens)
            if hi and hi.thinking_tokens else 0.0,
            "accuracy_delta_vs_high": rep.accuracy - hi.accuracy if hi else 0.0,
            "stopharm_pairs": rep.stopharm_pairs,
        }
    return summary
