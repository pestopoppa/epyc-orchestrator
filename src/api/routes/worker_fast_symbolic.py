"""Opt-in deterministic SymPy/Python-math tool loop for worker_fast (:8102).

Gated by ``features().worker_fast_deterministic_tools`` or the
``worker_fast_symbolic_tools`` alias (both default off). Every failure
mode (tool error, unknown tool, bad JSON, timeout, empty result, transport
error, failed verification) returns ``None`` so the caller falls back cleanly to
the standard frontdoor path.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any

from src.api.routes.worker_fast_tier0 import verify_dm_fast_worker_draft
from src.tools.worker_fast_tools import (
    DeterministicToolRegistry,
    build_default_worker_fast_registry,
    build_deterministic_tool_prompt_hint,
    select_packs_for_prompt,
)

log = logging.getLogger(__name__)

_MAX_CALLS_PER_TURN = 4
_MAX_PROMPT_CHARS = 4000

_MATH_CUES = re.compile(
    r"\b(solve|equation|calculate|compute|evaluate|simplify|expand|factor(?:ize|ise)?|derivative|"
    r"differentiate|integral|integrate|limit|gcd|lcm|greatest common|least common|prime|remainder|"
    r"modulo|mod|binomial|permutation|combination|how many ways|probability|expected value|"
    r"divisible|divisors?|sum of|product of|polynomial|roots? of|quadratic|fraction|percent(?:age)?)\b",
    re.IGNORECASE,
)
_CODE_CUES = re.compile(r"```|\bdef \w+\(|\bclass \w+|\bimport \w+|\btraceback\b", re.IGNORECASE)
_SYSTEM = (
    "You have exact deterministic tools. ALWAYS call a provided tool first to compute exact "
    "arithmetic, algebra, calculus, number theory, text/regex counts, calendar/timezone math, "
    "or JSON queries instead of calculating or counting by hand. Never include commas inside "
    "numbers in math expressions. After receiving the tool output, state the final answer concisely."
)


def is_symbolic_math_eligible(prompt: str, context: str = "") -> bool:
    """Narrow trigger: a math cue word plus at least one digit or a variable-like token."""
    if not isinstance(prompt, str) or not prompt.strip():
        return False
    if len(prompt) + len(context or "") > _MAX_PROMPT_CHARS:
        return False
    text = f"{context or ''}\n{prompt}"
    if _CODE_CUES.search(text):
        return False
    if not _MATH_CUES.search(prompt):
        return False
    return bool(re.search(r"\d", prompt))


def _tool_call_fields(tc: dict[str, Any]) -> tuple[str, str, Any]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = fn.get("name")
    args = fn.get("arguments", {})
    if not isinstance(name, str) or not name:
        raise ValueError("tool_call_missing_name")
    return str(tc.get("id") or f"call_{name}"), name, args


def run_role_deterministic_tools(
    request,
    primitives,
    routing_strategy,
    *,
    role: str,
    max_tokens: int,
    packs: Sequence[str] | None = None,
    registry: DeterministicToolRegistry | None = None,
    max_tool_turns: int = 2,
) -> dict[str, Any] | None:
    """Run the bounded (<=2 turn) tool loop for any role. Dict or None (fail open).

    ``packs`` restricts the selected packs (e.g. ``("symbolic",)`` for the alias flag).
    """
    call = getattr(primitives, "chat_completion_call", None)
    if not callable(call):
        return None
    try:
        context = request.context or ""
        selected = select_packs_for_prompt(request.prompt, context)
        if packs is not None:
            selected = tuple(p for p in selected if p in packs)
        if not selected:
            return None
        urls = getattr(primitives, "server_urls", None)
        if isinstance(urls, dict) and urls and role not in urls:
            return None
        registry = registry or build_default_worker_fast_registry(include_symbolic=True)
        schemas = registry.openai_schemas(selected)
        if not schemas:
            return None
        hint = build_deterministic_tool_prompt_hint(
            request.prompt, context, packs=selected, registry=registry
        )
        user = f"{context}\n\n{request.prompt}" if context else request.prompt
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM + "\n" + hint},
            {"role": "user", "content": user},
        ]
        tool_turns = 0
        calls_used = 0
        while True:
            resp = call(
                messages,
                role=role,
                tools=schemas,
                n_tokens=min(max_tokens, 1024),
                temperature=0.0,
            )
            if not isinstance(resp, dict):
                return None
            tool_calls = [tc for tc in (resp.get("tool_calls") or []) if isinstance(tc, dict)]
            if tool_calls:
                if tool_turns >= max_tool_turns or len(tool_calls) > _MAX_CALLS_PER_TURN:
                    return None
                tool_turns += 1
                parsed = []
                for tc in tool_calls:
                    cid, name, args = _tool_call_fields(tc)
                    if isinstance(args, str):
                        args = json.loads(args)  # JSON parse error -> fail closed
                    parsed.append((cid, name, args))
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.get("content") or "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)},
                            }
                            for cid, name, args in parsed
                        ],
                    }
                )
                for cid, name, args in parsed:
                    if name not in {sp["function"]["name"] for sp in schemas}:
                        return None
                    out = registry.dispatch(name, args)
                    calls_used += 1
                    if not out.get("ok") or out.get("result") in (None, "", [], {}):
                        return None
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": name,
                            "content": json.dumps(out["result"], default=str),
                        }
                    )
                continue
            answer = resp.get("content")
            if not isinstance(answer, str) or not answer.strip() or calls_used == 0:
                return None
            meta: dict[str, Any] = {}
            read_meta = getattr(primitives, "get_last_inference_meta", None)
            if callable(read_meta):
                got = read_meta()
                if isinstance(got, dict):
                    meta = dict(got)
            finish = resp.get("finish_reason")
            if finish and not meta.get("completion_reason"):
                meta["completion_reason"] = finish
            accepted, reason = verify_dm_fast_worker_draft(request.prompt, context, answer, meta)
            if not accepted:
                log.debug("worker_fast symbolic draft rejected: %s", reason)
                return None
            return {
                "answer": answer,
                "role": role,
                "routing_strategy": f"{routing_strategy}:"
                + ("dm_fast_worker_symbolic_tools" if role == "worker_fast" else f"{role}_deterministic_tools"),
                "tool_calls_used": calls_used,
            }
    except Exception:
        log.debug("deterministic tool loop failed open", exc_info=True)
        return None


def run_worker_fast_symbolic(
    request,
    primitives,
    routing_strategy,
    *,
    max_tokens: int = 1024,
    max_tool_turns: int = 2,
    packs: tuple[str, ...] | None = None,
) -> dict | None:
    """worker_fast entry point; delegates to the shared role-agnostic loop."""
    return run_role_deterministic_tools(
        request,
        primitives,
        routing_strategy,
        role="worker_fast",
        max_tokens=max_tokens,
        packs=packs,
        max_tool_turns=max_tool_turns,
    )


run_worker_fast_deterministic_tools = run_worker_fast_symbolic


def is_deterministic_tools_eligible(prompt: str, context: str = "", packs: tuple[str, ...] | None = None) -> bool:
    """True when the prompt/context is small enough and selects at least one allowed pack."""
    if not isinstance(prompt, str) or not prompt.strip():
        return False
    if len(prompt) + len(context or "") > _MAX_PROMPT_CHARS:
        return False
    if _CODE_CUES.search(f"{context or ''}\n{prompt}"):
        return False
    selected = select_packs_for_prompt(prompt, context or "")
    if packs is not None:
        selected = tuple(p for p in selected if p in packs)
    return bool(selected)
