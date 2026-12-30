"""Typed ``delegate_compute`` architect tool (default-OFF, ARCHITECT_TYPED_DELEGATE_COMPUTE).

Lets the architect hand a bounded deterministic check to a fast specialist
instead of grinding it on the CPU locally.  Three wire forms are parsed:

(a) ``<delegate_compute>{json}</delegate_compute>``
(b) ``<tool_call>{"name": "delegate_compute", "arguments": {...}}</tool_call>``
(c) ``<tool_call><function=delegate_compute><parameter=k>v</parameter>...</function></tool_call>``
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

VALID_TARGETS: tuple[str, ...] = ("worker_fast", "frontdoor", "coder_escalation", "worker_general")
VALID_KINDS: tuple[str, ...] = ("sympy_verify", "numeric_check", "code_exec", "web_lookup")
MAX_SPEC_CHARS = 1200
MAX_CHECK_CHARS = 400
MAX_COMPUTE_HOPS = 2

_DEFAULT_TARGET_BY_KIND = {
    "sympy_verify": "worker_fast",
    "numeric_check": "worker_fast",
    "web_lookup": "frontdoor",
    "code_exec": "coder_escalation",
}
_KIND_TOOLS = {
    "sympy_verify": "Use sympy (simplify/diff/integrate/solve/subs) to verify symbolically.",
    "numeric_check": "Use numpy/scipy to evaluate numerically; report value and tolerance.",
    "code_exec": "Write and run the minimal Python (numpy/scipy/sympy) needed; print the result.",
    "web_lookup": "Use web_search to look up the fact; cite the source in one line.",
}


@dataclass(frozen=True)
class DelegateComputeCall:
    target: str
    kind: str
    spec: str
    check: str = ""
    expected_format: str = ""


def _coerce(args: object) -> DelegateComputeCall | None:
    if not isinstance(args, dict):
        return None
    spec = str(args.get("spec") or "").strip()
    if not spec or len(spec) > MAX_SPEC_CHARS:
        return None
    check = str(args.get("check") or "").strip()
    if len(check) > MAX_CHECK_CHARS:
        return None
    kind = str(args.get("kind") or "").strip().lower()
    if kind not in VALID_KINDS:
        return None
    target = str(args.get("target") or "").strip().lower()
    if target not in VALID_TARGETS:
        target = _DEFAULT_TARGET_BY_KIND[kind]
    return DelegateComputeCall(
        target=target,
        kind=kind,
        spec=spec,
        check=check,
        expected_format=str(args.get("expected_format") or "").strip()[:120],
    )


def _loads(raw: str) -> object:
    try:
        return json.loads(raw.strip())
    except (ValueError, TypeError):
        return None


def parse_delegate_compute(response: str) -> DelegateComputeCall | None:
    """Parse the LAST valid delegate_compute call in ``response`` (outside <think>)."""
    if not response:
        return None
    text = re.split(r"</think>", response, flags=re.I)[-1]
    text = re.split(r"<think>", text, maxsplit=1, flags=re.I)[0]
    found: list[tuple[int, DelegateComputeCall]] = []

    for m in re.finditer(r"<delegate_compute>(.*?)</delegate_compute>", text, re.S | re.I):
        call = _coerce(_loads(m.group(1)))
        if call:
            found.append((m.start(), call))

    for m in re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.S | re.I):
        body = m.group(1).strip()
        if body.startswith("{"):
            obj = _loads(body)
            if isinstance(obj, dict) and obj.get("name") == "delegate_compute":
                args = obj.get("arguments", obj.get("parameters"))
                if isinstance(args, str):
                    args = _loads(args)
                call = _coerce(args)
                if call:
                    found.append((m.start(), call))
            continue
        fm = re.search(r"<function=delegate_compute>(.*?)</function>", body, re.S | re.I)
        if fm:
            params = {
                p.group(1).strip().lower(): p.group(2).strip()
                for p in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", fm.group(1), re.S)
            }
            call = _coerce(params)
            if call:
                found.append((m.start(), call))

    return max(found, key=lambda t: t[0])[1] if found else None


def format_delegate_compute_tool_spec() -> str:
    """Compact (~90 token) tool contract for the architect prompt."""
    return (
        "Do NOT grind long algebra/SymPy/numeric checks locally on CPU. Emit ONE call and wait:\n"
        '<delegate_compute>{"target":"worker_fast|frontdoor|coder_escalation",'
        '"kind":"sympy_verify|numeric_check|code_exec|web_lookup",'
        '"spec":"<=1200ch","check":"<=400ch"}</delegate_compute>\n'
        "worker_fast: fast arithmetic/SymPy simplify/diff/unit check. "
        "frontdoor: medium SciPy/multi-step or web_lookup. "
        "coder_escalation: full code/coupled ODE/algorithmic check."
    )


def build_compute_specialist_brief(call: DelegateComputeCall, *, task_id: str = "") -> str:
    """Deterministic specialist brief; prefixed with a typed Obs2Act record when available."""
    lines = [
        f"COMPUTE[{call.kind}] — execute, do not speculate.",
        _KIND_TOOLS[call.kind],
        f"SPEC: {call.spec}",
    ]
    if call.check:
        lines.append(f"CHECK: {call.check}")
    lines.append(
        f"REPLY: {call.expected_format or 'one line: RESULT=<value>; VERIFIED=yes|no'}"
        " (no prose, no re-derivation)."
    )
    brief = "\n".join(lines)
    try:
        from src.routing.delegation_handoff_fidelity import Obs2ActRecord

        rec = Obs2ActRecord(
            goal=call.spec,
            key_observations=(f"kind={call.kind}", f"task={task_id}") if task_id else (f"kind={call.kind}",),
            decision=f"delegate to {call.target}",
            actions=(_KIND_TOOLS[call.kind],),
            verification_outcome=call.check,
        )
        return f"{rec.render()}\n---\n{brief}"
    except Exception:
        return brief


def compute_decision(call: DelegateComputeCall, *, task_id: str = "") -> dict:
    """Architect decision dict for a typed compute call."""
    return {
        "mode": "investigate",
        "answer": "",
        "brief": build_compute_specialist_brief(call, task_id=task_id),
        "delegate_to": call.target,
        "delegate_mode": "react",
        "compute_kind": call.kind,
    }
