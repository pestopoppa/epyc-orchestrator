"""Architect delegation for chat endpoints.

Extracted from chat.py during Phase 1 decomposition.
Contains: architect decision parsing (TOON/JSON/text),
multi-loop delegation pipeline where architect formulates
investigation briefs and specialists execute via ReAct or REPL.
"""

# ruff: noqa: F401

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import re

from src.backends.repl_thinking_budget import (
    DS41F_ROLES,
    current_thinking_controls,
    thinking_controls_scope,
)
from contextlib import nullcontext
from src.graph.answer_resolution import repl_early_stop_predicate as _repl_early_stop
import time
from dataclasses import dataclass, field
from typing import Any, NamedTuple, TYPE_CHECKING

import hashlib as _hashlib
import threading


from src.constants import (
    DELEGATION_BRIEF_KEY_LEN,
    DELEGATION_MAX_SAME_TARGET,
    DELEGATION_MAX_TOTAL_TOKENS,
)
from src.delegation_reports import store_report
from src.env_parsing import env_int as _env_int
from src.exceptions import InferenceError
from src.prompt_builders.code_utils import is_raw_tool_call_leak
from src.prompt_builders.untrusted_data import (
    append_untrusted_data_field,
    delegation_untrusted_data_field,
)
from src.security.control_tokens import neutralise_control_tokens
from src.repl_environment import REPLEnvironment
from src.repl_environment.child_lane import closes_lanes

# Phase-1/2/3 extractions (2026-05-22 Task C). chat_delegation.py keeps the
# loop functions in place (Phase 4 deferred to keep test patches working at
# src.api.routes.chat_delegation.{_run_architect_decision,_run_specialist_loop,
# REPLEnvironment}). The extracted helpers below are re-exported so any future
# patches against e.g. chat_delegation._parse_architect_decision keep working.
from .chat_delegation_config import (
    PHASE_A_BUDGET_FRACTION,
    PHASE_A_CPU_MIN_SECONDS,
    DelegationConfig,
    _architect_thinking_controls,
    _live_architect_queue_depth,
    synthesis_queue_offload_depth,
    _delegation_config,
    _delegation_local,
    _delegation_specialist_turn_token_cap,
    _get_delegation_depth,
    _normalize_delegate_role,
    _sanitize_delegate_role,
    _valid_delegate_roles,
)
from .chat_delegation_decision import (
    _apply_decision_guards,
    _architect_output_leak,
    _extract_dsml_python,
    _has_dsml_markup,
    _is_empty_direct,
    _looks_like_architect_brief,
    _strip_dsml_markup,
    _architect_compute_token_budget,
    _architect_decision_token_budget,
    _classify_failure_reason,
    _extract_toon_decision,
    _parse_architect_decision,
    _parse_native_architect_decision,
    _strip_think,
    emit_typed_phase_a_decision,
    phase_a_reasoning_summary,
    phase_a_typed_decision_mode,
    render_typed_phase_a_decision,
    resolve_architect_decision,
)
from .chat_delegation_reports import (
    _build_compact_specialist_prompt,
    _compress_report_for_loop,
    _maybe_summarize_specialist_report,
    _store_report_handle,
    _to_report_handle_text,
    _trim_block,
)


log = logging.getLogger(__name__)


_MAX_FORCED_ANSWER_NUDGES = 1
_FORCED_ANSWER_NUDGE = (
    "Your previous output contained no usable decision (it was empty, unfinished "
    "reasoning, raw tool markup, unexecuted code, or a delegation brief). Reply now "
    "with ONE line only: D|<final answer> or I|brief:<task>|to:<role>. Be concise."
)


_ATURN_CRITIC_WRAP_TRAILER = (
    "The Python computation above already succeeded. Do NOT write another Python code "
    "block and do NOT re-derive from scratch. Immediately output the final verified "
    "answer wrapped in <answer>...</answer> (or <delegate to=\"...\">...</delegate> "
    "only if a required step is genuinely missing)."
)


def _is_valid_aturn_critic_decision(raw: str) -> bool:
    """True if offloaded critic output contains a usable decision form."""
    if not isinstance(raw, str):
        return False
    text = _strip_think(raw).strip()
    if not text or text.startswith("[ERROR"):
        return False
    if re.search(r"<answer>\s*\S.*?</answer>", text, re.S | re.I):
        return True
    if re.search(r"<delegate\b[^>]*>\s*\S.*?</delegate>", text, re.S | re.I):
        return True
    return bool(re.search(r"^\s*(?:D\|\S|I\|[^\n]+)", text, re.M))


def _min_synthesis_remaining_s(architect_role: str) -> float:
    """Wave AW-3: minimum remaining deadline needed to start an architect synthesis turn."""
    raw = os.environ.get("ORCHESTRATOR_DELEGATION_MIN_SYNTHESIS_REMAINING_S")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return 120.0 if architect_role in DS41F_ROLES else 30.0


def _audit_delegation_fidelity(source: str, delivered: str, role: str = "") -> dict | None:
    """Non-blocking DCP-13 fidelity audit (log-only; kill-switch ORCHESTRATOR_DELEGATION_FIDELITY_AUDIT=0)."""
    if os.environ.get("ORCHESTRATOR_DELEGATION_FIDELITY_AUDIT", "1") == "0":
        return None
    try:
        from src.routing.delegation_handoff_fidelity import check_handoff_fidelity

        rep = check_handoff_fidelity(source or "", delivered or "")
        if rep.ok and not rep.truncated and not rep.handle_only:
            return None
        summary = rep.as_dict()
        log.warning("delegation handoff fidelity issue role=%s: %s", role, summary)
        return summary
    except Exception:
        return None


def _latest_clean_report(full_reports: list[str]) -> str | None:
    for r in reversed(full_reports or []):
        if (
            isinstance(r, str)
            and r.strip()
            and not is_raw_tool_call_leak(r)
            and not r.startswith(("[ERROR:", "[Delegation timeout"))
        ):
            return r
    return None


def _ds41f_think_tokens(role: str, synthesis: bool) -> int:
    """Wave AT: bounded n_tok floor when DS41F thinking is on (fits 180s queue timeout)."""
    from src.api.routes import chat_delegation_config as _cfg

    budget = _cfg._env_int(
        "ORCHESTRATOR_DS41F_ARCHITECT_SYNTHESIS_BUDGET_TOKENS"
        if synthesis
        else "ORCHESTRATOR_DS41F_ARCHITECT_INVESTIGATION_BUDGET_TOKENS",
        _cfg.DS41F_SYNTHESIS_BUDGET_TOKENS if synthesis else _cfg.DS41F_INVESTIGATION_BUDGET_TOKENS,
    )
    if synthesis:
        return max(2048, budget + 768)
    return max(3072, budget + 1024)


def _gpu_fast_synthesis_available(
    architect_role: str, remaining_s: float, *, min_remaining_s: float = 30.0
) -> bool:
    """Wave CD: GPU architect_critic can synthesize when CPU DS41F lacks margin."""
    if architect_role not in DS41F_ROLES or architect_role == "architect_critic":
        return False
    flag = os.environ.get("ORCHESTRATOR_DELEGATION_FAST_SYNTHESIS_FALLBACK", "1")
    if flag.strip().lower() in ("0", "false", "no", "off"):
        return False
    if remaining_s < min_remaining_s:
        return False
    try:
        from src.registry.stack_priors_reader import live_stack_role_records

        return "architect_critic" in live_stack_role_records()
    except Exception:
        return False


_ATURN_ERROR_TOKENS = (
    "Traceback (most recent call last)",
    "[ERROR",
    "SyntaxError:",
    "NameError:",
    "TypeError:",
    "ValueError:",
    "RuntimeError:",
    "Execution error",
)


def _should_offload_aturn_to_critic(
    architect_role: str, aturn: int, last_output: str, remaining_s: float
) -> bool:
    """Format a clean computation result on GPU architect_critic, not CPU DS41F."""
    if aturn <= 0 or architect_role not in DS41F_ROLES:
        return False
    if os.environ.get("ORCHESTRATOR_ARCHITECT_ATURN_CRITIC_OFFLOAD", "1") == "0":
        return False
    if not isinstance(last_output, str) or not last_output.strip():
        return False
    if any(tok in last_output for tok in _ATURN_ERROR_TOKENS):
        return False
    return _gpu_fast_synthesis_available(architect_role, remaining_s)


def _truncated_proof_handoff_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_ARCHITECT_TRUNCATED_HANDOFF", "1").strip().lower() not in (
        "0",
        "false",
    )


if TYPE_CHECKING:
    from src.llm_primitives import LLMPrimitives


# Valid delegation targets for architect briefs
_VALID_DELEGATE_ROLES = _valid_delegate_roles()


def _delegation_synth_min_tokens() -> int:
    value = _env_int("ORCHESTRATOR_DELEGATION_SYNTH_MIN_TOKENS", 1024)
    return value if value >= 256 else 1024


def _coder_reasoning_override(cap: int) -> dict | None:
    value = _env_int("ORCHESTRATOR_DELEGATION_CODER_REASONING_BUDGET", -1)
    if value < 0:
        return None
    if value == 0:
        return {"enable_thinking": False}
    return {"enable_thinking": True, "reasoning_budget_tokens": min(value, cap // 2)}


def _failure_detail(error: object, *, in_band: bool = False) -> str:
    """Describe failures without copying backend messages or request data."""
    message = str(error).lower()
    if ("admission" in message or "queue" in message or "region" in message) and (
        "timeout" in message or "timed out" in message or "deadline" in message
    ):
        category = "admission_queue_timeout"
    elif "timeout" in message or "timed out" in message or "deadline" in message:
        category = "timeout"
    elif ("admission" in message or "queue" in message or "region" in message) and (
        "full" in message or "denied" in message
    ):
        category = "admission_queue_full"
    else:
        category = "in_band_error" if in_band else "exception"
    kind = "InBandError" if in_band else type(error).__name__
    return f"{kind}; {category}"[:160]


_INTENT_PREAMBLE_RE = re.compile(
    r"^(?:i\s+will|i['’]ll|let\s+me|let['’]s|first,?\s+(?:i\s+will|i['’]ll|let\s+me|let['’]s)"
    r"|next,?\s+(?:i\s+will|i['’]ll|let\s+me)"
    r"|to\s+solve\s+this,?\s+(?:i\s+will|i['’]ll|let\s+me))\b",
    re.IGNORECASE,
)
_ANSWER_IS_RE = re.compile(r"\b(?:answer|result|value|option|choice)\s+is\b", re.IGNORECASE)


def _is_intent_only_preamble(text: str) -> bool:
    """True for a single short line that states intent but computes/decides nothing."""
    t = (text or "").strip()
    if not t or len(t) > 220 or "\n" in t:
        return False
    if any(tok in t for tok in ("<answer>", "<delegate", "\\boxed", "####", "=", ":")):
        return False
    if not _INTENT_PREAMBLE_RE.match(t) or _ANSWER_IS_RE.search(t):
        return False
    if re.search(r"(?:\d|(?<![A-Za-z])[A-Z])[.!]?$", t):
        return False
    return True


def _delegation_error(reason: str, detail: str, elapsed_s: float) -> str:
    return f"[ERROR: Architect delegation failed: {detail}; break_reason={reason}; phase=A; elapsed_s={elapsed_s:.1f}]"


@closes_lanes
def _try_architect_deterministic_tools(
    question: str,
    context: str,
    primitives: "LLMPrimitives",
    architect_role: str,
    packs: tuple,
    arch_repl: Any,
    telemetry: dict | None = None,
) -> tuple | None:
    """Opt-in <=2-turn read-only Pack 1/2 tool loop; None = fail open to legacy."""
    try:
        if not callable(getattr(primitives, "chat_completion_call", None)):
            return None
        from types import SimpleNamespace

        from src.api.routes.worker_fast_symbolic import run_role_deterministic_tools

        deadline = primitives.get_request_deadline_s()
        remaining = (
            deadline - time.perf_counter() if isinstance(deadline, (int, float)) else 600.0
        )
        # Clean tool result -> format on GPU critic instead of a slow CPU turn.
        offload = _should_offload_aturn_to_critic(
            architect_role, 1, "tool-ok", remaining
        ) or _gpu_fast_synthesis_available(architect_role, remaining)
        role = "architect_critic" if offload else architect_role
        res = run_role_deterministic_tools(
            SimpleNamespace(prompt=question, context=context or ""),
            primitives,
            "architect",
            role=role,
            max_tokens=1024,
            packs=packs,
        )
        if not res or not res.get("answer"):
            return None
        answer = res["answer"]
        if re.search(r"<delegate\b|^\s*I\|", answer, re.MULTILINE):
            return None  # delegation directives take the normal path
        meta = {"aturn_critic_offload": True, "role": role} if offload else None
        if isinstance(telemetry, dict):
            telemetry["deterministic_tools"] = {"role": role, "offload": offload}
        calls = int(res.get("tool_calls_used", 0))
        return f"D|{answer}", 1, getattr(arch_repl, "_tool_invocations", 0) + calls, meta
    except Exception:
        log.debug("architect deterministic tools failed open", exc_info=True)
        return None


def _run_architect_decision(
    prompt_text: str,
    question: str,
    primitives: "LLMPrimitives",
    architect_role: str,
    tool_registry: "Any | None",
    tool_context: dict | None = None,
    *,
    synthesis: bool = False,
    telemetry: dict | None = None,
    thinking_tier: str = "",
    state: "Any | None" = None,
) -> tuple:
    """Run architect's mini-REPL decision loop (Phase A).

    ``telemetry`` (optional out-param) receives ``python_executions``: the
    number of inline ``arch_repl.execute`` calls (distinct from tools_used).

    Returns:
        (arch_response, computation_turns, tool_invocations, failure_reason)
    """
    from src.graph.helpers import _extract_prose_answer
    from src.prompt_builders import extract_code_from_response

    # Mini-REPL loop: architect can compute before deciding
    arch_repl = REPLEnvironment(
        context=question,
        llm_primitives=primitives,
        tool_registry=tool_registry,
        role=architect_role,
        tool_context=tool_context,
    )
    system_prompt = None
    if isinstance(prompt_text, tuple):
        system_prompt, prompt_text = prompt_text
    _det_packs: tuple = ()
    try:
        from src.features import features as _features

        if _features().architect_deterministic_tools and not synthesis:
            from src.tools.worker_fast_tools import (
                build_deterministic_tool_prompt_hint,
                register_deterministic_tools,
                select_packs_for_prompt,
            )

            _det_packs = tuple(select_packs_for_prompt(question, ""))
            if _det_packs:
                if tool_registry is not None:
                    register_deterministic_tools(tool_registry)
                _hint = build_deterministic_tool_prompt_hint(question, "", packs=_det_packs)
                if _hint:
                    prompt_text = f"{prompt_text}\n\n{_hint}"
    except Exception:
        log.debug("architect deterministic tools setup failed open", exc_info=True)
        _det_packs = ()
    if _det_packs:
        _det = _try_architect_deterministic_tools(
            question, "", primitives, architect_role, _det_packs, arch_repl, telemetry
        )
        if _det is not None:
            return _det
    arch_response = None
    arch_last_output = ""
    raw = ""

    if architect_role in DS41F_ROLES:
        # WAVE-BS-1: bounded DS41F Phase-A turn cap (env-overridable).
        max_turns = 1 if synthesis else _delegation_config().architect_phase_a_max_turns
    else:
        max_turns = 4
    python_executions = 0
    _preamble_nudged = False
    # WAVE-BS-1: one forced-answer retry (may exceed max_turns by one) instead
    # of ever serving empty D|, DSML markup, briefs, think monologue or raw code.
    _forced_nudges = 0
    _forced_retry_pending = False

    # WAVE-BT-1: think -> typed decision (see PHASE_A_TYPED_DECISION_MODES for
    # the exact trigger contract). Synthesis turns keep the legacy ladder: their
    # decision depends on delegation reports the typed prompt does not carry.
    _typed_mode = "off" if synthesis else phase_a_typed_decision_mode()
    _phase_a_raw_full = ""

    def _typed_phase_a(kind: str, trigger: str) -> str | None:
        """Rendered canonical decision, or None (fail-open to the legacy path)."""
        if _typed_mode == "off":
            return None
        typed = None
        error = None
        try:
            typed = emit_typed_phase_a_decision(
                question,
                phase_a_reasoning_summary(_phase_a_raw_full),
                primitives=primitives,
                architect_role=architect_role,
            )
        except Exception as exc:  # noqa: BLE001 -- typed call is strictly fail-open
            error = type(exc).__name__
            log.warning("Phase-A typed decision failed (%s): %s", kind, exc)
        rendered = render_typed_phase_a_decision(typed) if typed else None
        if telemetry is not None:
            telemetry.setdefault("phase_a_typed_decision", []).append(
                {
                    "mode": _typed_mode,
                    "trigger": trigger,
                    "kind": kind,
                    "turn": _aturn,
                    "action": (typed or {}).get("action"),
                    "used": rendered is not None,
                    **({"error": error} if error else {}),
                }
            )
        return rendered

    def _forced_answer_retry(kind: str):
        nonlocal arch_last_output, _forced_nudges, _forced_retry_pending
        if _typed_mode == "enforce" or (
            _typed_mode == "shadow" and _forced_nudges >= _MAX_FORCED_ANSWER_NUDGES
        ):
            trigger = "enforce_miss" if _typed_mode == "enforce" else "terminal_miss"
            rendered = _typed_phase_a(kind, trigger)
            if rendered is not None:
                log.info("Architect turn %d: %s output, typed decision (%s)", _aturn, kind, trigger)
                return rendered, _aturn + 1, arch_repl._tool_invocations, None
        if _forced_nudges < _MAX_FORCED_ANSWER_NUDGES:
            _forced_nudges += 1
            _forced_retry_pending = True
            arch_last_output = _FORCED_ANSWER_NUDGE
            log.info("Architect turn %d: %s output, forced-answer retry", _aturn, kind)
            return None
        log.warning("Architect turn %d: %s output after retry; failing Phase-A", _aturn, kind)
        return (
            None,
            _aturn + 1,
            arch_repl._tool_invocations,
            "unparseable_output",
            f"ArchitectOutputLeak; {kind}",
        )

    _decision_started = time.perf_counter()
    if telemetry is not None:
        telemetry["python_executions"] = 0
    for _aturn in range(max_turns + 1):
        if _aturn >= max_turns and not _forced_retry_pending:
            # Turn budget exhausted: return computed evidence, not Python source.
            arch_response = f"D|{arch_last_output}"
            _aturn = max_turns - 1  # report turns actually used
            break
        _forced_retry_pending_at_turn_start = _forced_retry_pending
        _forced_retry_pending = False
        if _aturn == 0:
            full_prompt = prompt_text
        elif delegation_untrusted_data_field():
            # AEI-LAUNDER-FIX-1: the computation result rides in a labelled data block.
            full_prompt = append_untrusted_data_field(
                prompt_text,
                [("computation result", arch_last_output)],
                trailer="Now make your decision (D|answer or I|brief:...|to:role):",
            )
        else:
            full_prompt = (
                f"{prompt_text}\n\n"
                f"Computation result:\n{neutralise_control_tokens(arch_last_output)}\n\n"  # CT-12.3c
                f"Now make your decision (D|answer or I|brief:...|to:role):"
            )
        # The call-site floor includes thinking and answer headroom for every
        # architect turn, independent of legacy role-map defaults.
        deadline = primitives.get_request_deadline_s()
        if isinstance(deadline, (int, float)) and time.perf_counter() >= deadline:
            return (
                None,
                _aturn,
                arch_repl._tool_invocations,
                "timeout",
                "DeadlineExhausted; timeout",
            )
        _was_forced = _forced_retry_pending_at_turn_start
        _remaining_s = (
            (deadline - time.perf_counter()) if isinstance(deadline, (int, float)) else 600.0
        )
        call_role = architect_role
        if not _was_forced and _should_offload_aturn_to_critic(
            architect_role, _aturn, arch_last_output, _remaining_s
        ):
            call_role = "architect_critic"
            if isinstance(telemetry, dict):
                telemetry["aturn_critic_offload"] = True
                telemetry["aturn_critic_offload_turns"] = (
                    int(telemetry.get("aturn_critic_offload_turns", 0)) + 1
                )

        def _controls_for(role: str, _aturn: int = _aturn) -> tuple:
            _qd = (
                _live_architect_queue_depth(role, state=state, primitives=primitives)
                if role in DS41F_ROLES
                else None
            )
            _pc = _architect_thinking_controls(
                role,
                1_000_000_000,
                synthesis=synthesis,
                thinking_tier=thinking_tier,
                queue_depth=_qd,
            )
            if role in DS41F_ROLES and _pc.get("enable_thinking"):
                _b = int(_pc.get("reasoning_budget_tokens") or 0)
                _fl = max(2048, _b + 768) if synthesis else max(2560, _b + 1024)
            else:
                _fl = (
                    (_delegation_synth_min_tokens() if synthesis else 1536)
                    if role in DS41F_ROLES
                    else 1024
                )
                if role == "architect_critic" and role != architect_role:
                    _fl = max(1024, _env_int("ORCHESTRATOR_ATURN_CRITIC_MAX_TOKENS", 1536))
                elif role == "architect_critic":
                    _fl = _env_int("ORCHESTRATOR_ARCHITECT_CRITIC_MIN_TOKENS", 2560)
            _nt = max(
                _fl,
                _architect_decision_token_budget(role)
                if _aturn == 0
                else _architect_compute_token_budget(role),
            )
            _tc = _architect_thinking_controls(
                role,
                _nt,
                synthesis=synthesis,
                thinking_tier=thinking_tier,
                queue_depth=_qd,
            )
            if (
                role == "architect_critic"
                and role != architect_role
                and role not in DS41F_ROLES
            ):
                _nt = _fl
                _tc = {
                    **_tc,
                    "enable_thinking": True,
                    "reasoning_budget_tokens": _env_int(
                        "ORCHESTRATOR_ATURN_CRITIC_THINK_BUDGET", 384
                    ),
                }
            elif role == "architect_critic" and role not in DS41F_ROLES:
                _tc = {
                    **_tc,
                    "enable_thinking": True,
                    "reasoning_budget_tokens": _env_int(
                        "ORCHESTRATOR_ARCHITECT_CRITIC_THINK_BUDGET", 1024
                    ),
                }
            return _qd, _nt, _tc

        q_depth, n_tok, _think_controls = _controls_for(call_role)
        # Direct answers may still include verification after the first line.
        # Stop only on a newline-terminated investigation directive, never D|A.
        _toon_re = re.compile(r"^I\|[^\n]+\|to:\w+[^\n]*\n", re.MULTILINE)
        # Qwen3 CoT is strictly one <think>...</think> then the answer.
        # A second <think> after </think> is always a degenerate loop —
        # kill generation and keep whatever answer appeared between them.
        _think_reentry_re = re.compile(r"</think>.*<think>", re.DOTALL)

        if isinstance(telemetry, dict) and call_role in DS41F_ROLES:
            telemetry["ds41f_thinking_profile"] = {
                "thinking_tier": thinking_tier,
                "queue_depth": q_depth,
                "effort": _think_controls.get("reasoning_effort"),
                "budget_tokens": _think_controls.get("reasoning_budget_tokens"),
                "n_tok": n_tok,
                "synthesis": synthesis,
            }
        ds41f_thinking_on = call_role in DS41F_ROLES and bool(
            _think_controls.get("enable_thinking")
        )
        max_unclosed_think_chars = _env_int(
            "ORCHESTRATOR_DS41F_MAX_UNCLOSED_THINK_CHARS",
            max(2048, int(_think_controls.get("reasoning_budget_tokens") or 1024) * 3),
        )

        def _architect_early_stop(text: str) -> bool:
            if (
                ds41f_thinking_on
                and max_unclosed_think_chars > 0
                and "</think>" not in text
                and len(text) >= max_unclosed_think_chars
            ):
                return True
            if (
                not ds41f_thinking_on
                or "</think>" in text.lower()
                or text.lstrip().lower().startswith(("<answer>", "<delegate"))
            ):
                post_think = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
                post_think = re.split(r"<think>", post_think, maxsplit=1, flags=re.IGNORECASE)[0]
                if any(
                    match.group(1).strip()
                    for match in re.finditer(
                        r"<delegate\b[^>]*>(.*?)</delegate>", post_think, re.S | re.I
                    )
                ) or any(
                    match.group(1).strip()
                    for match in re.finditer(r"<answer>(.*?)</answer>", post_think, re.S | re.I)
                ):
                    return True
            if _toon_re.search(_strip_think(text)):
                return True
            if _think_reentry_re.search(text):
                return True
            return False

        previous_early_stop = primitives._early_stop_check
        primitives._early_stop_check = _architect_early_stop
        try:
            with (
                (
                    _delegation_deadline_context(primitives, deadline)
                    if isinstance(deadline, (int, float))
                    else nullcontext()
                ),
                thinking_controls_scope(**_think_controls),
            ):
                _sys_kw = {"system_prompt": system_prompt} if system_prompt is not None else {}
                raw = None
                if call_role != architect_role:
                    _decision_trailer = "Now make your decision (D|answer or I|brief:...|to:role):"
                    offload_prompt = (
                        full_prompt.rpartition(_decision_trailer)[0] or full_prompt + "\n\n"
                    ) + _ATURN_CRITIC_WRAP_TRAILER
                    try:
                        raw = primitives.llm_call(
                            offload_prompt,
                            role=call_role,
                            skip_suffix=True,
                            n_tokens=n_tok,
                            **_sys_kw,
                        )
                    except (InferenceError, ConnectionError, TimeoutError, OSError) as _oe:
                        log.warning("aturn critic offload failed (%s); falling back", _oe)
                        raw = None
                    if not isinstance(raw, str) or not _is_valid_aturn_critic_decision(raw):
                        log.warning(
                            "aturn critic offload returned non-decision/truncated output; "
                            "retrying on %s",
                            architect_role,
                        )
                        if isinstance(telemetry, dict):
                            telemetry["aturn_critic_offload_fallback"] = True
                        call_role = architect_role
                        q_depth, n_tok, _think_controls = _controls_for(architect_role)
                        ds41f_thinking_on = architect_role in DS41F_ROLES and bool(
                            _think_controls.get("enable_thinking")
                        )
                        max_unclosed_think_chars = _env_int(
                            "ORCHESTRATOR_DS41F_MAX_UNCLOSED_THINK_CHARS",
                            max(
                                2048,
                                int(_think_controls.get("reasoning_budget_tokens") or 1024) * 3,
                            ),
                        )
                        raw = None
                if raw is None:
                    with thinking_controls_scope(**_think_controls):
                        raw = primitives.llm_call(
                            full_prompt,
                            role=architect_role,
                            skip_suffix=True,
                            n_tokens=n_tok,
                            **_sys_kw,
                        )
        except (InferenceError, ConnectionError, TimeoutError, OSError) as e:
            log.warning(f"Architect call failed (turn {_aturn}): {e}")
            return (
                None,
                _aturn + 1,
                arch_repl._tool_invocations,
                _classify_failure_reason(e),
                _failure_detail(e),
            )
        except Exception as e:
            log.warning(f"Architect call failed unexpectedly (turn {_aturn}): {e}")
            return (
                None,
                _aturn + 1,
                arch_repl._tool_invocations,
                _classify_failure_reason(e),
                _failure_detail(e),
            )
        finally:
            primitives._early_stop_check = previous_early_stop
        _phase_a_raw_full = raw  # WAVE-BT-1: full reasoning for the typed phase

        # Strip <think>...</think> tags (reasoning models), including
        # incomplete trailing blocks so mid-thought I|/D| aren't parsed.
        stripped = _strip_think(raw).strip()
        if not stripped and not str(raw or "").lstrip().startswith("[ERROR:"):
            # WAVE-BS-1: empty output or all tokens inside an unclosed <think>.
            failed = _forced_answer_retry("think_only" if str(raw or "").strip() else "empty")
            if failed is None:
                continue
            return failed
        if _has_dsml_markup(stripped) or _has_dsml_markup(raw):
            # WAVE-BS-1: leaked DeepSeek tool-call markup -- run its Python or strip it.
            dsml_src = stripped if _has_dsml_markup(stripped) else _strip_think(str(raw))
            dsml_code = _extract_dsml_python(dsml_src)
            cleaned = _strip_dsml_markup(dsml_src)
            if dsml_code:
                stripped = f"{cleaned}\n```python\n{dsml_code}\n```".strip()
            elif cleaned and not _has_dsml_markup(cleaned):
                stripped = cleaned
            else:
                failed = _forced_answer_retry("dsml_markup")
                if failed is None:
                    continue
                return failed
            raw = stripped
        if architect_role in DS41F_ROLES:
            # Raw-output fallbacks below must never reintroduce DS41F reasoning.
            raw = stripped
        # llm_call may return "[ERROR: ...]" strings instead of raising.
        # Treat these as Phase-A failures so break_reason is populated.
        if stripped.startswith("[ERROR:"):
            _reason = _classify_failure_reason(RuntimeError(stripped))
            _detail = _failure_detail(stripped, in_band=True)
            log.warning(
                "Architect in-band error: role=%s phase=A turn=%d elapsed_s=%.1f "
                "break_reason=%s detail=%s raw=%s",
                architect_role,
                _aturn + 1,
                time.perf_counter() - _decision_started,
                _reason,
                _detail,
                stripped[:300].replace("\n", "\\n"),
            )
            return (
                None,
                _aturn + 1,
                arch_repl._tool_invocations,
                _classify_failure_reason(RuntimeError(stripped)),
                _failure_detail(stripped, in_band=True),
            )
        outside_fences = re.sub(r"```.*?```", "", stripped, flags=re.DOTALL)
        if _parse_native_architect_decision(outside_fences) is not None:
            arch_response = outside_fences
            break
        # With Python, accept only a strict decision line outside the code.
        # Never mistake a directive in a string/comment for the computed answer.
        fence = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", stripped, re.DOTALL)
        if fence and re.search(r"^D\|", stripped[: fence.start()], re.MULTILINE):
            arch_response = _extract_toon_decision(stripped)
        elif fence:
            trailing = re.sub(r"```.*?```", "", stripped[fence.end() :], flags=re.DOTALL)
            arch_response = next(
                (
                    line.strip()
                    for line in trailing.splitlines()
                    if re.match(r"^[DI]\|", line.strip())
                    and _parse_architect_decision(line.strip(), strict=True) is not None
                ),
                None,
            )
        else:
            arch_response = _extract_toon_decision(stripped)
        if (
            arch_response
            and arch_response.startswith("D|")
            and _architect_output_leak(arch_response) in ("empty_direct", "architect_brief")
        ):
            arch_response = None  # WAVE-BS-1: never accept an empty/brief D| decision
        if arch_response:
            break
        # Valid Python fences must reach execution before JSON/prose rescue.
        code = ""
        if fence:
            candidate = extract_code_from_response(f"```python\n{fence.group(1)}```")
            try:
                if ast.parse(candidate).body:
                    code = candidate
            except SyntaxError:
                pass
        if (
            not code
            and (stripped.startswith("{") or stripped.startswith("```"))
            and len(stripped) > 5
        ):
            leak = _architect_output_leak(stripped)
            if leak:
                failed = _forced_answer_retry(leak)
                if failed is None:
                    continue
                return failed
            arch_response = stripped
            break

        if _aturn == 0 and not code:
            # Prose answer rescue: extract from "The answer is X"
            prose = _extract_prose_answer(stripped)
            if prose:
                arch_response = f"D|{prose}"
                log.info("Architect turn 0: no TOON, prose rescue -> D|%s", prose[:50])
            elif (
                not (stripped and re.match(r"^[DI]\|", stripped))
                and not synthesis
                and _aturn + 1 < max_turns
                and not _preamble_nudged
                and _is_intent_only_preamble(stripped)
            ):
                _preamble_nudged = True
                arch_last_output = (
                    "You stated an intent without computing or deciding. Either emit an "
                    "executable fenced ```python block now, or provide your final answer directly."
                )
                log.info("Architect turn 0: bare intent-only preamble, nudging once")
                continue
            else:
                # Avoid double-wrapping: if stripped already starts with
                # D| or I| (but _extract_toon_decision couldn't parse it,
                # e.g. bare "D|\n<reasoning>"), pass it through directly
                # so _parse_architect_decision's long-answer rescue can
                # extract the MCQ letter from the reasoning body.
                candidate = (
                    stripped
                    if stripped and re.match(r"^[DI]\|", stripped)
                    else (f"D|{stripped}" if stripped else raw)
                )
                leak = None if candidate.startswith("I|") else _architect_output_leak(candidate)
                if leak:
                    failed = _forced_answer_retry(leak)
                    if failed is None:
                        continue
                    return failed
                if _typed_mode == "enforce" and not candidate.startswith("I|"):
                    # WAVE-BT-1: ambiguous bare-text fallback -> canonical typed decision.
                    arch_response = _typed_phase_a("bare_text", "enforce_ambiguous")
                    if arch_response is not None:
                        break
                arch_response = candidate
                log.info(
                    "Architect turn 0: no TOON, treating raw output as D|answer (%d chars)",
                    len(stripped or raw),
                )
            break

        # Fenced computation is reachable from turn zero.
        code = code or extract_code_from_response(stripped)
        if not code.strip():
            # No code extracted, treat raw output as direct answer -- unless it
            # is a leak that must never be served (WAVE-BS-1).
            leak = _architect_output_leak(stripped) or ("empty_direct" if not stripped else None)
            if leak:
                failed = _forced_answer_retry(leak)
                if failed is None:
                    continue
                return failed
            arch_response = raw
            break
        # Comment-only guard: architect is reasoning in comments, not computing
        if all(not ln.strip() or ln.strip().startswith("#") for ln in code.split("\n")):
            prose = _extract_prose_answer(re.sub(r"```.*?```", "", stripped, flags=re.DOTALL))
            if prose:
                arch_response = f"D|{prose}"
                break
            log.info("Architect computation turn %d: comment-only, forcing an answer", _aturn)
            failed = _forced_answer_retry("unexecuted_code")
            if failed is None:
                continue
            return failed
        python_executions += 1
        if telemetry is not None:
            telemetry["python_executions"] = python_executions
        result = arch_repl.execute(code)
        if result.is_final:
            arch_response = result.final_answer or ""
            break
        arch_last_output = result.output or result.error or ""
        log.info(f"Architect computation turn {_aturn}: {len(arch_last_output)} chars output")
    else:
        # Only reachable after the bonus forced-answer turn executed code.
        arch_response = f"D|{arch_last_output}"

    return arch_response, _aturn + 1, arch_repl._tool_invocations, None


_REACTIVE_SEARCH_READ_TOOLS: frozenset[str] = frozenset(
    {
        "code_search",
        "doc_search",
        "grep",
        "peek",
        "peek_grep",
        "read_file",
        "open",
        "list_dir",
        "list_files",
        "file_info",
        "outline_file",
        "search_files",
        "find_files",
        "workspace_scan",
        "read_json",
    }
)

_DCP_SEED_STATUS_PRIORITY: dict[str, int] = {
    "disabled": 0,
    "empty": 1,
    "failed": 2,
    "succeeded": 3,
}


def _emit_dcp_seed_telemetry(
    seed_telemetry_out: dict[str, Any] | None,
    *,
    status: str,
    assembly_ms: float,
    render_ms: float,
    total_ms: float,
    seed_tokens: int,
    seed_files_count: int,
) -> None:
    """Populate request-scoped DCP-6 seed telemetry when a dict sink is provided."""
    if not isinstance(seed_telemetry_out, dict):
        return
    asm_r = round(max(0.0, float(assembly_ms)), 3)
    ren_r = round(max(0.0, float(render_ms)), 3)
    tot_r = max(round(max(0.0, float(total_ms)), 3), round(asm_r + ren_r, 3))
    seed_telemetry_out.update(
        {
            "dcp_seed_status": status,
            "dcp_seed_duration_ms": tot_r,
            "dcp_assembly_ms": asm_r,
            "dcp_render_ms": ren_r,
            "dcp_total_ms": tot_r,
            "dcp_seed_tokens": int(max(0, seed_tokens)),
            "dcp_seed_files_count": int(max(0, seed_files_count)),
        }
    )


def _count_reactive_search_read_calls(deleg_repl: Any, *, post_seed_exp_idx: int) -> int:
    """Count reactive search/read calls on `deleg_repl`, excluding pre-loop seed discovery."""
    if deleg_repl is None:
        return 0
    invoked = list(getattr(deleg_repl, "_invoked_tools", None) or [])
    exp_all = list(getattr(getattr(deleg_repl, "_exploration_log", None), "events", None) or [])
    exp_events = exp_all[max(0, post_seed_exp_idx) :]

    invoked_sr = 0
    invoked_read_file = 0
    for inv in invoked:
        name = getattr(inv, "tool_name", "") or ""
        if name in _REACTIVE_SEARCH_READ_TOOLS:
            invoked_sr += 1
            if name == "read_file":
                invoked_read_file += 1

    exp_sr = 0
    exp_read_file = 0
    for ev in exp_events:
        fn_name = getattr(ev, "function", "") or ""
        if fn_name in _REACTIVE_SEARCH_READ_TOOLS:
            exp_sr += 1
            if fn_name == "read_file":
                exp_read_file += 1

    # `_read_session_file` logs `read_file` to `_invoked_tools` and optionally `_exploration_log`.
    return invoked_sr + exp_sr - min(invoked_read_file, exp_read_file)


def _accumulate_dcp_seed_stats(stats: dict[str, Any], seed_tele: dict[str, Any]) -> None:
    """Merge per-specialist-loop DCP-6 seed telemetry into request-scoped `stats`."""
    cur = stats.setdefault(
        "dcp_seed",
        {
            "dcp_seed_status": "disabled",
            "dcp_seed_duration_ms": 0.0,
            "dcp_assembly_ms": 0.0,
            "dcp_render_ms": 0.0,
            "dcp_total_ms": 0.0,
            "dcp_seed_tokens": 0,
            "dcp_seed_files_count": 0,
            "dcp_seed_discovery_calls": 0,
            "reactive_search_read_calls": 0,
            "top_up_count": None,
            "top_up_observable": False,
        },
    )
    incoming_status = str(seed_tele.get("dcp_seed_status") or "disabled")
    cur_status = str(cur.get("dcp_seed_status") or "disabled")
    if _DCP_SEED_STATUS_PRIORITY.get(incoming_status, -1) >= _DCP_SEED_STATUS_PRIORITY.get(
        cur_status, -1
    ):
        cur["dcp_seed_status"] = incoming_status
    for ms_key in ("dcp_seed_duration_ms", "dcp_assembly_ms", "dcp_render_ms", "dcp_total_ms"):
        cur[ms_key] = round(
            float(cur.get(ms_key, 0.0) or 0.0) + float(seed_tele.get(ms_key, 0.0) or 0.0),
            3,
        )
    for int_key in (
        "dcp_seed_tokens",
        "dcp_seed_files_count",
        "dcp_seed_discovery_calls",
        "reactive_search_read_calls",
    ):
        cur[int_key] = int(cur.get(int_key, 0) or 0) + int(seed_tele.get(int_key, 0) or 0)
    cur["top_up_count"] = None
    cur["top_up_observable"] = False


def _maybe_dcp_seed_context(
    query: str,
    *,
    code_search_fn,
    base_ctx: str,
    budget: int = 2000,
    prior_decisions_fn=None,
    prior_decisions_budget: int = 400,
    prior_decisions_timeout_ms: float = 250.0,
    telemetry_out: dict[str, Any] | None = None,
    seed_telemetry_out: dict[str, Any] | None = None,
) -> str:
    """DCP-4 (J7): advisory delegation context pre-assembly (flag-gated, default off).

    Returns `base_ctx` augmented with a budget-bounded, rendered bundle of code relevant to
    `query` (so the specialist sees it upfront → fewer reactive top-ups), or `base_ctx`
    unchanged when the flag is off OR assembly fails. Advisory only: reactive discovery in
    the specialist REPL stays fully enabled; this is a seed, not a context firewall.
    When both ``dcp_pre_assembly`` and ``dcp_colbert_prior_decisions`` are enabled
    (TOC-CMP-13), also retrieves bounded ColBERT KB prior decisions within the shared
    token budget and records structured telemetry in ``telemetry_out``.
    When ``seed_telemetry_out`` is provided (DCP-6), records request-scoped assembly/render
    timings, status (``disabled`` / ``empty`` / ``failed`` / ``succeeded``), tokens, and
    file count without mutating shared worker primitives.
    Handoff: handoffs/active/delegation-context-preassembly.md (DCP-4).
    """
    from src.features import features as _get_features

    flags = _get_features()
    if not getattr(flags, "dcp_pre_assembly", False):
        _emit_dcp_seed_telemetry(
            seed_telemetry_out,
            status="disabled",
            assembly_ms=0.0,
            render_ms=0.0,
            total_ms=0.0,
            seed_tokens=0,
            seed_files_count=0,
        )
        return base_ctx

    prior_decisions_enabled = bool(getattr(flags, "dcp_colbert_prior_decisions", False))
    t_total_0 = time.monotonic()
    assembly_ms = 0.0
    render_ms = 0.0
    try:
        from pathlib import Path as _Path

        from src.context_assembly import conservative_char_estimator
        from src.context_discovery import (
            assemble_delegation_bundle,
            assemble_prior_decisions_context,
            render_bundle,
        )
        from src.repl_environment.task_root import get_task_root

        # BEP/DCP harness (Phase 1, #10): DCP bundle bodies come from the scratch task-root when
        # ORCHESTRATOR_EDIT_ROOT is active; else project_root (get_task_root() == project_root when
        # inactive → default-off parity).
        _root = _Path(get_task_root())

        def _file_reader_fn(path: str):
            try:
                return (_root / path).read_text(encoding="utf-8")
            except Exception:
                return None

        prior_seed = ""
        prior_tokens = 0
        code_budget = budget
        if prior_decisions_enabled:
            t_pd_0 = time.monotonic()
            try:
                pd_res = assemble_prior_decisions_context(
                    query,
                    budget=min(max(0, int(prior_decisions_budget)), max(0, int(budget))),
                    timeout_ms=prior_decisions_timeout_ms,
                    kb_query_fn=prior_decisions_fn,
                    neutralise_fn=neutralise_control_tokens,
                )
                prior_seed = pd_res.rendered
                prior_tokens = int(getattr(pd_res, "tokens", 0) or 0)
                code_budget = max(0, int(budget) - prior_tokens)
                meta = pd_res.telemetry_dict()
            except Exception as exc:  # noqa: BLE001 — fail closed on prior decisions
                log.debug("DCP-13 prior decisions skipped: %s", exc)
                meta = {
                    "prior_decisions_source": "colbert_kb",
                    "prior_decisions_count": 0,
                    "prior_decisions_tokens": 0,
                    "prior_decisions_ms": 0.0,
                    "prior_decisions_status": "error",
                }
            finally:
                assembly_ms += (time.monotonic() - t_pd_0) * 1000.0
            if isinstance(telemetry_out, dict):
                telemetry_out.update(meta)
            log.info(
                "DCP-13 prior_decisions source=%s count=%s tokens=%s ms=%s status=%s",
                meta["prior_decisions_source"],
                meta["prior_decisions_count"],
                meta["prior_decisions_tokens"],
                meta["prior_decisions_ms"],
                meta["prior_decisions_status"],
            )

        bundle = None
        seed = ""
        if code_budget > 0:
            t_asm_0 = time.monotonic()
            try:
                bundle = assemble_delegation_bundle(
                    query,
                    budget=code_budget,
                    code_search_fn=code_search_fn,
                    file_reader_fn=_file_reader_fn,
                )
            finally:
                assembly_ms += (time.monotonic() - t_asm_0) * 1000.0
            t_ren_0 = time.monotonic()
            try:
                # CT-12.3c: the rendered bundle is raw repository file content.
                seed = neutralise_control_tokens(
                    render_bundle(bundle, file_reader_fn=_file_reader_fn)
                )
            finally:
                render_ms = (time.monotonic() - t_ren_0) * 1000.0

        combined_parts: list[str] = []
        if seed:
            combined_parts.append(seed)
        if prior_seed:
            combined_parts.append(f"[DCP prior decisions]\n{prior_seed}")
        combined_seed = "\n\n".join(combined_parts)
        total_ms = (time.monotonic() - t_total_0) * 1000.0

        if combined_seed:
            seed_files_count = len(bundle.included()) if (bundle is not None and seed) else 0
            code_tokens = bundle.total_tokens() if (bundle is not None and seed) else 0
            seed_tokens = int(code_tokens) + (prior_tokens if prior_seed else 0)
            if seed_tokens == 0:
                seed_tokens = conservative_char_estimator(combined_seed)
            _emit_dcp_seed_telemetry(
                seed_telemetry_out,
                status="succeeded",
                assembly_ms=assembly_ms,
                render_ms=render_ms,
                total_ms=total_ms,
                seed_tokens=seed_tokens,
                seed_files_count=seed_files_count,
            )
            from .esc_control_packet import bound_seed

            return bound_seed(base_ctx, combined_seed, budget, conservative_char_estimator)

        _emit_dcp_seed_telemetry(
            seed_telemetry_out,
            status="empty",
            assembly_ms=assembly_ms,
            render_ms=render_ms,
            total_ms=total_ms,
            seed_tokens=0,
            seed_files_count=0,
        )
    except Exception as e:  # noqa: BLE001 — advisory; never block delegation
        total_ms = (time.monotonic() - t_total_0) * 1000.0
        _emit_dcp_seed_telemetry(
            seed_telemetry_out,
            status="failed",
            assembly_ms=assembly_ms,
            render_ms=render_ms,
            total_ms=total_ms,
            seed_tokens=0,
            seed_files_count=0,
        )
        log.debug("DCP-4 pre-assembly skipped: %s", e)
    return base_ctx


class SpecialistResult(NamedTuple):
    """Typed result of ``_run_specialist_loop`` (unpacks positionally as the legacy 8-tuple)."""

    report: str
    tool_invocations: int
    tools_called: list[str]
    tool_timings: list[dict]
    timed_out: bool
    report_rescued: bool
    inference_metadata: dict[str, Any]
    repl_turn_errors: list[dict]


@dataclass
class _DelegationRun:
    """Mutable state and accumulators for one multi-loop architect delegation run (A1-20)."""

    question: str
    context: str
    primitives: "LLMPrimitives"
    state: "Any"
    architect_role: str
    max_loops: int
    force_response_on_cap: bool
    toon_context: str
    tool_registry: "Any | None"
    interaction: "Any"
    stats: dict
    tool_context: dict | None = None
    thinking_tier: str = ""
    reports: list[str] = field(default_factory=list)
    full_reports: list[str] = field(default_factory=list)
    previous_brief_keys: set[str] = field(default_factory=set)
    delegate_history: list[str] = field(default_factory=list)
    total_tools: int = 0
    all_tools_called: list[str] = field(default_factory=list)

    def finalize_tool_stats(self, loops: int) -> None:
        self.stats["loops"] = loops
        self.stats["tools_used"] = max(
            self.total_tools,
            len(self.all_tools_called),
            len(self.stats.get("tool_timings", [])),
        )
        self.stats["tools_called"] = self.all_tools_called


def _repair_stop_stripped_fence(text: str, metadata: dict) -> str:
    """Restore a stripped closing fence only when the code body is complete."""
    if (
        not text
        or metadata.get("finish_reason") == "length"
        or metadata.get("completion_reason") == "length"
        or "[... truncated at " in text
    ):
        return text
    fences = list(re.finditer(r"^\s*```[^\n]*", text, re.MULTILINE))
    if len(fences) % 2 == 0:
        return text
    body = text[fences[-1].end() :].strip()
    if not body:
        return text
    try:
        complete = bool(ast.parse(body).body)
    except SyntaxError:
        complete = False
    if complete or (
        "#include" in body and body.count("{") > 0 and body.count("{") == body.count("}")
    ):
        return text.rstrip() + "\n```"
    return text


@closes_lanes
def _specialist_output_incomplete(text: str, metadata: dict) -> bool:
    """Keep cut-off generations on the architect synthesis path."""
    return (
        metadata.get("finish_reason") == "length"
        or metadata.get("completion_reason") == "length"
        or "[... truncated at " in text
        or len(re.findall(r"^\s*```", text, re.MULTILINE)) % 2 == 1
    )


_VERIFIED_FAST_EXIT_DISCOVERY_RE = re.compile(
    r"\b(?:map\s+the\s+open\s+questions|identify\s+the\s+files|file\s+relationships"
    r"|missing\s+evidence|discovery\s+only|do\s+not\s+propose\s+a\s+solution"
    r"|subtask\s+\d|part\s+1\s+of)\b",
    re.IGNORECASE,
)


def _is_verified_standalone_specialist_result(
    *,
    loop: int,
    brief: str,
    delegate_to: str,
    report: str,
    specialist_tools: int,
    specialist_infer_meta: dict,
) -> bool:
    """Wave AZ-3: skip the CPU architect rubber-stamp for REPL-verified specialist answers."""
    if os.environ.get("ORCHESTRATOR_DELEGATION_VERIFIED_FAST_EXIT", "1") == "0":
        return False
    meta = specialist_infer_meta or {}
    return bool(
        loop == 0
        and delegate_to in {"coder_escalation", "worker_general"}
        and isinstance(report, str)
        and report.strip()
        and not report.startswith(("[ERROR:", "[Delegation timeout"))
        and not _specialist_output_incomplete(report, meta)
        and meta.get("verified_clean") is True
        and not _VERIFIED_FAST_EXIT_DISCOVERY_RE.search(brief or "")
    )


def _answer_linked_check(prompt: str, report: str) -> bool:
    """Deterministic answer-linked verification; False forces architect synthesis."""
    from src.api.routes.chat_pipeline.adoption import is_adoptable_answer
    from src.verification.deterministic_cascade import (
        DEFAULT_CHECKS,
        CheckResult,
    )

    if not is_adoptable_answer(report):
        return False
    try:
        for check in DEFAULT_CHECKS:
            if check.network:
                continue
            if check.run(prompt or "", report, None) is CheckResult.FAIL:
                return False
    except Exception:
        return True
    return True


def _is_coding_task(question: str) -> bool:
    return any(
        signal in question.lower()
        for signal in (
            "sample input",
            "input format",
            "output format",
            "stdin",
            "write a python",
            "implement",
            "algorithm",
            "write code",
        )
    )


def _has_solution_code(text: str) -> bool:
    """Recognize runnable code without accepting a fenced prose preamble."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    for candidate in blocks or [text]:
        try:
            body = ast.parse(candidate.strip()).body
        except SyntaxError:
            # Preserve non-Python specialist solutions, e.g. C++.
            if re.search(r"^\s*#include\s*[<\"]", candidate, re.MULTILINE):
                return True
            continue
        for statement in body:
            if not isinstance(statement, ast.Expr):
                return True
            value = statement.value
            if isinstance(value, ast.Call):
                if isinstance(value.func, ast.Name) and value.func.id == "FINAL":
                    if value.args and isinstance(value.args[0], ast.Constant):
                        if isinstance(value.args[0].value, str) and _has_solution_code(
                            value.args[0].value
                        ):
                            return True
                    continue
                return True
    return False


@closes_lanes
def _run_specialist_loop(
    question: str,
    context: str,
    brief: str,
    delegate_to: str,
    delegate_mode: str,
    primitives: "LLMPrimitives",
    tool_registry: "Any | None",
    time_budget_s: float | None = None,
    tool_context: dict | None = None,
) -> SpecialistResult:
    """Run specialist delegation execution loop (Phase B).

    Returns:
        (report, tool_invocations, tools_called, tool_timings, timed_out,
        report_rescued, inference_metadata, repl_turn_errors)
    """
    from src.prompt_builders import (
        build_root_lm_prompt,
        extract_code_from_response,
        auto_wrap_final,
    )
    from src.prompt_builders.builder import build_corpus_context
    import hashlib

    tools_called: list[str] = []
    phase_tool_timings: list[dict] = []
    timed_out = False
    report_rescued = False
    infer_meta_last: dict[str, Any] = {}
    repl_turn_errors: list[dict] = []  # Per-turn error tracking for observability
    cfg = _delegation_config()

    # Both react and repl modes use the same REPL loop
    # (react = structured_mode=True, repl = structured_mode=False)
    structured = delegate_mode == "react"
    max_delegate_turns = (
        cfg.specialist_max_turns_react
        if delegate_mode == "react"
        else cfg.specialist_max_turns_repl
    )
    specialist_turn_cap = _delegation_specialist_turn_token_cap(
        delegate_mode=delegate_mode,
        question=question,
        brief=brief,
        delegate_to=delegate_to,
        cfg=cfg,
    )
    # Competitive programming tasks need more specialist time
    _is_coding = _is_coding_task(question)
    _specialist_cap = cfg.specialist_max_seconds * 2.5 if _is_coding else cfg.specialist_max_seconds
    specialist_time_budget_s = (
        min(_specialist_cap, float(time_budget_s)) if time_budget_s is not None else _specialist_cap
    )
    from .esc_control_packet import arm1_enabled, recipient_token_counter

    packet_on = arm1_enabled()
    packet_counter = recipient_token_counter(primitives, delegate_to) if packet_on else None
    q_for_specialist = question if packet_on else _trim_block(question, cfg.specialist_question_chars)
    brief_for_specialist = brief if packet_on else _trim_block(brief, cfg.specialist_brief_chars)
    ctx_for_specialist = context if packet_on else _trim_block(context, cfg.specialist_context_chars)
    specialist_started = time.perf_counter()
    deleg_repl: Any = None
    _dcp_prior_telemetry: dict[str, Any] = {}
    _dcp_seed_telemetry: dict[str, Any] = {}
    _post_seed_exp_events = 0
    _seed_discovery_calls = 0
    try:
        deleg_repl = REPLEnvironment(
            context=(
                f"{brief_for_specialist}\n\nContext:\n{ctx_for_specialist}"
                if ctx_for_specialist
                else brief_for_specialist
            ),
            llm_primitives=primitives,
            tool_registry=tool_registry,
            role=delegate_to,
            structured_mode=structured,
            tool_context=tool_context,
        )
        deleg_last_output = ""
        deleg_last_error = ""
        _prev_code_hash = ""  # dedup guard
        # Build specialist task: full question + architect's brief as
        # design guidance.  Previously only the brief was passed, so the
        # specialist never saw the actual problem (constraints, examples,
        # method signatures).
        specialist_task = f"{q_for_specialist}\n\n## Architect guidance\n{brief_for_specialist}"
        # Retrieve corpus context once for the delegation (turn 0 only)
        corpus_ctx = (
            build_corpus_context(
                role=delegate_to,
                task_description=q_for_specialist,
                task_id=primitives.get_request_task_id(),
                request_id=primitives.get_request_id(),
            )
            if cfg.specialist_corpus_context
            else ""
        )

        # DCP-4 (J7): advisory pre-assembled code bundle (flag-gated, default off).
        # No-op (returns corpus_ctx unchanged) when dcp_pre_assembly is off; otherwise seeds
        # the specialist with relevant code via the same ColGREP the REPL uses reactively.
        def _dcp_code_search(q: str, limit: int = 20):
            nonlocal _seed_discovery_calls
            _seed_discovery_calls += 1
            return deleg_repl._code_search(q, limit=limit)  # noqa: SLF001

        corpus_ctx = _maybe_dcp_seed_context(
            q_for_specialist,
            code_search_fn=_dcp_code_search,
            base_ctx=corpus_ctx,
            telemetry_out=_dcp_prior_telemetry,
            seed_telemetry_out=_dcp_seed_telemetry,
        )
        _post_seed_exp_events = len(
            getattr(getattr(deleg_repl, "_exploration_log", None), "events", None) or []
        )
        if _dcp_prior_telemetry:
            phase_tool_timings.append(
                {
                    "tool_name": "_dcp_prior_decisions",
                    "dcp_prior_decisions": _dcp_prior_telemetry,
                }
            )

        params = inspect.signature(primitives.llm_call).parameters
        specialist_supports_system = "system_prompt" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        for _turn in range(max_delegate_turns):
            elapsed_s = time.perf_counter() - specialist_started
            if elapsed_s >= specialist_time_budget_s:
                log.warning(
                    "Specialist loop timeout: role=%s mode=%s turns=%d elapsed=%.1fs budget=%.1fs",
                    delegate_to,
                    delegate_mode,
                    _turn,
                    elapsed_s,
                    specialist_time_budget_s,
                )
                timed_out = True
                report = (deleg_last_output or "").strip()
                if report.lower() in {"", "[no output]", "observation: [no output]"}:
                    report = (
                        f"[Delegation timeout after {_turn} turn(s), {elapsed_s:.1f}s. "
                        f"Specialist role={delegate_to}, mode={delegate_mode}. "
                        f"Brief={brief[:160]}]"
                    )
                break
            deleg_system_prompt = None
            if cfg.compact_specialist_prompt:
                deleg_prompt = _build_compact_specialist_prompt(
                    delegate_to=delegate_to,
                    question=q_for_specialist,
                    brief=brief_for_specialist,
                    turn=_turn,
                    last_output=deleg_last_output,
                    last_error=deleg_last_error,
                    is_coding=_is_coding,
                    ctx_for_specialist=ctx_for_specialist,
                    corpus_ctx=corpus_ctx,
                    count_tokens=packet_counter,
                    separate_system=(
                        delegate_to == "coder_escalation"
                        and _is_coding
                        and specialist_supports_system
                    ),
                )
                if isinstance(deleg_prompt, tuple):
                    deleg_system_prompt, deleg_prompt = deleg_prompt
            else:
                repl_state = deleg_repl.get_state()
                deleg_prompt = build_root_lm_prompt(
                    state=repl_state,
                    original_prompt=specialist_task,
                    last_output=deleg_last_output,
                    last_error=deleg_last_error,
                    turn=_turn,
                    corpus_context=corpus_ctx if _turn == 0 else "",
                )
            _final_re = re.compile(
                r"""FINAL\(\s*(?:'{3}(.+?)'{3}|"{3}(.+?)"{3}|(?!'{2}|"{2})["'](.+?)["']|(?!'{3}|"{3})(\S+?))\s*\)""",
                re.DOTALL,
            )
            _call_re = re.compile(
                r'CALL\s*\(\s*"[^"]+"\s*(?:,\s*\w+\s*=\s*(?:"[^"]*"|\'[^\']*\'|\d+|True|False|None))*\s*\)',
            )
            primitives._early_stop_check = _repl_early_stop(_final_re, _call_re)
            llm_started = time.perf_counter()
            try:
                scope = nullcontext()
                if (
                    delegate_to == "coder_escalation"
                    and _is_coding
                    and specialist_turn_cap >= 2048
                    and not current_thinking_controls()
                ):
                    env_val = (
                        os.environ.get("ORCHESTRATOR_CODER_DELEGATION_THINKING", "").strip().lower()
                    )
                    override = _coder_reasoning_override(specialist_turn_cap)
                    if override is not None:
                        scope = thinking_controls_scope(**override)
                    elif env_val in {"0", "false", "off"}:
                        scope = thinking_controls_scope(enable_thinking=False)
                    elif env_val in {"1", "true", "on"}:
                        scope = thinking_controls_scope(
                            enable_thinking=True,
                            reasoning_budget_tokens=min(1536, specialist_turn_cap // 2),
                        )
                    else:
                        scope = thinking_controls_scope(
                            enable_thinking=True,
                            reasoning_budget_tokens=min(768, specialist_turn_cap // 4),
                        )
                with scope:
                    code = primitives.llm_call(
                        deleg_prompt,
                        role=delegate_to,
                        stop_sequences=["\n```\n"],
                        n_tokens=specialist_turn_cap,
                        **({"system_prompt": deleg_system_prompt} if deleg_system_prompt else {}),
                    )
            finally:
                primitives._early_stop_check = None
            llm_elapsed_ms = (time.perf_counter() - llm_started) * 1000
            # TD-21.33: `primitives.llm_call` above and this read are in the SAME synchronous
            # call (no thread/task boundary crossed), so the per-call-safe ContextVar getter
            # applies cleanly -- unlike `_last_inference_meta`, a concurrent request against
            # this same (possibly shared) instance can never clobber it between the two lines.
            # Runtime `isinstance` (not the `TYPE_CHECKING`-only import above) so a test double
            # that is not a real `LLMPrimitives` keeps its pre-existing exact behavior.
            from src.llm_primitives import LLMPrimitives as _LLMPrimitivesRT

            _meta_val = (
                primitives.get_last_inference_meta()
                if isinstance(primitives, _LLMPrimitivesRT)
                else getattr(primitives, "_last_inference_meta", None)
            )
            infer_meta_last = dict(_meta_val or {})
            if infer_meta_last:
                infer_meta_last["llm_elapsed_ms"] = round(llm_elapsed_ms, 1)
            raw_deleg_output = code
            if cfg.trace_enabled:
                log.warning(
                    "Delegation trace turn=%d role=%s mode=%s prompt_chars=%d raw_chars=%d llm_ms=%.1f infer=%s",
                    _turn,
                    delegate_to,
                    delegate_mode,
                    len(deleg_prompt),
                    len(raw_deleg_output or ""),
                    llm_elapsed_ms,
                    infer_meta_last,
                )
            raw_deleg_output = _repair_stop_stripped_fence(raw_deleg_output, infer_meta_last)
            code = raw_deleg_output
            if _specialist_output_incomplete(raw_deleg_output, infer_meta_last):
                report = raw_deleg_output.strip()
                break  # Synthesize partial evidence; never execute cut-off code.
            if _is_coding and not _has_solution_code(raw_deleg_output):
                deleg_last_error = (
                    "Your previous response contained no executable code. Output ONLY the "
                    "complete runnable solution inside a ```python code block (or FINAL(code)) "
                    "with no preamble."
                )
                deleg_last_output = ""
                report = "[ERROR: Specialist returned no executable code]"
                report_rescued = False
                repl_turn_errors.append({"turn": _turn, "error": "no_executable_code"})
                continue
            code = extract_code_from_response(code)
            code = auto_wrap_final(code)
            if cfg.trace_enabled:
                log.warning(
                    "Delegation trace turn=%d extracted_code_chars=%d has_final=%s",
                    _turn,
                    len(code or ""),
                    "FINAL(" in (code or ""),
                )
            # Dedup guard: if coder generates identical code twice in a
            # row, inject an error to break the loop instead of wasting
            # another turn on the same silent execution.
            _raw_leak = (
                is_raw_tool_call_leak(raw_deleg_output)
                and "CALL(" not in code
                and "FINAL(" not in code
            )
            _code_hash = hashlib.sha256(code.encode()).hexdigest()
            if _code_hash == _prev_code_hash:
                # Identical code won't produce a different result — stop looping.
                # Return the raw output as a rescued report instead of burning
                # another LLM call that will likely repeat the same code again.
                repl_turn_errors.append({"turn": _turn, "error": "dedup_identical_code"})
                if _raw_leak:
                    break
                report = (raw_deleg_output or deleg_last_output or "").strip()
                if report:
                    report_rescued = True
                    log.info(
                        "Dedup guard: identical code on turn %d, returning existing output as report (%d chars)",
                        _turn,
                        len(report),
                    )
                break
            _prev_code_hash = _code_hash
            if _raw_leak:
                repl_turn_errors.append({"turn": _turn, "error": "raw_tool_call_leak"})
                deleg_last_error = (
                    "Do NOT emit <tool_call> or <function=...> markup. Write Python "
                    "directly (using CALL(...) for tools) and call FINAL(answer)."
                )
                continue
            # Prose report rescue: specialist answered in prose without
            # code or FINAL().  In delegation, the specialist's prose IS
            # the investigation report — return it to the architect for
            # synthesis instead of discarding it or looping.
            if "FINAL(" not in code and not any(
                ln.strip()
                and not ln.strip().startswith("#")
                and any(
                    ln.strip().startswith(kw)
                    for kw in (
                        "def ",
                        "class ",
                        "for ",
                        "while ",
                        "if ",
                        "try:",
                        "print(",
                        "result =",
                        "answer =",
                    )
                )
                for ln in code.split("\n")
            ):
                # No executable code found — treat raw prose as report
                report = raw_deleg_output.strip()
                if report:
                    report_rescued = True
                    log.info(
                        "Delegation prose report (turn %d): %d chars returned to architect",
                        _turn,
                        len(report),
                    )
                    break
            # Code-report rescue: specialist returned substantial code/design
            # text but omitted FINAL(). For delegation we need a report, not
            # necessarily an executed terminal value. Accept it directly to
            # avoid repeated 30s generation loops that only attempt FINAL().
            _has_blocked_input = "input()" in code and "CALL(" not in code
            non_comment_lines = [
                ln for ln in code.split("\n") if ln.strip() and not ln.strip().startswith("#")
            ]
            if _has_blocked_input and _is_coding and len(non_comment_lines) >= 6:
                try:
                    ast.parse(code)
                except SyntaxError:
                    pass
                else:
                    if _has_solution_code(raw_deleg_output) and (
                        "sys.stdin" in code or "def " in code or "if __name__" in code
                    ):
                        _has_blocked_input = False
            if "FINAL(" not in code and not _has_blocked_input:
                if len(non_comment_lines) >= 6 or len(code.strip()) >= 400:
                    report = raw_deleg_output.strip() or code.strip()
                    if report:
                        report_rescued = True
                        log.info(
                            "Delegation code report rescue (turn %d): %d chars returned to architect",
                            _turn,
                            len(report),
                        )
                        break
            # Comment-only guard
            if all(not ln.strip() or ln.strip().startswith("#") for ln in code.split("\n")):
                deleg_last_error = (
                    "Your output was all comments — no executable code ran. "
                    "Write Python code that computes the answer and call FINAL(answer)."
                )
                repl_turn_errors.append({"turn": _turn, "error": "comment_only"})
                deleg_last_output = ""
                continue
            exec_started = time.perf_counter()
            result = deleg_repl.execute(code)
            exec_elapsed_ms = (time.perf_counter() - exec_started) * 1000
            if cfg.trace_enabled:
                log.warning(
                    "Delegation trace turn=%d exec_ms=%.1f is_final=%s output_chars=%d error_chars=%d",
                    _turn,
                    exec_elapsed_ms,
                    bool(getattr(result, "is_final", False)),
                    len((getattr(result, "output", "") or "")),
                    len((getattr(result, "error", "") or "")),
                )
            if result.is_final:
                report = result.final_answer or ""
                # Specialist already reached a terminal answer; return directly
                # instead of spending another architect synthesis turn.
                report_rescued = True
                # Wave AZ-3: REPL executed real code/tools and reached FINAL() cleanly.
                if not (getattr(result, "error", "") or "").strip() and report.strip():
                    _has_non_final_exec = any(
                        ln.strip()
                        and not ln.strip().startswith("#")
                        and not ln.strip().startswith("FINAL(")
                        for ln in (code or "").splitlines()
                    )
                    if (
                        _has_non_final_exec
                        or _turn > 0
                        or getattr(deleg_repl, "_tool_invocations", 0) > 0
                    ):
                        if _answer_linked_check(specialist_task, report):
                            infer_meta_last["verified_clean"] = True
                        else:
                            infer_meta_last["verified_clean"] = False
                break
            deleg_last_output = result.output or ""
            deleg_last_error = result.error or ""
            if deleg_last_error:
                # Classify the error for observability
                _err = deleg_last_error
                if "NameError" in _err:
                    _err_type = "name_error"
                elif "Unknown tool" in _err or "ValueError" in _err:
                    _err_type = "tool_error"
                elif "SyntaxError" in _err:
                    _err_type = "syntax_error"
                elif "Timeout" in _err or "timeout" in _err:
                    _err_type = "timeout"
                else:
                    _err_type = "runtime_error"
                repl_turn_errors.append(
                    {
                        "turn": _turn,
                        "error": _err_type,
                        "detail": _err[:200],
                    }
                )
        else:
            log.warning(
                "Specialist loop turn cap reached: role=%s mode=%s turns=%d",
                delegate_to,
                delegate_mode,
                max_delegate_turns,
            )
            report = deleg_repl.get_state()
        # REQUEST-LOCAL invocation records captured at the _invoke_tool chokepoint
        # (src/repl_environment/context.py). Deliberately NOT
        # deleg_repl.tool_registry.get_invocation_log(): the registry is
        # process-global (one instance per API process), so its ring interleaves
        # every concurrently served request's calls and this specialist phase was
        # attributing other requests' tools — including their web_research results,
        # which feed the Search-R1 reward pipeline below.
        for inv in list(getattr(deleg_repl, "_invoked_tools", None) or []):
            tools_called.append(inv.tool_name)
            # Estimate tool output tokens (~4 chars per token)
            _output_tokens = 0
            if inv.success and inv.result is not None:
                if isinstance(inv.result, str):
                    _output_tokens = len(inv.result) // 4
                elif isinstance(inv.result, dict):
                    _output_tokens = len(str(inv.result)) // 4
            phase_tool_timings.append(
                {
                    "tool_name": inv.tool_name,
                    "elapsed_ms": inv.elapsed_ms,
                    "success": inv.success,
                    "output_tokens": _output_tokens,
                }
            )
            # Capture web_research results for Search-R1 reward pipeline
            if (
                inv.tool_name == "web_research"
                and inv.success
                and isinstance(getattr(inv, "result", None), dict)
            ):
                wr = inv.result
                phase_tool_timings.append(
                    {
                        "tool_name": "_web_research_result",
                        "web_research_data": {
                            "success": wr.get("success", True),
                            "error": wr.get("error", ""),
                            "no_results_reason": wr.get("no_results_reason", ""),
                            "query": wr.get("query", ""),
                            "search_backend": wr.get("search_backend", ""),
                            "search_result_count": wr.get("search_result_count", 0),
                            "pages_fetched": wr.get("pages_fetched", 0),
                            "pages_synthesized": wr.get("pages_synthesized", 0),
                            "pages_irrelevant": wr.get("pages_irrelevant", 0),
                            "irrelevant_rate": wr.get("irrelevant_rate", 0.0),
                            "total_elapsed_ms": wr.get("total_elapsed_ms", 0.0),
                            "sources": [
                                {
                                    "url": s.get("url", ""),
                                    "title": s.get("title", ""),
                                    **({"relevant": s["relevant"]} if "relevant" in s else {}),
                                }
                                for s in wr.get("sources", [])
                                if isinstance(s, dict)
                            ],
                        },
                    }
                )
    except (InferenceError, ConnectionError, TimeoutError, OSError) as e:
        report = f"[Delegation failed: {e}]"
        err_text = str(e).lower()
        timed_out = any(
            marker in err_text
            for marker in ("timeout", "timed out", "deadline", "lock timeout", "cancel")
        )
        return SpecialistResult(
            report,
            0,
            tools_called,
            phase_tool_timings,
            timed_out,
            report_rescued,
            infer_meta_last,
            repl_turn_errors,
        )
    except Exception as e:
        report = f"[Delegation failed (unexpected): {e}]"
        return SpecialistResult(
            report,
            0,
            tools_called,
            phase_tool_timings,
            timed_out,
            report_rescued,
            infer_meta_last,
            repl_turn_errors,
        )
    finally:
        if _dcp_seed_telemetry:
            _dcp_seed_telemetry["reactive_search_read_calls"] = _count_reactive_search_read_calls(
                deleg_repl,
                post_seed_exp_idx=_post_seed_exp_events,
            )
            _dcp_seed_telemetry["dcp_seed_discovery_calls"] = _seed_discovery_calls
            phase_tool_timings.append(
                {
                    "tool_name": "_dcp_seed_telemetry",
                    "dcp_seed_telemetry": _dcp_seed_telemetry,
                }
            )

    return SpecialistResult(
        report,
        deleg_repl._tool_invocations,
        tools_called,
        phase_tool_timings,
        timed_out,
        report_rescued,
        infer_meta_last,
        repl_turn_errors,
    )


def _delegation_has_image(state: Any, tool_context: dict | None, context: str) -> bool:
    for src in (tool_context, state):
        for key in ("has_image", "image_path", "image_base64", "images"):
            val = src.get(key) if isinstance(src, dict) else getattr(src, key, None)
            if val is True or (
                val
                and not isinstance(val, (bool, type(None)))
                and val is not None
                and not callable(val)
                and isinstance(val, (str, list, tuple))
            ):
                return True
    return False


def _delegation_compute_task(question: str) -> bool:
    """Allow CPU decode time and answer space for coding and computation."""
    return bool(
        re.search(
            r"\b(?:code|coding|python|program|function|implement|algorithm|math|calculate|compute|solve|equation|probability|stdin|sample input|input format|output format)\b|\d\s*[-+*/^=]",
            question,
            re.IGNORECASE,
        )
    )


def _phase_a_deadline_scope(primitives: Any, deadline_s: float):
    """WAVE-BS-1: bound Phase-A inference; tolerate primitives without request scoping."""
    if not callable(getattr(primitives, "request_context", None)) or not callable(
        getattr(primitives, "get_request_deadline_s", None)
    ):
        return nullcontext()
    try:
        return _delegation_deadline_context(primitives, deadline_s)
    except Exception as exc:  # noqa: BLE001 - deadline scoping must never break Phase-A
        log.debug("Phase-A deadline scope unavailable: %s", exc)
        return nullcontext()


def _delegation_deadline_context(primitives: "LLMPrimitives", deadline_s: float):
    """Preserve request metadata while tightening the inference deadline."""
    parent = primitives.get_request_deadline_s()
    if isinstance(parent, (int, float)):
        deadline_s = min(deadline_s, parent)
    remaining_ms = max(0, int((deadline_s - time.perf_counter()) * 1000))
    queue_ms = primitives.get_max_queue_wait_ms()
    if not isinstance(queue_ms, (int, float)):
        from src.scheduling.contention_gate import (
            _DEFAULT_BACKGROUND_WAIT_MS,
            _DEFAULT_FOREGROUND_WAIT_MS,
        )

        queue_ms = (
            _DEFAULT_BACKGROUND_WAIT_MS
            if primitives.get_request_priority() == "background"
            else _DEFAULT_FOREGROUND_WAIT_MS
        )
        queue_ms = min(queue_ms, remaining_ms)
    else:
        queue_ms = min(queue_ms, remaining_ms)
    return primitives.request_context(
        cancel_check=primitives.get_request_cancel_check(),
        deadline_s=deadline_s,
        task_id=primitives.get_request_task_id(),
        session_id=primitives.get_request_session_id(),
        request_id=primitives.get_request_id(),
        trial_id=primitives.get_request_trial_id(),
        batch_id=primitives.get_request_batch_id(),
        batch_placement_mode=primitives.get_batch_placement_mode(),
        max_queue_wait_ms=queue_ms,
        priority=primitives.get_request_priority(),
        workload_class=primitives.get_request_workload_class(),
    )


def _delegation_cache_bypassed() -> bool:
    """True for any EvalTower request (armed or unarmed fence); None = production."""
    from src.repl_environment import knowledge_fence

    return knowledge_fence.current() is not None


def _architect_delegated_answer(
    question: str,
    context: str,
    primitives: "LLMPrimitives",
    state: "Any",
    architect_role: str = "architect_general",
    max_loops: int = 3,
    force_response_on_cap: bool = True,
    tool_context: dict | None = None,
    thinking_tier: str = "",
) -> tuple[str, dict]:
    """Multi-loop architect delegation: architect decides, specialist investigates.

    Loop flow:
      1. Architect decides (answer directly or delegate)
      2. If delegate: specialist runs ReAct or REPL loop
      3. Architect synthesizes from report (or requests more)
      4. Repeat up to max_loops

    Args:
        question: The user's question.
        context: Optional context text.
        primitives: LLM primitives for inference.
        state: Application state (has tool_registry, etc.).
        architect_role: Architect role to use.
        max_loops: Maximum delegation loops.
        force_response_on_cap: If True, force architect to answer when cap reached.
            If False, return partial with needs_input flag (production mode).
        tool_context: Cascading tool-policy context for both REPLs (WS-3 no_web).

    Returns:
        Tuple of (answer_text, stats_dict).
    """
    from src.orchestration.interaction import (
        Interaction,
        InteractionTelemetry,
        SchedulerPolicy,
    )

    total_tools = 0
    all_tools_called: list[str] = []
    interaction = Interaction(
        kind="delegate",
        owner_role=architect_role,
        callee_role=architect_role,
        skill="architect_delegation",
        scheduler_policy=SchedulerPolicy.from_primitives(primitives),
        telemetry=InteractionTelemetry(
            interaction_type="delegate",
            skill="architect_delegation",
        ),
    )
    interaction.start()
    stats: dict = {
        "loops": 0,
        "phases": [],
        "specialist_output": "",
        "needs_input": False,
        "tools_used": 0,
        "delegation_events": [],
        "tool_timings": [],
        "cap_reached": False,
        "break_reason": "",
        "effective_max_loops": max_loops,
        "reentrant_depth": 0,
        "report_handles": [],
        "delegation_cache_lookups": 0,
        "delegation_cache_hits": 0,
        "delegation_cache_misses": 0,
    }

    # Optional TOON encoding for context
    toon_context = context
    if context:
        try:
            from src.services.toon_encoder import encode, is_available

            if is_available() and len(context) > 100:
                # HS-4-PB-TRUNC: no 3,000-char pre-cut; the prompt builder owns the (safety-only) ceiling.
                toon_context = encode({"ctx": context})
        except Exception as exc:
            log.debug("TOON encoding failed, using raw context: %s", exc)

    tool_registry = getattr(state, "tool_registry", None)
    reports: list[str] = []
    previous_brief_keys: set[str] = set()  # Semantic dedup: hash(brief + delegate_to)
    delegate_history: list[str] = []  # Track delegation targets for repetition guard

    # Re-entrance guard: if specialist escalates back to architect, reduce max_loops
    depth = _get_delegation_depth()
    if depth > 0:
        effective_max_loops = min(max_loops, 1)
        log.warning(
            "Re-entrant delegation detected (depth=%d), reducing max_loops %d -> %d",
            depth,
            max_loops,
            effective_max_loops,
        )
    else:
        effective_max_loops = max_loops
    stats["effective_max_loops"] = effective_max_loops
    stats["reentrant_depth"] = depth

    run = _DelegationRun(
        question=question,
        context=context,
        primitives=primitives,
        state=state,
        architect_role=architect_role,
        max_loops=effective_max_loops,
        force_response_on_cap=force_response_on_cap,
        toon_context=toon_context,
        tool_registry=tool_registry,
        interaction=interaction,
        stats=stats,
        tool_context=tool_context,
        thinking_tier=thinking_tier,
        reports=reports,
        previous_brief_keys=previous_brief_keys,
        delegate_history=delegate_history,
        total_tools=total_tools,
        all_tools_called=all_tools_called,
    )

    _delegation_local.depth = depth + 1
    try:
        cfg = _delegation_config()
        budget_s = cfg.total_max_seconds * (2.0 if _delegation_compute_task(question) else 1.0)
        if run.architect_role in DS41F_ROLES:
            budget_s = max(budget_s, PHASE_A_CPU_MIN_SECONDS)
        with _delegation_deadline_context(primitives, time.perf_counter() + budget_s):
            answer, result_stats = _architect_delegated_answer_inner(run)
        interaction.complete()
        return answer, result_stats
    except Exception:
        interaction.fail()
        raise
    finally:
        _delegation_local.depth = depth


def _architect_delegated_answer_inner(run: _DelegationRun) -> tuple[str, dict]:
    """Inner delegation loop operating on a ``_DelegationRun`` state object (A1-20)."""
    from src.prompt_builders import (
        build_architect_investigate_prompt,
        build_architect_synthesis_prompt,
    )

    question = run.question
    context = run.context
    primitives = run.primitives
    architect_role = run.architect_role
    max_loops = run.max_loops
    force_response_on_cap = run.force_response_on_cap
    toon_context = run.toon_context
    tool_registry = run.tool_registry
    reports = run.reports
    previous_brief_keys = run.previous_brief_keys
    delegate_history = run.delegate_history
    all_tools_called = run.all_tools_called
    stats = run.stats
    interaction = run.interaction
    tool_context = run.tool_context
    full_reports = run.full_reports

    cfg = _delegation_config()
    cumulative_delegate_tokens = 0
    orchestration_started = time.perf_counter()
    _is_compute_task = _delegation_compute_task(question)
    total_budget_s = cfg.total_max_seconds * (2.0 if _is_compute_task else 1.0)
    if architect_role in DS41F_ROLES:
        total_budget_s = max(
            total_budget_s,
            PHASE_A_CPU_MIN_SECONDS + _min_synthesis_remaining_s(architect_role),
        )
    delegation_deadline_s = orchestration_started + total_budget_s
    request_deadline = primitives.get_request_deadline_s()
    if isinstance(request_deadline, (int, float)):
        try:
            repair_tail_cfg = float(os.environ.get("ORCHESTRATOR_DELEGATION_REPAIR_TAIL_S", "15.0"))
        except ValueError:
            repair_tail_cfg = 15.0
        repair_tail_s = (
            max(0.0, repair_tail_cfg) if (request_deadline - orchestration_started) > 60.0 else 0.0
        )
        delegation_deadline_s = min(delegation_deadline_s, request_deadline - repair_tail_s)
    stats.setdefault("report_handles", [])
    params = inspect.signature(primitives.llm_call).parameters
    supports_system = "system_prompt" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    for loop in range(max_loops + 1):  # +1 for initial decision
        total_elapsed_s = time.perf_counter() - orchestration_started
        if time.perf_counter() >= delegation_deadline_s:
            log.warning(
                "Delegation total timeout: elapsed=%.1fs budget=%.1fs",
                total_elapsed_s,
                total_budget_s,
            )
            stats["break_reason"] = "wall_clock_budget"
            break
        synthesis_role = architect_role
        if loop > 0:
            _min_synth_s = _min_synthesis_remaining_s(architect_role)
            _remaining_s = delegation_deadline_s - time.perf_counter()
            if (
                _remaining_s < _min_synth_s
                and _latest_clean_report(full_reports) is not None
                and _gpu_fast_synthesis_available(architect_role, _remaining_s)
            ):
                log.warning(
                    "CPU DS41F synthesis margin short (%.1fs < %.1fs): GPU fast synthesis via architect_critic",
                    _remaining_s,
                    _min_synth_s,
                )
                stats["fast_synthesis_fallback"] = True
                stats["fast_synthesis_reason"] = "margin_short"
                synthesis_role = "architect_critic"
            elif (
                architect_role in DS41F_ROLES
                and _latest_clean_report(full_reports) is not None
                and (_offload_depth := synthesis_queue_offload_depth()) > 0
                and _gpu_fast_synthesis_available(architect_role, _remaining_s)
                and _live_architect_queue_depth(
                    architect_role, state=run.state, primitives=primitives
                )
                >= _offload_depth
            ):
                log.info(
                    "CPU DS41F queue congested (depth>=%d): GPU synthesis via architect_critic",
                    _offload_depth,
                )
                stats["fast_synthesis_fallback"] = True
                stats["fast_synthesis_reason"] = "queue_congested"
                synthesis_role = "architect_critic"
            elif _remaining_s < _min_synth_s and _latest_clean_report(full_reports) is not None:
                log.warning(
                    "Skipping architect synthesis loop %d: %.1fs remaining < %.1fs margin; "
                    "preserving clean specialist report",
                    loop,
                    _remaining_s,
                    _min_synth_s,
                )
                stats["break_reason"] = "deadline_margin_preserve_report"
                break
        phase_start = time.perf_counter()

        # ── Phase A: Architect call with computation REPL ──
        if loop == 0:
            prompt_text = build_architect_investigate_prompt(
                question,
                toon_context,
                separate_system=architect_role in DS41F_ROLES and supports_system,
            )
        else:
            report = reports[-1] if reports else ""
            prompt_text = build_architect_synthesis_prompt(
                question,
                report,
                loop,
                max_loops,
                **(
                    {"separate_system": synthesis_role in DS41F_ROLES and supports_system}
                    if "separate_system"
                    in inspect.signature(build_architect_synthesis_prompt).parameters
                    else {}
                ),
            )

        _phase_a_tele: dict = {}
        # WAVE-BS-1: a single Phase-A call may use at most a fixed share of the
        # total delegation budget, so one turn cannot hang for minutes.
        phase_a_budget_s = cfg.total_max_seconds * PHASE_A_BUDGET_FRACTION
        if synthesis_role in DS41F_ROLES:
            phase_a_budget_s = max(phase_a_budget_s, PHASE_A_CPU_MIN_SECONDS)
        phase_a_deadline_s = min(
            delegation_deadline_s,
            time.perf_counter() + phase_a_budget_s,
        )
        with _phase_a_deadline_scope(primitives, phase_a_deadline_s):
            decision_result = _run_architect_decision(
                prompt_text,
                question,
                primitives,
                synthesis_role,
                tool_registry,
                tool_context=tool_context,
                synthesis=loop > 0,
                telemetry=_phase_a_tele,
                thinking_tier=run.thinking_tier,
                state=run.state,
            )
        if _phase_a_tele.get("ds41f_thinking_profile"):
            stats.setdefault("ds41f_thinking_profiles", []).append(
                _phase_a_tele["ds41f_thinking_profile"]
            )
        if _phase_a_tele.get("phase_a_typed_decision"):
            stats.setdefault("phase_a_typed_decision", []).extend(
                _phase_a_tele["phase_a_typed_decision"]
            )
        if _phase_a_tele:
            stats["python_executions"] = int(stats.get("python_executions", 0)) + int(
                _phase_a_tele.get("python_executions", 0)
            )
        phase_a_failure_detail = "ArchitectError; unknown"
        if len(decision_result) == 3:
            # Backward-compatible path for tests/patches that still mock the legacy tuple.
            arch_response, computation_turns, arch_tools = decision_result
            phase_a_failure_reason = None
        elif len(decision_result) == 4:
            arch_response, computation_turns, arch_tools, phase_a_failure_reason = decision_result
        else:
            (
                arch_response,
                computation_turns,
                arch_tools,
                phase_a_failure_reason,
                phase_a_failure_detail,
            ) = decision_result
        run.total_tools += arch_tools

        if (
            arch_response is None
            and loop > 0
            and synthesis_role in DS41F_ROLES
            and (
                phase_a_failure_reason in ("deadline_exceeded", "timeout")
                or "admission_queue_timeout" in str(phase_a_failure_detail)
                or "timeout" in str(phase_a_failure_detail).lower()
            )
        ):
            _rescue_remaining_s = delegation_deadline_s - time.perf_counter()
            if _gpu_fast_synthesis_available(
                architect_role, _rescue_remaining_s, min_remaining_s=15.0
            ):
                log.warning("Synthesis timeout on %s: rescuing via architect_critic", synthesis_role)
                _rescue_prompt = build_architect_synthesis_prompt(
                    question,
                    reports[-1] if reports else "",
                    loop,
                    max_loops,
                    **(
                        {"separate_system": False}
                        if "separate_system"
                        in inspect.signature(build_architect_synthesis_prompt).parameters
                        else {}
                    ),
                )
                with _phase_a_deadline_scope(
                    primitives, min(delegation_deadline_s, time.perf_counter() + 60.0)
                ):
                    _rescue = _run_architect_decision(
                        _rescue_prompt,
                        question,
                        primitives,
                        "architect_critic",
                        tool_registry,
                        tool_context=tool_context,
                        synthesis=True,
                        telemetry=_phase_a_tele,
                        thinking_tier=run.thinking_tier,
                        state=run.state,
                    )
                if _rescue and _rescue[0] is not None:
                    arch_response, computation_turns, _r_tools = _rescue[0], _rescue[1], _rescue[2]
                    run.total_tools += _r_tools
                    synthesis_role = "architect_critic"
                    stats["fast_synthesis_fallback"] = True
                    stats["fast_synthesis_reason"] = "timeout_rescue"
                    phase_a_failure_reason = None
                    phase_a_failure_detail = ""

        if arch_response is None:
            # Early error return
            stats["break_reason"] = phase_a_failure_reason or "pre_delegation_architect_error"
            stats["phases"].append(
                {
                    "loop": loop,
                    "phase": "A",
                    "ms": round((time.perf_counter() - phase_start) * 1000),
                    "decision": "error",
                    "computation_turns": computation_turns,
                }
            )
            stats["failure_detail"] = phase_a_failure_detail
            if full_reports:
                return full_reports[-1], stats
            return _delegation_error(
                stats["break_reason"],
                phase_a_failure_detail,
                time.perf_counter() - orchestration_started,
            ), stats

        phase_a_ms = (time.perf_counter() - phase_start) * 1000
        # TD-21.4: fish first (unchanged behaviour on a clean parse); repair
        # on a miss instead of ever serving unparsed prose to the user or
        # silently clamping an unrecognized delegate_to/delegate_mode.
        decision = resolve_architect_decision(
            arch_response,
            primitives=primitives,
            architect_role=synthesis_role,
        )
        decision_answer = str(decision.get("answer", "") or "").strip()
        if decision["mode"] == "direct" and (
            _is_empty_direct(f"D|{decision_answer}")
            or _looks_like_architect_brief(decision_answer)
            or _has_dsml_markup(decision_answer)
        ):
            # WAVE-BS-1: an architect brief / tool markup / empty payload is
            # never a final answer -- surface as an error for the repair path.
            log.warning(
                "[architect-leak] direct answer is a brief/markup/empty (%d chars); erroring",
                len(decision_answer),
            )
            decision = dict(decision)
            decision["answer"] = "[ERROR: architect decision leaked a delegation brief or markup]"
            decision_answer = decision["answer"]
        _handoff_body = arch_response.strip() if isinstance(arch_response, str) else ""
        if _handoff_body.startswith("D|"):
            _handoff_body = _handoff_body[2:].strip()
        if (
            decision["mode"] == "direct"
            and decision_answer.startswith("[ERROR:")
            and _truncated_proof_handoff_enabled()
            and loop == 0
            and not full_reports
            and "coder_escalation" in _valid_delegate_roles()
            and len(_handoff_body) >= 200
            and not _handoff_body.startswith(("[ERROR:", "I|", "{"))
        ):
            log.info(
                "[architect-handoff] converting truncated/unframed architect derivation "
                "(%d chars) to coder_escalation repl",
                len(_handoff_body),
            )
            decision = {
                "mode": "investigate",
                "answer": "",
                "brief": "Complete and verify the architect's partial derivation in Python/SymPy "
                "and return the exact final answer:\n" + _handoff_body[-1600:],
                "delegate_to": "coder_escalation",
                "delegate_mode": "repl",
            }
            decision_answer = ""
        if decision["mode"] == "direct" and decision_answer.startswith("[ERROR:"):
            stats["break_reason"] = _classify_failure_reason(RuntimeError(decision_answer))
            stats["phases"].append(
                {
                    "loop": loop,
                    "phase": "A",
                    "ms": round(phase_a_ms),
                    "decision": "error",
                    "computation_turns": computation_turns,
                }
            )
            stats["failure_detail"] = _failure_detail(decision_answer, in_band=True)
            if full_reports:
                return full_reports[-1], stats
            return _delegation_error(
                stats["break_reason"],
                stats["failure_detail"],
                time.perf_counter() - orchestration_started,
            ), stats
        stats["phases"].append(
            {
                "loop": loop,
                "phase": "A",
                "ms": round(phase_a_ms),
                "decision": decision["mode"],
                "computation_turns": computation_turns,
            }
        )

        log.info(
            f"Architect loop {loop}: {decision['mode']} ({phase_a_ms:.0f}ms, {computation_turns} turns)"
        )

        decision = _apply_decision_guards(decision, question, loop, primitives, architect_role)

        # ── Direct/final answer ──
        if decision["mode"] == "direct":
            answer = decision["answer"]
            # An approval placeholder supplies no verified user-facing answer.
            if answer.lower().strip().startswith("approved") and stats["specialist_output"]:
                stats["break_reason"] = "unverified_approval"
                break
            run.finalize_tool_stats(loop)
            return answer, stats

        # ── Last-loop guard: skip specialist, go to forced synthesis ──
        # Running the specialist on the final iteration wastes hundreds of
        # seconds and the result is thrown away by forced synthesis anyway.
        if loop >= max_loops:
            log.info(
                "Architect still wants to investigate on last loop (%d), forcing synthesis", loop
            )
            stats["break_reason"] = "max_loops"
            break

        # ── Phase B: Specialist execution ──
        brief = decision["brief"]
        _urls = getattr(primitives, "server_urls", None) or getattr(primitives, "_backends", None)
        delegate_to = _sanitize_delegate_role(
            decision["delegate_to"],
            has_image=_delegation_has_image(run.state, tool_context, context),
            available_roles=set(_urls) if isinstance(_urls, dict) and _urls else None,
        )
        delegate_mode = decision["delegate_mode"]

        # Typed delegate_compute: worker_fast/frontdoor pass through (not vision, so
        # _sanitize_delegate_role leaves them); enforce hop cap and attach telemetry.
        if decision.get("compute_kind"):
            from src.api.routes.chat_delegation_compute import MAX_COMPUTE_HOPS

            _hops = int(stats.get("compute_hops", 0))
            if _hops >= MAX_COMPUTE_HOPS:
                stats["break_reason"] = "compute_hop_cap"
                break
            stats["compute_hops"] = _hops + 1
            stats.setdefault("compute_calls", []).append(
                {"kind": decision["compute_kind"], "target": delegate_to}
            )

        # ── Loop guard 1: Semantic dedup ──
        # Hash brief + delegate_to as combined key. Architect rephrasing
        # the same brief to a different target still gets caught because
        # we also check target repetition separately (guard 3).
        brief_key = _hashlib.sha256(
            f"{brief.strip().lower()[:DELEGATION_BRIEF_KEY_LEN]}|{delegate_to}".encode()
        ).hexdigest()
        if brief_key in previous_brief_keys:
            log.warning(
                "Semantic dedup: duplicate brief+target (loop %d, target=%s), forcing synthesis",
                loop,
                delegate_to,
            )
            stats["break_reason"] = "semantic_dedup"
            break
        previous_brief_keys.add(brief_key)

        # ── Loop guard 2: Max cumulative tokens ──
        if cumulative_delegate_tokens > DELEGATION_MAX_TOTAL_TOKENS:
            log.warning(
                "Token budget exceeded: %d > %d tokens across delegation loops, forcing synthesis",
                cumulative_delegate_tokens,
                DELEGATION_MAX_TOTAL_TOKENS,
            )
            stats["break_reason"] = "token_budget"
            break

        # ── Loop guard 3: Role repetition ──
        # If architect delegates to the same role N consecutive times, force synthesis.
        delegate_history.append(delegate_to)
        if len(delegate_history) >= DELEGATION_MAX_SAME_TARGET:
            recent = delegate_history[-DELEGATION_MAX_SAME_TARGET:]
            if all(r == delegate_to for r in recent):
                log.warning(
                    "Role repetition guard: %s delegated %d consecutive times, forcing synthesis",
                    delegate_to,
                    DELEGATION_MAX_SAME_TARGET,
                )
                stats["break_reason"] = "role_repetition"
                break

        log.info(f"Delegating to {delegate_to} (mode={delegate_mode}): {brief[:100]}...")

        phase_b_start = time.perf_counter()
        tokens_before = primitives.total_tokens_generated
        remaining_budget_s = delegation_deadline_s - time.perf_counter()
        specialist_cap_s = cfg.specialist_max_seconds * (2.5 if _is_compute_task else 1.0)
        specialist_budget_s = min(specialist_cap_s, max(0.0, remaining_budget_s))
        if specialist_budget_s <= 0:
            stats["break_reason"] = "wall_clock_budget"
            break

        # ── Delegation result cache: check before running specialist ──
        from src.delegation_cache import get_delegation_cache as _get_deleg_cache

        _deleg_cache = _get_deleg_cache()
        _cache_key = _deleg_cache.make_key(brief, delegate_to)
        phase_tool_timings: list[dict] = []
        specialist_repl_errors: list[dict] = []
        _cache_bypassed = _delegation_cache_bypassed()
        _cached = None
        if _cache_bypassed:
            stats["delegation_cache_bypassed"] = True
        else:
            stats["delegation_cache_lookups"] = (
                int(stats.get("delegation_cache_lookups", 0) or 0) + 1
            )
            # Legacy cache entries contain only the loop-compressed text. They
            # cannot safely stand in for the original user-facing report.
            _cached = _deleg_cache.get(_cache_key, require_full_report=True)
            if _cached is not None and not getattr(_cached, "full_report", None):
                _cached = None
        if _cached is not None:
            report = _cached.report
            report_for_loop = report
            final_report = report
            full_report = _cached.full_report
            report_handle = _cached.report_handle
            specialist_timed_out = False
            report_rescued = False
            specialist_infer_meta: dict = {}
            if report_handle:
                stats["report_handles"].append(report_handle)
            stats["delegation_cache_hits"] = int(stats.get("delegation_cache_hits", 0) or 0) + 1
            log.info(
                "Delegation cache hit (loop %d, target=%s, age=%.0fs)",
                loop,
                delegate_to,
                _cached.age_seconds,
            )
        else:
            if not _cache_bypassed:
                stats["delegation_cache_misses"] = (
                    int(stats.get("delegation_cache_misses", 0) or 0) + 1
                )
            specialist_deadline_s = min(
                delegation_deadline_s, time.perf_counter() + specialist_budget_s
            )
            with _delegation_deadline_context(primitives, specialist_deadline_s):
                (
                    report,
                    deleg_tools,
                    deleg_tools_called,
                    phase_tool_timings,
                    specialist_timed_out,
                    report_rescued,
                    specialist_infer_meta,
                    specialist_repl_errors,
                ) = _run_specialist_loop(
                    question,
                    context,
                    brief,
                    delegate_to,
                    delegate_mode,
                    primitives,
                    tool_registry,
                    time_budget_s=specialist_budget_s,
                    tool_context=tool_context,
                )
            run.total_tools += deleg_tools
            all_tools_called.extend(deleg_tools_called)
            full_report = report
            # Rescued reports are returned in full, so skip the (discarded)
            # summarization call; the report handle is still persisted.
            report_for_loop, report_handle = _compress_report_for_loop(
                report,
                question,
                primitives,
                delegate_to,
                skip_summary=report_rescued,
            )
            final_report = full_report if report_rescued else report_for_loop
            _audit_delegation_fidelity(full_report, final_report, delegate_to)
            if report_handle:
                stats["report_handles"].append(report_handle)

            # Store in cache for future reuse (skip failed/error reports)
            cache_report = final_report
            if (
                not _cache_bypassed
                and cache_report
                and not cache_report.startswith(("[ERROR", "[Delegation failed"))
            ):
                delegate_tokens_for_cache = primitives.total_tokens_generated - tokens_before
                _deleg_cache.put(
                    _cache_key,
                    cache_report,
                    delegate_to,
                    tokens_used=delegate_tokens_for_cache,
                    report_handle=report_handle,
                    full_report=full_report,
                )

        phase_b_ms = (time.perf_counter() - phase_b_start) * 1000
        delegate_tokens = primitives.total_tokens_generated - tokens_before
        cumulative_delegate_tokens += delegate_tokens
        reports.append(report_for_loop)
        full_reports.append(full_report)
        stats["specialist_output"] = full_report
        stats["phases"].append(
            {
                "loop": loop,
                "phase": "B",
                "ms": round(phase_b_ms),
                "delegate_to": delegate_to,
                "delegate_mode": delegate_mode,
            }
        )
        filtered_tool_timings: list[dict] = []
        for timing_entry in phase_tool_timings:
            if (
                isinstance(timing_entry, dict)
                and timing_entry.get("tool_name") == "_dcp_prior_decisions"
                and isinstance(timing_entry.get("dcp_prior_decisions"), dict)
            ):
                stats["dcp_prior_decisions"] = dict(timing_entry["dcp_prior_decisions"])
            elif (
                isinstance(timing_entry, dict)
                and timing_entry.get("tool_name") == "_dcp_seed_telemetry"
                and isinstance(timing_entry.get("dcp_seed_telemetry"), dict)
            ):
                _accumulate_dcp_seed_stats(stats, timing_entry["dcp_seed_telemetry"])
            else:
                filtered_tool_timings.append(timing_entry)
        stats["tool_timings"].extend(filtered_tool_timings)
        # Delegation telemetry
        report_text = final_report or ""
        failed_prefixes = (
            "[ERROR",
            "[Delegation failed",
            "[Delegation timeout",
            "[Investigation failed",
            "[REPL delegation failed",
        )
        success = bool(report_text) and not report_text.startswith(failed_prefixes)
        stats["delegation_events"].append(
            interaction.emit_event(
                to_role=delegate_to,
                task_summary=brief[:DELEGATION_BRIEF_KEY_LEN],
                success=success,
                elapsed_ms=round(phase_b_ms),
                tokens_generated=delegate_tokens,
                metadata={
                    "inference_meta": {
                        "transport": specialist_infer_meta.get("transport"),
                        "completion_reason": specialist_infer_meta.get("completion_reason"),
                        "prompt_ms": specialist_infer_meta.get("prompt_ms"),
                        "gen_ms": specialist_infer_meta.get("gen_ms"),
                        "first_token_ms": specialist_infer_meta.get("first_token_ms"),
                        "chunks": specialist_infer_meta.get("stream_chunks"),
                        "tokens": specialist_infer_meta.get("tokens"),
                        "llm_elapsed_ms": specialist_infer_meta.get("llm_elapsed_ms"),
                    },
                    "repl_turn_errors": specialist_repl_errors,
                },
            ).to_delegation_event_payload()
        )

        log.info(f"Specialist {delegate_to} done ({phase_b_ms:.0f}ms, {len(final_report)} chars)")

        if _is_verified_standalone_specialist_result(
            loop=loop,
            brief=brief,
            delegate_to=delegate_to,
            report=final_report,
            specialist_tools=deleg_tools if _cached is None else 0,
            specialist_infer_meta=specialist_infer_meta,
        ):
            log.info(
                "Verified specialist fast-exit (role=%s, tools=%d): skipping redundant architect loop-1 review",
                delegate_to,
                deleg_tools if _cached is None else 0,
            )
            stats["break_reason"] = "verified_specialist_fast_exit"
            run.finalize_tool_stats(loop + 1)
            return final_report, stats

        # Specialist timeout is a strong signal of lock pressure or decode stall.
        # Force synthesis immediately instead of re-delegating into another stall.
        if specialist_timed_out:
            stats["break_reason"] = "specialist_timeout"
            break
        # If specialist already produced a substantial report (prose/code rescue),
        # return it directly to avoid an expensive architect synthesis hop.
        if (
            report_rescued
            and not is_raw_tool_call_leak(final_report)
            and (not _is_coding_task(question) or _has_solution_code(final_report))
            and not _specialist_output_incomplete(final_report, specialist_infer_meta)
        ):
            stats["break_reason"] = "specialist_report"
            run.finalize_tool_stats(loop + 1)
            return final_report, stats

    # ── Cap reached ──
    run.finalize_tool_stats(max_loops)

    if force_response_on_cap:
        stats["cap_reached"] = True
        if not stats.get("break_reason"):
            stats["break_reason"] = "forced_synthesis"
        if (
            stats.get("break_reason") in {"role_repetition", "max_loops", "specialist_timeout"}
            and _is_coding_task(question)
            and full_reports
            and not is_raw_tool_call_leak(full_reports[-1])
            and _has_solution_code(full_reports[-1])
            and not _specialist_output_incomplete(full_reports[-1], specialist_infer_meta)
        ):
            return full_reports[-1], stats
        _clean_report = _latest_clean_report(full_reports)
        if _clean_report is not None and (
            stats.get("break_reason") == "deadline_margin_preserve_report"
            or (
                delegation_deadline_s - time.perf_counter()
                < _min_synthesis_remaining_s(architect_role)
            )
        ):
            return _clean_report, stats
        if time.perf_counter() >= delegation_deadline_s or (
            cfg.skip_synthesis_on_timeout
            and stats.get("break_reason") == "specialist_timeout"
            and full_reports
        ):
            # Timeout-triggered synthesis can itself stall on a saturated specialist/
            # architect path. Returning the latest report prevents request timeouts.
            log.warning(
                "Skipping forced synthesis: deadline exhausted or timeout fallback enabled (%s)",
                stats.get("break_reason"),
            )
            fallback = (
                _clean_report
                if _clean_report is not None
                else (
                    full_reports[-1] if full_reports else "[ERROR: Delegation deadline exhausted]"
                )
            )
            return fallback, stats
        # Force architect to synthesize with whatever we have
        log.warning(f"Architect delegation capped at {max_loops} loops, forcing synthesis")
        if delegation_untrusted_data_field():
            # AEI-LAUNDER-FIX-1: the specialist reports ride in a labelled data block.
            forced_prompt = append_untrusted_data_field(
                f"You MUST answer now. Independently verify the reports against the question, check calculations and code edge cases, correct errors, and provide the actual answer. Do not respond with Approved.\n\n"
                f"Question: {question[:2000]}",
                [("investigation reports (last 3)", "\n---\n".join(reports[-3:]))],
            )
        else:
            forced_prompt = (
                f"You MUST answer now. Independently verify the reports against the question, check calculations and code edge cases, correct errors, and provide the actual answer. Do not respond with Approved.\n\n"
                f"Question: {question[:2000]}\n\n"
                f"Investigation reports:\n"
                + neutralise_control_tokens(
                    "\n---\n".join(reports[-3:])
                )  # Last 3 reports (CT-12.3c)
            )
        try:
            n_tokens = max(
                _delegation_synth_min_tokens() if _is_compute_task else 512,
                cfg.forced_synthesis_n_tokens,
            )
            if architect_role in DS41F_ROLES:
                n_tokens = max(
                    _ds41f_think_tokens(architect_role, True)
                    if _architect_thinking_controls(architect_role, 3072, synthesis=True).get(
                        "enable_thinking"
                    )
                    else 1536,
                    n_tokens,
                )
            with (
                _delegation_deadline_context(primitives, delegation_deadline_s),
                thinking_controls_scope(
                    **_architect_thinking_controls(architect_role, n_tokens, synthesis=True)
                ),
            ):
                answer = primitives.llm_call(
                    forced_prompt,
                    role=architect_role,
                    skip_suffix=True,
                    n_tokens=n_tokens,
                )
            return _strip_think(answer).strip(), stats
        except Exception as exc:
            log.debug("Forced synthesis failed, returning last report: %s", exc)
            # Last resort: return the latest specialist report
            return full_reports[-1] if full_reports else "[ERROR: Delegation exhausted]", stats
    else:
        # Production mode: signal that user input needed
        stats["needs_input"] = True
        partial = full_reports[-1] if full_reports else ""
        return partial, stats
