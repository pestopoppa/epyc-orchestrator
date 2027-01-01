"""Pipeline stage 9: Direct LLM call mode.

Handles direct LLM calls without REPL wrapper. Includes output
formalizer and quality escalation. (The MemRL-informed answer review gate was
removed by RI-18c: its pre-registered DROP verdict.)
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import time
from dataclasses import asdict
from contextlib import nullcontext

from src.solo_isolation import get_strict_solo_role
from src.api.models import ChatRequest, ChatResponse
from src.api.models.responses import wave_ai_telemetry
from src.api.routes.chat_pipeline.factual_search_fallback import maybe_search_fallback
from src.api.routes.chat_pipeline.finish_reason import finish_reason_fields
from src.api.routes.chat_utils import (
    QWEN_STOP,
    RoutingResult,
    _formalize_output,
    _should_formalize,
    _truncate_looped_answer,
)
from src.api.routes.chat_pipeline.telemetry import (
    llm_completion_meta,
    llm_completion_probabilities,
    work_completion_meta,
)
from src.api.services.memrl import failure_disposition_meta, score_completed_task
from src.api.structured_logging import task_extra
from src.classifiers.code_prompt_intent import (
    CODE_IMPACT_AUDIT_HINT,
    INLINE_PATCH_ROLES,
    _is_code_impact_audit_prompt,
    _is_inline_patch_prompt,
    _is_read_only_analysis_prompt,
    _strict_compaction_limit,
    has_explicit_output_ceiling,
)
from src.classifiers.compaction_entities import (
    build_compaction_repair_prompt,
    check_compaction_output,
    format_compaction_hint,
    select_best_compaction,
)
from src.classifiers.inline_patch_verifier import (
    build_patch_repair_prompt,
    verify_and_repair_inline_patch,
)
from src.env_parsing import env_bool, env_int
from src.llm_primitives import LLMPrimitives
from src.prompt_builders.code_utils import is_raw_tool_call_leak
from src.roles import Role
from src.routing.uncertainty_gate import (
    evaluate_uncertainty_voi,
    summarize_completion_probabilities,
    uncertainty_gate_mode,
)
from src.backends.repl_thinking_budget import (
    DS41F_ROLES,
    current_generation_cap,
    ds41f_reasoning_effort,
    split_orphan_think,
    thinking_controls_scope,
)

from src.api.routes.chat_pipeline.stages import _quality_escalate

log = logging.getLogger(__name__)

# Give MCQs enough headroom for reasoning models (e.g. frontdoor on GPU at
# 117 t/s); easy MCQs still stop early while harder reasoning MCQs are not
# truncated mid-derivation before emitting the final letter.
_MCQ_RE = re.compile(
    r"(?:^|\n)\s*\(?[A-J]\s*[).\]]",
    re.MULTILINE,
)
_STRUCTURED_OUTPUT_RE = re.compile(
    r"\b(?:solution\s*=|checkpoint_indices\b|Q1\b[\s\S]*?\bQ2\b"
    r"|(?:return|respond|output|emit|provide|produce|give|answer|format)\b[^\n.!?]*\bJSON\b"
    r"|JSON\s+(?:schema|object|array|output|format)\b"
    r"|(?:object|array|dict(?:ionary)?)\s+schema\b"
    r"|schema\s*[:=]\s*[\[{])",
    re.IGNORECASE,
)
_TOOL_CALL_LEAK_RE = re.compile(
    r"<tool_call\b[^>]*>.*?</tool_call\s*>|<function\s*=[^>]+>.*?</function\s*>",
    re.IGNORECASE | re.DOTALL,
)
_MCQ_MAX_TOKENS = 2048
_DS41F_SHORT_DIRECT_MAX_TOKENS = 1536


def _is_mcq_prompt(prompt: str) -> bool:
    return not _STRUCTURED_OUTPUT_RE.search(prompt) and bool(_MCQ_RE.search(prompt))


def _enrich_escalation_prompt_with_brief(
    primitives,
    prompt,
    failed_answer,
    from_role,
    telemetry=None,
):
    """Append a compact prior-attempt brief to an escalated prompt (fail-open)."""
    try:
        if not isinstance(failed_answer, str) or len(failed_answer) < 1200:
            return prompt
        from src.api.routes.worker_fast_routing import (
            compress_case_brief_for_escalation,
            is_fast_worker_feature_ready,
        )

        if not is_fast_worker_feature_ready("worker_fast_escalation_brief"):
            return prompt
        brief = compress_case_brief_for_escalation(
            primitives,
            prompt,
            failed_answer,
            from_role=from_role,
        )
        if not isinstance(brief, str) or not brief.strip() or brief.lstrip().startswith("[ERROR"):
            return prompt
        if isinstance(telemetry, dict):
            telemetry["escalation_brief_applied"] = True
        return (
            f"{prompt}\n\n[Prior attempt summary \u2014 do not repeat failed path]\n{brief.strip()}"
        )
    except Exception:
        return prompt


def _mcq_final(primitives, prompt: str, output: str, role: str, options: list[str]) -> str:
    """Resolve only the final letter after the unrestricted reasoning call."""
    mode = os.getenv("ORCHESTRATOR_DIRECT_MCQ_TYPED_FINAL", "fallback").strip().lower()
    if mode == "off" or len(options) < 2:
        return output
    reasoning, answer = split_orphan_think(output)
    if "<think>" in answer:
        start = answer.index("<think>") + len("<think>")
        end = answer.find("</think>", start)
        reasoning = answer[start:end] if end >= 0 else answer[start:]
        answer = answer[end + len("</think>") :] if end >= 0 else ""
    clean = re.fullmatch(r"(?:Answer:\s*)?\(?([A-J])\)?[.]?", answer.strip(), re.I)
    letter = clean.group(1).upper() if clean else None
    if letter in options and not (mode == "always" and reasoning.strip()):
        return letter
    if not reasoning and letter not in options:
        reasoning = output
    if mode == "always" and not reasoning.strip():
        return output
    grammar = "root ::= " + " | ".join(f'"{letter}"' for letter in options)
    try:
        with thinking_controls_scope(enable_thinking=False, reasoning_budget_tokens=0):
            final = primitives.llm_call(
                f"{prompt}\n\n[Prior reasoning]\n{reasoning}\n[/Prior reasoning]\n"
                "Return only the correct option letter.",
                role=role,
                n_tokens=4,
                skip_suffix=True,
                grammar=grammar,
            ).strip()
        if final in options:
            return final
    except Exception:
        log.debug("Constrained MCQ final failed; retaining direct output", exc_info=True)
    return output


# Detect code-generation tasks to increase token budget and enforce code-only output.
_CODE_TASK_RE = re.compile(
    r"(?:Write|Implement|Create|Build) (?:a |an? )?(?:Python|C\+\+|Java|program|solution|function)",
    re.IGNORECASE,
)
_NON_PYTHON_LANG_RE = re.compile(
    r"\b(?:C\+\+|C#)(?!\w)|\b(?:Java|JavaScript|TypeScript|Rust|Golang|SQL|Bash|Shell)\b",
    re.IGNORECASE,
)
_CODE_MAX_TOKENS = 4096

_EXACT_LOOKUP_RE = re.compile(
    r"(?:^|\n)\s*(?:Question:\s*)?What (?:is|was|are) the (?:\w+\s+){0,3}?"
    r"(?:value|magic number|passkey|pass key|code|number|password|key|id)\b",
    re.IGNORECASE,
)
_OPEN_ENDED_RE = re.compile(
    r"\b(?:summari[sz]e|essay|explain|prove|proof|discuss|describe|write|implement)\b",
    re.IGNORECASE,
)
_DEBUG_TASK_RE = re.compile(
    r"\b(?:bug\s+fixing|find\s+and\s+fix\s+the\s+bug|fix\s+(?:only\s+)?the\s+bug"
    r"|provide\s+the\s+corrected\s+code|debug\s+the\s+following)\b",
    re.IGNORECASE,
)
_MULTI_Q_HINT = (
    "Answer ONLY the final question at the end of the prompt. Output ONLY the exact "
    "requested choice letter(s) on the final line, with no markdown table, bolding, "
    "or prose wrapper."
)
_CONCISE_HINT = (
    "Output ONLY the exact requested value or choice letter on the final line, "
    "without a markdown table, bolding, or prose. Copy the entire source identifier "
    "verbatim, including prefixes, underscores, and hyphens. For example, copy "
    "foo_123 or ID-42 exactly as written."
)


def _is_raw_tool_call_leak(answer: str) -> bool:
    """True when a direct-lane answer *starts* with raw tool-call markup."""
    return is_raw_tool_call_leak(answer)


def _is_closed_book_factual_request(request, routing) -> bool:
    """True for closed-book factual routing or niche-factual prompts (fail-open)."""
    if str(getattr(routing, "routing_strategy", "") or "").endswith(":closed_book_factual"):
        return True
    try:
        from src.classifiers.factual_risk import is_closed_book_niche_factual

        return bool(is_closed_book_niche_factual(request.prompt or "", request.context or ""))
    except Exception:
        return False


def _needs_abstention_escalation(answer: str, prompt: str) -> bool:
    """Detect leaked attempts and short, unsolicited abstentions."""
    if not answer.strip() or answer.startswith("[ERROR:"):
        return False
    if re.match(r"^\s*\[Attempt\s+\d+:", answer, re.IGNORECASE):
        return True
    if re.search(
        r"\b(?:say\s+['\"]?i\s+don'?t\s+know|respond\s+['\"]?i\s+don'?t\s+know|"
        r"if\s+(?:the\s+)?(?:context|passage|document|text)\s+does\s+not|"
        r"unanswerable|insufficient\s+information)\b",
        prompt,
        re.IGNORECASE,
    ):
        return False
    stripped = answer.strip()
    match = re.search(
        r"\b(?:i\s+don'?t\s+know|i\s+do\s+not\s+know|"
        r"i\s+need\s+to\s+(?:research|find|search)|"
        r"don'?t\s+have\s+sufficient\s+confidence|not\s+confident\s+enough\s+to|"
        r"(?:don'?t|do\s+not)\s+have\s+(?:reliable|enough|sufficient)\s+information|"
        r"cannot\s+(?:verify|confirm)|unable\s+to\s+(?:verify|confirm|determine)|"
        r"lack\s+sufficient\s+(?:information|data|context))\b",
        stripped,
        re.IGNORECASE,
    )
    return bool(match and (len(stripped) <= 450 or (len(stripped) <= 1000 and match.start() < 350)))


_NO_TOOLS_REMINDER = (
    "\n\nTools are unavailable in this mode. Answer directly in plain text "
    "without <tool_call> or <function=...> markup."
)
_OUTPUT_CEILING_HINT = (
    "Keep the final answer within the stated limit using the requested format. "
    "Use dense, prose-free formatting where possible, keep required paths, IDs and code verbatim, "
    "and omit introductions, filler and repeated labels."
)


def _closed_book_effort() -> int:
    try:
        return int(os.environ.get("ORCHESTRATOR_DS41F_CLOSED_BOOK_EFFORT", "15"))
    except (TypeError, ValueError):
        return 15


def _frontdoor_hard_thinking_budget(routing: RoutingResult, *, n_tokens: int) -> int | None:
    if (
        os.getenv("ORCHESTRATOR_FRONTDOOR_HARD_THINKING", "1").strip().lower()
        in ("0", "false", "no", "off")
        or n_tokens < 768
    ):
        return None
    tier = str(getattr(routing, "thinking_tier", "") or "").strip().lower()
    dm_rt = str(getattr(routing, "dm_route_tier", "") or "").strip().lower()
    dm_comp = str(getattr(routing, "dm_complexity", "") or "").strip().lower()
    if tier not in ("concise", "deep") and not (dm_rt == "uncertain" and dm_comp == "hard"):
        return None
    budget = max(128, env_int("ORCHESTRATOR_FRONTDOOR_HARD_THINKING_BUDGET", 768))
    if tier == "deep":
        budget = max(budget, 1024)
    return int(min(budget, max(128, n_tokens - 512)))


def _concise_lookup_hint(prompt: str) -> str:
    """Return a one-line concise-answer hint for exact lookup/MCQ prompts, else ''."""
    import os

    env = os.environ.get("ORCHESTRATOR_DIRECT_CONCISE_LOOKUP")
    if env is not None:
        if env.strip() == "0":
            return ""
    else:
        try:
            from src.features import features

            if not getattr(features(), "direct_concise_lookup", True):
                return ""
        except Exception:
            pass
    tail = prompt[-1200:]
    code_span = prompt if len(prompt) <= 2000 else tail
    if _DEBUG_TASK_RE.search(code_span) or _CODE_TASK_RE.search(code_span):
        return ""
    if _is_mcq_prompt(prompt) and len(_MCQ_RE.findall(tail)) >= 2:
        if (
            len(prompt) > 4000
            and len(re.findall(r"(?:^|\n)\s*Question\s+\d+\b", prompt, re.IGNORECASE)) >= 2
        ):
            return _MULTI_Q_HINT
        return _CONCISE_HINT
    m = _EXACT_LOOKUP_RE.search(tail)
    if m and not _OPEN_ENDED_RE.search(tail[m.start() :]):
        return _CONCISE_HINT
    if len(prompt) <= 2000:
        m_head = _EXACT_LOOKUP_RE.search(prompt)
        if m_head and not _OPEN_ENDED_RE.search(prompt):
            return _CONCISE_HINT
    return ""


def _restore_dropped_identifier_prefix(answer: str, prompt: str, context: str = "") -> str:
    """Restore a unique source identifier when its bare suffix never stands alone."""
    raw = answer.strip()
    if len(raw) < 3 or not re.fullmatch(r"[A-Za-z0-9]+", raw):
        return answer

    source = f"{prompt}\n{context}"
    if raw not in source:
        return answer

    suffix = re.escape(raw)
    if re.search(rf"(?<![A-Za-z0-9_-]){suffix}(?![A-Za-z0-9_-])", source):
        return answer

    matches = set(
        re.findall(
            rf"(?<![A-Za-z0-9_-])([A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)*[_-]{suffix})(?![A-Za-z0-9_-])",
            source,
        )
    )
    return next(iter(matches)) if len(matches) == 1 else answer


def _cap_direct_tokens(request: ChatRequest, default_tokens: int) -> int:
    """Clamp direct-stage generation when a caller supplies a request cap."""
    if request.max_tokens is None:
        return default_tokens
    return min(default_tokens, max(1, int(request.max_tokens)))


def _needs_length_continuation(
    answer: str, *, is_code_task: bool, completion_reason: str | None
) -> bool:
    """Detect length-limited output that appears to end inside code."""
    tail = answer.strip()
    if completion_reason != "length" or not tail or tail.startswith("[ERROR:"):
        return False
    if answer.count("```") % 2:
        return True
    if not is_code_task:
        return False
    last_line = tail.splitlines()[-1].strip()
    if re.search(r"(?:[+*/%=<>!&|^.,:\-]|\b(?:and|or|not))$", last_line):
        return True
    if re.search(r"(?:}|```|\bpass|\breturn(?:\s+[^=]+)?)\s*[;]?$", last_line):
        return False
    return True


def _stitch_continuation(answer: str, continuation: str) -> str:
    """Remove a repeated trailing line before appending the continuation."""
    last_line = answer.split("\n")[-1]
    if last_line.strip() and continuation.startswith(last_line):
        continuation = continuation[len(last_line) :]
    return answer + continuation


def _restore_stripped_answer_stop(answer: str) -> str:
    """Restore answer close tag omitted when ``</answer>`` fires as a stop sequence."""
    if answer and "<answer>" in answer and "</answer>" not in answer:
        return answer + "</answer>"
    return answer


# :8083 roles (coder_escalation/architect_critic) excluded: live A/B NO-GO (2.15x checkpoint round-trip tax).
_DIRECT_DET_ROLES = frozenset(
    {
        "frontdoor",
        "worker_general",
        "worker_math",
        "worker_explore",
        "worker_coder",
    }
)


def _try_direct_deterministic_tools(request, primitives, routing, role: str, n_tokens: int):
    """Opt-in deterministic tool loop; returns answer text or None (fail open)."""
    try:
        from src.features import features as _features

        if not _features().direct_deterministic_tools:
            return None
        from src.api.routes.worker_fast_symbolic import (
            is_deterministic_tools_eligible,
            run_role_deterministic_tools,
        )

        if not is_deterministic_tools_eligible(request.prompt, request.context or ""):
            return None
        res = run_role_deterministic_tools(
            request, primitives, routing.routing_strategy, role=str(role), max_tokens=n_tokens
        )
        gate = getattr(routing, "uncertainty_gate", None) or {}
        gate["direct_deterministic_tools"] = {
            "role": role,
            "accepted": res is not None,
            "tool_calls_used": (res or {}).get("tool_calls_used", 0),
        }
        routing.uncertainty_gate = gate
        return res["answer"] if res else None
    except Exception:
        log.debug("direct deterministic tools failed open", exc_info=True)
        return None


def _execute_direct(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    start_time: float,
    initial_role,
) -> ChatResponse:
    """Execute direct mode under the request's explicit or routed budget."""
    from src.backends.repl_thinking_budget import request_budget_scope

    with request_budget_scope(request, routing):
        return _execute_direct_with_budget(
            request, routing, primitives, state, start_time, initial_role
        )


def _execute_direct_with_budget(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    start_time: float,
    initial_role,
) -> ChatResponse:
    """Handle direct LLM call mode (no REPL wrapper)."""
    log.info(
        "Direct-answer mode for %s (prompt: %d chars)",
        initial_role,
        len(request.prompt),
        extra=task_extra(
            task_id=routing.task_id,
            role=str(initial_role),
            stage="execute",
            mode="direct",
            prompt_len=len(request.prompt),
        ),
    )

    direct_prompt = request.prompt
    if request.context:
        direct_prompt = f"{request.context}\n\n{request.prompt}"

    # Inject SkillBank skill context if available (SkillRL §3.2)
    if routing.skill_context:
        # CT-12.3c: SkillBank text is learned from past (untrusted) tasks.
        from src.security.control_tokens import neutralise_control_tokens

        direct_prompt = f"{neutralise_control_tokens(routing.skill_context)}\n\n{direct_prompt}"

    # Cap token budget for MCQs to prevent self-doubt loops where the
    # model states the correct answer then second-guesses into a wrong one.
    inline_patch = str(initial_role) in INLINE_PATCH_ROLES and _is_inline_patch_prompt(
        request.prompt, request.context
    )
    compaction_limit = _strict_compaction_limit(request.prompt)
    code_impact_audit = _is_code_impact_audit_prompt(request.prompt, request.context or "")
    generic_followups = not (inline_patch or compaction_limit)
    is_mcq = generic_followups and not code_impact_audit and _is_mcq_prompt(request.prompt)
    mcq_tokens = _MCQ_MAX_TOKENS
    is_code_task = bool(_CODE_TASK_RE.search(request.prompt))
    is_ds41f = str(initial_role) in DS41F_ROLES
    is_debug_task = bool(_DEBUG_TASK_RE.search(request.prompt))
    bounded_thinking_off = not request.thinking_budget and env_bool(
        "ORCHESTRATOR_DS41F_BOUNDED_THINKING_OFF", default=True
    )
    attempted_roles: set[str] = set()

    def ds41f_thinking_off(role: str, *, bounded: bool) -> bool:
        return bounded_thinking_off and bounded and role in DS41F_ROLES

    def upgrade_thinking_controls(
        role: str, *, reasoning_effort: int | None = None, reasoning_budget_tokens: int | None = None
    ):
        if ds41f_thinking_off(role, bounded=True):
            return thinking_controls_scope(enable_thinking=False, reasoning_budget_tokens=0)
        return thinking_controls_scope(
            enable_thinking=True,
            reasoning_effort=reasoning_effort,
            reasoning_budget_tokens=reasoning_budget_tokens,
        )

    if inline_patch:
        default_tokens = max(1, env_int("ORCHESTRATOR_DIRECT_PATCH_MAX_TOKENS", 6144))
    elif is_mcq:
        default_tokens = mcq_tokens
    elif not compaction_limit and (is_code_task or is_debug_task):
        default_tokens = _CODE_MAX_TOKENS
    else:
        # A visible answer limit belongs in the prompt. The generation limit also
        # needs to cover reasoning and any template markers before the answer.
        try:
            from src.config import get_config

            default_tokens = max(512, int(get_config().chat.direct_default_max_tokens))
        except (ImportError, AttributeError, TypeError, ValueError):
            default_tokens = 4096
    if is_debug_task and generic_followups and not is_mcq:
        default_tokens = max(default_tokens, _CODE_MAX_TOKENS)
    if is_ds41f:
        # DS41F spends this same completion budget on reasoning and the answer.
        default_tokens = (
            max(512, env_int("ORCHESTRATOR_ARCHITECT_MCQ_MAX_TOKENS", 3072))
            if is_mcq
            else max(512, env_int("ORCHESTRATOR_ARCHITECT_DIRECT_MAX_TOKENS", 3072))
        )
    _closed_book_fast = is_ds41f and (
        getattr(routing, "routing_strategy", "") == "decision_model_pre_routing:closed_book_factual"
    )
    if _closed_book_fast:
        default_tokens = max(256, env_int("ORCHESTRATOR_DS41F_CLOSED_BOOK_MAX_TOKENS", 768))
    default_tokens = _cap_direct_tokens(request, default_tokens)

    # Code tasks: prepend code-only instruction to prevent prose rambling
    if (
        generic_followups
        and not code_impact_audit
        and is_code_task
        and not is_debug_task
        and not is_mcq
        and not _NON_PYTHON_LANG_RE.search(request.prompt)
    ):
        direct_prompt = (
            "Respond with ONLY valid Python code. No explanations, no markdown formatting. "
            "Start directly with imports or function definitions.\n\n" + direct_prompt
        )

    if inline_patch:
        _hint = (
            "Emit the unified diff directly from the provided context in a ```diff block. "
            "Do not narrate tool inspection steps."
        )
    elif compaction_limit:
        limit, unit = compaction_limit
        _hint = format_compaction_hint(
            limit, unit, f"{request.prompt}\n{request.context or ''}"
        )
    elif code_impact_audit:
        _hint = CODE_IMPACT_AUDIT_HINT
    else:
        _hint = _concise_lookup_hint(request.prompt)
    if _hint:
        direct_prompt = f"{direct_prompt}\n\n{_hint}"
    if has_explicit_output_ceiling(request.prompt):
        direct_prompt = f"{direct_prompt}\n\n{_OUTPUT_CEILING_HINT}"

    # F2: registry-selected agent file ahead of the task (flag default off -> no-op)
    from src.prompt_builders.agent_file import agent_file_block

    _agent_block = agent_file_block(initial_role)
    if _agent_block:
        direct_prompt = f"{_agent_block}\n\n{direct_prompt}"

    # TR-4.2: role template guidance (default-OFF; no-op unless flag + composition).
    _role_comp = getattr(routing, "role_model_composition", None)
    if _role_comp:
        from src.classifiers.role_taxonomy import role_aware_routing_enabled

        if role_aware_routing_enabled():
            from src.routing.role_model_composition import apply_role_template_guidance

            direct_prompt = apply_role_template_guidance(direct_prompt, _role_comp)

    # RTE-LOG-1: stage the block layout (hashes and lengths only; never raises).
    from src.backends import prompt_layout

    prompt_layout.record_prompt(
        direct_prompt,
        named=[("context", request.context or ""), ("task", request.prompt)],
        turn_index=0,
    )

    # Merge default stop sequences with any request-level overrides
    # (e.g. callers pass "</answer>" to halt after answer tags).
    stop_seqs = [QWEN_STOP, "</answer>"]
    if request.stop_sequences:
        stop_seqs = list(dict.fromkeys(stop_seqs + request.stop_sequences))
    if is_ds41f:
        stop_seqs = [stop for stop in stop_seqs if stop != "\n\n\n"]

    strictly_pinned = routing.routing_strategy in ("bounded_direct_tool", "strict_budget_compaction")
    keep_off_coder = (
        strictly_pinned
        or routing.routing_strategy.endswith(
            (":long_doc_frontdoor", ":frontdoor_non_code_demotion")
        )
        or (
            str(initial_role) == "frontdoor"
            and _is_read_only_analysis_prompt(request.prompt, request.context or "")
        )
    )

    def primary_call_is_bounded(n_tokens: int) -> bool:
        generation_cap = request.max_tokens or current_generation_cap()
        return (
            is_mcq
            or _closed_book_fast
            or strictly_pinned
            or n_tokens <= _DS41F_SHORT_DIRECT_MAX_TOKENS
            or (generation_cap is not None and generation_cap <= n_tokens)
        )

    gate_mode = uncertainty_gate_mode()
    gate_enabled = (
        generic_followups
        and gate_mode in ("shadow", "enforce")
        and str(initial_role) == "frontdoor"
        and (request.n_probs is None or request.n_probs >= 2)
        and len(request.prompt or "") <= 4000
        and len(request.context or "") < 2000
    )
    effective_n_probs = (
        (2 if request.n_probs is None else request.n_probs) if gate_enabled else request.n_probs
    )
    gate_telemetry = None
    direct_called = False
    primary_direct_meta: dict | None = None

    tokens_before_direct: int | None = None

    def direct_call(
        n_tokens: int, prompt_override: str | None = None, force_thinking_off: bool = False
    ) -> str:
        nonlocal tokens_before_direct
        nonlocal direct_called, primary_direct_meta
        direct_called = True
        if force_thinking_off:
            controls = thinking_controls_scope(enable_thinking=False, reasoning_budget_tokens=0)
        elif inline_patch:
            budget = min(2048, n_tokens // 3)
            controls = thinking_controls_scope(
                enable_thinking=None if budget else False,
                reasoning_effort="low",
                reasoning_budget_tokens=budget,
            )
        elif ds41f_thinking_off(str(initial_role), bounded=primary_call_is_bounded(n_tokens)):
            controls = thinking_controls_scope(enable_thinking=False, reasoning_budget_tokens=0)
        elif not is_ds41f:
            controls = nullcontext()
            if str(initial_role) == "frontdoor":
                _fd_budget = _frontdoor_hard_thinking_budget(routing, n_tokens=n_tokens)
                if _fd_budget is not None:
                    controls = thinking_controls_scope(
                        enable_thinking=True, reasoning_budget_tokens=_fd_budget
                    )
        elif _closed_book_fast:
            _eff = _closed_book_effort()
            controls = (
                thinking_controls_scope(enable_thinking=False)
                if _eff <= 0
                else thinking_controls_scope(enable_thinking=True, reasoning_effort=min(100, _eff))
            )
        else:
            effort = ds41f_reasoning_effort(None)
            budget = max(256, n_tokens - 512) if is_mcq else None
            if (
                not is_mcq
                and str(getattr(routing, "thinking_tier", "") or "").strip().lower() == "deep"
                and os.getenv("ORCHESTRATOR_DS41F_DYNAMIC_THINKING_POLICY", "1").strip().lower()
                not in ("0", "false", "no", "off")
            ):
                from src.api.routes.chat_delegation_config import _live_architect_queue_depth

                queue_depth = _live_architect_queue_depth(
                    "architect_general", state=state, primitives=primitives
                )
                if queue_depth < max(1, env_int("ORCHESTRATOR_DS41F_QUEUE_CONCISE_DEPTH", 2)):
                    if "ORCHESTRATOR_DS41F_ARCHITECT_EFFORT" not in os.environ:
                        effort = max(1, min(100, env_int("ORCHESTRATOR_DS41F_DEEP_EFFORT", 25)))
                    budget = min(
                        max(256, n_tokens - 512),
                        max(256, env_int("ORCHESTRATOR_DS41F_DEEP_BUDGET_TOKENS", 2048)),
                    )
            from src.routing.effort_controller import (
                resolve_effort_profile as _res_profile,
                scale_reasoning_effort as _scale_eff,
            )

            if effort is not None:
                effort = _scale_eff(
                    effort, _res_profile(getattr(request, "routing_effort", None)).ds41f_effort_scale
                )
            controls = thinking_controls_scope(
                enable_thinking=True,
                reasoning_effort=effort,
                reasoning_budget_tokens=budget,
            )
        if tokens_before_direct is None:
            tokens_before_direct = int(getattr(primitives, "total_tokens_generated", 0) or 0)
        output = None
        if (
            prompt_override is None
            and not is_mcq
            and request.output_schema is None
            and str(initial_role) in _DIRECT_DET_ROLES
        ):
            output = _try_direct_deterministic_tools(
                request, primitives, routing, str(initial_role), n_tokens
            )
        with controls:
            if output is None:
                attempted_roles.add(str(initial_role))
                output = primitives.llm_call(
                    prompt_override if prompt_override is not None else direct_prompt,
                    role=str(initial_role),
                    n_tokens=n_tokens,
                    skip_suffix=True,
                    stop_sequences=stop_seqs,
                    json_schema=request.output_schema,
                    n_probs=effective_n_probs,
                )
        if hasattr(primitives, "get_last_inference_meta"):
            _m = primitives.get_last_inference_meta() or {}
            if _m.get("completion_probabilities"):
                primary_direct_meta = _m
        if is_mcq and request.output_schema is None:
            options = sorted(set(re.findall(r"(?:^|\n)\s*\(?([A-J])\s*[).\]]", request.prompt)))
            output = _mcq_final(
                primitives,
                prompt_override if prompt_override is not None else direct_prompt,
                output,
                str(initial_role),
                options,
            )
        return split_orphan_think(output)[1] if is_ds41f else output

    if str(initial_role) == "frontdoor" and get_strict_solo_role() is None:
        from src.api.routes.worker_fast_tier0 import (
            _UNSUPPORTED_FIELDS,
            dm_fast_worker_confidence,
            try_worker_fast_tier0,
            verify_dm_fast_worker_draft,
        )
        from src.api.routes.worker_fast_routing import is_fast_worker_feature_ready
        from src.typed_decisions.transition_gates import (
            evaluate_fast_worker_gate,
            evaluate_post_frontdoor_gate,
            post_frontdoor_gate_mode,
            fast_worker_gate_max_chars,
            fast_worker_gate_mode,
            fast_worker_input_block_reason,
        )

        verified = None
        dm_worker_attempted = False
        has_unsupported = any(
            getattr(request, name, None) for name in _UNSUPPORTED_FIELDS if name != "context"
        )
        total_input_chars = len(request.prompt) + len(request.context or "")
        if (
            fast_worker_gate_mode() != "off"
            and not has_unsupported
            and total_input_chars <= fast_worker_gate_max_chars()
        ):
            try:
                dm_fw = evaluate_fast_worker_gate(
                    request_text=request.prompt, context_text=request.context or ""
                )
                if dm_fw is not None:
                    gate_telemetry = getattr(routing, "uncertainty_gate", None)
                    if gate_telemetry is None:
                        gate_telemetry = {}
                    gate_telemetry["dm_fast_worker_gate"] = asdict(dm_fw)
                    routing.uncertainty_gate = gate_telemetry
                    if (
                        dm_fw.mode == "enforce"
                        and dm_fw.should_escalate
                        and is_fast_worker_feature_ready("worker_fast_routing")
                        and not (is_code_task or is_debug_task or code_impact_audit)
                    ):
                        dm_worker_attempted = True
                        fw_prompt = (
                            f"{request.context}\n\n{request.prompt}"
                            if request.context
                            else request.prompt
                        )
                        sink = getattr(primitives, "chunk_sink", None)
                        fw_kwargs: dict = {"role": "worker_fast", "n_tokens": min(default_tokens, 2048)}
                        try:
                            _params = inspect.signature(primitives.llm_call).parameters
                            _var_kw = any(p.kind == p.VAR_KEYWORD for p in _params.values())
                        except (TypeError, ValueError):
                            _params, _var_kw = {}, False
                        if "n_probs" in _params or _var_kw:
                            fw_kwargs["n_probs"] = 2
                        if "skip_suffix" in _params or _var_kw:
                            fw_kwargs["skip_suffix"] = True
                        with sink(None) if callable(sink) else nullcontext():
                            draft = primitives.llm_call(fw_prompt, **fw_kwargs)
                        read_meta = getattr(primitives, "get_last_inference_meta", None)
                        meta = read_meta() if callable(read_meta) else None
                        meta = meta if isinstance(meta, dict) else {}
                        accepted, reject_reason = verify_dm_fast_worker_draft(
                            request.prompt, request.context or "", draft, meta
                        )
                        conf = dm_fast_worker_confidence(meta)
                        if accepted and post_frontdoor_gate_mode() == "enforce":
                            try:
                                pf_res = evaluate_post_frontdoor_gate(
                                    request_text=request.prompt,
                                    candidate_answer=draft,
                                    confidence=conf,
                                )
                                if pf_res is not None and pf_res.should_escalate:
                                    accepted, reject_reason = False, "post_frontdoor_escalate"
                            except Exception:
                                log.debug("DM fast worker post gate failed open", exc_info=True)
                        if accepted:
                            verified = {
                                "answer": draft,
                                "role": "worker_fast",
                                "routing_strategy": f"{routing.routing_strategy}:dm_fast_worker_gate",
                            }
                        else:
                            gate_telemetry["dm_fast_worker_post_check"] = {
                                "accepted": False,
                                "reason": reject_reason,
                                "confidence": conf,
                            }
                            verified = None
            except Exception:
                log.debug("DM fast worker gate failed open", exc_info=True)

        symbolic_attempted = False
        try:
            from src.features import features as _sym_features

            _ff = _sym_features()
            _det = bool(_ff.worker_fast_deterministic_tools)
            if (_det or _ff.worker_fast_symbolic_tools) and verified is None and not (
                dm_worker_attempted or has_unsupported or is_code_task or is_debug_task or code_impact_audit
            ):
                from src.api.routes.worker_fast_symbolic import (
                    is_deterministic_tools_eligible,
                    run_worker_fast_deterministic_tools,
                )

                _packs = None if _det else ("symbolic",)
                if is_deterministic_tools_eligible(request.prompt, request.context or "", _packs) and (
                    is_fast_worker_feature_ready("worker_fast_routing")
                ):
                    symbolic_attempted = True
                    sym = run_worker_fast_deterministic_tools(
                        request,
                        primitives,
                        routing.routing_strategy,
                        max_tokens=default_tokens,
                        packs=_packs,
                    )
                    gate_tel = getattr(routing, "uncertainty_gate", None) or {}
                    gate_tel["dm_fast_worker_symbolic"] = {
                        "accepted": sym is not None,
                        "tool_calls_used": (sym or {}).get("tool_calls_used", 0),
                    }
                    routing.uncertainty_gate = gate_tel
                    if sym is not None:
                        verified = sym
        except Exception:
            log.debug("worker_fast symbolic seam failed open", exc_info=True)

        if not (
            dm_worker_attempted
            or symbolic_attempted
            or is_code_task
            or is_debug_task
            or is_mcq
            or code_impact_audit
            or fast_worker_input_block_reason(request.prompt, request.context or "")
        ):
            verified = try_worker_fast_tier0(
                request, primitives, routing.routing_strategy, max_tokens=default_tokens
            )
        if verified is not None:
            return ChatResponse(
                answer=verified["answer"],
                turns=1,
                tokens_used=primitives.total_tokens_generated,
                elapsed_seconds=time.perf_counter() - start_time,
                mock_mode=False,
                real_mode=True,
                routed_to=verified["role"],
                role_history=[verified["role"]],
                routing_strategy=verified["routing_strategy"],
                mode="direct",
                tokens_generated=primitives.total_tokens_generated,
                tools_used=0,
                prompt_eval_ms=primitives.total_prompt_eval_ms,
                generation_ms=primitives.total_generation_ms,
                predicted_tps=primitives._last_predicted_tps,
                completion_probabilities=(
                    llm_completion_probabilities(primitives) if request.n_probs else []
                ),
                http_overhead_ms=primitives.total_http_overhead_ms,
                **wave_ai_telemetry(routing),
                **finish_reason_fields(primitives),
            )

    cascade_result = None
    patch_retried = False
    try:
        from src.features import features
        from src.proactive_delegation.consultation_cascade import (
            prepend_initial_analysis,
            run_tier2_first_consultation,
            should_use_consultation_cascade,
        )


        from src.backends.repl_thinking_budget import budget_scope

        parameters = inspect.signature(primitives.llm_call).parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())

        def cascade_call(
            prompt,
            *,
            role,
            max_tokens,
            enable_thinking,
            reasoning_budget_tokens,
            reasoning_effort=None,
            json_schema=None,
        ):
            max_tokens = _cap_direct_tokens(request, max_tokens)
            if ds41f_thinking_off(str(role), bounded=primary_call_is_bounded(max_tokens)):
                enable_thinking = False
                reasoning_budget_tokens = 0
                reasoning_effort = None
            kwargs = {
                "role": role,
                "n_tokens": max_tokens,
                "stop_sequences": stop_seqs,
                "skip_suffix": True,
            }
            if json_schema is not None:
                kwargs["json_schema"] = json_schema
            for key, value in (
                ("enable_thinking", enable_thinking),
                ("reasoning_budget_tokens", reasoning_budget_tokens),
                ("reasoning_effort", reasoning_effort),
            ):
                if value is not None and (key in parameters or accepts_kwargs):
                    kwargs[key] = value
            # Wave O.1: the controls ride a flag-independent ContextVar to the wire, so a
            # narrower llm_call signature (or repl_thinking_budget=0) no longer drops them.
            with (
                thinking_controls_scope(
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    reasoning_budget_tokens=reasoning_budget_tokens,
                ),
                budget_scope(reasoning_budget_tokens),
            ):
                attempted_roles.add(str(role))
                return primitives.llm_call(prompt, **kwargs)

        if (
            generic_followups
            and get_strict_solo_role() is None
            and not request.force_role
            and not _closed_book_fast
            and should_use_consultation_cascade(
                str(initial_role),
                direct_prompt,
                real_mode=request.real_mode,
                escalation_compression=features().escalation_compression,
            )
        ):
            cascade_result = run_tier2_first_consultation(
                cascade_call, direct_prompt, n_tokens=default_tokens
            )
            initial_role = cascade_result.resolved_by
            answer = cascade_result.answer
            if cascade_result.resolved_by == "architect_general":
                # Wave O.1: never surface DS41F's leaked "reasoning</think>" prefix.
                answer = split_orphan_think(answer)[1]
        else:
            if (
                str(initial_role) == "architect_general"
                and not _closed_book_fast
                and request.real_mode
            ):
                direct_prompt = prepend_initial_analysis(cascade_call, direct_prompt)
            answer = direct_call(default_tokens)
        answer = answer.strip("\r\n") if inline_patch else answer.strip()
        if (
            compaction_limit
            and get_strict_solo_role() is None
            and not answer.lstrip().startswith("[ERROR")
        ):
            try:
                _limit, _unit = compaction_limit
                _meta = primitives.get_last_inference_meta() or {}
                _src = f"{request.prompt}\n{request.context or ''}"
                _chk = check_compaction_output(
                    answer, _src, _limit, _unit, completion_reason=_meta.get("completion_reason")
                )
                if not (_chk.within_budget and not _chk.missing_anchors and not _chk.truncated_tail):
                    _dl = primitives.get_request_deadline_s()
                    if _dl is None or _dl - time.perf_counter() >= 15.0:
                        _retry = direct_call(
                            default_tokens,
                            build_compaction_repair_prompt(direct_prompt, answer, _chk),
                            force_thinking_off=True,
                        ).strip()
                        _rmeta = primitives.get_last_inference_meta() or {}
                        answer = select_best_compaction(
                            answer,
                            _retry,
                            _src,
                            _limit,
                            _unit,
                            orig_completion_reason=_meta.get("completion_reason"),
                            retry_completion_reason=_rmeta.get("completion_reason"),
                        )
            except Exception:
                log.debug("Direct compaction repair failed open", exc_info=True)
    except Exception as e:
        err_text = str(e).lower()
        if "lock timeout" in err_text or "cancelled" in err_text or "deadline exceeded" in err_text:
            answer = f"[ERROR: Direct LLM call cancelled/timed out: {e}]"
            elapsed = time.perf_counter() - start_time
            return ChatResponse(
                answer=answer,
                turns=1,
                tokens_used=primitives.total_tokens_generated,
                elapsed_seconds=elapsed,
                mock_mode=False,
                real_mode=True,
                cache_stats=primitives.get_cache_stats() if primitives._backends else None,
                routed_to=str(initial_role),
                role_history=[str(initial_role)],
                routing_strategy=routing.routing_strategy,
                mode="direct",
                tokens_generated=primitives.total_tokens_generated,
                formalization_applied=routing.formalization_applied,
                tools_used=0,
                prompt_eval_ms=primitives.total_prompt_eval_ms,
                generation_ms=primitives.total_generation_ms,
                predicted_tps=primitives._last_predicted_tps,
                http_overhead_ms=primitives.total_http_overhead_ms,
                skills_retrieved=len(routing.skill_ids),
                **wave_ai_telemetry(routing),
                skill_ids=routing.skill_ids,
            )
        log.warning(
            "Direct LLM call failed (%s), retrying once...",
            e,
            extra=task_extra(
                task_id=routing.task_id,
                role=str(initial_role),
                stage="execute",
                mode="direct",
                error_type=type(e).__name__,
            ),
        )
        try:
            retry_tokens = _cap_direct_tokens(
                request,
                default_tokens if inline_patch or is_ds41f else (mcq_tokens if is_mcq else 4096),
            )
            answer = direct_call(retry_tokens)
            answer = answer.strip("\r\n") if inline_patch else answer.strip()
        except Exception as e2:
            answer = f"[ERROR: Direct LLM call failed after retry: {e2}]"
    else:
        if inline_patch and get_strict_solo_role() is None and not answer.lstrip().startswith("[ERROR"):
            try:
                vr = verify_and_repair_inline_patch(answer, request.prompt, request.context)
                if vr.verified:
                    if vr.repaired:
                        answer = vr.normalized_answer
                else:
                    deadline = primitives.get_request_deadline_s()
                    if deadline is None or deadline - time.perf_counter() >= 20.0:
                        patch_retried = True
                        retried = direct_call(
                            default_tokens,
                            build_patch_repair_prompt(direct_prompt, vr.reason, answer),
                            force_thinking_off=True,
                        ).strip("\r\n")
                        if retried.strip() and not retried.lstrip().startswith("[ERROR"):
                            rvr = verify_and_repair_inline_patch(
                                retried, request.prompt, request.context
                            )
                            if rvr.verified:
                                answer = rvr.normalized_answer
                            elif rvr.has_diff and not vr.has_diff:
                                answer = retried
            except Exception:
                log.debug("Direct inline patch verification failed open", exc_info=True)

    can_continue = generic_followups or (
        inline_patch and not patch_retried and "--- " in answer and "+++ " in answer
    )
    if can_continue and direct_called and os.getenv(
        "ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "1"
    ).strip().lower() not in ("0", "false"):
        try:
            meta = primitives.get_last_inference_meta() or {}
            deadline = primitives.get_request_deadline_s()
            if _needs_length_continuation(
                answer,
                is_code_task=is_code_task or is_debug_task,
                completion_reason=meta.get("completion_reason"),
            ) and (deadline is None or deadline - time.perf_counter() >= 25.0):
                continuation_prompt = (
                    f"{direct_prompt}\n\n"
                    "Your previous response was cut off at the token limit. Continue directly "
                    "from the exact cut-off point without repeating already-written text.\n\n"
                    f"Cut-off tail:\n{answer[-2000:]}"
                )
                with thinking_controls_scope(enable_thinking=False):
                    continuation = primitives.llm_call(
                        continuation_prompt,
                        role=str(initial_role),
                        n_tokens=1024,
                        skip_suffix=True,
                        stop_sequences=stop_seqs,
                    )
                if (
                    isinstance(continuation, str)
                    and continuation.strip()
                    and not continuation.lstrip().startswith("[ERROR:")
                ):
                    answer = _stitch_continuation(answer, continuation)
        except Exception:
            log.debug("Direct length continuation failed open", exc_info=True)

    if (
        generic_followups
        and direct_called
        and str(initial_role) == "frontdoor"
        and not strictly_pinned
        and not request.force_role
        and os.getenv("ORCHESTRATOR_DIRECT_ABSTENTION_ESCALATE", "1").strip().lower()
        not in ("0", "false")
        and _needs_abstention_escalation(answer, request.prompt)
    ):
        try:
            deadline = primitives.get_request_deadline_s()
            backends = getattr(primitives, "_backends", None)
            urls = getattr(primitives, "server_urls", None)
            available = (isinstance(backends, dict) and bool(backends.get("architect_critic"))) or (
                isinstance(urls, dict) and bool(urls.get("architect_critic"))
            )
            if available and (deadline is None or deadline - time.perf_counter() >= 25.0):
                with thinking_controls_scope(enable_thinking=False):
                    upgraded = primitives.llm_call(
                        direct_prompt,
                        role="architect_critic",
                        n_tokens=min(2048, default_tokens),
                        skip_suffix=True,
                        stop_sequences=stop_seqs,
                    )
                if isinstance(upgraded, str):
                    upgraded = upgraded.strip()
                    if (
                        upgraded
                        and not upgraded.startswith("[ERROR:")
                        and not _needs_abstention_escalation(upgraded, request.prompt)
                    ):
                        answer = upgraded
                        initial_role = Role.ARCHITECT_CRITIC
        except Exception:
            log.debug("Direct abstention escalation failed open", exc_info=True)

    decision = None
    summary = None
    if gate_enabled and direct_called and answer and not answer.startswith("[ERROR"):
        try:
            meta = (
                primary_direct_meta
                if isinstance(primary_direct_meta, dict)
                and primary_direct_meta.get("completion_probabilities")
                else (
                    primitives.get_last_inference_meta() or {}
                    if hasattr(primitives, "get_last_inference_meta")
                    else {}
                )
            )
            summary = summarize_completion_probabilities(
                meta.get("completion_probabilities"), answer_text=answer
            )
            admission = getattr(state, "admission", None)
            urls = getattr(primitives, "server_urls", None) or {}

            def queue_depth(role: str, fallback: int) -> int:
                raw = urls.get(role, "") if isinstance(urls, dict) else ""
                if not isinstance(raw, str) or not raw or admission is None:
                    return fallback
                try:
                    snapshots = [
                        admission.slot_capacity(url.strip(), role=role) for url in raw.split(",")
                    ]
                    if not snapshots or any(snapshot is None for snapshot in snapshots):
                        return fallback
                    return sum(snapshot.queued for snapshot in snapshots)
                except Exception:
                    return fallback

            decision = evaluate_uncertainty_voi(
                summary,
                queue_depth_gpu1=queue_depth("coder_escalation", 0),
                queue_depth_arch=queue_depth("architect_general", 2),
                is_code_task=is_code_task or is_debug_task,
            )
            gate_telemetry = {**(gate_telemetry or {}), **asdict(decision)}
            routing.uncertainty_gate = gate_telemetry
            if decision.action != "accept":
                log.info(
                    "Uncertainty gate %s: %s (%s)", gate_mode, decision.action, decision.reason
                )
            if (
                get_strict_solo_role() is None
                and gate_mode == "enforce"
                and decision.action != "accept"
                and not request.force_role
                and not strictly_pinned
            ):
                from src.routing.effort_controller import architect_escalation_allowed

                target = (
                    "coder_escalation"
                    if decision.action == "escalate_gpu1"
                    or not architect_escalation_allowed(getattr(request, "routing_effort", None))
                    else "architect_general"
                )
                gpu_url = urls.get("coder_escalation") if isinstance(urls, dict) else None
                targets = (target,)
                if (
                    target == "architect_general"
                    and isinstance(gpu_url, str)
                    and gpu_url.strip()
                    and "coder_escalation" not in attempted_roles
                    and not keep_off_coder
                    and decision.summary.get("uncertainty_signal") != "explicit_consult"
                    and getattr(routing, "difficulty_band", None) != "hard"
                ):
                    targets = ("coder_escalation", target)
                for target in targets:
                    if target in attempted_roles or (target == "coder_escalation" and keep_off_coder):
                        continue
                    target_tokens = (
                        _DS41F_SHORT_DIRECT_MAX_TOKENS
                        if target == "architect_general"
                        else max(default_tokens, 3072)
                    )
                    attempted_roles.add(target)
                    try:
                        with upgrade_thinking_controls(
                            target,
                            reasoning_effort=15 if target == "architect_general" else None,
                            reasoning_budget_tokens=1536 if target == "coder_escalation" else None,
                        ):
                            upgraded = primitives.llm_call(
                                direct_prompt,
                                role=target,
                                n_tokens=_cap_direct_tokens(request, target_tokens),
                                skip_suffix=True,
                            )
                    except Exception:
                        log.debug("Uncertainty gate upgrade failed for %s", target, exc_info=True)
                        continue
                    getter = getattr(primitives, "get_last_inference_meta", None)
                    upgrade_meta = (
                        getter()
                        if callable(getter)
                        else getattr(primitives, "_last_inference_meta", None)
                    )
                    keep_primary = (
                        isinstance(upgrade_meta, dict)
                        and upgrade_meta.get("completion_reason") == "length"
                        and isinstance(answer, str)
                        and bool(answer.strip())
                        and not answer.lstrip().startswith("[ERROR")
                    )
                    if keep_primary:
                        gate_telemetry["escalation_truncated_kept_primary"] = True
                    elif isinstance(upgraded, str):
                        upgraded = split_orphan_think(upgraded)[1].strip()
                        if upgraded and not upgraded.startswith("[ERROR:"):
                            answer = upgraded
                            initial_role = target
                            gate_telemetry.pop("escalation_truncated_kept_primary", None)
                            break
        except Exception:
            log.debug("Uncertainty gate failed open", exc_info=True)

    if (
        generic_followups
        and direct_called
        and answer
        and answer.strip()
        and not answer.lstrip().startswith("[ERROR")
        and not request.force_role
    ):

        def architect_total_busy() -> int:
            from src.runtime.cpu_region_lock import get_role_queue_depth

            admission = getattr(state, "admission", None)
            urls = getattr(primitives, "server_urls", None) or {}
            raw = urls.get("architect_general", "") if isinstance(urls, dict) else ""
            depth = 0
            if admission and isinstance(raw, str) and raw:
                snapshots = [
                    admission.slot_capacity(url.strip(), role="architect_general")
                    for url in raw.split(",")
                ]
                if snapshots and all(snapshot is not None for snapshot in snapshots):
                    depth = sum(
                        int(getattr(snapshot, "active", 0) or 0) + int(snapshot.queued)
                        for snapshot in snapshots
                    )
            cross = get_role_queue_depth("architect_general")
            if isinstance(cross, dict):
                cross_total = int(
                    cross.get(
                        "total",
                        int(cross.get("active", 0)) + int(cross.get("waiting", 0)),
                    )
                )
            else:
                cross_total = int(cross or 0)
            return max(depth, cross_total)

        dm_entry_role = str(initial_role)
        try:
            from src.typed_decisions.transition_gates import (
                evaluate_post_frontdoor_gate,
                post_frontdoor_gate_mode,
            )

            if (
                dm_entry_role == "frontdoor"
                and post_frontdoor_gate_mode() != "off"
                and (decision is None or decision.action == "accept")
            ):
                dm_pf = evaluate_post_frontdoor_gate(
                    request_text=request.prompt,
                    candidate_answer=answer,
                    uncertainty_score=decision.summary.get("uncertainty_score")
                    if decision
                    else None,
                    mean_logprob=summary.mean_logprob if summary else None,
                    min_logprob=summary.min_logprob if summary else None,
                    tokens_generated=summary.token_count if summary else None,
                    difficulty_band=getattr(routing, "difficulty_band", None),
                    factual_risk_band=getattr(routing, "factual_risk_band", None),
                    routing_effort=getattr(request, "routing_effort", None),
                )
                if dm_pf is not None:
                    if gate_telemetry is None:
                        gate_telemetry = {}
                    gate_telemetry["dm_post_frontdoor"] = asdict(dm_pf)
                    routing.uncertainty_gate = gate_telemetry
                    target = None
                    if not strictly_pinned and dm_pf.mode == "enforce" and dm_pf.should_escalate:
                        from src.routing.effort_controller import architect_escalation_allowed

                        try:
                            from src.typed_decisions.transition_gates import (
                                post_frontdoor_arch_threshold,
                            )

                            from src.routing.effort_controller import (
                                apply_threshold_delta as _apply_delta,
                                resolve_effort_profile as _res_profile,
                            )

                            arch_thresh = _apply_delta(
                                post_frontdoor_arch_threshold(),
                                _res_profile(
                                    getattr(request, "routing_effort", None)
                                ).post_frontdoor_arch_threshold_delta,
                            )
                        except Exception:
                            arch_thresh = 0.99
                        p_esc = float(getattr(dm_pf, "p_escalate", 1.0))
                        busy = architect_total_busy()
                        long_prompt = len(request.prompt or "") > 3000
                        _prompt_lc = (request.prompt or "").lower()
                        is_code_trace = any(
                            cue in _prompt_lc
                            for cue in (
                                "def ",
                                "class ",
                                "return ",
                                "```",
                                "function ",
                                "output of",
                            )
                        )
                        high_factual_risk = (
                            str(getattr(routing, "factual_risk_band", "") or "").lower() == "high"
                        )
                        target = (
                            "architect_general"
                            if (
                                not is_code_task
                                and not is_debug_task
                                and not is_code_trace
                                and not high_factual_risk
                                and not long_prompt
                                and p_esc >= arch_thresh
                                and busy < 2
                                and architect_escalation_allowed(
                                    getattr(request, "routing_effort", None)
                                )
                            )
                            else "coder_escalation"
                        )
                    if target and (target == "architect_general" or not keep_off_coder):
                        gate_telemetry["dm_post_frontdoor"]["escalated_to"] = target
                        gate_telemetry["dm_post_frontdoor"]["arch_busy"] = busy
                        _cb_fast = target == "architect_general" and (
                            _is_closed_book_factual_request(request, routing)
                        )
                        if _cb_fast:
                            gate_telemetry["dm_post_frontdoor"]["closed_book_fast"] = True
                        upgrade_tokens = (
                            max(256, env_int("ORCHESTRATOR_DS41F_CLOSED_BOOK_MAX_TOKENS", 768))
                            if _cb_fast
                            else 2560
                            if target == "architect_general"
                            else max(default_tokens, 3584)
                        )
                        with upgrade_thinking_controls(
                            target,
                            reasoning_effort=(
                                _closed_book_effort()
                                if _cb_fast
                                else 20
                                if target == "architect_general"
                                else None
                            ),
                            reasoning_budget_tokens=(
                                max(128, env_int("ORCHESTRATOR_DS41F_CLOSED_BOOK_THINK_BUDGET", 384))
                                if _cb_fast
                                else 1536
                            ),
                        ):
                            attempted_roles.add(target)
                            upgraded = primitives.llm_call(
                                direct_prompt,
                                role=target,
                                n_tokens=_cap_direct_tokens(request, upgrade_tokens),
                                skip_suffix=True,
                            )
                        getter = getattr(primitives, "get_last_inference_meta", None)
                        upgrade_meta = (
                            getter()
                            if callable(getter)
                            else getattr(primitives, "_last_inference_meta", None)
                        )
                        keep_primary = (
                            isinstance(upgrade_meta, dict)
                            and upgrade_meta.get("completion_reason") == "length"
                            and isinstance(answer, str)
                            and bool(answer.strip())
                            and not answer.lstrip().startswith("[ERROR")
                        )
                        if keep_primary:
                            gate_telemetry["dm_post_frontdoor"][
                                "escalation_truncated_kept_primary"
                            ] = True
                        elif isinstance(upgraded, str):
                            upgraded = split_orphan_think(upgraded)[1].strip()
                            if upgraded and not upgraded.startswith("[ERROR"):
                                answer, initial_role = upgraded, target
                                gate_telemetry["dm_post_frontdoor"]["escalation_applied"] = True
        except Exception:
            log.warning("Post-frontdoor gate failed open", exc_info=True)

        try:
            from src.typed_decisions.transition_gates import (
                evaluate_post_specialist_gate,
                post_specialist_gate_mode,
            )

            if dm_entry_role == "coder_escalation" and post_specialist_gate_mode() != "off":
                dm_ps = evaluate_post_specialist_gate(
                    request_text=request.prompt,
                    candidate_answer=answer,
                    specialist="coder_escalation",
                    difficulty_band=getattr(routing, "difficulty_band", None),
                    factual_risk_band=getattr(routing, "factual_risk_band", None),
                    routing_effort=getattr(request, "routing_effort", None),
                )
                if dm_ps is not None:
                    if gate_telemetry is None:
                        gate_telemetry = {}
                    gate_telemetry["dm_post_specialist"] = asdict(dm_ps)
                    routing.uncertainty_gate = gate_telemetry
                    if dm_ps.mode == "enforce" and dm_ps.should_escalate:
                        try:
                            from src.typed_decisions.transition_gates import (
                                post_specialist_max_busy,
                            )

                            max_busy = post_specialist_max_busy()
                        except Exception:
                            max_busy = 3
                        p_ps = float(getattr(dm_ps, "p_escalate", 0.0))
                        effective_cap = max_busy + (1 if p_ps >= 0.88 else 0)
                        busy = architect_total_busy()
                        _cb = _is_closed_book_factual_request(request, routing)
                        if not _cb:
                            effective_cap = min(
                                effective_cap,
                                max(0, env_int("ORCHESTRATOR_DM_POST_SPEC_NON_CB_MAX_BUSY", 2)),
                            )
                        gate_telemetry["dm_post_specialist"]["arch_busy"] = busy
                        gate_telemetry["dm_post_specialist"]["arch_busy_cap"] = effective_cap
                        from src.routing.effort_controller import (
                            architect_escalation_allowed as _arch_ok,
                        )

                        if not _arch_ok(getattr(request, "routing_effort", None)):
                            gate_telemetry["dm_post_specialist"]["skipped_reason"] = (
                                "ultra_fast_no_architect"
                            )
                        elif busy < effective_cap:
                            _ps_tel = gate_telemetry["dm_post_specialist"]
                            _tok_after = int(getattr(primitives, "total_tokens_generated", 0) or 0)
                            prior_specialist_tokens = max(
                                int(summary.token_count or 0) if summary else 0,
                                max(0, _tok_after - (tokens_before_direct or 0)),
                            )
                            high_tok_cutoff = env_int("ORCHESTRATOR_DM_POST_SPEC_HIGH_TOK_CUTOFF", 2200)
                            try:
                                high_tok_p_min = float(
                                    os.environ.get("ORCHESTRATOR_DM_POST_SPEC_HIGH_TOK_P_MIN", "1.01")
                                )
                            except ValueError:
                                high_tok_p_min = 1.01
                            _have_ans = (
                                isinstance(answer, str)
                                and bool(answer.strip())
                                and not answer.lstrip().startswith("[ERROR")
                            )
                            _high = (
                                not _cb and prior_specialist_tokens >= high_tok_cutoff and _have_ans
                            )
                            if _high and p_ps < high_tok_p_min:
                                _ps_tel["skipped_reason"] = "high_prior_spend_low_p"
                                _ps_tel["prior_specialist_tokens"] = prior_specialist_tokens
                            else:
                                _ps_tel["escalated_to"] = "architect_general"
                                if _cb:
                                    _ps_tel["closed_book_fast"] = True
                                    _esc_prompt = direct_prompt
                                    _eff = _closed_book_effort()
                                    _bud = max(
                                        128, env_int("ORCHESTRATOR_DS41F_CLOSED_BOOK_THINK_BUDGET", 384)
                                    )
                                    _ntok = _cap_direct_tokens(
                                        request,
                                        max(256, env_int("ORCHESTRATOR_DS41F_CLOSED_BOOK_MAX_TOKENS", 768)),
                                    )
                                else:
                                    _esc_prompt = _enrich_escalation_prompt_with_brief(
                                        primitives,
                                        direct_prompt,
                                        answer,
                                        "coder_escalation",
                                        telemetry=_ps_tel,
                                    )
                                    if _high:
                                        _ps_tel["prior_specialist_tokens"] = prior_specialist_tokens
                                        _eff = 15
                                        _bud = max(
                                            256,
                                            env_int("ORCHESTRATOR_DM_POST_SPEC_HIGH_TOK_THINK_BUDGET", 896),
                                        )
                                        _ntok = _cap_direct_tokens(
                                            request,
                                            max(512, env_int("ORCHESTRATOR_DM_POST_SPEC_HIGH_TOK_MAX_TOKENS", 1536)),
                                        )
                                    else:
                                        _eff = 20
                                        _bud = max(
                                            256, env_int("ORCHESTRATOR_DM_POST_SPEC_THINK_BUDGET", 1152)
                                        )
                                        _ntok = _cap_direct_tokens(
                                            request,
                                            max(512, env_int("ORCHESTRATOR_DM_POST_SPEC_MAX_TOKENS", 2048)),
                                        )
                                with upgrade_thinking_controls(
                                    "architect_general",
                                    reasoning_effort=_eff,
                                    reasoning_budget_tokens=_bud,
                                ):
                                    attempted_roles.add("architect_general")
                                    upgraded = primitives.llm_call(
                                        _esc_prompt,
                                        role="architect_general",
                                        n_tokens=_ntok,
                                        skip_suffix=True,
                                    )
                                getter = getattr(primitives, "get_last_inference_meta", None)
                                upgrade_meta = (
                                    getter()
                                    if callable(getter)
                                    else getattr(primitives, "_last_inference_meta", None)
                                )
                                keep_primary = (
                                    isinstance(upgrade_meta, dict)
                                    and upgrade_meta.get("completion_reason") == "length"
                                    and _have_ans
                                )
                                if keep_primary:
                                    _ps_tel["escalation_truncated_kept_primary"] = True
                                elif isinstance(upgraded, str):
                                    upgraded = split_orphan_think(upgraded)[1].strip()
                                    if upgraded and not upgraded.startswith("[ERROR"):
                                        answer, initial_role = upgraded, "architect_general"
                                        _ps_tel["escalation_applied"] = True
        except Exception:
            log.warning("Post-specialist gate failed open", exc_info=True)

    if generic_followups and _is_raw_tool_call_leak(answer):
        log.warning(
            "Direct lane raw tool_call leak on role=%s; retrying once without tool markup",
            initial_role,
        )
        try:
            retried = direct_call(default_tokens, direct_prompt + _NO_TOOLS_REMINDER)
            if (
                isinstance(retried, str)
                and retried.strip()
                and not retried.startswith("[ERROR")
                and not _is_raw_tool_call_leak(retried)
            ):
                answer = retried
        except Exception:
            log.debug("Direct tool_call leak retry failed open", exc_info=True)

    # Defense-in-depth: truncate if model loops back to prompt
    if answer and not answer.startswith("[ERROR"):
        answer = _truncate_looped_answer(answer, direct_prompt)
        answer = _restore_stripped_answer_stop(answer)
        # Direct completions have no native tool-call channel.
        cleaned = _TOOL_CALL_LEAK_RE.sub("", answer)
        if cleaned != answer and cleaned.strip():
            answer = cleaned.strip()

    # 2026-05-23: previously stripped gemma-4 `<|channel>thought` markers
    # here as a stop-gap for /completion-routed gemma-4 output. That fix
    # was retired in commit 2c1711a once worker_general roles were
    # switched to /v1/chat/completions (server-side jinja parses the
    # multi-channel format cleanly). If a future gemma-family role
    # leaks channel markers, restore the call to
    # strip_gemma4_channel_markers() — the helper is still in chat_utils.

    # Output formalizer: enforce format constraints
    if generic_followups and answer and not answer.startswith("[ERROR") and not request.force_role:
        should_fmt, fmt_spec = _should_formalize(request.prompt)
        if should_fmt:
            answer = _formalize_output(answer, request.prompt, fmt_spec, primitives)

    if _hint == _CONCISE_HINT and not (is_mcq or is_code_task or is_debug_task):
        answer = _restore_dropped_identifier_prefix(answer, request.prompt, request.context or "")

    # Entropy-inspired output quality check
    quality_target = Role.CODER_ESCALATION
    if str(quality_target) in attempted_roles:
        quality_target = Role.ARCHITECT_GENERAL

    allow_quality_escalation = generic_followups and not keep_off_coder and not request.force_role
    quality_controls = nullcontext()
    if quality_target == Role.ARCHITECT_GENERAL:
        from src.routing.effort_controller import architect_escalation_allowed

        allow_quality_escalation = (
            allow_quality_escalation
            and str(quality_target) not in attempted_roles
            and architect_escalation_allowed(getattr(request, "routing_effort", None))
        )
        if ds41f_thinking_off(str(quality_target), bounded=True):
            quality_controls = thinking_controls_scope(enable_thinking=False, reasoning_budget_tokens=0)

    with quality_controls:
        answer, initial_role = _quality_escalate(
            answer,
            direct_prompt,
            primitives,
            initial_role,
            allow_escalation=allow_quality_escalation,
            escalation_role=quality_target,
            request_id=request.request_id or routing.task_id,
            progress_logger=getattr(state, "progress_logger", None),
            task_id=routing.task_id,
        )

    from src.features import features as _fsf_features

    answer, _fsf_fired = maybe_search_fallback(
        request, answer, primitives, initial_role, enabled=_fsf_features().factual_search_fallback
    )

    if cascade_result and cascade_result.resolved_by != str(initial_role):
        cascade_result.resolved_by = str(initial_role)
        cascade_result.role_history.append(str(initial_role))

    elapsed = time.perf_counter() - start_time
    state.increment_request(mock_mode=False, turns=1)
    answer_chars = len(answer or "")
    success = bool((answer or "").strip()) and not answer.startswith("[ERROR")

    if state.progress_logger:
        state.progress_logger.log_task_completed(
            task_id=routing.task_id,
            success=success,
            details=f"Direct answer mode ({initial_role}), {elapsed:.3f}s",
            completion_meta={
                "producer_role": str(initial_role),
                "delegation_lineage": cascade_result.role_history
                if cascade_result
                else [str(initial_role)],
                "final_answer_role": str(initial_role),
                "answer_chars": answer_chars,
                **llm_completion_meta(primitives),
                **({"uncertainty_gate": gate_telemetry} if gate_telemetry else {}),
                # M-11a2b: the answer itself, not just its length. `answer_chars`
                # alone is why every episodic row could say a route succeeded but
                # never what it produced.
                **work_completion_meta(answer=answer),
                # `success` above is False for BOTH an in-band
                # `[ERROR: Direct LLM call cancelled/timed out: ...]` banner and
                # an empty reply — neither of which is a statement about answer
                # quality. Stamping the structural disposition keeps the reward
                # writer from turning a backend blip into `initial_q = 0.25`,
                # below the 0.3 retrieval floor. A real wrong answer is
                # unstamped and still earns its negative reward.
                **failure_disposition_meta(
                    answer=answer,
                    tokens_generated=primitives.total_tokens_generated,
                ),
            },
        )
        score_completed_task(
            state,
            routing.task_id,
            force_role=request.force_role,
            real_mode=request.real_mode,
        )

    cache_stats = primitives.get_cache_stats() if primitives._backends else None

    return ChatResponse(
        answer=answer,
        turns=1,
        tokens_used=primitives.total_tokens_generated,
        elapsed_seconds=elapsed,
        mock_mode=False,
        real_mode=True,
        cache_stats=cache_stats,
        routed_to=cascade_result.resolved_by if cascade_result else str(initial_role),
        role_history=cascade_result.role_history if cascade_result else [str(initial_role)],
        routing_strategy=(
            "tier2_first_consultation_cascade" if cascade_result else routing.routing_strategy
        ),
        mode="direct",
        tokens_generated=primitives.total_tokens_generated,
        formalization_applied=routing.formalization_applied,
        tools_used=1 if _fsf_fired else 0,
        tools_called=["web_search"] if _fsf_fired else [],
        prompt_eval_ms=primitives.total_prompt_eval_ms,
        generation_ms=primitives.total_generation_ms,
        predicted_tps=primitives._last_predicted_tps,
        completion_probabilities=(
            llm_completion_probabilities(primitives) if request.n_probs else []
        ),
        http_overhead_ms=primitives.total_http_overhead_ms,
        skills_retrieved=len(routing.skill_ids),
        **wave_ai_telemetry(routing),
        skill_ids=routing.skill_ids,
        **finish_reason_fields(primitives),
    )
