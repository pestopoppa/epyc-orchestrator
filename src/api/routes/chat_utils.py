"""Utility functions and constants for chat endpoints.

Extracted from chat.py during Phase 1 decomposition.
Contains: token estimation, stub detection, answer resolution,
output quality heuristics, format enforcement, and shared constants.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.features import features
from src.prompt_builders import (
    build_formalizer_prompt,
    detect_format_constraints,
)
from src.roles import Role

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.llm_primitives import LLMPrimitives
    from src.repl_environment.types import ExecutionResult
    from src.services.document_preprocessor import PreprocessingResult


async def watch_disconnect(http_request: Any, cancel_event: threading.Event) -> None:
    """Set ``cancel_event`` once the HTTP client disconnects (polled every 100 ms)."""
    while not cancel_event.is_set():
        try:
            if await http_request.is_disconnected():
                cancel_event.set()
                return
        except Exception:
            # Best-effort disconnect tracking; ignore transient request state errors.
            return
        await asyncio.sleep(0.1)


_UNSET = object()


async def to_thread_keeping_context(fn: Any, /, *args: Any, **kwargs: Any) -> Any:
    """``asyncio.to_thread`` that also keeps the ContextVars ``fn`` sets.

    For request-setup work that is blocking (embedder HTTP, FAISS) but also binds
    per-request ContextVars, e.g. routing-stage timing (A1-01).
    """
    ctx = contextvars.copy_context()
    result = await asyncio.to_thread(ctx.run, fn, *args, **kwargs)
    for var, value in ctx.items():
        if var.get(_UNSET) is not value:
            var.set(value)
    return result


# ── Role-specific timeouts (Phase 1b: KV cache bug mitigation) ──────────
# Sourced lazily from centralized config (src.config.TimeoutsConfig) — A1-14:
# avoids calling get_config() at module import time while preserving module
# attribute compatibility via PEP 562 __getattr__.
from src.config import get_config as _get_config


def role_timeout_for(role: str) -> int:
    """Return the current configured timeout for a role via live ``get_config()``."""
    return _get_config().timeouts.for_role(role)


def _default_timeout_s() -> int:
    return _get_config().timeouts.default_request


def _three_stage_config() -> dict[str, Any]:
    chat_cfg = _get_config().chat
    return {
        "enabled": True,
        "threshold_tokens": chat_cfg.summarization_threshold_tokens,
        "multi_doc_discount": chat_cfg.multi_doc_discount,
        "stage1_role": Role.FRONTDOOR,
        "stage2_role": Role.INGEST_LONG_CONTEXT,
        "compression": {
            "enabled": chat_cfg.compression_enabled,
            "min_chars": chat_cfg.compression_min_chars,
            "target_ratio": chat_cfg.compression_target_ratio,
            "stage1_context_limit": chat_cfg.stage1_context_limit,
        },
    }


def _long_context_config() -> dict[str, Any]:
    chat_cfg = _get_config().chat
    return {
        "enabled": chat_cfg.long_context_enabled,
        "threshold_chars": chat_cfg.long_context_threshold_chars,
        "max_turns": chat_cfg.long_context_max_turns,
    }


def __getattr__(name: str) -> Any:
    """Lazy config-backed module constants (A1-14: zero import-time config work)."""
    if name == "ROLE_TIMEOUTS":
        return _get_config().timeouts.role_timeouts_dict()
    if name == "DEFAULT_TIMEOUT_S":
        return _default_timeout_s()
    if name in ("THREE_STAGE_CONFIG", "TWO_STAGE_CONFIG"):
        return _three_stage_config()
    if name == "QWEN_STOP":
        return _get_config().llm.qwen_stop_token
    if name == "LONG_CONTEXT_CONFIG":
        return _long_context_config()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class RoutingResult:
    """Encapsulates all routing decisions made before execution.

    Created by _route_request(), consumed by mode handlers and response builder.
    Frozen after creation — routing is a read-only decision.
    """

    task_id: str
    task_ir: dict
    use_mock: bool
    routing_decision: list = field(default_factory=list)
    routing_strategy: str = ""
    formalization_applied: bool = False
    # Input formalization uses a separate generation subprocess without exact
    # prompt-token reporting, so any attempt makes request generation usage unknown.
    formalization_attempted: bool = False
    timeout_s: int = field(default_factory=_default_timeout_s)
    document_result: PreprocessingResult | None = None
    tool_required: bool = False  # True when task needs tools (file search, computation)
    tool_hint: str | None = None  # Specific tool name if deterministic
    skill_context: str = ""  # Formatted skill text for prompt injection (SkillRL §3.2)
    skill_ids: list[str] = field(default_factory=list)  # IDs of retrieved skills
    # Factual-risk scoring (populated in shadow/enforce mode, empty when off)
    factual_risk_score: float = 0.0
    factual_risk_band: str = ""
    factual_risk_mode: str = ""
    # Difficulty-adaptive signal (populated in shadow/enforce mode, empty when off)
    difficulty_score: float = 0.0
    difficulty_band: str = ""
    # Estimated pre-inference cost (relative units: tier_weight × estimated_tokens / 1M)
    estimated_cost: float = 0.0
    # Trinity tri-role axis (TR-2.1 of tri-role-coordinator-architecture.md).
    # Per-call assignment {"thinker", "worker", "verifier"}, orthogonal to
    # routing_decision (which selects the model). Default "worker" for backward
    # compat with pre-TR-2 callers. Logged in shadow mode regardless of feature
    # flag; only acted on when ORCHESTRATOR_ROLE_AWARE_ROUTING=1.
    assigned_role: str = "worker"
    # Passive/enforce X-MAS routing metadata, populated only when X-MAS config
    # is enabled. Kept with the routing result so downstream execution gates can
    # respect an applied enforce decision without parsing strategy strings.
    xmas_meta: dict | None = None
    # TR-4.1 role+model composition (RoleModelComposition as dict). None unless
    # ORCHESTRATOR_ROLE_AWARE_ROUTING is ON.
    role_model_composition: dict | None = None
    # Set only by the opt-in routing budget policy; None preserves caller/default behavior.
    reasoning_budget: int | None = None
    # Optional policy output, clamped to the decode reserve already used for admission.
    generation_max_tokens: int | None = None
    # Decision-model gate metadata (empty when the gate did not run).
    dm_route_tier: str = ""
    dm_complexity: str = ""
    thinking_tier: str = ""

    @property
    def role(self) -> str:
        """Primary role for this request."""
        if self.routing_decision:
            return str(self.routing_decision[0])
        return str(Role.FRONTDOOR)

    def timeout_for_role(self, role: str) -> int:
        """Get timeout for a specific role (used during escalation)."""
        return role_timeout_for(role)


def _estimate_tokens(text: str) -> int:
    """Estimate token count from text (rough: 4 chars per token)."""
    return len(text) // 4


# ── Chat template application (per-role) ───────────────────────────────
#
# chat.py's direct-mode path used to hardcode the Qwen3 ChatML template
# unconditionally before sending to /completion. That broke silently after
# the 2026-05-08 worker_general swap to gemma-4-26B-A4B-it (gemma uses
# <start_of_turn>...<end_of_turn>, not <|im_start|>...<|im_end|>). Routes
# to worker_general/worker_summarize aliases started producing
# 0 tokens — gemma4 saw the Qwen markers as random tokens and refused to
# generate, after which the orchestrator escalated to frontdoor (real cost:
# ~60s of dead-loop time per request).
#
# This helper inspects the chosen role's model name (from the live registry)
# and emits the correct turn-marker wrapper. Unknown model families return
# the prompt unchanged (defensive: never make things worse than the
# pass-through baseline).
#
# Family detection is case-insensitive substring match on `model.name`.
# Note: llama-server's /chat/completions endpoint applies the Jinja template
# server-side from the GGUF metadata — that's the more principled path. We
# keep this orchestrator-side wrapper because the direct path goes through
# /completion (which does not), and rewriting that backend is a larger
# refactor.

_TEMPLATE_QWEN_CHATML = (
    "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
)
# Gemma 2 / Gemma 3 use the classic `<start_of_turn>` / `<end_of_turn>`
# turn markers.
_TEMPLATE_GEMMA3 = (
    "<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n"
)
# Gemma 4 (e.g. gemma-4-26B-A4B-it) actually ships a NEW multi-channel
# template with `<|turn>` / `<turn|>` markers + a `<|channel>thought`
# reasoning channel. Verified 2026-05-22 by reading the GGUF's embedded
# chat_template + calling the live server's /apply-template endpoint.
# HOWEVER: empirically (2026-05-22), feeding the proper gemma-4 template
# to ik_llama.cpp's /completion endpoint TIMES OUT with 0 tokens (tested
# with and without the channel prefix). The /v1/chat/completions
# endpoint with --jinja works fine (returns answers in 0.07s).
#
# Until worker_general's backend is switched to /chat/completions, fall
# back to the gemma-3 template — it produces output with some
# `<|channel>` artifacts in the response (visible bytes that need
# stripping downstream) but at least the request completes. The
# completion-quality issue is documented as a follow-up; see deferred
# section in the 2026-05-22 progress entry.
_TEMPLATE_GEMMA4 = _TEMPLATE_GEMMA3
_TEMPLATE_LLAMA3 = (
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
    "{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
)


def _detect_template_family(model_name: str) -> str:
    """Return a family identifier for `model_name`, or 'unknown'.

    Match order matters: more-specific variants first (e.g. gemma-4
    before gemma).
    """
    if not model_name:
        return "unknown"
    n = model_name.lower()
    # Gemma 4 — uses the new <|turn>/<channel|> template, different from
    # gemma 2/3. Match BEFORE generic "gemma" so we route to the right
    # family.
    if "gemma-4" in n or "gemma4" in n:
        return "gemma4"
    # Gemma 2/3 — classic start_of_turn/end_of_turn template.
    if "gemma" in n:
        return "gemma3"
    # MiniMax-M2: uses ChatML-ish but with different markers; pass-through for now
    if "minimax" in n:
        return "minimax"
    # Llama 3.x — needs the header-id template
    if "llama-3" in n or "llama3" in n or "meta-llama-3" in n:
        return "llama3"
    # Qwen family (Qwen2.5, Qwen3, Qwen3.5, Qwen3.6, Qwen3-Next, Qwen-VL, etc.)
    # This is the broadest match — keep it last so more specific families win.
    if "qwen" in n or "deepseek-r1-distill-qwen" in n:
        return "qwen"
    # Phi-4 uses Phi-4 chat template (close to ChatML); pass-through default
    if "phi-4" in n or "phi4" in n:
        return "phi"
    return "unknown"


def _wrap_for_family(user_prompt: str, family: str) -> str:
    """Apply turn-marker wrap for a known family; pass-through otherwise."""
    if family == "gemma4":
        return _TEMPLATE_GEMMA4.format(user=user_prompt)
    if family == "gemma3" or family == "gemma":  # alias kept for back-compat
        return _TEMPLATE_GEMMA3.format(user=user_prompt)
    if family == "llama3":
        return _TEMPLATE_LLAMA3.format(user=user_prompt)
    if family in ("qwen", "minimax", "phi"):
        # MiniMax + Phi-4 both accept Qwen-style ChatML markers per empirical
        # check. If a future model breaks, add a dedicated entry above.
        return _TEMPLATE_QWEN_CHATML.format(user=user_prompt)
    return user_prompt


def _is_already_templated(user_prompt: str) -> bool:
    """True if `user_prompt` already contains any known turn markers."""
    return (
        "<|im_start|>" in user_prompt
        or "<start_of_turn>" in user_prompt  # gemma 2/3
        or "<|turn>" in user_prompt  # gemma 4
        or "<|begin_of_text|>" in user_prompt
    )


def apply_chat_template_for_model(model_name: str, user_prompt: str) -> str:
    """Wrap `user_prompt` with markers appropriate for `model_name`.

    Use this when the caller already knows the model name (e.g. worker_pool
    has it via `WorkerConfig.model_path`'s basename). For callers that only
    know the role, use `apply_chat_template_for_role` instead.

    Returns the prompt unchanged if it's already templated or if the family
    is unknown. Never raises.
    """
    if not user_prompt or _is_already_templated(user_prompt):
        return user_prompt
    family = _detect_template_family(model_name)
    out = _wrap_for_family(user_prompt, family)
    if out is user_prompt and family == "unknown":
        log.debug(
            "apply_chat_template_for_model: no template for model=%s; passing through",
            model_name,
        )
    return out


def apply_chat_template_for_role(
    role_name: str,
    user_prompt: str,
    registry: "object | None" = None,
) -> str:
    """Wrap `user_prompt` with the role's chat-template turn markers.

    Looks up the role's model name from the registry and dispatches to
    `apply_chat_template_for_model`. Returns the original prompt unchanged
    if it's already templated, or wrapped with the Qwen ChatML fallback if
    registry/role lookup fails (preserves the legacy behavior used by the
    dominant Qwen-stack callers).

    Safe to call from chat.py and worker_pool; never raises.
    """
    if not user_prompt or _is_already_templated(user_prompt):
        return user_prompt
    canonical_role_name = str(Role.from_string(role_name) or role_name)
    if registry is None:
        # Legacy fallback: Qwen ChatML — matches pre-fix behavior for callers
        # that can't see the registry. The dominant stack is Qwen, so the
        # fallback is "right by default" for unknown-registry callers.
        return _TEMPLATE_QWEN_CHATML.format(user=user_prompt)
    try:
        role = registry.get_role(canonical_role_name)  # type: ignore[attr-defined]
        model_name = getattr(role.model, "name", "") or ""
    except Exception as exc:
        log.warning(
            "apply_chat_template_for_role: registry lookup failed for role=%s: %s — "
            "using Qwen ChatML fallback",
            role_name, exc,
        )
        return _TEMPLATE_QWEN_CHATML.format(user=user_prompt)
    return apply_chat_template_for_model(model_name, user_prompt)


def _is_stub_final(text: str) -> bool:
    """Detect when FINAL() arg is a stub pointing to printed output.

    Models often print their analysis via print(), then call
    FINAL("Analysis complete. See above.") — the real content
    is in result.output, not result.final_answer.
    """
    from src.classifiers import is_stub_final

    return is_stub_final(text)


def _strip_tool_outputs(text: str, tool_outputs: list[str]) -> str:
    """Strip known tool outputs from captured REPL output.

    Delegates to src.classifiers.output_parser.strip_tool_outputs.
    """
    from src.classifiers import strip_tool_outputs

    return strip_tool_outputs(text, tool_outputs)


# 2026-05-23: `strip_gemma4_channel_markers()` retired entirely.
# It was added 2026-05-22 (commit 3d69e97) as a stop-gap to clean
# `<|channel>thought\n<channel|>` artifacts that gemma-4-26B-A4B-it
# emitted into /completion responses. The /v1/chat/completions
# migration (commit 2c1711a, 2026-05-23) made the helper unreachable —
# all gemma-family worker roles now route via /v1/chat/completions
# which applies --jinja server-side and parses the multi-channel
# format cleanly. The wire-up in direct_stage.py was removed in
# ab889b1; this turn fully retires the helper to avoid carrying dead
# code. If a future gemma-family role ever lands on /completion, see
# wiki/chat-templates.md for the proper handling.


_FUNCTION_REPR_RE = re.compile(r"<(?:function|class|module) \w+ at 0x[0-9a-fA-F]+>")


def _resolve_answer(result: "ExecutionResult", tool_outputs: list[str] | None = None) -> str:
    """Extract the best answer from an ExecutionResult.

    Handles cases where the model prints content then uses a stub FINAL().
    Strips tool outputs (my_role, route_advice, list_dir) from captured output.
    Strips Python object repr strings that leak when model evaluates a bare name.
    """
    captured = result.output.strip() if result.output else ""
    final = result.final_answer or ""

    # Strip tool outputs from captured stdout
    if tool_outputs:
        captured = _strip_tool_outputs(captured, tool_outputs)

    # Guard: strip function/class repr strings from captured output.
    # These leak when the model's last REPL turn evaluates a bare function name
    # (e.g. `is_valid_parenthese`) without calling FINAL() — Python echoes
    # `<function is_valid_parenthese at 0x...>` which becomes the answer.
    if captured and _FUNCTION_REPR_RE.fullmatch(captured):
        captured = ""
    if final and _FUNCTION_REPR_RE.fullmatch(final.strip()):
        final = ""

    if captured and _is_stub_final(final):
        return captured
    elif captured and final and captured != final:
        # Prepend captured output if FINAL() doesn't already contain it
        if final not in captured:
            return f"{captured}\n\n{final}"
        return final
    else:
        return final


def _truncate_looped_answer(answer: str, prompt: str) -> str:
    """Truncate answer if prompt text reappears (loop detection).

    Delegates to src.classifiers.output_parser.truncate_looped_answer.
    """
    from src.classifiers import truncate_looped_answer

    return truncate_looped_answer(answer, prompt)


def _should_formalize(prompt: str) -> tuple[bool, str]:
    """Detect if the prompt has format constraints that need enforcement.

    Args:
        prompt: The user's prompt.

    Returns:
        Tuple of (should_formalize, format_spec_description).
    """
    if not features().output_formalizer:
        return False, ""

    constraints = detect_format_constraints(prompt)
    if constraints:
        return True, "; ".join(constraints)
    return False, ""


_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _check_format_part(answer: str, part: str) -> bool | None:
    """Tri-state deterministic check of one constraint: True/False/None(unknown)."""
    part = part.strip().lower()
    text = answer.strip()
    if m := re.fullmatch(r"exactly (\d+) words", part):
        return len(text.split()) == int(m.group(1))
    if m := re.fullmatch(r"at most (\d+) words", part):
        return len(text.split()) <= int(m.group(1))
    if part == "json format":
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        try:
            json.loads(body)
            return True
        except ValueError:
            return False
    if part == "numbered list":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return bool(lines) and all(re.match(r"\s*\d+[.)]\s+\S", ln) for ln in lines)
    if part == "bullet list":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return bool(lines) and all(re.match(r"\s*[-*\u2022]\s+\S", ln) for ln in lines)
    if part == "uppercase":
        return text == text.upper()
    if part == "lowercase":
        return text == text.lower()
    if part == "one sentence":
        return len(re.findall(r"[.!?](?:\s|$)", text)) <= 1 and "\n" not in text
    return None


def _format_spec_verdict(answer: str, format_spec: str) -> bool | None:
    """False if any part fails, True if all parts verified, else None (unverifiable)."""
    verdicts = [_check_format_part(answer, p) for p in format_spec.split(";") if p.strip()]
    if not verdicts:
        return None
    if any(v is False for v in verdicts):
        return False
    return True if all(v is True for v in verdicts) else None


def _satisfies_format_spec(answer: str, format_spec: str) -> bool:
    """True only when the answer deterministically satisfies every constraint."""
    return _format_spec_verdict(answer, format_spec) is True


def _formalize_output(
    answer: str,
    prompt: str,
    format_spec: str,
    primitives: "LLMPrimitives",
) -> str:
    """Reformat an answer to satisfy detected format constraints.

    Uses the live general worker for fast reformatting.
    The answer content is correct — only format needs fixing.

    Args:
        answer: The correct-content answer to reformat.
        prompt: The original user prompt.
        format_spec: Description of format constraints to satisfy.
        primitives: LLM primitives for inference.

    Returns:
        Reformatted answer, or original if formalization fails.
    """
    if _satisfies_format_spec(answer, format_spec):
        log.info("Answer already satisfies format spec; skipping formalizer")
        return answer
    formalizer_prompt = build_formalizer_prompt(answer, prompt, format_spec)
    try:
        from src.api.routes.worker_fast_routing import llm_call_with_fast_worker_fallback

        result = llm_call_with_fast_worker_fallback(
            primitives, formalizer_prompt,
            fallback_role="worker_general",
            n_tokens=2000,
            skip_suffix=True,
        )
        reformatted = result.strip()
        # LLMPrimitives uses in-band error sentinels for some admission and
        # transport failures.  They are failures, not candidate formatting;
        # preserve the substantive answer exactly as the fail-open contract
        # promises instead of replacing it with a long error string.
        if reformatted.startswith("[ERROR:"):
            log.warning("Output formalization returned an in-band error; preserving answer")
            return answer
        if reformatted and len(reformatted) > 5:
            # Revalidate before adopting: reject rewrites that break a checkable
            # (non-JSON) constraint or silently drop numbers from the answer.
            if _format_spec_verdict(reformatted, format_spec) is False and "json" not in format_spec.lower():
                log.warning("Formalizer rewrite fails format spec; preserving answer")
                return answer
            if set(_NUM_RE.findall(answer)) - set(_NUM_RE.findall(reformatted)):
                log.warning("Formalizer rewrite dropped numbers; preserving answer")
                return answer
            log.info(f"Formalized output for constraint: {format_spec}")
            return reformatted
        return answer
    except Exception as e:
        log.warning(f"Output formalization failed: {e}")
        return answer
