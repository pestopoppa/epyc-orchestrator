"""Chat endpoints for the orchestrator API.

Hosts ``/chat``, ``/chat/stream``, ``/chat/reward``, and ``/chat/delegation-report``
endpoints along with request-level orchestration helpers (cheap-first speculative
pre-filter, scout-stage dispatch, and the ``_handle_chat()`` stage dispatcher).
Core pipeline stages and helpers live in focused sibling modules:

- chat_utils.py       — Constants + utility functions
- chat_vision.py      — Vision pipeline (OCR, VL routing, ReAct VL)
- chat_summarization.py — Two-stage/three-stage context processing
- chat_review.py      — Output quality detection, plan review
- chat_delegation.py  — Architect delegation (TOON parsing, multi-loop)
- chat_routing.py     — Intent classification, mode selection, routing
- chat_pipeline/      — Stage implementations (routing, direct, edit, repl, stream)
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import threading
import time
import uuid
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncGenerator

from src.solo_isolation import (
    STRICT_SOLO_LITERAL_ROLES,
    get_strict_solo_role,
    is_strict_solo_forced,
    resolve_strict_solo_role,
    strict_solo_scope,
    strict_solo_stream,
)
from src.api_runtime_mode import get_mode

log = logging.getLogger(__name__)

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from src.api.dependencies import dep_app_state
from src.api.models import ChatRequest, ChatResponse, RewardRequest
from src.api.state import AppState
from src.backends.prompt_layout import normalize_source, source_scope, source_stream
from src.classifiers.code_prompt_intent import INLINE_PATCH_ROLES, _is_inline_patch_prompt
from src.config import get_config
from src.constants import TASK_IR_OBJECTIVE_LEN
from src.repl_environment import knowledge_fence
from src.repl_environment import task_root as task_root_mod
from src.runtime import quiescence
from src.runtime import routing_stage_timing
from src.scheduling import contention_gate_capture, gate_observation
from src.delegation_reports import load_report
from src.task_ir import canonicalize_task_ir
from src.prompt_builders import build_root_lm_prompt
from src.prompt_builders.builder import build_corpus_context
from src.prompt_builders.resolver import prompt_dir_override
from src.spec_policy import speculative_n_max_override
from src.api.services.memrl import (
    ensure_memrl_initialized,
    failure_disposition_meta,
    score_completed_task,
    store_external_reward,
)
from src.llm_primitives import LLMPrimitives
from src.repl_environment.child_lane import closes_lanes
from src.roles import Role, architect_repl_allowed
from src.sse_utils import (
    create_sse_response,
    done_event,
    error_event,
    token_event,
    turn_end_event,
    turn_start_event,
)

# Decomposed modules (Phase 1 — extract-and-move, no behavior changes)
from src.api.routes.chat_utils import watch_disconnect
from src.api.routes.chat_review import (
    _plan_review_abort_message,
    _plan_review_should_abort,
)
from src.api.routes.chat_routing import (
    _select_mode,
)
from src.api.services.episodic_switch import episodic_lookups_enabled
from src.features import features
from src.flag_env import episodic_source_label_on

if TYPE_CHECKING:
    from src.api.routes.chat_utils import RoutingResult


def _validated_output_usage(
    count: Any, status: Any, sources: Any
) -> tuple[int | None, str, list[str]]:
    """Preserve reported output usage only with complete native provenance."""
    valid = (
        isinstance(count, int)
        and not isinstance(count, bool)
        and count >= 0
        and status == "reported"
        and isinstance(sources, list)
        and bool(sources)
        and all(isinstance(source, str) and bool(source.strip()) for source in sources)
    )
    return (count, "reported", list(sources)) if valid else (None, "unknown", [])

# Phase 1b: Pipeline stage functions (extracted from _handle_chat)
from src.api.routes.chat_pipeline import (
    _route_request,
    _route_request_async,
    _preprocess,
    _init_primitives,
    _execute_mock,
    _execute_vision,
    _execute_vision_multimodal,
    _plan_review_gate,
    _execute_proactive,
    _execute_delegated,
    _execute_react,
    _execute_direct,
    _execute_repl,
    _annotate_error,
    _attach_budget_diagnostics,
)
from src.api.routes.chat_pipeline.edit_stage import _execute_edit
from src.api.routes.chat_pipeline.vision_stage import _vision_roles
from src.api.routes.chat_pipeline.script_interceptor import try_intercept
from src.api.routes.chat_pipeline.routing_decision import task_type_for_role
from src.tool_policy import tool_context_for


_PROMPT_OVERRIDE_BASE = (
    Path(__file__).resolve().parents[3] / "tmp" / "gepa_prompt_roots"
)


def _validated_prompt_dir_override(value: str | None) -> Path | None:
    if not value:
        return None
    try:
        root = Path(value).expanduser().resolve(strict=True)
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"x_orchestrator_prompt_root does not exist: {value}",
        ) from exc
    if not root.is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"x_orchestrator_prompt_root is not a directory: {root}",
        )
    base_value = os.environ.get("ORCHESTRATOR_PROMPT_ROOT_OVERRIDE_BASE")
    base = Path(base_value).expanduser() if base_value else _PROMPT_OVERRIDE_BASE
    base = base.resolve(strict=False)
    try:
        root.relative_to(base)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"x_orchestrator_prompt_root must be under {base}",
        ) from exc
    return root

# Factual question prefixes that the coding cheap-first model handles poorly.
# Prompts starting with these are routed past cheap-first to frontdoor/REPL
# which have better general knowledge and web-search access.
_FACTUAL_QUESTION_PREFIXES = (
    "who ", "who was ", "what was ", "what year", "in what year",
    "where was ", "in which ", "which country", "which city",
    "when did ", "when was ",
)

# Task types that require multi-step REPL execution and cannot be handled
# by the cheap-first single-shot path.
_REPL_ONLY_TASK_TYPES = frozenset({"coder", "agentic"})

def _is_architect_direct_mcq(prompt: str, context: str = "") -> bool:
    """Wave AY-3: short non-code, non-repo MCQs default to 1-call direct DS41F."""
    if os.environ.get("ORCHESTRATOR_ARCHITECT_MCQ_DIRECT_FAST", "1") == "0":
        return False
    prompt = prompt or ""
    if len(prompt) > 2500 or len((context or "").strip()) >= 2000 or "```" in prompt:
        return False
    if len(re.findall(r"(?:^|\n)\s*\(?[A-J]\s*[).\]]", prompt)) < 2:
        return False
    return not re.search(
        r"\b(?:write\s+a\s+(?:function|program|script)|implement|repository|codebase|file\s+path|patch)\b",
        prompt,
        re.IGNORECASE,
    )


router = APIRouter()


@router.get("/chat/delegation-report/{report_id}")
async def fetch_delegation_report(
    report_id: str,
    offset: int = Query(default=0, ge=0),
    max_chars: int = Query(default=2400, ge=64, le=12000),
):
    """Fetch persisted delegation report chunk by handle id."""
    payload = load_report(report_id, offset=offset, max_chars=max_chars)
    return payload


_UNFENCED_EVAL_REQUESTS = 0


def _note_unfenced_eval_request(request: ChatRequest) -> None:
    """AP-54: an eval rollout from a client that predates `eval_fence` runs
    UNFENCED. Say so in the log (first occurrence, then every 500th) rather than
    letting the gap pass silently. Behaviour is unchanged."""
    global _UNFENCED_EVAL_REQUESTS
    _UNFENCED_EVAL_REQUESTS += 1
    if _UNFENCED_EVAL_REQUESTS == 1 or _UNFENCED_EVAL_REQUESTS % 500 == 0:
        log.warning(
            "AP-54: eval_batch /chat request without eval_fence (request_id=%s, "
            "count=%d) — rollout is UNFENCED; the client predates the knowledge fence",
            request.request_id,
            _UNFENCED_EVAL_REQUESTS,
        )


def _apply_ufh_controls(request: ChatRequest) -> ChatRequest:
    """UFH-CDOPD: bind the mode (backend lora scale) and apply the verbosity hint.

    No-op (same object) when neither x_lora_mode nor x_verbosity is set.
    """
    from src.ufh_controls import UFHControls, apply_verbosity_to_prompt, bind_controls

    controls = UFHControls(
        lora_scale=getattr(request, "x_lora_mode", None),
        verbosity=getattr(request, "x_verbosity", None),
    )
    if not controls.active:
        return request
    bind_controls(controls)
    if controls.verbosity is None:
        return request
    return request.model_copy(
        update={"prompt": apply_verbosity_to_prompt(request.prompt, controls.verbosity)}
    )


def _request_with_source_header(request: ChatRequest, http_request: Request | None) -> ChatRequest:
    """Accept an explicit source header when the request has no body label."""
    if http_request is None:
        return request
    update: dict = {}
    if request.x_request_source is None:
        source = normalize_source(http_request.headers.get("x-request-source"))
        if source:
            update["x_request_source"] = source
    # Wave N: eval anti-memorization headers (no schema break for other callers).
    hdrs = http_request.headers
    qid = (hdrs.get("x-eval-question-id") or "").strip()
    if qid and not request.eval_question_id:
        update["eval_question_id"] = qid[:128]
    if (hdrs.get("x-eval-anti-memorization") or "").strip().lower() in {"1", "true", "yes"}:
        if not request.eval_anti_memorization:
            update["eval_anti_memorization"] = True
    return request.model_copy(update=update) if update else request


def _request_solo_role(request: ChatRequest) -> str | None:
    if is_strict_solo_forced(request):
        return resolve_strict_solo_role(request.force_role)
    return None


def suppress_memory_write(http_request: Request | None) -> bool:
    """Recognize the write-suppression opt-in for the non-streaming chat route."""
    return http_request is not None and http_request.headers.get("x-suppress-memory-write") == "1"


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    http_request: Request,
    state: AppState = Depends(dep_app_state),
) -> ChatResponse:
    """Process a chat request through the orchestrator.

    Modes:
    - mock_mode=True (default): Returns simulated response, no real inference
    - real_mode=True: Uses RadixAttention caching with live llama-server instances
    - Neither: Uses legacy model server (if configured)

    The real_mode flag enables:
    - CachingBackend with prefix routing
    - Cache statistics in response
    - Full orchestration loop with Root LM (Phase 8)
    """
    shared_state = state
    if suppress_memory_write(http_request):
        # Startup normally initializes MemRL. A cold request must not initialize
        # the store itself, since initialization can migrate the SQLite schema.
        if request.real_mode and features().memrl and not state._memrl_initialized:
            raise HTTPException(status_code=503, detail="MemRL is not initialized")
        state = copy(state)
        state.progress_logger = None
        state.q_scorer = None
    request = _apply_ufh_controls(_request_with_source_header(request, http_request))
    solo_role = _request_solo_role(request)
    from src.runtime.live_telemetry import emit_lifecycle_transition

    if not request.request_id:
        request.request_id = f"api-{uuid.uuid4().hex[:12]}"
    # EVL-42 1c-fix (d): ChatRequest.tools/tool_choice are deprecated and never
    # consumed on /chat; make a caller that relies on them visible, not silent.
    ignored_tool_fields = request.ignored_tool_fields()
    if ignored_tool_fields:
        log.warning(
            "ChatRequest %s: deprecated field(s) %s supplied but /chat does not consume "
            "native tool schemas; use /v1/chat/completions.",
            request.request_id,
            ",".join(ignored_tool_fields),
        )
    api_identity = {
        "request_id": request.request_id,
        "batch_id": request.batch_id,
        "role": request.force_role or request.role or None,
    }
    emit_lifecycle_transition(
        "queued",
        details={
            "handler": "/chat",
            "workload_class": request.workload_class,
            "request_priority": request.request_priority,
        },
        **api_identity,
    )
    emit_lifecycle_transition(
        "api_request_started",
        details={
            "handler": "/chat",
            "workload_class": request.workload_class,
            "request_priority": request.request_priority,
        },
        **api_identity,
    )
    handler_outcome = "failed"
    # Track active requests for idle-time Q-scoring (thread-safe)
    shared_state.increment_active()
    cancel_event = threading.Event()
    use_disconnect_watcher = bool(request.real_mode and get_mode().watch_disconnect)
    watcher = (
        asyncio.create_task(watch_disconnect(http_request, cancel_event))
        if use_disconnect_watcher
        else None
    )
    prompt_dir = _validated_prompt_dir_override(request.x_orchestrator_prompt_root)
    # BRIDGE RESIDUAL 1 — collect the contention verdict for THIS request. Both
    # exits below (the error JSONResponse and the plain return) are downstream of
    # the single stamp, so neither can drop it.
    gate_observation.begin()
    # AP-54: per-request eval knowledge fence. No carrier (and no behaviour
    # change) unless the client sent `eval_fence`.
    fence_carrier = knowledge_fence.begin(request.eval_fence)
    if fence_carrier is None and request.workload_class == "eval_batch":
        _note_unfenced_eval_request(request)
    # INF-78 OAB-1: per-request task scope (ContextVar — concurrent requests never share it).
    # task_root was validated by ChatRequest; None installs nothing (production unchanged).
    # INF-78 OAB-3 (R2): suppress fire-and-forget work for this request; False is a no-op.
    # Both are installed INSIDE the try so the finally always clears them (and decrements
    # the active-request count) even if installation fails.
    task_scope = None
    quiescence_carrier = None
    try:
        try:
            task_scope = task_root_mod.begin_request_scope(
                request.task_root, request.edit_mode, request.read_roots
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        quiescence_carrier = quiescence.begin(
            request.quiescent_after,
            request_id=request.request_id or "",
            budget_s=request.timeout_s,
        )
        with (
            prompt_dir_override(prompt_dir),
            speculative_n_max_override(request.speculative_n_max),
            source_scope(request.x_request_source),
            strict_solo_scope(solo_role),
        ):
            response = await _handle_chat(request, state, cancel_event=cancel_event)
        response.contention_gate = gate_observation.snapshot()
        if fence_carrier is not None:
            response.eval_fence = fence_carrier.snapshot()
        if task_scope is not None:
            response.task_scope = task_scope.snapshot()
        if quiescence_carrier is not None:
            response.quiescence = quiescence_carrier.snapshot()
        from src.typed_decisions.self_check import (
            SelfCheckInput,
            per_turn_self_check_enabled,
            run_turn_self_check_async,
        )

        if solo_role is None and per_turn_self_check_enabled():
            sc = await run_turn_self_check_async(
                SelfCheckInput(
                    prompt=request.prompt,
                    response_text=response.answer or "",
                    role=str(response.routed_to or ""),
                    turn=int(response.turns or 0),
                    mode=str(response.mode or ""),
                    finish_reason=response.finish_reason,
                    error=response.error_detail,
                    error_code=response.error_code,
                ),
                checker=getattr(state, "self_check_checker", None),
                force_enable=True,
            )
            if sc is not None:
                response.self_check = sc.to_dict()
        # SC19 — persist the echoed verdict for the vidya belief kernel. Opt-in via
        # ORCHESTRATOR_CONTENTION_GATE_CAPTURE, never raises; the JSONL capture is the
        # durable bytes the adapter projects from. Both exits below (error JSONResponse
        # and the plain return) are downstream of this single stamp.
        contention_gate_capture.capture(response.contention_gate, request_id=request.request_id)
        # Return appropriate HTTP status instead of silent 200 OK on failure
        if response.error_code:
            handler_outcome = "failed"
            headers = {}
            if response.error_code == 503:
                headers["Retry-After"] = "30"
                from src.runtime.gpu_window import parse_parked_sentinel

                parked = parse_parked_sentinel(response.error_detail)
                if parked is not None:
                    headers["Retry-After"] = str(parked["retry_after_s"])
                elif features().dynamic_queue_backpressure:
                    from src.scheduling.queue_backpressure import (
                        DEFAULT_CHAT_503_FALLBACK_S,
                        record_backpressure_bounce,
                        resolve_backpressure_decision,
                    )

                    bp_decision = resolve_backpressure_decision(
                        admission=getattr(state, "admission", None),
                        role=str(response.routed_to or ""),
                        fallback_delay_s=DEFAULT_CHAT_503_FALLBACK_S,
                        for_bounce=True,
                    )
                    headers.update(bp_decision.headers())
                    record_backpressure_bounce(
                        bp_decision,
                        route="/chat",
                        error_kind="chat_503",
                        role=str(response.routed_to or ""),
                        task_id=str(request.request_id or ""),
                        progress_logger=getattr(state, "progress_logger", None),
                    )
            return JSONResponse(
                status_code=response.error_code,
                content=response.model_dump(),
                headers=headers or None,
            )
        # AEI-TOKEN-ROOT-CAPTURE: one root-token row per completed request (flag off: no-op).
        try:
            from src.llm_primitives.usage_root import path_tag, record_root

            record_root(
                request.request_id, response.prompt_tokens, response.output_tokens_reported,
                path_tag(response.routed_to),
            )
        except Exception:
            log.warning("usage root capture failed", exc_info=True)
        handler_outcome = "completed"
        return response
    except asyncio.CancelledError:
        handler_outcome = "disconnected"
        raise
    except TimeoutError:
        handler_outcome = "timeout"
        raise
    finally:
        # A carrier must never outlive its request — a leaked one would attribute
        # this request's gate verdict to the next caller on the same context.
        gate_observation.clear()
        knowledge_fence.clear()
        task_root_mod.clear_request_scope()
        quiescence.finish(quiescence_carrier)
        quiescence.clear()
        if cancel_event.is_set() and handler_outcome == "failed":
            handler_outcome = "disconnected"
        emit_lifecycle_transition(
            "completed" if handler_outcome == "completed" else "failed",
            details={
                "handler": "/chat",
                "outcome": handler_outcome,
                "workload_class": request.workload_class,
            },
            **api_identity,
        )
        emit_lifecycle_transition(
            "api_request_finished",
            details={
                "handler": "/chat",
                "outcome": handler_outcome,
                "client_disconnected": cancel_event.is_set(),
                "workload_class": request.workload_class,
            },
            **api_identity,
        )
        cancel_event.set()
        if watcher is not None:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher
        shared_state.decrement_active()


@router.post("/chat/reward")
async def inject_reward(
    request: RewardRequest,
    state: AppState = Depends(dep_app_state),
):
    """Inject an external reward signal into MemRL.

    Used by orchestrator_eval.py to close the learning loop: after
    deterministic scoring of a benchmark answer, the score is fed back
    as a reward so the Q-scorer can learn from routing decisions.

    Supports precomputed embeddings via `embedding` field to avoid
    re-embedding the same task_description across multiple reward injections.
    """
    success = await asyncio.to_thread(
        store_external_reward,
        state,
        request.task_description,
        request.action,
        request.reward,
        request.context,
        request.embedding,
    )
    return {"success": success}


async def _try_cheap_first(
    request: ChatRequest,
    routing: "RoutingResult",
    primitives: "LLMPrimitives",
    state: AppState,
    start_time: float,
    initial_role,
    execution_mode: str,
) -> ChatResponse | None:
    """Speculative pre-filter: try answering with cheap 7B model first.

    Returns ChatResponse if the cheap answer passes quality gate,
    or None to fall through to the normal pipeline.

    The cheap attempt is a speculative optimization layer ABOVE the existing
    delegation/escalation chain. On failure, the 7B's output can be passed
    as context to the specialist, giving the expensive model a head start.
    """
    import logging

    log = logging.getLogger(__name__)

    cfg = get_config().chat
    if not cfg.try_cheap_first_enabled:
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="disabled",
            cheap_role=str(getattr(cfg, "try_cheap_first_role", "")),
            phase=str(getattr(cfg, "try_cheap_first_phase", "")),
        )
        return None

    # Skip for forced modes, vision, delegation, or already-cheap roles
    cheap_role = cfg.try_cheap_first_role
    if request.force_mode or request.force_role:
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="forced_request",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
        )
        return None
    normalized_initial_role = Role.from_string(str(initial_role)) if initial_role is not None else None
    if normalized_initial_role == Role.INGEST_LONG_CONTEXT:
        # The long-context route is a capacity boundary, not merely a model
        # preference.  Sending the full prompt through the speculative cheap
        # worker first defeats that boundary and can strand an oversized
        # request on worker_general before ingest ever runs.
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="long_context_capacity_route",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
        )
        return None
    if normalized_initial_role in {Role.WORKER_GENERAL, Role.WORKER_MATH, Role.WORKER_VISION}:
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="already_cheap_or_vision",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            initial_role=str(normalized_initial_role or initial_role),
        )
        return None  # Already cheap
    if execution_mode == "delegated":
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="delegated_mode",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
        )
        return None
    if execution_mode in {"repl", "react", "edit"}:
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="tool_mode_required",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            detail=execution_mode,
        )
        return None
    if (
        cfg.try_cheap_first_phase == "A"
        and str(routing.routing_strategy or "").startswith("decision_model_pre_routing")
        and normalized_initial_role not in {None, Role.FRONTDOOR}
    ):
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="decision_model_specialist",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            initial_role=str(initial_role),
        )
        return None
    if _cheap_first_same_backend(request, primitives, cheap_role, initial_role):
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="same_backend_as_initial",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            initial_role=str(initial_role),
        )
        return None

    # RI-2: Skip cheap-first when factual risk is high — cheap models are
    # unreliable on factual questions and incorrect answers are worse than slow.
    if routing.factual_risk_band == "high":
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="high_factual_risk",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            factual_risk_band=routing.factual_risk_band,
        )
        return None

    # Phase B/C: check Q-value before attempting
    if cfg.try_cheap_first_phase in ("B", "C"):
        if (
            episodic_lookups_enabled(request)  # M-12k: off skips the Q-value lookup
            and hasattr(state, "hybrid_router")
            and state.hybrid_router is not None
        ):
            try:
                task_ir = {
                    "task_type": "chat",
                    "objective": request.prompt[:TASK_IR_OBJECTIVE_LEN],
                    "routing_preferences": request.routing_preferences,
                }
                task_ir = canonicalize_task_ir(task_ir)
                results = state.hybrid_router.retriever.retrieve_for_routing(task_ir)
                # Check if the cheap role Q-value is above threshold
                worker_q = 0.0
                for r in results:
                    if r.memory.metadata.get("role") == cheap_role:
                        worker_q = max(worker_q, r.q_value)
                if worker_q < cfg.try_cheap_first_q_threshold:
                    _log_cheap_first_counter(
                        state,
                        routing.task_id,
                        attempted=False,
                        passed=None,
                        reason="low_q_value",
                        cheap_role=cheap_role,
                        phase=cfg.try_cheap_first_phase,
                        worker_q=worker_q,
                        q_threshold=cfg.try_cheap_first_q_threshold,
                    )
                    return None  # MemRL says cheap won't work for this task class
            except Exception:
                pass  # Fall through to Phase A behavior

    # Attempt cheap answer
    prompt = request.prompt
    if request.context:
        prompt = f"{request.context}\n\n{request.prompt}"
    skill_context = getattr(routing, "skill_context", "") or ""
    if skill_context:
        from src.security.control_tokens import neutralise_control_tokens

        prompt = f"{neutralise_control_tokens(skill_context)}\n\n{prompt}"

    try:
        from src.api.routes.chat_utils import QWEN_STOP, apply_chat_template_for_role

        # 2026-05-23: skip template wrap when cheap_role routes through
        # /v1/chat/completions (server-side jinja handles templating).
        from src.chat_completions_roles import chat_completions_roles
        _cc_roles = chat_completions_roles()  # shared SoT (was a divergent inline default)
        if cheap_role in _cc_roles:
            templated_prompt = prompt
        else:
            # Apply per-role chat template — without this, gemma-family cheap
            # roles (worker_general post 2026-05-08 swap) see raw text instead
            # of the expected turn markers and return 0 tokens.
            templated_prompt = apply_chat_template_for_role(
                cheap_role,
                prompt,
                registry=getattr(state, "registry", None),
            )
        # QWEN_STOP only applies if the templated prompt is actually Qwen-
        # marked. For non-Qwen families, the marker won't appear in output;
        # for Qwen, leaving it in is safe.
        answer = await asyncio.to_thread(
            primitives.llm_call,
            templated_prompt,
            role=cheap_role,
            n_tokens=cfg.try_cheap_first_max_tokens,
            skip_suffix=True,
            stop_sequences=["\n\n\n", QWEN_STOP],
        )
        answer = answer.strip()
    except Exception as e:
        log.debug("Cheap-first attempt failed: %s", e)
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=True,
            passed=False,
            reason="llm_exception",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            detail=type(e).__name__,
        )
        return None

    # Quality gate: reject empty, very short, or error-like answers
    if not answer or len(answer) < 20:
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=True,
            passed=False,
            reason="empty_or_short_answer",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            elapsed_seconds=time.perf_counter() - start_time,
            answer_chars=len(answer or ""),
        )
        return None
    if answer.startswith("[ERROR"):
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=True,
            passed=False,
            reason="error_answer",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            elapsed_seconds=time.perf_counter() - start_time,
            answer_chars=len(answer),
        )
        return None

    # Check for obvious quality issues
    from src.api.routes.chat_review import _detect_output_quality_issue

    quality_issue = _detect_output_quality_issue(answer)
    if quality_issue:
        log.debug("Cheap-first quality gate failed: %s", quality_issue)
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=True,
            passed=False,
            reason="quality_issue",
            cheap_role=cheap_role,
            phase=cfg.try_cheap_first_phase,
            elapsed_seconds=time.perf_counter() - start_time,
            answer_chars=len(answer),
            detail=str(quality_issue)[:160],
        )
        return None

    # Passed quality gate — return cheap answer
    elapsed = time.perf_counter() - start_time
    log.info(
        "Try-cheap-first PASSED: %s answered in %.1fs (phase %s)",
        cheap_role, elapsed, cfg.try_cheap_first_phase,
    )
    _log_cheap_first_counter(
        state,
        routing.task_id,
        attempted=True,
        passed=True,
        reason="passed",
        cheap_role=cheap_role,
        phase=cfg.try_cheap_first_phase,
        elapsed_seconds=elapsed,
        answer_chars=len(answer),
    )

    return ChatResponse(
        answer=answer,
        turns=1,
        elapsed_seconds=elapsed,
        mock_mode=False,
        real_mode=True,
        routed_to=cheap_role,
        role_history=[cheap_role],
        routing_strategy=f"cheap_first:{routing.routing_strategy}",
        generation_ms=elapsed * 1000,
        mode="direct",
        cheap_first_attempted=True,
        cheap_first_passed=True,
        skills_retrieved=len(routing.skill_ids) if skill_context else 0,
        skill_ids=list(routing.skill_ids) if skill_context else [],
        tokens_generated=primitives.total_tokens_generated,
    )


def _cheap_first_same_backend(request, primitives, cheap_role, initial_role) -> bool:
    """True when cheap_role and initial_role resolve to the same backend URLs."""
    from src.llm_primitives.backend import _normalise_role_urls

    cheap_key = cheap_role.value if isinstance(cheap_role, Role) else str(cheap_role)
    init_parsed = Role.from_string(str(initial_role)) if initial_role is not None else None
    init_key = init_parsed.value if init_parsed is not None else str(initial_role)

    merged: dict[str, str] = {}
    sources = []
    try:
        sources.append(get_config().server_urls.as_dict())
    except Exception:
        pass
    sources.extend([
        getattr(primitives, "_server_urls", None),
        getattr(primitives, "server_urls", None),
        getattr(request, "server_urls", None),
    ])
    for src in sources:
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(k, str) and isinstance(v, str) and v.strip():
                    merged[k] = v
    a, b = merged.get(cheap_key), merged.get(init_key)
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    cheap_urls, initial_urls = _normalise_role_urls(a), _normalise_role_urls(b)
    return bool(cheap_urls and initial_urls and cheap_urls == initial_urls)


def _log_cheap_first_counter(
    state: AppState,
    task_id: str,
    *,
    attempted: bool,
    passed: bool | None,
    reason: str,
    cheap_role: str = "",
    phase: str = "",
    initial_role: str = "",
    factual_risk_band: str = "",
    worker_q: float | None = None,
    q_threshold: float | None = None,
    elapsed_seconds: float | None = None,
    answer_chars: int | None = None,
    detail: str = "",
) -> None:
    """Append try-cheap-first denominator/accept/reject telemetry to progress JSONL."""
    progress_logger = getattr(state, "progress_logger", None)
    if not progress_logger:
        return
    try:
        from orchestration.repl_memory.progress_logger import EventType, ProgressEntry

        data = {
            "kind": "try_cheap_first",
            "cheap_first_attempted": attempted,
            "cheap_first_passed": passed,
            "reason": reason,
            "cheap_role": str(cheap_role or ""),
            "phase": str(phase or ""),
        }
        if initial_role:
            data["initial_role"] = initial_role
        if factual_risk_band:
            data["factual_risk_band"] = factual_risk_band
        if worker_q is not None:
            data["worker_q"] = round(float(worker_q), 4)
        if q_threshold is not None:
            data["q_threshold"] = round(float(q_threshold), 4)
        if elapsed_seconds is not None:
            data["elapsed_seconds"] = round(float(elapsed_seconds), 4)
        if answer_chars is not None:
            data["answer_chars"] = int(answer_chars)
        if detail:
            data["detail"] = detail
        progress_logger.log(
            ProgressEntry(
                event_type=EventType.ROUTING_FALLBACK,
                task_id=task_id,
                data=data,
            )
        )
    except Exception:
        log.debug("Cheap-first progress telemetry failed", exc_info=True)


async def _run_scout_stage(
    request: ChatRequest,
    primitives: Any,
    initial_role: Any,
    cancel_event: threading.Event | None,
    request_deadline_s: float,
    holder: dict[str, Any],
) -> ChatRequest:
    """INF-78 OAB-8: run the scouts and return the request the planner turn will see.

    The original request object is never mutated (a copy carries the augmented prompt), and
    every scout has returned before this does, so none can outlive the reply (R2)."""
    from src.api.routes.chat_pipeline.scout_stage import augment_prompt, run_scouts

    spec = request.scouts
    role = str(spec.role or request.force_role or initial_role)
    from src.api.routes.chat_pipeline import scout_evidence
    capture = None
    try:
        capture = scout_evidence.Capture.begin(request.request_id)
    except Exception:  # noqa: BLE001 -- optional trace never changes product behavior
        log.exception("scout evidence capture setup failed")
    stage = None
    try:
        stage = await run_scouts(
            spec,
            scope=task_root_mod.request_scope(),
            role=role,
            primitives=primitives,
            cancel_event=cancel_event,
            request_deadline_s=request_deadline_s,
            parent_request_id=getattr(request, "request_id", None),
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 -- scouts degrade to none; the planner still runs
        log.warning("scout stage failed for %s: %s", request.request_id, exc)
        holder["report"] = {"schema": "epyc.orchestrator.scouts.v1", "enabled": True,
                            "role": role, "error": f"{type(exc).__name__}: {exc}"[:500],
                            "launched": 0, "completed": 0, "scouts": []}
        return request
    finally:
        if capture is not None:
            try:
                capture.finish(stage)
            except Exception:  # noqa: BLE001 -- optional trace never changes product behavior
                log.exception("scout evidence capture failed")
    holder["report"] = stage.report
    if not stage.block:
        return request
    return request.model_copy(update={"prompt": augment_prompt(request.prompt, stage.block)})


async def _run_cheap_first_gate(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: Any,
    state: AppState,
    start_time: float,
    initial_role: Any,
    execution_mode: str,
) -> ChatResponse | None:
    """Stage 7.9: run cheap-first bypass checks and speculative pre-filter (A1-15)."""
    chat_cfg = get_config().chat
    cheap_first_role = chat_cfg.try_cheap_first_role
    cheap_first_phase = chat_cfg.try_cheap_first_phase
    task_type = routing.task_ir.get("task_type")
    xmas_enforced_non_cheap_role = (
        routing.xmas_meta
        and routing.xmas_meta.get("applied") is True
        and str(initial_role) != str(cheap_first_role)
    )
    if xmas_enforced_non_cheap_role:
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="xmas_enforce",
            cheap_role=cheap_first_role,
            phase=cheap_first_phase,
            detail="xmas_enforce_applied",
        )
        return None
    if (
        request.prompt.lower().startswith(_FACTUAL_QUESTION_PREFIXES)
        or task_type in _REPL_ONLY_TASK_TYPES
    ):
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=False,
            passed=None,
            reason="pre_bypass",
            cheap_role=cheap_first_role,
            phase=cheap_first_phase,
            detail="factual_prefix_or_repl_only_task",
        )
        return None

    cheap_result = await _try_cheap_first(
        request, routing, primitives, state, start_time, initial_role, execution_mode
    )
    if cheap_result is None:
        return None
    if (
        cheap_result.answer
        and "<answer>" in cheap_result.answer
        and "</answer>" not in cheap_result.answer
    ):
        cheap_result.answer += "</answer>"
    if cheap_result.answer and "<answer>" not in cheap_result.answer:
        _log_cheap_first_counter(
            state,
            routing.task_id,
            attempted=True,
            passed=False,
            reason="raw_answer_without_answer_tag",
            cheap_role=cheap_result.routed_to,
            phase=cheap_first_phase,
            answer_chars=len(cheap_result.answer),
            elapsed_seconds=cheap_result.elapsed_seconds,
        )
        return None
    return cheap_result


async def _handle_chat(
    request: ChatRequest,
    state: AppState,
    cancel_event: threading.Event | None = None,
) -> ChatResponse:
    """Pipeline dispatcher — orchestrates stages in ``chat_pipeline/``.

    Pipeline:
        0. try_intercept()      → zero-token local response (flag-gated)
        1. _route_request()     → RoutingResult (role, strategy, timeout)
        2. _preprocess()        → input formalization (mutates request)
        3. _execute_mock()      → ChatResponse (mock mode early return)
        4. _init_primitives()   → LLMPrimitives (backend setup)
        5. _plan_review_gate()  → optional routing adjustment
        6. _execute_vision()    → ChatResponse | None (vision early return)
        6.8 _run_scout_stage()  → INF-78 OAB-8 read-only scouts (only when request.scouts)
        7. Mode selection       → "direct" / "react" / "repl" / "delegated" / "edit"
        7.9 _run_cheap_first_gate() → speculative cheap-first pre-filter
        8. Mode handler         → ChatResponse (delegated / react / edit / direct / repl)
        9. _annotate_error()    → set error_code/error_detail on failures
    """
    start_time = time.perf_counter()

    # Stage 0: zero-cost local resolution for deterministic prompts.
    if get_strict_solo_role() is None and features().script_interception:
        interception = try_intercept(request.prompt)
        if interception.matched:
            elapsed = time.perf_counter() - start_time
            state.increment_request(mock_mode=False, turns=0)
            return ChatResponse(
                answer=interception.result or "",
                turns=0,
                tokens_used=0,
                elapsed_seconds=elapsed,
                mock_mode=False,
                real_mode=False,
                routed_to="local_script",
                role_history=["local_script"],
                routing_strategy=f"script_interception:{interception.pattern_name}",
                mode="script_interception",
                generation_ms=interception.elapsed_ms,
            )

    # Stage 1: Routing
    routing = await _route_request_async(request, state, route_fn=_route_request)

    # Stage 2: Input formalization
    await asyncio.to_thread(_preprocess, request, state, routing)

    # HS-TD-1: Pre-dispatch typed risk/intent classification (non-gating, default off).
    predispatch_telemetry: dict[str, Any] | None = None
    f = features()
    if f.predispatch_risk_classifier:
        from src.typed_decisions.predispatch_classifier import (
            classify_predispatch_shadow,
            record_predispatch_telemetry,
        )

        _pd_result = await classify_predispatch_shadow(
            primitives=getattr(state, "llm_primitives", None),
            backend_pool=getattr(state, "backend_pool", None),
            mock_mode=f.mock_mode or routing.use_mock,
            prompt=request.prompt,
            context=request.context or "",
            tools=None,
            disable_repl=False,
        )
        predispatch_telemetry = _pd_result.telemetry()
        record_predispatch_telemetry(
            _pd_result,
            route="/chat",
            session_id=str(request.session_id or ""),
            turn_id=str(routing.task_id or ""),
            progress_logger=getattr(state, "progress_logger", None),
        )

    # Stage 3: Mock mode (early return)
    if routing.use_mock:
        mock_resp = _execute_mock(request, routing, state, start_time)
        if predispatch_telemetry is not None:
            mock_resp.predispatch_classification = predispatch_telemetry
        return mock_resp

    # Stage 4: Initialize LLM backends
    primitives = _init_primitives(request, state)
    request_deadline_s = time.perf_counter() + max(1.0, float(routing.timeout_s))
    if request.client_deadline_unix_s is not None:
        # Clamp against client-observed wall-clock deadline to avoid server work
        # outliving client timeout under admission/concurrency queueing.
        client_remaining_s = request.client_deadline_unix_s - time.time()
        request_deadline_s = min(
            request_deadline_s,
            time.perf_counter() + max(0.0, client_remaining_s),
        )
    with primitives.request_context(
        cancel_check=cancel_event.is_set if cancel_event is not None else None,
        deadline_s=request_deadline_s,
        task_id=routing.task_id,
        session_id=request.session_id,
        request_id=request.request_id,
        trial_id=request.trial_id,
        batch_id=request.batch_id,
        priority=(
            "background"
            if str(request.request_priority).strip().lower() == "background"
            else "interactive"
        ),
        workload_class=request.workload_class,
        batch_placement_mode=request.batch_placement_mode,
        max_queue_wait_ms=request.max_queue_wait_ms,  # Phase B: cross-role gate budget
    ):
        if routing.formalization_attempted:
            primitives.mark_request_prompt_usage_unknown()
            primitives.mark_request_output_usage_unknown()

        def _attach_routing_telemetry(resp: ChatResponse) -> ChatResponse:
            """NIB2-35: stamp shadow routing signals onto the response so
            seeding_diagnostics.jsonl can persist them for offline analysis."""
            try:
                resp.factual_risk_score = float(getattr(routing, "factual_risk_score", 0.0) or 0.0)
                resp.factual_risk_band = str(getattr(routing, "factual_risk_band", "") or "")
                resp.difficulty_score = float(getattr(routing, "difficulty_score", 0.0) or 0.0)
                resp.difficulty_band = str(getattr(routing, "difficulty_band", "") or "")
                resp.xmas_meta = getattr(routing, "xmas_meta", None)
                # RI-16: per-request routing-stage latency (ms).
                stage_telemetry = routing_stage_timing.telemetry_for(routing.task_id)
                if stage_telemetry is not None:
                    resp.routing_stage_ms = stage_telemetry["stage_ms"]
            except Exception:
                # Best-effort telemetry attachment; never break the response.
                pass
            return resp

        # INF-78 OAB-8: the scout stage's provenance, stamped on every finalized response.
        scout_holder: dict[str, Any] = {}

        def _finalize(resp: ChatResponse) -> ChatResponse:
            try:
                _ans = getattr(resp, "answer", None)
                if (
                    isinstance(_ans, str)
                    and _ans.strip()
                    and not _ans.lstrip().startswith("[ERROR:")
                ):
                    from src.graph.helpers import normalize_format_prefix, normalize_unified_diff

                    resp.answer = normalize_format_prefix(normalize_unified_diff(_ans), request.prompt)
            except Exception:  # fail-open
                pass
            if scout_holder.get("report") is not None:
                resp.scouts = scout_holder["report"]
            if predispatch_telemetry is not None:
                resp.predispatch_classification = predispatch_telemetry
            get_request_prompt_tokens = getattr(
                primitives, "get_request_prompt_tokens", None
            )
            if request.real_mode and not callable(get_request_prompt_tokens):
                log.warning(
                    "Request prompt-token usage unavailable for request_id=%s: "
                    "primitives getter missing; returning null",
                    request.request_id,
                )
            try:
                prompt_tokens = (
                    get_request_prompt_tokens()
                    if request.real_mode and callable(get_request_prompt_tokens)
                    else None
                )
                resp.prompt_tokens = (
                    prompt_tokens
                    if isinstance(prompt_tokens, int)
                    and not isinstance(prompt_tokens, bool)
                    and prompt_tokens >= 0
                    else None
                )
            except Exception:
                # Prompt usage is additive telemetry and must not affect serving.
                log.warning(
                    "Could not read request prompt-token usage for request_id=%s; returning null",
                    request.request_id,
                    exc_info=True,
                )
                resp.prompt_tokens = None
            get_request_output_usage = getattr(
                primitives, "get_request_output_usage", None
            )
            try:
                if request.real_mode and callable(get_request_output_usage):
                    output_count, output_status, output_sources = get_request_output_usage()
                else:
                    output_count, output_status, output_sources = None, "unknown", []
                (
                    resp.output_tokens_reported,
                    resp.output_tokens_status,
                    resp.output_tokens_sources,
                ) = _validated_output_usage(output_count, output_status, output_sources)
            except Exception:
                log.warning(
                    "Could not read request output-token usage for request_id=%s; returning unknown",
                    request.request_id,
                    exc_info=True,
                )
                resp.output_tokens_reported = None
                resp.output_tokens_status = "unknown"
                resp.output_tokens_sources = []
            return _annotate_error(
                _attach_routing_telemetry(_attach_budget_diagnostics(resp, primitives))
            )

        # Stage 5: Architect plan review gate
        plan_review_result = await asyncio.to_thread(
            _plan_review_gate, request, routing, primitives, state
        )
        if _plan_review_should_abort(plan_review_result):
            assert plan_review_result is not None
            answer = _plan_review_abort_message(plan_review_result)
            elapsed = time.perf_counter() - start_time
            state.increment_request(mock_mode=False, turns=1)
            if state.progress_logger:
                state.progress_logger.log_task_completed(
                    routing.task_id,
                    success=False,
                    details=answer,
                    completion_meta={
                        "producer_role": "architect_general",
                        "delegation_lineage": ["architect_general"],
                        "final_answer_role": "architect_general",
                    },
                )
                score_completed_task(
                    state,
                    routing.task_id,
                    force_role=request.force_role,
                    real_mode=request.real_mode,
                )
            return _finalize(
                ChatResponse(
                    answer=answer,
                    turns=1,
                    tokens_used=int(getattr(primitives, "total_tokens_generated", 0) or 0),
                    elapsed_seconds=elapsed,
                    mock_mode=False,
                    real_mode=request.real_mode,
                    routed_to="architect_general",
                    role_history=["architect_general"],
                    routing_strategy=f"plan_review_drop:{routing.routing_strategy}",
                    mode="plan_review_drop",
                    tokens_generated=int(getattr(primitives, "total_tokens_generated", 0) or 0),
                    formalization_applied=routing.formalization_applied,
                    generation_ms=float(getattr(primitives, "total_generation_ms", 0.0) or 0.0),
                    error_code=422,
                    error_detail=answer,
                    skills_retrieved=len(routing.skill_ids) if routing.skill_ids else None,
                    skill_ids=routing.skill_ids,
                )
            )

        # Stage 6: Vision pipeline (early return if image/file present)
        vision_result = await _execute_vision(request, routing, primitives, state, start_time)
        if vision_result is not None:
            return _finalize(vision_result)

        # Stage 6.5: Proactive delegation for COMPLEX tasks
        proactive_result = await _execute_proactive(
            request,
            routing,
            primitives,
            state,
            start_time,
        )
        if proactive_result is not None:
            return _finalize(proactive_result)

        # Stage 7: Mode selection
        initial_role = routing.routing_decision[0] if routing.routing_decision else Role.FRONTDOOR

        # Stage 6.8 (INF-78 OAB-8): orchestrator-run read-only scouts, concurrently, BEFORE
        # the planner turn; their labelled summaries head the planner's root context. Off
        # unless the request enables them — the default path never enters this branch.
        # OAB-17 F15: mode selection judges the CALLER's prompt, not the scout block.
        mode_prompt = request.prompt
        if (
            get_strict_solo_role() is None
            and request.scouts is not None
            and request.scouts.enabled
            and request.real_mode
        ):
            request = await _run_scout_stage(
                request, primitives, initial_role, cancel_event, request_deadline_s,
                scout_holder,
            )

        vision_roles = _vision_roles()
        forced_mode = request.force_mode if request.force_mode in ("direct", "react", "repl", "delegated", "edit") else None

        # Vision-preprocessed requests need REPL document context unless an explicit
        # forced mode is set. For multi-file/document workflows we keep synthesis on
        # frontdoor; for pure image workflows preserve vision role if selected/forced.
        if routing.document_result is not None:
            execution_mode = forced_mode or "repl"
            if request.files:
                initial_role = Role.FRONTDOOR
            elif request.force_role in vision_roles:
                initial_role = request.force_role
            elif str(initial_role) not in vision_roles:
                initial_role = Role.FRONTDOOR
        elif forced_mode:
            execution_mode = forced_mode
        elif (
            str(get_strict_solo_role() or initial_role) in INLINE_PATCH_ROLES
            and _is_inline_patch_prompt(mode_prompt, request.context)
        ):
            execution_mode = "direct"
        else:
            execution_mode = await asyncio.to_thread(
                _select_mode,
                mode_prompt,
                request.context or "",
                state,
                episodic_lookups=episodic_lookups_enabled(request),
            )

        initial_role = get_strict_solo_role() or initial_role

        # INF-78 scoped exception (operator 2026-09-25): the architect may run REPL only
        # for task-scoped requests. Unscoped architect REPL keeps today's behaviour (the
        # 2026-09-24 ruling is caller-side) but is logged so a violation is visible.
        if execution_mode == "repl" and not architect_repl_allowed(
                initial_role, task_root=getattr(request, "task_root", None)):
            log.warning(
                "architect REPL without task_root (role=%s): outside the INF-78 scoped "
                "exception; operator ruling 2026-09-24 keeps the architect out of REPL",
                initial_role)

        # Stage 7.5: Vision multimodal handler
        # Text-only paths (_execute_direct, _execute_repl) discard image data.
        # When a vision role has image data, route through the VL handler instead.
        if str(initial_role) in vision_roles and (request.image_path or request.image_base64):
            vision_mm = await _execute_vision_multimodal(
                request, routing, primitives, state, start_time, initial_role, execution_mode,
            )
            if vision_mm is not None:
                return _finalize(vision_mm)

        # Stage 7.9: Try-cheap-first speculative pre-filter.
        cheap_result = await _run_cheap_first_gate(
            request, routing, primitives, state, start_time, initial_role, execution_mode
        )
        if cheap_result is not None:
            return _finalize(cheap_result)

        # Stage 8: Execute selected mode (with fallthrough on failure)

        # 8a: Delegated mode (architect → specialist)
        # _execute_delegated checks delegation_allowed internally and returns None if not allowed
        # Natural mode selection returns direct/repl; preserve caller mode and task scope.
        _closed_book_fast = (
            str(initial_role) == "architect_general"
            and forced_mode is None
            and request.real_mode
            and getattr(routing, "routing_strategy", "")
            == "decision_model_pre_routing:closed_book_factual"
        )
        _architect_direct_fast = _closed_book_fast or (
            str(initial_role) == "architect_general"
            and forced_mode is None
            and request.real_mode
            and _is_architect_direct_mcq(request.prompt, request.context or "")
        )
        if _architect_direct_fast and execution_mode != "direct":
            # Wave AU-1/AY-3: closed-book factual and short non-code MCQs -> 1-call DS41F direct.
            execution_mode = "direct"
        from src.routing.effort_controller import resolve_effort_profile as _res_effort

        _arch_deleg_ok = _res_effort(getattr(request, "routing_effort", None)).allow_architect_delegation
        if not _arch_deleg_ok and forced_mode is None and str(initial_role) == "architect_general":
            execution_mode = "direct"
        if execution_mode == "delegated" or (
            str(initial_role) == "architect_general"
            and _arch_deleg_ok
            and not _architect_direct_fast
            and forced_mode is None
            and request.real_mode
            and request.task_root is None
            and request.edit_mode == task_root_mod.EDIT_MODE_NONE
        ):
            result = await asyncio.to_thread(
                _execute_delegated,
                request,
                routing,
                primitives,
                state,
                start_time,
                initial_role,
                execution_mode,
            )
            if result is not None:
                return _finalize(result)

        # 8b: ReAct tool loop mode
        if execution_mode == "react":
            result = await asyncio.to_thread(
                _execute_react,
                request,
                routing,
                primitives,
                state,
                start_time,
                initial_role,
            )
            if result is not None:
                return _finalize(result)

        # 8b2: Edit-transaction mode — one-shot full-file edit (chat_pipeline/edit_stage.py)
        if execution_mode == "edit" and request.real_mode:
            edit_response = await _execute_edit(
                request,
                routing,
                primitives,
                state,
                start_time,
                initial_role,
                request_deadline_s,
                execute_direct_fn=_execute_direct,
            )
            return _finalize(edit_response)

        # 8c: Direct LLM call mode
        if execution_mode == "direct" and request.real_mode:
            from src.chat_completions_roles import chat_completions_roles

            _cc_roles = chat_completions_roles()  # shared SoT (was a divergent inline default)
            direct_request = request
            if str(initial_role) not in _cc_roles:
                from src.api.routes.chat_utils import apply_chat_template_for_role

                templated_prompt = apply_chat_template_for_role(
                    str(initial_role),
                    request.prompt,
                    registry=getattr(state, "registry", None),
                )
                direct_request = (
                    request.model_copy(update={"prompt": templated_prompt})
                    if hasattr(request, "model_copy")
                    else request.copy(update={"prompt": templated_prompt})
                )
            _direct_result = await asyncio.to_thread(
                _execute_direct,
                direct_request,
                routing,
                primitives,
                state,
                start_time,
                initial_role,
            )
            if _direct_result.answer:
                _direct_result.answer = _direct_result.answer.lstrip('\n ')
            return _finalize(_direct_result)

        # 8d: REPL orchestration mode (default fallback)
        _repl_result = await _execute_repl(request, routing, primitives, state, start_time, initial_role)
        if "<answer>" in _repl_result.answer and "</answer>" not in _repl_result.answer:
            _repl_result.answer += "</answer>"
        return _finalize(_repl_result)


async def _stream_direct_single_turn(
    request: ChatRequest,
    primitives: Any,
    state: AppState,
    start_time: float,
    task_id: str,
    role: str,
) -> AsyncGenerator[dict, None]:
    """Single-turn direct inference for force_mode='direct' (no REPL loop)."""
    yield turn_start_event(turn=1, role=role)
    try:
        result = await asyncio.to_thread(primitives.llm_call, request.prompt, role=role)
    except Exception as e:
        if state.progress_logger:
            state.progress_logger.log_task_completed(
                task_id, success=False, details=str(e),
                completion_meta=failure_disposition_meta(error=e) or None,
            )
        yield error_event(str(e))
        yield done_event()
        return
    text = str(getattr(result, "text", result) or "")
    for piece in re.findall(r"[^.!?\n]+[.!?]*\s*|\n", text) or ([text] if text else []):
        yield token_event(piece)
    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
    yield turn_end_event(tokens=len(text.split()), elapsed_ms=elapsed_ms)
    if state.progress_logger:
        state.progress_logger.log_task_completed(
            task_id, success=bool(text.strip()), details="direct single-turn",
            completion_meta={"producer_role": role, "final_answer_role": role,
                             "delegation_lineage": [role]},
        )
    yield done_event()


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    state: AppState = Depends(dep_app_state),
    http_request: Request = None,
) -> StreamingResponse:
    """SSE streaming endpoint with routing metadata.

    Streams events using standardized SSE format (via sse_utils):
    - turn_start: {type: "turn_start", turn: N, role: "..."}
    - thinking: {type: "thinking", content: "..."} (when thinking_budget > 0)
    - token: {type: "token", content: "..."}
    - tool: {type: "tool", name: "...", args: {...}, result: ...}
    - permission_request: {type: "permission_request", id: "...", tool: "...", args: {...}}
    - file: {type: "file", path: "...", content: "...", action: "create"|"modify"}
    - turn_end: {type: "turn_end", tokens: N, elapsed_ms: N}
    - error: {type: "error", message: "..."}
    - done: [DONE] when complete

    Parameters:
    - thinking_budget: Token budget for internal reasoning (0=disabled)
    - permission_mode: "normal", "auto-accept", or "plan"

    Note: Uses sse-starlette when available (via feature flag), otherwise
    falls back to manual SSE formatting for backward compatibility.
    """
    request = _apply_ufh_controls(_request_with_source_header(request, http_request))
    if not request.request_id:
        request.request_id = f"api-{uuid.uuid4().hex[:12]}"
    # INF-78 review fix F2: neither streaming path below installs a task scope or a
    # quiescence carrier (compare /chat's `begin_request_scope` / `quiescence.begin` in the
    # `try` block above) — a caller that sends task_root/read_roots/quiescent_after/edit_mode
    # here would have them silently ignored, so the model would run with the FULL, unscoped
    # filesystem surface while the caller believes it is confined. Refuse explicitly instead
    # of streaming an unscoped run under a scoped-looking request.
    if (
        request.task_root is not None
        or request.read_roots
        or request.quiescent_after
        or request.edit_mode != task_root_mod.EDIT_MODE_NONE
        or (request.scouts is not None and request.scouts.enabled)
    ):
        raise HTTPException(
            status_code=422,
            detail="task scope / quiescent_after / scouts not supported on /chat/stream",
        )
    # INF-78 OAB-7: the streaming paths never attach a context bundle either.
    if request.context_bundle is not None:
        raise HTTPException(
            status_code=422, detail="context_bundle not supported on /chat/stream"
        )
    solo_role = _request_solo_role(request)
    if solo_role is not None:
        request = request.model_copy(update={"role": solo_role})

    # Unified streaming path — reuses pipeline stages from _handle_chat()
    if features().unified_streaming:
        from src.api.routes.chat_pipeline.stream_adapter import generate_stream

        stream = generate_stream(request, state)
        if solo_role is not None:
            stream = strict_solo_stream(stream, solo_role)
        return create_sse_response(source_stream(stream, request.x_request_source))

    # Legacy inline streaming path (preserved until unified_streaming is validated)
    # Generate task ID for MemRL tracking (outside generator for closure)
    task_id = f"stream-{uuid.uuid4().hex[:8]}"

    @closes_lanes
    async def generate() -> AsyncGenerator[dict, None]:
        start_time = time.perf_counter()
        use_mock = request.mock_mode and not request.real_mode
        # RI-16: this path has no priors/route/mode stages; it times the turn-0
        # routing context (its review gate was removed by RI-18c).
        routing_stage_timing.begin(task_id, routing_stage_timing.PATH_LEGACY_STREAM)

        # Construct task_ir and log start (MemRL integration)
        task_ir = {
            "task_type": "chat_stream",
            "objective": request.prompt[:TASK_IR_OBJECTIVE_LEN],
            "priority": "interactive",
            "routing_preferences": request.routing_preferences,
        }
        task_ir = canonicalize_task_ir(task_ir)
        if request.x_request_source in {"smoke", "probe", "health"} or (
            request.x_request_source and episodic_source_label_on()
        ):
            task_ir["request_source"] = request.x_request_source
        if state.progress_logger:
            state.progress_logger.log_task_started(
                task_id=task_id,
                task_ir=task_ir,
                routing_decision=[request.role],
                routing_strategy="mock" if use_mock else "rules",
            )

        # Mock mode (shared with unified stream_adapter — A1-06)
        if use_mock:
            from src.api.routes.chat_pipeline.stream_adapter import _stream_mock

            async for event in _stream_mock(
                request,
                None,
                state,
                start_time,
                task_id=task_id,
                include_completion_meta=False,
                score_with_request_flags=solo_role is not None,
            ):
                yield event
            return

        # Real mode - initialize MemRL components on first real use (lazy loading)
        await asyncio.to_thread(ensure_memrl_initialized, state)

        server_urls = request.server_urls or get_config().server_urls.as_dict()
        try:
            primitives = LLMPrimitives(
                mock_mode=False,
                server_urls=server_urls,
                registry=state.registry,
                health_tracker=state.health_tracker,
                admission_controller=getattr(state, "admission", None),
                backend_pool=getattr(state, "backend_pool", None),
                server_urls_source="request" if request.server_urls else "config",
            )
        except Exception as e:
            # Log failure (MemRL). Backend construction failed, so NO role ever
            # served this request: an infra exception here carries zero quality
            # information and must not reach the reward writer (it scored -0.5 →
            # initial_q 0.25, under the 0.3 retrieval floor, evicting the memory
            # outright). An application bug still classifies as a task failure
            # and is still scored.
            if state.progress_logger:
                state.progress_logger.log_task_completed(
                    task_id,
                    success=False,
                    details=str(e),
                    completion_meta=failure_disposition_meta(error=e) or None,
                )
                if solo_role is None:
                    score_completed_task(state, task_id)
            yield error_event(str(e))
            yield done_event()
            return

        with contextlib.ExitStack() as _usage_stack:
            req_ctx_fn = getattr(primitives, "request_context", None)
            if callable(req_ctx_fn):
                _usage_stack.enter_context(
                    req_ctx_fn(
                        task_id=task_id,
                        session_id=request.session_id,
                        request_id=request.request_id,
                        trial_id=request.trial_id,
                        batch_id=request.batch_id,
                    )
                )
            from src.llm_primitives.usage_root import record_stream_root

            _usage_stack.callback(record_stream_root, request.request_id, primitives)

            if request.force_mode == "direct":
                async for event in _stream_direct_single_turn(
                    request, primitives, state, start_time, task_id,
                    str(request.role or Role.FRONTDOOR),
                ):
                    yield event
                return

            from types import SimpleNamespace

            from src.api.routes.chat_pipeline.stream_adapter import _stream_repl
            from src.backends.repl_thinking_budget import assess_request_budgets

            current_role = request.role or Role.FRONTDOOR
            if solo_role in STRICT_SOLO_LITERAL_ROLES:
                current_role = solo_role
            _legacy_reasoning_budget, _legacy_generation_cap = assess_request_budgets(
                request, str(current_role), task_id, get_config().chat
            )
            _legacy_budget_routing = SimpleNamespace(
                reasoning_budget=_legacy_reasoning_budget,
                generation_max_tokens=_legacy_generation_cap,
            )
            async for event in _stream_repl(
                request,
                _legacy_budget_routing,
                primitives,
                state,
                start_time,
                task_id_override=task_id,
                tool_context_override=tool_context_for(task_type_for_role(request.role)),
                fixed_cap_tokens=None,
                score_with_request_flags=solo_role is not None,
                record_state_escalation=True,
                build_root_lm_prompt_fn=build_root_lm_prompt,
                build_corpus_context_fn=build_corpus_context,
            ):
                yield event

        # Use SSE utilities for response (handles sse-starlette vs manual fallback)
    stream = generate()
    if solo_role is not None:
        stream = strict_solo_stream(stream, solo_role)
    return create_sse_response(source_stream(stream, request.x_request_source))
