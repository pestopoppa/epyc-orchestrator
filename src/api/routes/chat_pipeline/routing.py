"""Pipeline stages 1-3 + 5: routing, preprocessing, backend init, plan review."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import urllib.request
import uuid
from typing import Callable

from fastapi import HTTPException

from src.solo_isolation import get_strict_solo_role, is_strict_solo_forced
from src.api.models import ChatRequest
from src.api.services.episodic_switch import episodic_lookups_enabled
from src.api.services.memrl import ensure_memrl_initialized
from src.config import get_config
from src.constants import TASK_IR_OBJECTIVE_LEN
from src.features import features
from src.llm_primitives import LLMPrimitives
from src.runtime import routing_stage_timing
from src.task_ir import canonicalize_task_ir

from src.api.routes.chat_pipeline.routing_decision import (
    _TIER_COST_WEIGHTS as _TIER_COST_WEIGHTS,  # noqa: F401 - compatibility re-export
    bounded_direct_tool_request,
    cheap_routing_scores,
    paired_fg,
    pandora_enabled,
    pandora_route,
    apply_failure_veto,
    apply_ingest_triviality_guard,
    assess_difficulty,
    assess_factual_risk,
    classify_trinity_role,
    derive_task_type_from_route,
    estimate_routing_cost,
    fence_nonserving_route,
    log_routing_start,
    resolve_decode_estimate,
    resolve_timeout,
    select_initial_route,
)
from src.api.routes.chat_review import (
    _apply_plan_review,
    _architect_plan_review,
    _needs_plan_review,
    _plan_review_should_abort,
    _store_plan_review_episode,
)
from src.api.routes.chat_routing import _classify_and_route
from src.api.routes.chat_routing import _heuristic_role_priors
from src.api.routes.chat_utils import (
    RoutingResult,
)
from src.api.structured_logging import task_extra

log = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


def apply_long_doc_frontdoor_guard(
    request: ChatRequest,
    routing_decision: list,
    routing_strategy: str,
    task_id: str,
) -> tuple[list, str]:
    """Keep long-document reads off CPU architect_general (65k ctx, slow prefill)."""
    threshold = _env_int("ORCHESTRATOR_LONG_DOC_FRONTDOOR_MIN_CHARS", 20000)
    if threshold <= 0 or getattr(request, "force_role", None):
        return routing_decision, routing_strategy
    if not routing_decision or not str(routing_decision[0]).startswith("architect_general"):
        return routing_decision, routing_strategy
    prompt = request.prompt or ""
    context = request.context or ""
    total_chars = len(prompt) + len(context)
    if total_chars < threshold:
        return routing_decision, routing_strategy
    from src.proactive_delegation.complexity import has_architect_trigger

    edge = " ".join(
        part for text in (prompt, context) for part in (text[:1000], text[-1000:]) if part
    )
    if has_architect_trigger(edge):
        return routing_decision, routing_strategy
    log.info(
        "Long-doc frontdoor guard: %s -> frontdoor (total_chars=%d, threshold=%d)",
        routing_decision[0],
        total_chars,
        threshold,
        extra=task_extra(
            task_id=task_id, role="frontdoor", stage="routing", strategy="long_doc_frontdoor"
        ),
    )
    return ["frontdoor"], f"{routing_strategy}:long_doc_frontdoor"


def _enforce_ufh14_c1_passthrough(request: ChatRequest) -> None:
    """UFH14-C1: 422 on multi-endpoint passthrough (no-op when flag off)."""
    from src.scheduling import ufh14_c1_stack_policy as pol

    try:
        pol.guard_request_urls(getattr(request, "server_urls", None))
    except pol.PolicyViolation as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def apply_architect_queue_backpressure(
    request: ChatRequest,
    routing_decision: list,
    routing_strategy: str,
    task_id: str,
) -> tuple[list, str]:
    """Opt-in shed of architect_general to coder_escalation when its queue is deep."""
    threshold = _env_int("ORCHESTRATOR_ARCHITECT_QUEUE_SHED_DEPTH", 0)
    if threshold <= 0 or getattr(request, "force_role", None):
        return routing_decision, routing_strategy
    if not routing_decision or not str(routing_decision[0]).startswith("architect_general"):
        return routing_decision, routing_strategy
    from src.runtime.cpu_region_lock import get_role_queue_depth

    depth = get_role_queue_depth("architect_general")
    if depth["waiting"] < threshold:
        return routing_decision, routing_strategy
    log.warning(
        "Architect queue shed: architect_general -> coder_escalation (active=%d, waiting=%d, threshold=%d)",
        depth["active"],
        depth["waiting"],
        threshold,
        extra=task_extra(
            task_id=task_id, role="coder_escalation", stage="routing", strategy="architect_queue_shed"
        ),
    )
    return ["coder_escalation"], f"{routing_strategy}:architect_queue_shed"

_XMAS_MAX_EVIDENCE_LATENCY_RATIO = 1.10
_XMAS_MIN_SPEEDUP_FOR_TIE = 0.95
_EVAL_BATCH_FRONTDOOR_URL_ENV = "ORCHESTRATOR_EVAL_BATCH_FRONTDOOR_URL"
_EVAL_BATCH_FRONTDOOR_ROLES_ENV = "ORCHESTRATOR_EVAL_BATCH_FRONTDOOR_ROLES"
_EVAL_BATCH_FRONTDOOR_HEALTH_TIMEOUT_S = 0.5
_DEFAULT_EVAL_BATCH_FRONTDOOR_ROLES = (
    "frontdoor",
    "coder_escalation",
    "worker_summarize",
)


def _numeric_metric(metrics: dict, key: str) -> float | None:
    value = metrics.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _xmas_quality(metrics: dict) -> float | None:
    correct = _numeric_metric(metrics, "correct")
    if correct is not None:
        return correct
    return _numeric_metric(metrics, "accuracy")


def _eval_batch_frontdoor_url() -> str | None:
    raw = os.environ.get(_EVAL_BATCH_FRONTDOOR_URL_ENV, "").strip()
    if raw:
        return raw.rstrip("/")
    try:
        from scripts.server.stack_manifest import PORT_MAP

        port = PORT_MAP.get("eval_batch_frontdoor")
        if isinstance(port, int) and port > 0:
            return f"http://localhost:{port}"
    except Exception:
        return None
    return None


def _eval_batch_frontdoor_roles() -> tuple[str, ...]:
    raw = os.environ.get(_EVAL_BATCH_FRONTDOOR_ROLES_ENV, "").strip()
    if not raw:
        return _DEFAULT_EVAL_BATCH_FRONTDOOR_ROLES
    return tuple(role.strip() for role in raw.split(",") if role.strip())


def _eval_batch_frontdoor_healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(
            f"{url.rstrip('/')}/health",
            timeout=_EVAL_BATCH_FRONTDOOR_HEALTH_TIMEOUT_S,
        ) as resp:
            return 200 <= int(getattr(resp, "status", 0)) < 300
    except Exception:
        return False


def _eval_batch_frontdoor_fits(request: ChatRequest) -> bool:
    """Whether the auxiliary lane can admit this request without truncation.

    The corrected lane has two slots over a 32K total context. Long EvalTower
    prompts must remain on the primary half fleet, whose per-slot context is
    much larger, rather than making the auxiliary look fast by rejecting or
    truncating them.
    """
    try:
        from scripts.server.stack_manifest import (
            LAUNCH_CONTEXT_TOKENS,
            resolve_slots,
        )

        slots = resolve_slots("eval_batch_frontdoor", "eval_batch_frontdoor").slots
        per_slot_tokens = int(LAUNCH_CONTEXT_TOKENS["eval_batch_frontdoor"]) // max(1, int(slots))
    except Exception:
        return False
    prompt_tokens = max(1, (len(str(request.prompt or "")) + 3) // 4)
    output_reserve = max(1, int(request.max_tokens or 4096))
    return prompt_tokens + output_reserve <= per_slot_tokens


def _server_urls_with_eval_batch_frontdoor(
    request: ChatRequest,
    server_urls: dict[str, str],
) -> tuple[dict[str, str], bool]:
    """Optionally route eval-batch traffic to the warm P-BENCH-3 lane.

    This is deliberately default-off and request-specific: normal primitives are
    cached/reused, while eval-batch rewrites create a fresh primitive map so an
    opt-in batch endpoint cannot leak into interactive traffic.
    """
    if (
        get_strict_solo_role() is not None
        or is_strict_solo_forced(request)
        or request.server_urls
        or not request.real_mode
    ):
        return server_urls, False
    if request.workload_class != "eval_batch":
        return server_urls, False
    if not features().eval_batch_serving:
        return server_urls, False
    if not _eval_batch_frontdoor_fits(request):
        log.info(
            "eval-batch request exceeds auxiliary per-slot context; keeping primary split fleet"
        )
        return server_urls, False

    url = _eval_batch_frontdoor_url()
    if not url:
        log.warning("eval_batch_serving enabled but no eval-batch frontdoor URL is configured")
        return server_urls, False
    if not _eval_batch_frontdoor_healthy(url):
        log.warning("eval_batch_serving enabled but eval-batch frontdoor is not healthy: %s", url)
        return server_urls, False

    rewritten = dict(server_urls)
    changed = False
    for role in _eval_batch_frontdoor_roles():
        if role in rewritten:
            rewritten[role] = url
            changed = True
    return (rewritten, changed) if changed else (server_urls, False)


def _xmas_latency_ratio(suggested: dict, incumbent: dict) -> float | None:
    suggested_latency = _numeric_metric(suggested, "wall_mean_s")
    incumbent_latency = _numeric_metric(incumbent, "wall_mean_s")
    if suggested_latency is None or incumbent_latency is None or incumbent_latency <= 0:
        return None
    return suggested_latency / incumbent_latency


def _xmas_evidence_allows_incumbent_replacement(
    xmas_meta: dict,
    previous_role: str,
    suggested_role: str,
) -> tuple[bool, str]:
    """Return whether cell evidence justifies replacing the incumbent route."""
    candidate_metrics = xmas_meta.get("candidate_metrics") or {}
    if not isinstance(candidate_metrics, dict):
        return False, "missing_candidate_metrics"
    suggested_metrics = candidate_metrics.get(suggested_role)
    if not isinstance(suggested_metrics, dict):
        return False, "suggested_role_not_evaluated"
    incumbent_metrics = candidate_metrics.get(previous_role)
    if not isinstance(incumbent_metrics, dict):
        return False, "incumbent_role_not_evaluated"

    suggested_quality = _xmas_quality(suggested_metrics)
    incumbent_quality = _xmas_quality(incumbent_metrics)
    if suggested_quality is None or incumbent_quality is None:
        return False, "missing_quality_evidence"

    latency_ratio = _xmas_latency_ratio(suggested_metrics, incumbent_metrics)
    if latency_ratio is not None and latency_ratio > _XMAS_MAX_EVIDENCE_LATENCY_RATIO:
        return False, "evidence_latency_regression"

    if suggested_quality > incumbent_quality:
        return True, "evidence_quality_lift"
    if suggested_quality < incumbent_quality:
        return False, "evidence_quality_regression"
    if latency_ratio is not None and latency_ratio < _XMAS_MIN_SPEEDUP_FOR_TIE:
        return True, "evidence_speed_lift"
    return False, "evidence_no_lift_over_incumbent"


def _apply_xmas_enforce_override(
    request: ChatRequest,
    routing_decision: list,
    routing_strategy: str,
    xmas_meta: dict | None,
) -> tuple[list, str]:
    """Apply a guarded X-MAS route override when metadata is enforce-ready."""
    if (
        bounded_direct_tool_request(request)
        and not request.force_role
        and request.role in (None, "", "frontdoor")
    ):
        return routing_decision, routing_strategy
    if not xmas_meta or xmas_meta.get("mode") != "enforce":
        return routing_decision, routing_strategy
    if request.force_role:
        xmas_meta["applied"] = False
        xmas_meta["apply_reason"] = "forced_role"
        return routing_decision, routing_strategy
    if xmas_meta.get("winner_table_status") != "loaded":
        xmas_meta["applied"] = False
        xmas_meta["apply_reason"] = "winner_table_not_loaded"
        return routing_decision, routing_strategy
    if not xmas_meta.get("is_confident"):
        xmas_meta["applied"] = False
        xmas_meta["apply_reason"] = "low_confidence"
        return routing_decision, routing_strategy
    suggested_role = xmas_meta.get("suggested_role")
    if not suggested_role:
        xmas_meta["applied"] = False
        xmas_meta["apply_reason"] = "no_suggested_role"
        return routing_decision, routing_strategy

    previous_role = str(routing_decision[0]) if routing_decision else ""
    xmas_meta["previous_role"] = previous_role
    if suggested_role == previous_role:
        xmas_meta["applied"] = False
        xmas_meta["apply_reason"] = "already_selected"
        return routing_decision, routing_strategy
    evidence_allows, evidence_reason = _xmas_evidence_allows_incumbent_replacement(
        xmas_meta,
        previous_role,
        str(suggested_role),
    )
    xmas_meta["incumbent_role"] = previous_role
    xmas_meta["incumbent_policy"] = "evidence_lift_or_speedup"
    xmas_meta["incumbent_reason"] = evidence_reason
    if not evidence_allows:
        xmas_meta["applied"] = False
        xmas_meta["apply_reason"] = evidence_reason
        return routing_decision, routing_strategy

    xmas_meta["applied"] = True
    xmas_meta["apply_reason"] = evidence_reason
    return [str(suggested_role)], f"xmas_enforce:{routing_strategy}"


def _compose_role_model_metadata(
    request: ChatRequest, routing_decision: list, assigned_role: str
) -> dict | None:
    """TR-4.1: role+model composition metadata; None (no-op) when flag is OFF."""
    from src.classifiers.role_taxonomy import role_aware_routing_enabled

    if not role_aware_routing_enabled():
        return None
    try:
        from src.routing.role_model_composition import (
            compose_role_and_model,
            extract_prior_role_from_request,
        )

        roles = [str(r) for r in routing_decision]
        if not roles:
            return None
        composition = compose_role_and_model(
            assigned_role=assigned_role,
            selected_server_role=roles[0],
            candidate_server_roles=roles[1:],
            prior_role=extract_prior_role_from_request(request),
        )
        return composition.to_dict()
    except Exception as exc:
        log.debug("Role-model composition skipped: %s", exc)
        return None


def _route_request(
    request: ChatRequest,
    state,
    routing_path: str = routing_stage_timing.PATH_CHAT,
) -> RoutingResult:
    """Determine routing decision, strategy, and task metadata.

    Produces a RoutingResult that captures all routing decisions made
    before execution begins. Includes failure graph veto and MemRL logging.

    RI-16: starts the request's routing-stage timing (``routing_path`` labels the
    pipeline); the stage timers are observability-only and never alter the route.
    """
    route_start = time.perf_counter()
    task_id = f"chat-{uuid.uuid4().hex[:8]}"
    routing_stage_timing.begin(task_id, routing_path)
    router = getattr(state, "hybrid_router", None)
    if router is not None and callable(getattr(type(router), "_clear_thread_decision_meta", None)):
        router._clear_thread_decision_meta()
    task_ir = canonicalize_task_ir(
        {
            "task_type": "chat",
            "objective": request.prompt[:TASK_IR_OBJECTIVE_LEN],
            "priority": "interactive",
            "context_preview": request.context or "",
            "routing_preferences": request.routing_preferences,
        }
    )
    # Wave N: carry eval anti-memorization metadata (canonicalize drops unknown keys).
    _eval_qid = getattr(request, "eval_question_id", None)
    if _eval_qid or getattr(request, "eval_anti_memorization", None):
        if _eval_qid:
            task_ir["_eval_question_id"] = str(_eval_qid)
        task_ir["_eval_max_self_similarity"] = float(
            os.environ.get("EPYC_EVAL_MAX_SELF_SIMILARITY", "0.995")
        )

    use_mock = request.mock_mode and not request.real_mode
    has_image = bool(request.image_path or request.image_base64)
    with routing_stage_timing.timed("priors"):
        heuristic_priors = _heuristic_role_priors(
            request.prompt,
            request.context or "",
            has_image=has_image,
        )

    # Initialize MemRL early for real_mode to enable HybridRouter
    if request.real_mode and not use_mock:
        with routing_stage_timing.timed("memrl_init"):
            ensure_memrl_initialized(state)

    decision_model_telemetry: dict = {}
    gate_kwargs = (
        {"decision_model_telemetry": decision_model_telemetry}
        if features().decision_model_pre_routing or pandora_enabled()
        else {}
    )
    # Determine routing using HybridRouter if available, otherwise rules
    with routing_stage_timing.timed("route"):
        routing_decision, routing_strategy, skill_context, skill_ids = select_initial_route(
            request,
            state,
            task_ir,
            use_mock,
            heuristic_priors,
            _classify_and_route,
            **gate_kwargs,
        )
    xmas_meta = None
    try:
        from src.classifiers.xmas_routing import build_xmas_routing_metadata

        with routing_stage_timing.timed("xmas"):
            xmas_meta = build_xmas_routing_metadata(
                request.prompt,
                request.context or "",
            )
        routing_decision, routing_strategy = _apply_xmas_enforce_override(
            request,
            routing_decision,
            routing_strategy,
            xmas_meta,
        )
    except Exception:
        xmas_meta = None

    if not use_mock:
        routing_decision, routing_strategy = fence_nonserving_route(
            routing_decision,
            routing_strategy,
        )

    role_for_signals = str(routing_decision[0]) if routing_decision else ""
    with routing_stage_timing.timed("factual_risk"):
        _factual_risk_score, _factual_risk_band = assess_factual_risk(
            request.prompt,
            role_for_signals,
            task_id,
        )

    # Failure graph veto — revert high-risk specialists to frontdoor
    # RI-5: Veto threshold modulated by factual-risk band.
    # High factual risk → lower veto threshold (more conservative routing).
    # Low factual risk → higher threshold (allow specialist attempts).
    with routing_stage_timing.timed("failure_veto"):
        routing_decision, routing_strategy = apply_failure_veto(
            state,
            routing_decision,
            routing_strategy,
            _factual_risk_band,
            task_id,
            has_image=has_image,
        )

    # Difficulty-signal scoring (shadow/enforce mode only — no-op when mode is "off")
    role_for_signals = str(routing_decision[0]) if routing_decision else ""
    with routing_stage_timing.timed("difficulty"):
        _difficulty_score, _difficulty_band = assess_difficulty(
            request.prompt,
            role_for_signals,
            task_id,
        )

    # The opt-in policy uses only existing classifier bands and operator-supplied
    # budgets. No defaults are inferred from measurements or role identity.
    from src.config import get_config

    _chat_budget_cfg = get_config().chat
    from src.backends.repl_thinking_budget import routing_budget_outputs

    if features().repl_thinking_budget:
        _reasoning_budget, _generation_max_tokens = routing_budget_outputs(
            request, _difficulty_band, _chat_budget_cfg
        )
    else:
        _reasoning_budget, _generation_max_tokens = None, None
    if _reasoning_budget is not None or _generation_max_tokens is not None:
        log.info(
            "Difficulty budget policy: band=%s reasoning_budget=%s generation_max_tokens=%s",
            _difficulty_band,
            _reasoning_budget,
            _generation_max_tokens,
            extra=task_extra(task_id=task_id, stage="routing", strategy="budget_policy"),
        )

    # Ingest-triviality guard (opt-in): keep trivially-easy short prompts off the
    # ingest_long_context 80B specialist. Reuses _difficulty_band; no-op when the
    # ingest_triviality_guard feature flag is off. Placed after the failure veto
    # and difficulty scoring so it sees the final pre-execution route.
    routing_decision, routing_strategy = apply_ingest_triviality_guard(
        request,
        routing_decision,
        routing_strategy,
        _difficulty_band,
        task_id,
    )
    routing_decision, routing_strategy = apply_long_doc_frontdoor_guard(
        request, routing_decision, routing_strategy, task_id
    )
    routing_decision, routing_strategy = apply_architect_queue_backpressure(
        request, routing_decision, routing_strategy, task_id
    )
    _enforce_ufh14_c1_passthrough(request)

    # TR-3.2: Trinity tri-role classification (shadow mode). Always populates
    # `assigned_role` regardless of the ROLE_AWARE_ROUTING flag — TR-4 gates
    # acting on the role; TR-3.3 uses shadow telemetry to decide promotion.
    with routing_stage_timing.timed("trinity"):
        _assigned_role = classify_trinity_role(request, routing_decision, task_id)

    if solo_role := get_strict_solo_role():
        routing_decision = [solo_role]
        routing_strategy = "forced"
        _assigned_role = solo_role
    _role_model_composition = _compose_role_model_metadata(
        request, routing_decision, _assigned_role
    )

    # Estimated cost (tier weight × prompt tokens / 1M — relative units for Pareto)
    _estimated_cost = estimate_routing_cost(request, state, routing_decision)

    sample_key = _factual_risk_sample_key(request, task_id)
    try:
        from src.classifiers.factual_risk import get_mode as _fr_get_mode

        _factual_risk_mode = _fr_get_mode(
            role=role_for_signals,
            sample_key=sample_key,
        )
    except Exception:
        _factual_risk_mode = ""

    # RI-16: the pre-execution routing decision is complete here; close its wall
    # timer so the routing_decision event below carries route_total.
    timing = routing_stage_timing.current()
    if timing is not None and timing.task_id == task_id:
        timing.record("route_total", (time.perf_counter() - route_start) * 1000.0)

    # Log task start (MemRL integration). This must happen after all shadow
    # signals are computed so TR-3.3/W7 telemetry is durable in progress JSONL.
    log_routing_start(
        request,
        state,
        task_id,
        task_ir,
        routing_decision,
        routing_strategy,
        heuristic_priors,
        _factual_risk_score,
        _factual_risk_band,
        _factual_risk_mode,
        _difficulty_score,
        _difficulty_band,
        _estimated_cost,
        _assigned_role,
        xmas_meta,
        **gate_kwargs,
    )

    # Compute role-specific timeout
    decode_estimate = resolve_decode_estimate(
        request, routing_decision, getattr(state, "registry", None)
    )
    timeout_s = (
        resolve_timeout(request, routing_decision, decode_estimate=decode_estimate)
        if decode_estimate is not None
        else resolve_timeout(request, routing_decision)
    )

    # Detect tool requirement for forced tool use
    from src.api.routes.chat_routing import detect_tool_requirement

    tool_required, tool_hint = detect_tool_requirement(request.prompt)

    # WS-3: Derive task_type from routed role so cascading tool policy can deny
    # web tools for reasoning domains. Without this, task_type stays "chat" and
    # NO_WEB_TASK_TYPES never matches.
    derive_task_type_from_route(task_ir, routing_decision)

    if skill_ids:
        try:
            from src.api.services.memrl import register_task_skills

            register_task_skills(task_id, skill_ids)
        except Exception as e:  # never fail a chat request on SkillBank bookkeeping
            log.warning("register_task_skills failed: %s", e)

    _dm_gate = (decision_model_telemetry or {}).get("decision_model_gate") or {}
    _dm_cats = _dm_gate.get("catalogues") or []
    _dm_cat = _dm_cats[-1] if _dm_cats and isinstance(_dm_cats[-1], dict) else {}
    result = RoutingResult(
        dm_route_tier=str(_dm_cat.get("route_tier") or ""),
        dm_complexity=str(_dm_cat.get("complexity") or ""),
        thinking_tier=str(_dm_gate.get("thinking_tier") or _dm_cat.get("thinking_tier") or ""),
        task_id=task_id,
        task_ir=task_ir,
        use_mock=use_mock,
        routing_decision=routing_decision,
        routing_strategy=routing_strategy,
        timeout_s=timeout_s,
        tool_required=tool_required,
        tool_hint=tool_hint,
        skill_context=skill_context,
        skill_ids=skill_ids,
        factual_risk_score=_factual_risk_score,
        factual_risk_band=_factual_risk_band,
        factual_risk_mode=_factual_risk_mode,
        difficulty_score=_difficulty_score,
        difficulty_band=_difficulty_band,
        reasoning_budget=_reasoning_budget,
        generation_max_tokens=_generation_max_tokens,
        estimated_cost=_estimated_cost,
        assigned_role=_assigned_role,
        xmas_meta=xmas_meta,
        role_model_composition=_role_model_composition,
    )
    result.routing_metadata = decision_model_telemetry
    result.routing_metadata["f_scores"] = cheap_routing_scores(router, heuristic_priors)
    return result


async def _route_request_async(
    request: ChatRequest,
    state,
    routing_path: str | None = None,
    *,
    route_fn: Callable[..., RoutingResult] | None = None,
) -> RoutingResult:
    """Run synchronous Stage-1 routing off the asyncio event loop.

    Preserves caller patch points (``route_fn`` defaults to ``_route_request``)
    and propagates the worker thread's ``RoutingStageTiming`` instance back to
    the awaiting task's ``ContextVar`` so downstream ``_select_mode`` and
    response telemetry observe the request-local timings.
    """
    from orchestration.repl_memory.embedder import request_embedding_cache, routing_embedding_cache

    fn = route_fn or _route_request
    routing_embedding_cache.set(None)

    def _run():
        with request_embedding_cache() as cache:
            if routing_path is None:
                result = fn(request, state)
            else:
                result = fn(request, state, routing_path=routing_path)
            return result, routing_stage_timing.current(), cache

    result, thread_timing, cache = await asyncio.to_thread(_run)
    routing_embedding_cache.set(cache)
    if thread_timing is not None and getattr(thread_timing, "task_id", None) == getattr(
        result, "task_id", None
    ):
        routing_stage_timing._CURRENT.set(thread_timing)
    return result


# ── Stage 2: Preprocessing ──────────────────────────────────────────────


def _preprocess(request: ChatRequest, state, routing: RoutingResult) -> None:
    """Apply input formalization if enabled. Mutates request.context and routing."""
    if (
        get_strict_solo_role() is None
        and not is_strict_solo_forced(request)
        and features().input_formalizer
        and request.real_mode
        and not routing.use_mock
        and routing.routing_strategy not in ("mock",)
    ):
        from src.formalizer import should_formalize_input, formalize_prompt, inject_formalization

        should_fml, problem_hint = should_formalize_input(request.prompt)
        if should_fml:
            # formalize_prompt runs generation outside LLMPrimitives and exposes
            # no exact prompt-token usage. Record attempts (including failures)
            # so the later request aggregate cannot present a partial total.
            routing.formalization_attempted = True
            fml_result = formalize_prompt(request.prompt, problem_hint, state.registry)
            if fml_result.success:
                request.context = inject_formalization(
                    request.prompt, request.context or "", fml_result.ir_json
                )
                routing.formalization_applied = True
                log.info(
                    "Input formalization: %s (%.1fs, %s)",
                    problem_hint,
                    fml_result.elapsed_seconds,
                    fml_result.model_role,
                    extra=task_extra(
                        task_id=routing.task_id,
                        stage="preprocess",
                        latency_ms=fml_result.elapsed_seconds * 1000,
                    ),
                )


# ── Stage 3: Backend initialization ─────────────────────────────────────


def _init_primitives(request: ChatRequest, state) -> LLMPrimitives:
    """Initialize LLM backends for real inference.

    Reuses shared LLMPrimitives instance for connection pooling when possible.
    Raises HTTPException(503) if backends unavailable.
    """
    if request.real_mode:
        server_urls = request.server_urls or get_config().server_urls.as_dict()
        server_urls, eval_batch_urls = _server_urls_with_eval_batch_frontdoor(
            request,
            server_urls,
        )
        request_specific_urls = bool(request.server_urls) or eval_batch_urls

        shared = getattr(state, "_real_primitives", None)
        if shared is not None and not request_specific_urls:
            primitives = shared
        else:
            try:
                primitives = LLMPrimitives(
                    mock_mode=False,
                    server_urls=server_urls,
                    registry=state.registry,
                    health_tracker=getattr(state, "health_tracker", None),
                    admission_controller=getattr(state, "admission", None),
                    num_slots=get_config().server.num_slots,
                    server_urls_source=("request" if request_specific_urls else "config"),
                    backend_pool=getattr(state, "backend_pool", None),
                )
                if not request_specific_urls:
                    state._real_primitives = primitives
            except Exception as e:
                raise HTTPException(
                    status_code=503,
                    detail=f"Failed to initialize real mode backends: {e}",
                )

        # Per-request counters and cache_prompt live on a fresh RequestScope in this
        # request's context, never on the shared instance (A1-02/A2-01).
        primitives.begin_request(cache_prompt=request.cache_prompt)

        if not primitives._backends:
            raise HTTPException(
                status_code=503,
                detail="No backends available. Ensure llama-server is running on configured ports.",
            )
    else:
        primitives = LLMPrimitives(mock_mode=False, registry=state.registry)
        if primitives.model_server is None:
            raise HTTPException(
                status_code=503,
                detail="Real inference not available: no model server configured",
            )

    return primitives


# ── Stage 5: Plan review gate ───────────────────────────────────────────


def _paired_route_shadow(primitives, routing, request, f_scores):
    """Observe the existing sidecar once on its bounded background worker."""
    from src.typed_decisions import shadow

    started = time.perf_counter()
    try:
        roles = list(routing.routing_decision)
        questions = shadow.route_questions(roles, candidates=list(f_scores))
        role = "worker_general"
        family = None
        provenance = None
        if features().typed_decisions_cpu_sidecar:
            from src.typed_decisions.sidecar_profiles import resolve_sidecar_route

            resolution = resolve_sidecar_route("routing", fallback_role=role, enabled=True)
            role, family = resolution.role, resolution.family.value
            provenance = resolution.to_provenance_dict()
        state = shadow._route_state(request.prompt, request.context or "")
        result = shadow._run(
            primitives,
            state=state,
            questions=questions,
            role=role,
            mode="json",
            question_family=family,
        )
        elapsed = (time.perf_counter() - started) * 1000
        for decision in result.decisions:
            if str(decision.question_id) == "role" and not result.failures:
                g_scores = {
                    option: decision.probabilities.get(option, 0.0)
                    for option in questions[0].options
                }
                paired_fg(routing.routing_metadata, f_scores, g_scores, elapsed)
        path = shadow._resolve_log_path(None)
        if path is not None:
            shadow._append_jsonl(
                path,
                shadow._success_record(
                    surface="chat_pipeline.routing",
                    mode="json",
                    role=role,
                    order=[str(q.id) for q in questions],
                    state_sha256=shadow._sha256(state),
                    result=result,
                    incumbent=dict(
                        roles=roles, strategy=routing.routing_strategy, task_id=routing.task_id
                    ),
                    elapsed_ms=elapsed,
                    sidecar_profile=provenance,
                ),
            )
    except Exception:
        log.debug("Paired routing shadow failed open", exc_info=True)


def _plan_review_gate(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
) -> list | None:
    """Run architect plan review if applicable. Returns modified routing_decision or None."""
    if get_strict_solo_role() is not None or is_strict_solo_forced(request):
        return None

    # TD-5: observability-only typed-decision shadow next to the incumbent
    # route. `_route_request` decides the route before request-scoped
    # primitives exist, so this gate is the first point on BOTH pipeline paths
    # (chat.py and stream_adapter.py) where the pre-review decision and the
    # primitives coexist. It submits and returns; it never mutates routing,
    # never raises, and is skipped entirely — no import, no call — when off.
    from src.runtime import quiescence as _quiescence

    # INF-78 OAB-3 (R2): the shadow runs on a daemon executor after the reply; a
    # quiescent_after request skips it (suppress() is only consulted when the flag is on).
    if features().typed_decisions_shadow and not _quiescence.suppress("typed_decisions_shadow"):
        from src.typed_decisions.shadow import submit_route_shadow

        shadow_kwargs = {
            "prompt": request.prompt,
            "context": request.context or "",
            "incumbent_roles": routing.routing_decision,
            "strategy": routing.routing_strategy,
            "task_id": routing.task_id,
        }
        if features().typed_decisions_cpu_sidecar:
            shadow_kwargs["question_family"] = "routing"
        metadata = getattr(routing, "routing_metadata", None)
        f_scores = metadata.get("f_scores", {}) if metadata is not None else {}
        if f_scores and os.environ.get("ORCHESTRATOR_TYPED_DECISIONS_SHADOW_LOG"):
            from src.typed_decisions.shadow import submit_bounded_shadow_work

            inspect_shadow = True
            if pandora_enabled():
                # Probe lazily without executing the shadow on the request thread.
                marker = []
                pandora_route(f_scores, lambda: marker.append(True) or f_scores, metadata)
                inspect_shadow = bool(marker)
            if inspect_shadow:
                submit_bounded_shadow_work(
                    _paired_route_shadow, primitives, routing, request, dict(f_scores)
                )
        else:
            submit_route_shadow(primitives, **shadow_kwargs)

    plan_review_result = None
    # RI-3: Force plan review when factual risk is high, regardless of complexity heuristics.
    # High-risk prompts need architect oversight to catch factual errors.
    _current_role = routing.routing_decision[0] if routing.routing_decision else ""
    factual_risk_mode = str(getattr(routing, "factual_risk_mode", "") or "")
    if not factual_risk_mode:
        from src.classifiers.factual_risk import get_mode as _fr_get_mode

        factual_risk_mode = _fr_get_mode(
            role=_current_role,
            sample_key=_factual_risk_sample_key(
                request,
                str(getattr(routing, "task_id", "") or ""),
            ),
        )
    risk_forced = routing.factual_risk_band == "high" and factual_risk_mode == "enforce"
    needs_review = _needs_plan_review(
        routing.task_ir,
        routing.routing_decision,
        state,
        episodic_lookups=episodic_lookups_enabled(request),
    )
    if request.real_mode and features().plan_review and (needs_review or risk_forced):
        plan_review_result = _architect_plan_review(
            routing.task_ir, routing.routing_decision, primitives, state, routing.task_id
        )
        if plan_review_result and plan_review_result.decision == "drop":
            # A rejected plan falls back to the normal route. In particular,
            # synthesized one-step plans often only restate the objective; the
            # architect should be able to discard that scaffolding without
            # refusing the user's underlying task.
            routing.task_ir.pop("plan", None)
        elif (
            plan_review_result
            and plan_review_result.decision != "ok"
            and not _plan_review_should_abort(plan_review_result)
        ):
            routing.routing_decision = _apply_plan_review(
                routing.routing_decision, plan_review_result
            )
        if plan_review_result:
            _store_plan_review_episode(state, routing.task_id, routing.task_ir, plan_review_result)
    return plan_review_result


def _factual_risk_sample_key(request: ChatRequest, task_id: str) -> str:
    """Stable key for RI-10 canary arm assignment.

    Caller-provided request IDs let controlled canary accrual jobs choose a
    deterministic arm before dispatch. Ordinary traffic keeps the existing
    server task-id behavior.
    """
    request_id = str(getattr(request, "request_id", "") or "").strip()
    return request_id or str(task_id or "")
