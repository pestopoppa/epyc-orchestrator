"""Pipeline stage 10: REPL orchestration mode.

The largest pipeline stage — manages the multi-turn REPL loop with
escalation support, generation monitoring, two-stage summarization,
long-context exploration, and quality review gates.

The inner escalation loop is now driven by the pydantic-graph orchestration
graph (src.graph), replacing the manual for-loop. Bug fixes included:
- escalation_count is incremented on every escalation
- failure_graph.record_failure() is called on every error
- hypothesis_graph.add_evidence() is called on task outcomes
- Hardcoded EscalationPolicy() fallbacks are eliminated
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import Counter
from datetime import datetime, timezone

from src.solo_isolation import get_strict_solo_role, is_strict_solo_forced
from src.api.models import ChatRequest, ChatResponse
from src.api.models.responses import wave_ai_telemetry
from src.api.routes.chat_pipeline.finish_reason import finish_reason_fields
from src.api.routes.chat_pipeline.telemetry import (
    llm_completion_meta,
    work_completion_meta,
)
from src.api.services.memrl import failure_disposition_meta, score_completed_task
from src.graph import run_task, GraphConfig, TaskDeps, TaskState
from src.llm_primitives import LLMPrimitives
from src.constants import TOOL_OUTPUT_MATCH_LEN
from src.repl_environment import REPLEnvironment
from src.repl_environment.child_lane import closes_lanes
from src.session.lease import HeldSessionLease, SessionLeaseManager
from src.session.models import Checkpoint
from src.session.protocol import normalize_checkpoint_for_repl_restore
from src.structured_output.repair import parse_with_repair, primitives_completer
from src.security.control_tokens import neutralise_control_tokens

from src.api.routes.chat_summarization import (
    _run_two_stage_summarization,
    _should_use_two_stage,
)
from src.api.routes.chat_utils import (
    LONG_CONTEXT_CONFIG,
    TWO_STAGE_CONFIG,
    RoutingResult,
    _strip_tool_outputs,
)
from src.api.structured_logging import task_extra

log = logging.getLogger(__name__)


# ── Stage 10: REPL orchestration mode ───────────────────────────────────


def _repl_work_meta(repl, answer: str) -> dict:
    """Build the M-11a2b `work` payload for a REPL-mode completion.

    Reads the two request-local trajectory records the REPL already keeps:

      * ``repl._invoked_tools`` — the request-local invocation records captured
        at the ``_invoke_tool`` chokepoint. Deliberately NOT
        ``repl.tool_registry.get_invocation_log()``, which is a process-global
        diagnostic ring shared by every concurrent request (and bounded, so it both
        leaks other requests' tools and silently evicts), see the note at the
        tools_called site below.
      * ``repl.get_code_log()`` — the bounded per-step code log
        (``REPLState.CODE_LOG_MAX_STEPS`` / ``CODE_LOG_MAX_CHARS``).

    Every read is guarded: work capture is observational and must never be the
    reason a completed request fails.
    """
    tool_calls: list = []
    repl_steps: list = []
    try:
        for inv in list(getattr(repl, "_invoked_tools", None) or []):
            tool_calls.append(
                {
                    # Same field names the tool_timings telemetry already uses,
                    # so there is one shape for "a tool ran", not two.
                    "tool_name": getattr(inv, "tool_name", None),
                    "elapsed_ms": getattr(inv, "elapsed_ms", None),
                    "success": getattr(inv, "success", None),
                }
            )
    except Exception:  # pragma: no cover - defensive
        tool_calls = []
    try:
        get_code_log = getattr(repl, "get_code_log", None)
        if callable(get_code_log):
            raw_steps = get_code_log()
            if isinstance(raw_steps, list):
                repl_steps = raw_steps
    except Exception:  # pragma: no cover - defensive
        repl_steps = []
    return work_completion_meta(
        answer=answer,
        tool_calls=tool_calls,
        repl_steps=repl_steps,
    )


def _tools_success(
    answer: str,
    tool_outputs: list,
    tool_invocations: int,
    invocation_log: list | None = None,
) -> bool | None:
    """Infer whether tool outputs influenced the final answer."""
    if tool_invocations <= 0:
        return None
    if not answer:
        return None

    if tool_outputs:
        answer_text = answer.lower()
        for output in tool_outputs:
            text = str(output).strip()
            if not text:
                continue
            if text[:TOOL_OUTPUT_MATCH_LEN].lower() in answer_text:
                return True
        return False

    # Deferred mode: _tool_outputs may be intentionally empty.
    if invocation_log:
        successes = [bool(getattr(inv, "success", False)) for inv in invocation_log]
        if successes:
            return any(successes)
    return False


def _build_delegation_diagnostics(
    role_history: list[str],
    delegation_events: list[dict],
    answer: str = "",
) -> dict:
    def _infer_break_reason() -> str:
        if delegation_events:
            for event in reversed(delegation_events):
                if not isinstance(event, dict):
                    continue
                reason = str(event.get("break_reason", "") or "").strip()
                if reason:
                    return reason
        text = (answer or "").lower()
        if not text:
            return ""
        if "before execution" in text or "pre-delegation" in text:
            return "pre_delegation_abort"
        if "lock timeout" in text:
            return "pre_delegation_lock_timeout"
        if "cancelled" in text or "canceled" in text:
            return "request_cancelled"
        if "deadline exceeded" in text:
            return "deadline_exceeded"
        if "timed out" in text or "timeout" in text:
            return "request_timeout"
        return ""

    edge_counts = Counter(
        (e.get("from_role", ""), e.get("to_role", ""))
        for e in delegation_events
        if isinstance(e, dict)
    )
    repeated_edges = {
        f"{src}->{dst}": n
        for (src, dst), n in edge_counts.items()
        if src and dst and n > 1
    }
    role_counts = Counter(role_history)
    repeated_roles = {r: n for r, n in role_counts.items() if n > 1}
    infer = [
        (e.get("inference_meta") or {})
        for e in delegation_events
        if isinstance(e, dict)
    ]
    infer = [m for m in infer if m]
    avg_prompt_ms = None
    avg_gen_ms = None
    if infer:
        p = [float(m.get("prompt_ms", 0) or 0) for m in infer]
        g = [float(m.get("gen_ms", 0) or 0) for m in infer]
        avg_prompt_ms = round(sum(p) / max(len(p), 1), 1)
        avg_gen_ms = round(sum(g) / max(len(g), 1), 1)
    loops = 0
    if delegation_events:
        try:
            loops = max(
                int(e.get("loop", 0) or 0)
                for e in delegation_events
                if isinstance(e, dict)
            )
        except (ValueError, TypeError):
            loops = len(delegation_events)
    return {
        "loops": int(loops),
        "phases_count": len(delegation_events),
        "break_reason": _infer_break_reason(),
        "cap_reached": False,
        "effective_max_loops": 0,
        "reentrant_depth": 0,
        "report_handles_count": 0,
        "report_handles": [],
        "delegation_inference_hops": len(infer),
        "avg_prompt_ms": avg_prompt_ms,
        "avg_gen_ms": avg_gen_ms,
        "role_chain_len": len(role_history),
        "delegation_events_count": len(delegation_events),
        "repeated_edges": repeated_edges,
        "repeated_roles": repeated_roles,
    }


def _build_tool_chain_summary(invocation_log: list, chain_exec_log: list[dict] | None = None) -> list[dict]:
    """Group chained tool invocations by chain_id for response diagnostics."""
    def _normalize_wave_timeline(entry: dict) -> list[dict]:
        """Return canonical wave-level chain telemetry for API responses."""
        raw = entry.get("wave_timeline", [])
        waves_list: list[dict] = []
        if isinstance(raw, list):
            for idx, item in enumerate(raw):
                if not isinstance(item, dict):
                    continue
                tools = item.get("tools", [])
                if not isinstance(tools, list):
                    tools = []
                waves_list.append(
                    {
                        "wave_index": int(item.get("wave_index", idx) or idx),
                        "tools": [str(t) for t in tools],
                        "mode_used": str(item.get("mode_used", entry.get("mode_used", "seq"))),
                        "elapsed_ms": item.get("elapsed_ms"),
                        "fallback_to_seq": bool(
                            item.get("fallback_to_seq", entry.get("fallback_to_seq", False))
                        ),
                        "parallel_mutations_enabled": bool(
                            item.get(
                                "parallel_mutations_enabled",
                                entry.get("parallel_mutations_enabled", False),
                            )
                        ),
                    }
                )

        if waves_list:
            return waves_list

        # Backward-compatible fallback when only wave count is available.
        if entry.get("waves", 0):
            return [
                {
                    "wave_index": 0,
                    "tools": [str(t) for t in (entry.get("tools", []) or [])],
                    "mode_used": str(entry.get("mode_used", "seq")),
                    "elapsed_ms": None,
                    "fallback_to_seq": bool(entry.get("fallback_to_seq", False)),
                    "parallel_mutations_enabled": bool(
                        entry.get("parallel_mutations_enabled", False)
                    ),
                }
            ]
        return []

    chains: dict[str, dict] = {}
    for inv in invocation_log:
        chain_id = getattr(inv, "chain_id", None)
        if not chain_id:
            continue
        entry = chains.setdefault(
            chain_id,
            {
                "chain_id": chain_id,
                "caller_type": getattr(inv, "caller_type", "chain"),
                "tools": [],
                "elapsed_ms": 0.0,
                "success": True,
            },
        )
        entry["tools"].append(getattr(inv, "tool_name", ""))
        entry["elapsed_ms"] += float(getattr(inv, "elapsed_ms", 0.0) or 0.0)
        entry["success"] = bool(entry["success"] and getattr(inv, "success", False))

    if chain_exec_log:
        for meta in chain_exec_log:
            if not isinstance(meta, dict):
                continue
            cid = str(meta.get("chain_id", "")).strip()
            if not cid:
                continue
            entry = chains.setdefault(
                cid,
                {
                    "chain_id": cid,
                    "caller_type": "chain",
                    "tools": [],
                    "elapsed_ms": 0.0,
                    "success": True,
                },
            )
            for k in (
                "mode_requested",
                "mode_used",
                "fallback_to_seq",
                "parallel_mutations_enabled",
                "waves",
                "steps",
                "wave_timeline",
            ):
                if k in meta:
                    entry[k] = meta[k]

    summaries = list(chains.values())
    for entry in summaries:
        entry["wave_timeline"] = _normalize_wave_timeline(entry)
    summaries.sort(key=lambda c: c["chain_id"])
    return summaries


async def _execute_repl(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    start_time: float,
    initial_role,
) -> ChatResponse:
    """Handle REPL orchestration mode (file exploration, tool access, large context).

    A request that carries ``session_id`` restores and then re-checkpoints that
    session's globals. uvicorn runs several worker processes, so two such
    requests can land on different workers; without cross-process ownership
    both restore the same checkpoint and the later save erases the earlier
    turn. The request therefore holds the session's SQLite lease (D-f) for its
    whole duration and fences its checkpoint write with the lease token.
    """
    session_id = getattr(request, "session_id", None)
    session_store = getattr(state, "session_store", None)
    manager = getattr(session_store, "leases", None) if session_id else None
    if not isinstance(manager, SessionLeaseManager):
        return await _execute_repl_body(
            request, routing, primitives, state, start_time, initial_role, None
        )
    async with HeldSessionLease(
        manager, session_id, label=f"chat:{routing.task_id}"
    ) as held:
        return await _execute_repl_body(
            request, routing, primitives, state, start_time, initial_role, held
        )


def _symbolic_repl_prompt(prompt: str, context: str | None) -> str:
    """Append a compute-in-REPL instruction for symbolic state-tracking tasks."""
    from src.api.routes.chat_routing import _requires_symbolic_repl

    if not _requires_symbolic_repl(prompt, context):
        return prompt
    return (
        prompt
        + "\n\nCompute and verify the exact step-by-step state transitions "
        "programmatically in the Python REPL before calling FINAL(answer); "
        "do not estimate the final state mentally."
    )


def _build_repl_context(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    initial_role,
    session_lease: HeldSessionLease | None,
):
    """Phase 1: build context/bundle/document and initialize the REPL environment."""
    task_id = routing.task_id

    context_bundle = None
    root_prompt = _symbolic_repl_prompt(request.prompt, request.context)
    if getattr(request, "context_bundle", None) is not None:
        from src.repl_environment.context_bundle import ContextBundle

        context_bundle = ContextBundle.from_payload(
            request.context_bundle,
            print_cap_bytes=request.context_print_cap_bytes,
            pull_budget_bytes=request.context_pull_budget_bytes,
            search_enabled=bool(getattr(request, "context_search", False)),
        )
        root_prompt = (
            f"{request.prompt}\n\n{neutralise_control_tokens(context_bundle.render_root_block())}"
        )

    combined_context = root_prompt
    if request.context:
        combined_context += f"\n\nContext:\n{request.context}"

    if routing.skill_context:
        combined_context = (
            f"{neutralise_control_tokens(routing.skill_context)}\n\n{combined_context}"
        )

    from src.tool_policy import tool_context_for

    _tool_context = tool_context_for(routing.task_ir.get("task_type"))

    if routing.document_result and routing.document_result.document_result:
        from src.repl_document import DocumentContext, DocumentREPLEnvironment
        from src.services.document_preprocessor import format_injection_flag_note

        doc_result = routing.document_result.document_result
        doc_context = DocumentContext.from_document_result(doc_result)
        doc_text = (
            format_injection_flag_note(getattr(routing.document_result, "injection_flags", None))
            + doc_result.to_searchable_text()
        )
        combined_context = f"Question: {request.prompt}\n\n{doc_text}"

        repl = DocumentREPLEnvironment(
            context=combined_context,
            document_context=doc_context,
            llm_primitives=primitives,
            tool_registry=state.tool_registry,
            script_registry=state.script_registry,
            role=initial_role,
            progress_logger=state.progress_logger,
            task_id=task_id,
            retriever=state.hybrid_router.retriever if state.hybrid_router else None,
            hybrid_router=state.hybrid_router,
            tool_context=_tool_context,
        )
        log.info(
            "Using DocumentREPLEnvironment: %d sections, %d figures",
            len(doc_context.sections),
            len(doc_context.figures),
            extra=task_extra(task_id=task_id, stage="execute", mode="repl_document"),
        )
    else:
        repl = REPLEnvironment(
            context=combined_context,
            llm_primitives=primitives,
            tool_registry=state.tool_registry,
            script_registry=state.script_registry,
            role=initial_role,
            progress_logger=state.progress_logger,
            task_id=task_id,
            retriever=state.hybrid_router.retriever if state.hybrid_router else None,
            hybrid_router=state.hybrid_router,
            tool_context=_tool_context,
        )

    if session_lease is not None and session_lease.lease is not None:
        repl._lane_lease_validator = session_lease.validator()

    from src.repl_environment.environment import install_monty_lane

    install_monty_lane(repl)

    tool_validation_observer = None
    if os.environ.get("ORCHESTRATOR_TOOL_VALIDATION_OBSERVER", "").strip() == "1":
        try:
            from src.graph import tool_validation_observer as _tvo
            from src.graph import trajectory_artifact

            if trajectory_artifact.enabled():
                tool_validation_observer = _tvo.attach(repl)
        except Exception:
            log.debug("tool validation observer unavailable", exc_info=True)

    episode_usage_baseline = None
    from src.features import features as _episode_features

    if getattr(_episode_features(), "context_arm_ab", False):
        from src.graph import episode_usage, trajectory_artifact

        if trajectory_artifact.enabled():
            episode_usage_baseline = episode_usage.begin(primitives, repl, task_id)

    if context_bundle is not None:
        repl.attach_context_bundle(context_bundle)
        log.info(
            "Context bundle attached: %d sections, %d bytes (%d in the prompt), print cap %d B",
            len(context_bundle.sections),
            context_bundle.total_bytes,
            sum(s.nbytes for s in context_bundle.sections if s.inline),
            context_bundle.print_cap_bytes,
            extra=task_extra(task_id=task_id, stage="execute", mode="repl_context_bundle"),
        )

    return (
        repl,
        root_prompt,
        combined_context,
        context_bundle,
        tool_validation_observer,
        episode_usage_baseline,
    )


def _restore_session_globals(
    request: ChatRequest,
    routing: RoutingResult,
    repl,
    state,
    session_lease: HeldSessionLease | None,
):
    """Phase 2: bind session and restore checkpointed REPL globals if leased."""
    task_id = routing.task_id
    session_id = getattr(request, "session_id", None)
    if session_id:
        try:
            from src.graph import trajectory_artifact

            trajectory_artifact.bind_session(task_id, session_id)
        except Exception:
            pass

    session_store = state.session_store if hasattr(state, "session_store") else None
    session_persistence: dict[str, object] = {
        "session_id": session_id,
        "restore_attempted": bool(session_id and session_store),
        "restore_found_checkpoint": False,
        "restore_success": False,
        "restored_globals": 0,
        "claimed_globals": 0,
        "unavailable_globals": {},
        "skipped_globals": [],
        "restore_error": None,
        "checkpoint_saved": False,
        "checkpoint_id": None,
        "saved_globals": 0,
        "save_error": None,
        "restore_protocol": {},
        "save_protocol_version": None,
        "lease_token": None,
        "lease_error": None,
        "lease_lost": False,
    }
    lease_blocked = False
    if session_lease is not None:
        session_persistence["lease_token"] = session_lease.token
        if session_lease.error:
            lease_blocked = True
            session_persistence["lease_error"] = session_lease.error
            session_persistence["restore_error"] = "session_lease_unavailable"
            session_persistence["save_error"] = "session_lease_unavailable"

    dc1_pre_checkpoint: Checkpoint | None = None
    dc1_pre_exploration_count: int = 0
    if session_id and session_store and not lease_blocked:
        from src.features import features as _episode_features

        try:
            checkpoint = session_store.get_latest_checkpoint(session_id)
            if checkpoint:
                session_persistence["restore_found_checkpoint"] = True
                restore_payload, protocol_diag = normalize_checkpoint_for_repl_restore(
                    checkpoint.to_dict()
                )
                session_persistence["restore_protocol"] = protocol_diag
                reconciliation = repl.restore(restore_payload) or {}
                session_persistence["restore_success"] = True
                if getattr(_episode_features(), "dc1_resume_preamble_telemetry", False):
                    dc1_pre_checkpoint = checkpoint
                    dc1_pre_exploration_count = len(
                        getattr(getattr(repl, "_exploration_log", None), "events", []) or []
                    )
                session_persistence["restored_globals"] = len(
                    reconciliation.get("restored", [])
                )
                session_persistence["claimed_globals"] = reconciliation.get(
                    "claimed", len(restore_payload.get("user_globals", {}))
                )
                session_persistence["unavailable_globals"] = dict(
                    reconciliation.get("unavailable", {})
                )
                session_persistence["skipped_globals"] = list(
                    restore_payload.get("skipped_user_globals", []) or []
                )
                log.info(
                    "Restored %d globals from session %s",
                    session_persistence.get("restored_globals", 0),
                    session_id[:8],
                    extra=task_extra(task_id=task_id, stage="execute", mode="repl_restore"),
                )
        except Exception as e:
            session_persistence["restore_error"] = str(e)
            log.warning(
                "Session globals restore failed for %s: %s",
                session_id[:8],
                e,
                extra=task_extra(task_id=task_id, stage="execute", mode="repl_restore"),
            )

    return (
        session_id,
        session_store,
        session_persistence,
        lease_blocked,
        dc1_pre_checkpoint,
        dc1_pre_exploration_count,
    )


async def _maybe_two_stage(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    start_time: float,
    initial_role,
    context_bundle,
) -> ChatResponse | None:
    """Phase 3: short-circuit via two-stage summarization when eligible."""
    if not (
        context_bundle is None
        and request.real_mode
        and _should_use_two_stage(prompt=request.prompt, context=request.context)
    ):
        return None
    task_id = routing.task_id
    try:
        answer, two_stage_stats = await _run_two_stage_summarization(
            prompt=request.prompt,
            context=request.context or "",
            primitives=primitives,
            state=state,
            task_id=task_id,
        )

        elapsed = time.perf_counter() - start_time
        state.increment_request(mock_mode=False, turns=2)
        actual_role_history = [
            str(role_name)
            for role_name in two_stage_stats.get("role_history", [])
            if role_name
        ]
        producer_role = str(
            two_stage_stats.get("producer_role")
            or (
                actual_role_history[-1]
                if actual_role_history
                else TWO_STAGE_CONFIG["stage1_role"]
            )
        )
        reported_role_history = []
        for role_name in [str(initial_role), *actual_role_history]:
            if not reported_role_history or reported_role_history[-1] != role_name:
                reported_role_history.append(role_name)

        if state.progress_logger:
            cache_info = "cache hit" if two_stage_stats.get("cache_hit") else "cache miss"
            state.progress_logger.log_task_completed(
                task_id=task_id,
                success=True,
                details=f"Two-stage summarization ({cache_info}), {elapsed:.3f}s",
                completion_meta={
                    "producer_role": producer_role,
                    "delegation_lineage": reported_role_history,
                    "final_answer_role": producer_role,
                    **llm_completion_meta(primitives),
                },
            )
            score_completed_task(
                state,
                task_id,
                force_role=request.force_role,
                real_mode=request.real_mode,
            )

        cache_stats = primitives.get_cache_stats() if primitives._backends else None

        return ChatResponse(
            answer=answer,
            turns=2,
            tokens_used=primitives.total_tokens_generated,
            elapsed_seconds=elapsed,
            mock_mode=False,
            real_mode=True,
            cache_stats=cache_stats,
            routed_to=str(initial_role),
            role_history=reported_role_history,
            routing_strategy=routing.routing_strategy,
            mode="repl",
            tokens_generated=primitives.total_tokens_generated,
            formalization_applied=routing.formalization_applied,
            tools_used=0,
            prompt_eval_ms=primitives.total_prompt_eval_ms,
            generation_ms=primitives.total_generation_ms,
            predicted_tps=primitives._last_predicted_tps,
            http_overhead_ms=primitives.total_http_overhead_ms,
            skills_retrieved=len(routing.skill_ids) if routing.skill_ids else None,
            **wave_ai_telemetry(routing),
            skill_ids=routing.skill_ids,
        )
    except Exception as e:
        logging.warning(f"Two-stage summarization failed: {type(e).__name__}: {e}")
        return None


async def _run_graph_with_schema_validation(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    repl,
    initial_role,
    root_prompt: str,
    combined_context: str,
    max_turns: int,
    session_id: str | None,
    session_lease: HeldSessionLease | None,
    lease_blocked: bool,
    episode_usage_baseline,
    tool_validation_observer,
):
    """Phase 4: run the orchestration graph with optional FINAL() schema validation/repair."""
    task_id = routing.task_id
    graph_config = GraphConfig(max_turns=max_turns)
    try:
        graph_config = GraphConfig.from_config()
        graph_config.max_turns = max_turns
    except Exception:
        pass

    if is_strict_solo_forced(request):
        graph_config.max_escalations = 0

    from src.features import features as _get_features
    from src.graph.helpers import (
        _format_validation_failure_message,
        _render_schema_preamble,
        _validate_final_answer,
        answer_force_at as _answer_force_at,
        select_provisional_answer,
    )

    _schema = request.output_schema if _get_features().final_schema_validation else None
    if _schema:
        _schema_preamble = _render_schema_preamble(_schema)
        combined_context = f"{_schema_preamble}\n\n{combined_context}"
        root_prompt = f"{root_prompt}\n\n{_schema_preamble}"

    _cache_affinity_bonus = 0.0
    if getattr(_get_features(), "cache_affinity_session_stickiness", False):
        _router = getattr(state, "hybrid_router", None)
        _meta = getattr(_router, "last_decision_meta", None) if _router is not None else None
        if isinstance(_meta, dict):
            _cache_affinity_bonus = float(_meta.get("cache_affinity_bonus", 0.0) or 0.0)

    task_state = TaskState(
        task_id=task_id,
        prompt=root_prompt,
        context=combined_context,
        task_ir=routing.task_ir,
        task_type=str(routing.task_ir.get("task_type", "chat")),
        current_role=initial_role,
        role_history=[str(initial_role)],
        max_turns=max_turns,
        tool_required=routing.tool_required,
        tool_hint=routing.tool_hint,
        difficulty_band=routing.difficulty_band,
        cache_affinity_bonus=_cache_affinity_bonus,
    )
    task_state.answer_force_at_s = _answer_force_at(primitives)

    task_deps = TaskDeps(
        primitives=primitives,
        repl=repl,
        failure_graph=state.failure_graph if hasattr(state, "failure_graph") else None,
        hypothesis_graph=state.hypothesis_graph if hasattr(state, "hypothesis_graph") else None,
        config=graph_config,
        progress_logger=state.progress_logger,
        session_store=state.session_store if hasattr(state, "session_store") else None,
        session_id=session_id if (session_lease is not None and not lease_blocked) else None,
        session_fencing_token=(
            session_lease.token if (session_lease is not None and not lease_blocked) else None
        ),
    )

    _max_validation_attempts = 2 if _schema else 1
    graph_result = None
    _schema_valid: bool | None = None
    _schema_invalid_reason: str | None = None
    _provisional_telemetry: dict | None = None
    _turns_all_attempts = 0
    _attempt = 0

    for _attempt in range(_max_validation_attempts):
        from src.backends.repl_thinking_budget import request_budget_scope

        with request_budget_scope(request, routing):
            graph_result = await run_task(task_state, task_deps, start_role=initial_role)
        _turns_all_attempts += int(getattr(graph_result, "turns", 0) or 0)
        if getattr(_get_features(), "provisional_answer", False) is True:
            _prov_candidates = list(getattr(task_state, "provisional_answers", None) or [])
            if not _prov_candidates:
                _repl_prov = getattr(repl, "_provisional_answers", None)
                if isinstance(_repl_prov, list):
                    _prov_candidates = list(_repl_prov)
                    task_state.provisional_answers = _prov_candidates
            _ans_str = str(getattr(graph_result, "answer", "") or "")
            _hit_max_turns = not _ans_str or (
                not getattr(graph_result, "success", False)
                and _ans_str.startswith("[Max turns")
            )
            if _hit_max_turns:
                _prov_sel = select_provisional_answer(
                    _prov_candidates,
                    output_schema=request.output_schema,
                )
                _provisional_telemetry = {
                    "provisional_count": _prov_sel["provisional_count"],
                    "provisional_rescued": _prov_sel["provisional_rescued"],
                    "provisional_rejected_count": _prov_sel["provisional_rejected_count"],
                }
                task_state.artifacts["_provisional_telemetry"] = dict(_provisional_telemetry)
                if _prov_sel["provisional_rescued"] and _prov_sel["answer"] is not None:
                    log.info(
                        "Provisional max-turns rescue: selected valid answer "
                        "(count=%d, rejected=%d)",
                        _prov_sel["provisional_count"],
                        _prov_sel["provisional_rejected_count"],
                    )
                    graph_result.answer = _prov_sel["answer"]
                    graph_result.success = True
                elif _ans_str.startswith("[Max turns"):
                    break
            else:
                _provisional_telemetry = {
                    "provisional_count": len(_prov_candidates),
                    "provisional_rescued": False,
                    "provisional_rejected_count": 0,
                }
                task_state.artifacts["_provisional_telemetry"] = dict(_provisional_telemetry)
        if not _schema or not graph_result.answer:
            break
        _ok, _err, _ = _validate_final_answer(graph_result.answer, _schema)
        if not _ok:
            _producing_role = (
                str(graph_result.role_history[-1])
                if graph_result.role_history
                else str(initial_role)
            )
            _repair = parse_with_repair(
                graph_result.answer,
                schema=_schema,
                complete=primitives_completer(primitives, _producing_role),
                site="repl_final",
                require_evidence=True,
            )
            if _repair.status in ("parsed", "repaired"):
                graph_result.answer = json.dumps(_repair.value)
                _ok, _err = True, None
            else:
                _err = _repair.reason or _err
        if _ok:
            _schema_valid = True
            break
        _schema_valid = False
        _schema_invalid_reason = _err or "(unknown)"
        if _attempt + 1 < _max_validation_attempts:
            _failure_msg = _format_validation_failure_message(
                _schema, _schema_invalid_reason, graph_result.answer
            )
            task_state.context = f"{combined_context}\n\n{_failure_msg}"
            task_state.prompt = f"{root_prompt}\n\n{_failure_msg}"
            task_state.turns = 0
            task_state.current_role = initial_role
            task_state.role_history = [str(initial_role)]

    if getattr(_get_features(), "context_arm_ab", False):
        from src.graph import episode_usage, trajectory_artifact

        if trajectory_artifact.enabled():
            trajectory_artifact.note_episode_usage(
                task_state,
                episode_usage.finish(episode_usage_baseline, primitives, repl, task_id),
                graph_attempts=_attempt + 1,
            )

    if os.environ.get("ORCHESTRATOR_TOOL_VALIDATION_OBSERVER", "").strip() == "1":
        try:
            from src.graph import trajectory_artifact

            trajectory_artifact.note_tool_validation(
                task_state,
                tool_validation_observer.snapshot() if tool_validation_observer is not None else None,
            )
        except Exception:
            log.debug("tool validation observer finalization failed", exc_info=True)

    turns = max(int(graph_result.turns or 0), _turns_all_attempts)
    return (
        task_state,
        graph_result,
        turns,
        _schema,
        _schema_valid,
        _schema_invalid_reason,
        _provisional_telemetry,
    )


def _save_session_checkpoint(
    *,
    session_id: str | None,
    session_store,
    session_lease: HeldSessionLease | None,
    lease_blocked: bool,
    repl,
    turns: int,
    task_id: str,
    session_persistence: dict[str, object],
    dc1_pre_checkpoint: Checkpoint | None,
    dc1_pre_exploration_count: int,
) -> None:
    """Persist D-c1 post-resume attribution and session checkpoint when eligible."""
    from src.features import features as _get_features

    if (
        dc1_pre_checkpoint is not None
        and session_id
        and getattr(_get_features(), "dc1_resume_preamble_telemetry", False)
    ):
        try:
            from src.session.dc1_resume_telemetry import (
                build_prose_preamble_for_checkpoint,
                record_post_resume_attribution,
                split_post_resume_code_log,
            )

            current_code_log = repl.get_code_log() if hasattr(repl, "get_code_log") else []
            post_code_log = split_post_resume_code_log(
                dc1_pre_checkpoint.code_log, current_code_log
            )
            all_events = list(
                getattr(getattr(repl, "_exploration_log", None), "events", []) or []
            )
            post_events = all_events[dc1_pre_exploration_count:]
            prose_preamble = build_prose_preamble_for_checkpoint(
                session_store, session_id, dc1_pre_checkpoint
            )
            record_post_resume_attribution(
                session_id=session_id,
                prose_preamble=prose_preamble,
                pre_code_log=dc1_pre_checkpoint.code_log,
                post_code_log=post_code_log,
                pre_code_log_metrics=dc1_pre_checkpoint.code_log_metrics,
                post_exploration_events=post_events,
                checkpoint_id=dc1_pre_checkpoint.id,
                task_id=task_id,
            )
        except Exception:
            log.debug("D-c1 post-resume attribution telemetry failed", exc_info=True)

    if (
        session_id
        and session_store
        and not lease_blocked
        and getattr(repl, "timed_out", False) is not True
    ):
        try:
            session = session_store.get_session(session_id)
            if session:
                repl_checkpoint = repl.checkpoint()
                raw_handle_store = repl_checkpoint.get("handle_store")
                handle_store = (
                    {str(k): str(v) for k, v in raw_handle_store.items()}
                    if isinstance(raw_handle_store, dict)
                    else None
                )
                checkpoint = Checkpoint(
                    id=str(uuid.uuid4()),
                    session_id=session_id,
                    created_at=datetime.now(timezone.utc),
                    context_hash="sha256:chat_pipeline",
                    artifacts=repl_checkpoint.get("artifacts", {}),
                    execution_count=repl_checkpoint.get("execution_count", 0),
                    exploration_calls=repl_checkpoint.get("exploration_calls", 0),
                    message_count=turns,
                    trigger="chat_request",
                    user_globals=repl_checkpoint.get("user_globals", {}),
                    pickled_globals=repl_checkpoint.get("pickled_globals", {}),
                    variable_lineage=repl_checkpoint.get("variable_lineage", {}),
                    skipped_user_globals=repl_checkpoint.get("skipped_user_globals", []),
                    code_log=list(repl_checkpoint.get("code_log", []) or []),
                    code_log_metrics=dict(repl_checkpoint.get("code_log_metrics", {}) or {}),
                    handle_store=handle_store,
                    protocol_version=1,
                )
                if session_lease is not None:
                    session_store.save_checkpoint(
                        checkpoint, fencing_token=session_lease.token
                    )
                else:
                    session_store.save_checkpoint(checkpoint)
                session_persistence["checkpoint_saved"] = True
                session_persistence["checkpoint_id"] = checkpoint.id
                session_persistence["saved_globals"] = len(checkpoint.user_globals)
                session_persistence["save_protocol_version"] = checkpoint.protocol_version
            else:
                session_persistence["save_error"] = "session_not_found"
        except Exception as e:
            session_persistence["save_error"] = str(e)
            if session_lease is not None:
                session_persistence["lease_lost"] = session_lease.lost
            log.warning(
                "Session checkpoint save failed for %s: %s",
                session_id[:8],
                e,
                extra=task_extra(task_id=task_id, stage="execute", mode="repl_checkpoint"),
            )
    elif session_id and session_store and getattr(repl, "timed_out", False) is True:
        session_persistence["save_error"] = "repl_timed_out"


def _assemble_repl_response(
    *,
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    repl,
    start_time: float,
    initial_role,
    max_turns: int,
    task_state: TaskState,
    graph_result,
    turns: int,
    schema,
    schema_valid: bool | None,
    schema_invalid_reason: str | None,
    provisional_telemetry: dict | None,
    context_bundle,
    session_id: str | None,
    session_store,
    session_lease: HeldSessionLease | None,
    lease_blocked: bool,
    session_persistence: dict[str, object],
    dc1_pre_checkpoint: Checkpoint | None,
    dc1_pre_exploration_count: int,
) -> ChatResponse:
    """Phase 5: rescue empty answers, log telemetry, save checkpoint, and build ChatResponse."""
    task_id = routing.task_id
    answer = graph_result.answer
    role_history = graph_result.role_history or [str(initial_role)]
    current_role = role_history[-1] if role_history else str(initial_role)
    delegation_events = graph_result.delegation_events

    if not answer:
        last_output = task_state.last_output
        if last_output:
            from src.graph.helpers import _rescue_from_last_output

            rescued = _rescue_from_last_output(last_output)
            if rescued:
                log.info("Post-graph rescue: %r", rescued[:100])
                answer = rescued

    if not answer:
        last_output = task_state.last_output
        tool_outputs = repl.artifacts.get("_tool_outputs", [])
        cleaned_output = _strip_tool_outputs(last_output, tool_outputs) if last_output else ""

        from src.features import features as _get_features

        if getattr(_get_features(), "empty_output_vacuity_guard", False) and repl.artifacts.get(
            "_empty_final_refused"
        ):
            answer = "[FINAL() was called with an empty answer and was refused; no answer was produced]"
        elif cleaned_output and len(cleaned_output) > 20:
            answer = f"[Max turns ({max_turns}) reached without FINAL()]\n\n{cleaned_output}"
        elif last_output:
            answer = (
                f"[Max turns ({max_turns}) reached without FINAL()]\n\nLast output:\n{last_output}"
            )
        else:
            answer = f"[Max turns ({max_turns}) reached without FINAL()]"

    elapsed = time.perf_counter() - start_time
    state.increment_request(mock_mode=False, turns=turns)

    cache_stats = None
    if request.real_mode and primitives._backends:
        cache_stats = primitives.get_cache_stats()

    success = not (answer or "").lstrip().startswith(("[ERROR", "[Max turns", "[FAILED"))
    repl.log_exploration_completed(success=success, result=answer)

    from src.repl_environment.recall_telemetry import (
        maybe_flush_recall_attribution,
        recall_telemetry_enabled,
    )

    if recall_telemetry_enabled():
        try:
            maybe_flush_recall_attribution(
                repl=repl,
                answer_text=answer,
                routed_role=str(current_role),
                role_history=[str(r) for r in role_history],
                role=str(current_role),
                task_id=task_id,
                turn=turns,
            )
        except Exception:
            log.debug("recall answer attribution flush failed", exc_info=True)

    if state.progress_logger:
        role_info = f", roles: {' -> '.join(role_history)}" if len(role_history) > 1 else ""
        state.progress_logger.log_task_completed(
            task_id=task_id,
            success=success,
            details=f"Real inference: {turns} turns, {elapsed:.3f}s{role_info}",
            completion_meta={
                "producer_role": current_role,
                "delegation_lineage": role_history,
                "final_answer_role": current_role,
                "workspace_version": (task_state.workspace_state or {}).get("version", 0),
                "workspace_decisions": len((task_state.workspace_state or {}).get("decisions", [])),
                **llm_completion_meta(primitives),
                **_repl_work_meta(repl, answer),
                **failure_disposition_meta(
                    answer=answer,
                    tokens_generated=primitives.total_tokens_generated,
                ),
                **(provisional_telemetry if provisional_telemetry is not None else {}),
            },
        )
        score_completed_task(
            state,
            task_id,
            force_role=request.force_role,
            real_mode=request.real_mode,
        )

    invocation_log = list(getattr(repl, "_invoked_tools", None) or [])
    tool_outputs = repl.artifacts.get("_tool_outputs", [])
    tools_success = _tools_success(
        answer,
        tool_outputs,
        repl._tool_invocations,
        invocation_log=invocation_log,
    )
    delegation_success = (
        any(e.get("success") for e in delegation_events) if delegation_events else None
    )
    delegation_diag = _build_delegation_diagnostics(
        role_history,
        delegation_events,
        answer=answer,
    )

    tools_called = [inv.tool_name for inv in invocation_log]
    tool_timings = [
        {"tool_name": inv.tool_name, "elapsed_ms": inv.elapsed_ms, "success": inv.success}
        for inv in invocation_log
    ]
    chain_exec_log = []
    if hasattr(repl, "get_chain_execution_log"):
        try:
            chain_exec_log = repl.get_chain_execution_log()
        except Exception:
            chain_exec_log = []
    tool_chains = _build_tool_chain_summary(invocation_log, chain_exec_log=chain_exec_log)
    tools_used = max(repl._tool_invocations, len(tools_called), len(tool_timings))

    parallel_tools = False
    if len(tools_called) >= 2:
        read_only = set()
        if hasattr(repl, "_get_read_only_tools"):
            try:
                read_only = repl._get_read_only_tools()
            except Exception:
                read_only = set()
        if not read_only and repl.tool_registry and hasattr(repl.tool_registry, "get_read_only_tools"):
            try:
                read_only = set(repl.tool_registry.get_read_only_tools())
            except Exception:
                read_only = set()
        parallel_tools = all(t in read_only for t in tools_called) and len(tools_called) >= 2

    _save_session_checkpoint(
        session_id=session_id,
        session_store=session_store,
        session_lease=session_lease,
        lease_blocked=lease_blocked,
        repl=repl,
        turns=turns,
        task_id=task_id,
        session_persistence=session_persistence,
        dc1_pre_checkpoint=dc1_pre_checkpoint,
        dc1_pre_exploration_count=dc1_pre_exploration_count,
    )

    web_research_results = []
    for inv in invocation_log:
        if inv.tool_name == "web_research" and inv.success and isinstance(getattr(inv, "result", None), dict):
            wr = inv.result
            web_research_results.append({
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
            })

    scratchpad_insights = [
        {"turn": e.turn, "category": e.category, "insight": e.insight, "confidence": e.confidence}
        for e in task_state.scratchpad_entries
        if hasattr(e, "category")
    ]

    _schema_error_code = 422 if (schema and schema_valid is False) else None
    context_pulls = None
    if context_bundle is not None:
        context_pulls = context_bundle.accounting()
        _pt = context_pulls["totals"]
        log.info(
            "Context bundle pulls: %d calls, %d/%d bytes pulled/offered (%d unique), "
            "%d printed -> %d shown, %d capped turns, %d refused",
            _pt["pull_calls"],
            _pt["bytes_pulled"],
            context_pulls["offered"]["bytes"],
            _pt["unique_bytes"],
            _pt["printed_bytes"],
            _pt["shown_bytes"],
            _pt["turns_capped"],
            _pt["refused"],
            extra=task_extra(task_id=task_id, stage="execute", mode="repl_context_bundle"),
        )
    _schema_error_detail = (
        f"FINAL() value failed output_schema validation after retry and repair: "
        f"{schema_invalid_reason}"
        if _schema_error_code
        else None
    )

    return ChatResponse(
        answer=answer,
        turns=turns,
        tokens_used=primitives.total_tokens_generated,
        elapsed_seconds=elapsed,
        mock_mode=False,
        real_mode=request.real_mode,
        cache_stats=cache_stats,
        routed_to=str(current_role),
        role_history=[str(r) for r in role_history],
        routing_strategy=routing.routing_strategy,
        mode="repl",
        tokens_generated=primitives.total_tokens_generated,
        formalization_applied=routing.formalization_applied,
        error_code=_schema_error_code,
        error_detail=_schema_error_detail,
        tools_used=tools_used,
        tools_called=tools_called,
        tool_timings=tool_timings,
        tool_chains=tool_chains,
        delegation_events=delegation_events,
        delegation_diagnostics=delegation_diag,
        tools_success=tools_success,
        delegation_success=delegation_success,
        prompt_eval_ms=primitives.total_prompt_eval_ms,
        generation_ms=primitives.total_generation_ms,
        predicted_tps=primitives._last_predicted_tps,
        http_overhead_ms=primitives.total_http_overhead_ms,
        think_harder_attempted=task_state.think_harder_attempted,
        think_harder_succeeded=task_state.think_harder_succeeded,
        think_harder_expected_roi=float(task_state.artifacts.get("think_harder_expected_roi", 0.0)),
        grammar_enforced=task_state.grammar_enforced,
        turn1_grammar_shape=task_state.turn1_grammar_shape,
        turn1_grammar_format=getattr(task_state, "turn1_grammar_format", ""),
        turn1_output_probe=task_state.turn1_output_probe,
        parallel_tools_used=parallel_tools,
        cache_affinity_bonus=task_state.cache_affinity_bonus,
        skills_retrieved=len(routing.skill_ids) if routing.skill_ids else None,
        **wave_ai_telemetry(routing, task_state),
        skill_ids=routing.skill_ids,
        session_persistence=session_persistence,
        compaction_triggered=task_state.compaction_count > 0,
        compaction_tokens_saved=task_state.compaction_tokens_saved,
        compression_metrics=task_state.compression_metrics,
        web_research_results=web_research_results,
        scratchpad_insights=scratchpad_insights,
        provisional_telemetry=provisional_telemetry,
        **finish_reason_fields(primitives),
        context_pulls=context_pulls,
    )


@closes_lanes
async def _execute_repl_body(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    start_time: float,
    initial_role,
    session_lease: HeldSessionLease | None,
) -> ChatResponse:
    """Body of :func:`_execute_repl`; ``session_lease`` is None when unleased."""
    (
        repl,
        root_prompt,
        combined_context,
        context_bundle,
        tool_validation_observer,
        episode_usage_baseline,
    ) = _build_repl_context(request, routing, primitives, state, initial_role, session_lease)

    (
        session_id,
        session_store,
        session_persistence,
        lease_blocked,
        dc1_pre_checkpoint,
        dc1_pre_exploration_count,
    ) = _restore_session_globals(request, routing, repl, state, session_lease)

    if get_strict_solo_role() is None and not is_strict_solo_forced(request):
        two_stage_resp = await _maybe_two_stage(
            request, routing, primitives, state, start_time, initial_role, context_bundle
        )
        if two_stage_resp is not None:
            return two_stage_resp

    context_chars = len(combined_context)
    use_long_context_exploration = (
        LONG_CONTEXT_CONFIG["enabled"]
        and request.real_mode
        and context_chars > LONG_CONTEXT_CONFIG["threshold_chars"]
    )
    if use_long_context_exploration:
        logging.info(
            f"Long context detected ({context_chars:,} chars). Using REPL exploration strategy."
        )

    max_turns = (
        LONG_CONTEXT_CONFIG["max_turns"] if use_long_context_exploration else request.max_turns
    )
    if getattr(request, "task_root", None):
        max_turns = request.max_turns

    (
        task_state,
        graph_result,
        turns,
        schema,
        schema_valid,
        schema_invalid_reason,
        provisional_telemetry,
    ) = await _run_graph_with_schema_validation(
        request=request,
        routing=routing,
        primitives=primitives,
        state=state,
        repl=repl,
        initial_role=initial_role,
        root_prompt=root_prompt,
        combined_context=combined_context,
        max_turns=max_turns,
        session_id=session_id,
        session_lease=session_lease,
        lease_blocked=lease_blocked,
        episode_usage_baseline=episode_usage_baseline,
        tool_validation_observer=tool_validation_observer,
    )

    return _assemble_repl_response(
        request=request,
        routing=routing,
        primitives=primitives,
        state=state,
        repl=repl,
        start_time=start_time,
        initial_role=initial_role,
        max_turns=max_turns,
        task_state=task_state,
        graph_result=graph_result,
        turns=turns,
        schema=schema,
        schema_valid=schema_valid,
        schema_invalid_reason=schema_invalid_reason,
        provisional_telemetry=provisional_telemetry,
        context_bundle=context_bundle,
        session_id=session_id,
        session_store=session_store,
        session_lease=session_lease,
        lease_blocked=lease_blocked,
        session_persistence=session_persistence,
        dc1_pre_checkpoint=dc1_pre_checkpoint,
        dc1_pre_exploration_count=dc1_pre_exploration_count,
    )
