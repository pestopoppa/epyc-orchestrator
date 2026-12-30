"""Orchestration graph nodes — typed escalation flow.

Each node class maps to one or more orchestration roles. The ``run()``
return-type Union encodes which transitions are valid, enforced at type
check time.  Shared helpers live in ``src.graph.helpers``.

Bug fixes included in this migration:
- ``state.escalation_count`` is incremented on every escalation.
- ``deps.failure_graph.record_failure()`` is called on every error.
- ``deps.hypothesis_graph.add_evidence()`` is called on task outcomes.
- Hardcoded ``EscalationPolicy()`` fallbacks are eliminated.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Union

from pydantic_graph import BaseNode, End

from src.env_parsing import env_int
from src.solo_isolation import get_strict_solo_role
from src.features import features as _get_features
from src.roles import Role

from src.graph.state import (
    TaskDeps,
    TaskResult,
    TaskState,
)
from src.graph.decision_gates import (
    _admit_early_abort_escalation,
    _check_coder_escalation_patch_pre_gate,
)
from src.graph.langgraph.state import (
    APPEND_FIELDS,
    lg_to_task_state,
    task_state_to_lg,
)

# Import all helpers from the extracted module
from src.graph.decision_gates import TurnAction, decide_after_turn
from src.graph.helpers import (  # noqa: F401 — re-exported for backward compat
    Ctx,
    MAX_CONSECUTIVE_NUDGES,
    _add_evidence,
    _check_approval_gate,
    _check_budget_exceeded,
    _classify_error,
    _build_think_harder_config,
    _detect_role_cycle,
    _execute_turn,
    _extract_final_from_raw,
    _extract_prose_answer,
    _is_comment_only,
    _is_infra_failure,
    _log_escalation,
    _make_end_result,
    _maybe_compact_context,
    _record_failure,
    _record_mitigation,
    _repeated_nudge_failure,
    _rescue_from_last_output,
    _resolve_answer,
    _should_escalate,
    _should_retry,
    _should_skip_last_output_rescue_at_max_turns,
    _should_think_harder,
    _timeout_skip,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LangGraph Phase 3: per-node dispatch helper
# ---------------------------------------------------------------------------

# Node name → (LG node function, pydantic_graph return type mapping)
# Lazy-imported to avoid circular imports at module level.
_LG_NODE_MAP: dict | None = None


def _get_lg_node_map():
    """Lazy-load LangGraph node functions to avoid circular imports."""
    global _LG_NODE_MAP
    if _LG_NODE_MAP is None:
        from src.graph.langgraph.nodes import (
            frontdoor_node,
            worker_node,
            coder_node,
            coder_escalation_node,
            ingest_node,
            architect_node,
        )
        _LG_NODE_MAP = {
            "frontdoor": frontdoor_node,
            "worker": worker_node,
            "coder": coder_node,
            "coder_escalation": coder_escalation_node,
            "ingest": ingest_node,
            "architect": architect_node,
        }
    return _LG_NODE_MAP


# Maps next_node string → pydantic_graph node class (populated after class defs)
_NEXT_NODE_TO_PG: dict[str, type] = {}


async def _run_via_langgraph(ctx, node_name: str):
    """Dispatch a single node execution to the LangGraph backend.

    Converts pydantic_graph ctx to LangGraph state, calls the LG node function,
    then maps the result back to a pydantic_graph return value (node instance or End).

    This allows per-node migration: the pydantic_graph outer loop remains in control
    while individual node logic can be swapped to LangGraph functions.
    """
    lg_func = _get_lg_node_map()[node_name]

    # Convert TaskState → LangGraph state dict
    lg_state = task_state_to_lg(ctx.state)

    # Save originals for append-reducer fields before LG call.
    # LG nodes return deltas (trimmed by state_update_delta), so we must
    # prepend the originals after lg_to_task_state overwrites them.
    _append_originals = {
        field: list(getattr(ctx.state, field, []))
        for field in APPEND_FIELDS
    }

    # Build RunnableConfig with deps in configurable
    config = {
        "configurable": {
            "deps": ctx.deps,
            "think_harder_min_expected_roi": getattr(ctx.state, "think_harder_min_expected_roi", 1.2),
            "think_harder_min_samples": getattr(ctx.state, "think_harder_min_samples", 3),
            "think_harder_cooldown_turns": getattr(ctx.state, "think_harder_cooldown_turns", 5),
            "think_harder_ema_alpha": getattr(ctx.state, "think_harder_ema_alpha", 0.3),
            "think_harder_min_marginal_utility": getattr(ctx.state, "think_harder_min_marginal_utility", 0.05),
        }
    }

    # Call LangGraph node function
    result = await lg_func(lg_state, config)

    # Apply state updates back to the pydantic_graph TaskState
    lg_to_task_state(result, ctx.state)

    # Restore append-reducer fields: prepend originals to the deltas
    # that lg_to_task_state set via setattr
    for field, original in _append_originals.items():
        delta = getattr(ctx.state, field, [])
        setattr(ctx.state, field, original + delta)

    # Map next_node → pydantic_graph return type
    next_node = result.get("next_node", "__end__")
    if next_node == "__end__":
        # Extract result from LG state
        lg_result = result.get("_result", {})
        return End(
            TaskResult(
                answer=lg_result.get("answer", ""),
                success=lg_result.get("success", False),
                role_history=lg_result.get("role_history", list(ctx.state.role_history)),
                turns=lg_result.get("turns", ctx.state.turns),
                delegation_events=lg_result.get("delegation_events", list(ctx.state.delegation_events)),
            )
        )

    # Return the appropriate pydantic_graph node instance
    pg_cls = _NEXT_NODE_TO_PG.get(next_node)
    if pg_cls is None:
        raise ValueError(f"Unknown next_node from LangGraph: {next_node!r}")
    return pg_cls()


def _record_escalation_role(state: TaskState, role: Role) -> None:
    """Record a role transition."""
    state.record_role(role)


def _next_escalation_role(state: TaskState, target: Role) -> Role:
    if target == Role.CODER_ESCALATION and (
        state.current_role == target or target in state.role_history
    ):
        return Role.ARCHITECT_GENERAL
    return target


def _handle_model_escalation(
    ctx: Ctx, artifacts: dict[str, Any], fallback: Role, *, log_escalation
) -> Role | None:
    if not artifacts.pop("_escalation_requested", False):
        return None

    state = ctx.state
    requested = artifacts.pop("_escalation_target", None)
    reason = artifacts.pop("_escalation_reason", "Model requested")
    already_logged = bool(artifacts.pop("_escalation_handoff_logged", False))
    repl_artifacts = getattr(ctx.deps.repl, "artifacts", None)
    for key in (
        "_escalation_requested",
        "_escalation_target",
        "_escalation_reason",
        "_escalation_handoff_logged",
    ):
        state.artifacts.pop(key, None)
        if isinstance(repl_artifacts, dict):
            repl_artifacts.pop(key, None)

    target = Role.from_string(requested) if isinstance(requested, str) else None
    if target not in (Role.CODER_ESCALATION, Role.ARCHITECT_GENERAL):
        target = fallback
    target = _next_escalation_role(state, target)
    if (
        get_strict_solo_role() is not None
        or target == state.current_role
        or state.escalation_count >= ctx.deps.config.max_escalations
        or artifacts.get("_context_budget_exhausted")
        or _is_infra_failure(artifacts)
    ):
        return None

    state.artifacts.update(artifacts)
    state.escalation_count += 1
    state.consecutive_failures = 0
    from_role = str(state.current_role)
    _record_escalation_role(state, target)
    if not already_logged:
        from src.orchestration.ask_telemetry import ask_telemetry_enabled, emit_escalate_handoff

        if ask_telemetry_enabled():
            emit_escalate_handoff(
                progress_logger=getattr(ctx.deps, "progress_logger", None),
                task_id=state.task_id,
                from_role=from_role,
                target_role=str(target),
                reason=str(reason),
                source="graph_handoff",
                primitives=getattr(ctx.deps, "primitives", None),
            )
    log_escalation(ctx, from_role, str(target), f"Model-initiated: {reason}")
    return target


# ── Node classes (unified via decision_gates.decide_after_turn — A2-10) ─


def _pg_hooks(*, use_escalation_role_helper: bool = False) -> dict[str, Any]:
    hooks: dict[str, Any] = {
        "_resolve_answer": _resolve_answer,
        "_classify_error": _classify_error,
        "_record_failure": _record_failure,
        "_record_mitigation": _record_mitigation,
        "_log_escalation": _log_escalation,
        "_admit_early_abort_escalation": _admit_early_abort_escalation,
        "_should_think_harder": _should_think_harder,
        "_build_think_harder_config": _build_think_harder_config,
        "_should_escalate": _should_escalate,
        "_should_retry": _should_retry,
        "_add_evidence": _add_evidence,
        "_repeated_nudge_failure": _repeated_nudge_failure,
        "MAX_CONSECUTIVE_NUDGES": MAX_CONSECUTIVE_NUDGES,
    }
    if use_escalation_role_helper:
        hooks["_record_escalation_role"] = _record_escalation_role
    return hooks


def _end_at_turn_limit(ctx: Ctx, label: str, reason: str) -> End[TaskResult]:
    state = ctx.state
    if not _should_skip_last_output_rescue_at_max_turns(state):
        rescued = _rescue_from_last_output(state.last_output)
        if rescued:
            log.info("Max-turns rescue (%s): %r", label, rescued[:100])
            return _make_end_result(ctx, rescued, True)
    return _make_end_result(ctx, reason, False)


def _check_pg_pre_turn_limits(ctx: Ctx, label: str) -> End[TaskResult] | None:
    state = ctx.state
    if state.turns >= state.max_turns:
        return _end_at_turn_limit(ctx, label, f"[Max turns ({state.max_turns}) reached]")

    budget_reason = _check_budget_exceeded(ctx)
    if budget_reason:
        rescued = _rescue_from_last_output(state.last_output)
        if rescued:
            log.info("Budget rescue (%s): %s — %r", label, budget_reason, rescued[:100])
            return _make_end_result(ctx, rescued, True)
        return _make_end_result(ctx, f"[{budget_reason}]", False)
    return None


def _apply_pg_transition(
    ctx: Ctx,
    output: str,
    error: str | None,
    is_final: bool,
    artifacts: dict[str, Any],
    *,
    self_cls: type,
    escalate_to: Role | None,
    escalate_cls: type | None,
    allow_nudge_escalation: bool = False,
    record_mitigation: bool = False,
    terminal: bool = False,
    use_escalation_role_helper: bool = False,
):
    if escalate_to is not None:
        requested = _handle_model_escalation(
            ctx, artifacts, escalate_to, log_escalation=_log_escalation
        )
        if requested is not None:
            return select_start_node(requested)
        target = _next_escalation_role(ctx.state, escalate_to)
        if target != escalate_to:
            escalate_to, escalate_cls = target, ArchitectNode

    decision = decide_after_turn(
        ctx,
        output,
        error,
        is_final,
        artifacts,
        escalate_to=escalate_to,
        allow_nudge_escalation=allow_nudge_escalation,
        record_mitigation=record_mitigation,
        terminal=terminal,
        hooks=_pg_hooks(use_escalation_role_helper=use_escalation_role_helper),
    )
    if decision.action == TurnAction.END_OK:
        return _make_end_result(ctx, decision.answer, True)
    if decision.action == TurnAction.END_FAIL:
        return _make_end_result(ctx, decision.answer, False)
    if decision.action == TurnAction.ESCALATE and escalate_cls is not None:
        return escalate_cls()
    return self_cls()


@dataclass
class FrontdoorNode(BaseNode[TaskState, TaskDeps, TaskResult]):
    """Entry node for unclassified/frontdoor requests.

    Escalates to CoderEscalationNode on failure (via escalation map: FRONTDOOR → CODER_ESCALATION).
    """

    async def run(
        self, ctx: Ctx
    ) -> Union[
        "FrontdoorNode", "CoderEscalationNode", "WorkerNode", "ArchitectNode", End[TaskResult]
    ]:
        if _get_features().langgraph_frontdoor:
            return await _run_via_langgraph(ctx, "frontdoor")
        limited = _check_pg_pre_turn_limits(ctx, "frontdoor")
        if limited is not None:
            return limited

        output, error, is_final, artifacts = await _execute_turn(ctx, Role.FRONTDOOR)
        return _apply_pg_transition(
            ctx, output, error, is_final, artifacts,
            self_cls=FrontdoorNode,
            escalate_to=Role.CODER_ESCALATION,
            escalate_cls=CoderEscalationNode,
            allow_nudge_escalation=True,
        )


@dataclass
class WorkerNode(BaseNode[TaskState, TaskDeps, TaskResult]):
    """Worker node for all WORKER_* roles.

    Escalates to CoderEscalationNode on failure.
    """

    async def run(
        self, ctx: Ctx
    ) -> Union["WorkerNode", "CoderEscalationNode", "ArchitectNode", End[TaskResult]]:
        if _get_features().langgraph_worker:
            return await _run_via_langgraph(ctx, "worker")
        limited = _check_pg_pre_turn_limits(ctx, "worker")
        if limited is not None:
            return limited

        output, error, is_final, artifacts = await _execute_turn(ctx, ctx.state.current_role)
        return _apply_pg_transition(
            ctx, output, error, is_final, artifacts,
            self_cls=WorkerNode,
            escalate_to=Role.CODER_ESCALATION,
            escalate_cls=CoderEscalationNode,
        )


@dataclass
class CoderNode(BaseNode[TaskState, TaskDeps, TaskResult]):
    """Coder node for THINKING_REASONING.

    Escalates to ArchitectNode on failure (or model-initiated escalation).
    """

    async def run(
        self, ctx: Ctx
    ) -> Union["CoderNode", "CoderEscalationNode", "ArchitectNode", End[TaskResult]]:
        if _get_features().langgraph_coder:
            return await _run_via_langgraph(ctx, "coder")
        limited = _check_pg_pre_turn_limits(ctx, "coder")
        if limited is not None:
            return limited

        state = ctx.state
        output, error, is_final, artifacts = await _execute_turn(ctx, state.current_role)
        return _apply_pg_transition(
            ctx, output, error, is_final, artifacts,
            self_cls=CoderNode,
            escalate_to=Role.ARCHITECT_GENERAL,
            escalate_cls=ArchitectNode,
            record_mitigation=True,
            use_escalation_role_helper=True,
        )


@dataclass
class CoderEscalationNode(BaseNode[TaskState, TaskDeps, TaskResult]):
    """Coder escalation node. Escalates to live architect_general."""

    async def run(
        self, ctx: Ctx
    ) -> Union["CoderEscalationNode", "ArchitectNode", End[TaskResult]]:
        if _get_features().langgraph_coder_escalation:
            return await _run_via_langgraph(ctx, "coder_escalation")
        limited = _check_pg_pre_turn_limits(ctx, "coder_escalation")
        if limited is not None:
            return limited

        pre_gate_skip = _check_coder_escalation_patch_pre_gate(ctx)
        if pre_gate_skip is not None:
            return _make_end_result(ctx, json.dumps(pre_gate_skip, sort_keys=True), False)

        output, error, is_final, artifacts = await _execute_turn(ctx, Role.CODER_ESCALATION)
        return _apply_pg_transition(
            ctx, output, error, is_final, artifacts,
            self_cls=CoderEscalationNode,
            escalate_to=Role.ARCHITECT_GENERAL,
            escalate_cls=ArchitectNode,
            record_mitigation=True,
            use_escalation_role_helper=True,
        )


@dataclass
class IngestNode(BaseNode[TaskState, TaskDeps, TaskResult]):
    """Ingest node for INGEST_LONG_CONTEXT. Escalates to ArchitectNode."""

    async def run(
        self, ctx: Ctx
    ) -> Union["IngestNode", "CoderEscalationNode", "ArchitectNode", End[TaskResult]]:
        if _get_features().langgraph_ingest:
            return await _run_via_langgraph(ctx, "ingest")
        limited = _check_pg_pre_turn_limits(ctx, "ingest")
        if limited is not None:
            return limited

        output, error, is_final, artifacts = await _execute_turn(ctx, Role.INGEST_LONG_CONTEXT)
        return _apply_pg_transition(
            ctx, output, error, is_final, artifacts,
            self_cls=IngestNode,
            escalate_to=Role.ARCHITECT_GENERAL,
            escalate_cls=ArchitectNode,
            use_escalation_role_helper=True,
        )


@dataclass
class ArchitectNode(BaseNode[TaskState, TaskDeps, TaskResult]):
    """Architect node — terminal. No further escalation."""

    async def run(
        self, ctx: Ctx
    ) -> Union["ArchitectNode", End[TaskResult]]:
        state = ctx.state
        if state.escalation_count > 0 and ctx.deps.repl is not None:
            max_turns = env_int("ORCHESTRATOR_REPL_ESCALATED_ARCH_MAX_TURNS", 1)
            if max_turns > 0:
                if state.escalated_architect_start_turn is None:
                    state.escalated_architect_start_turn = state.turns
                if state.turns - state.escalated_architect_start_turn >= max_turns:
                    return _end_at_turn_limit(
                        ctx, "architect", f"[Max turns ({max_turns}) reached for escalated architect]"
                    )
        if _get_features().langgraph_architect:
            return await _run_via_langgraph(ctx, "architect")
        limited = _check_pg_pre_turn_limits(ctx, "architect")
        if limited is not None:
            return limited

        output, error, is_final, artifacts = await _execute_turn(ctx, Role.ARCHITECT_GENERAL)
        return _apply_pg_transition(
            ctx, output, error, is_final, artifacts,
            self_cls=ArchitectNode,
            escalate_to=None,
            escalate_cls=None,
            record_mitigation=True,
            terminal=True,
        )


# ── LangGraph Phase 3: populate next_node → pydantic_graph class mapping ──

_NEXT_NODE_TO_PG.update({
    "frontdoor": FrontdoorNode,
    "worker": WorkerNode,
    "coder": CoderNode,
    "coder_escalation": CoderEscalationNode,
    "ingest": IngestNode,
    "architect": ArchitectNode,
})


# ── Node selection helper ──────────────────────────────────────────────

# Maps initial roles to their starting node class.
_ROLE_TO_NODE: dict[Role, type] = {
    Role.FRONTDOOR: FrontdoorNode,
    Role.WORKER_GENERAL: WorkerNode,
    Role.WORKER_MATH: WorkerNode,
    Role.WORKER_SUMMARIZE: WorkerNode,
    Role.WORKER_VISION: WorkerNode,
    Role.TOOLRUNNER: WorkerNode,
    Role.THINKING_REASONING: CoderNode,
    Role.CODER_ESCALATION: CoderEscalationNode,
    Role.INGEST_LONG_CONTEXT: IngestNode,
    Role.ARCHITECT_GENERAL: ArchitectNode,
}


def select_start_node(role: Role | str) -> BaseNode:
    """Select the graph start node class for a given role."""
    if isinstance(role, str):
        role = Role.from_string(role) or Role.FRONTDOOR

    node_cls = _ROLE_TO_NODE.get(role, FrontdoorNode)
    return node_cls()


def _verify_repl_candidate(state: Any, response: str, code: str) -> str | None:
    """Reject deterministic defects before execution with bounded repair feedback."""
    from src.api.routes.chat_pipeline.verify_monitor import is_verify_monitor_enabled

    if not is_verify_monitor_enabled():
        return None
    from src.api.routes.chat_pipeline.verify_monitor import VerifyMonitorRunner
    from src.env_parsing import env_int

    used = getattr(state, "verify_monitor_interventions", 0)
    cap = max(0, env_int("ORCHESTRATOR_VERIFY_MONITOR_MAX_INTERVENTIONS", 2))
    runner = VerifyMonitorRunner(max_interventions=1)
    runner.feed(response)
    if isinstance(code, str):
        from src.prompt_builders import extract_code_from_response, auto_wrap_final

        candidate = auto_wrap_final(extract_code_from_response(code))
        runner.feed("\n```python\n" + candidate + "\n```")
    failures = [result for result in runner.results if not result.passed]
    if not failures:
        return None
    if used < cap:
        setattr(state, "verify_monitor_interventions", used + 1)
        return runner.feedback[0]
    # Exhaustion never authorizes a known-invalid candidate.
    return "VerifyMonitor intervention limit reached: " + failures[0].diagnostic
