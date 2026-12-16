"""LangGraph node functions — framework-agnostic wrappers around _execute_turn().

Each function mirrors a pydantic_graph node class from ``src.graph.nodes``.
They receive OrchestratorState, call the same ``_execute_turn()`` helper,
mutate state fields, and return a dict update with ``next_node`` set to
control conditional edges.

Node names used in edges:
    "frontdoor", "worker", "coder", "coder_escalation",
    "ingest", "architect", "__end__"
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.roles import Role
from src.graph.state import TaskDeps, TaskState
from src.graph.decision_gates import (
    _admit_early_abort_escalation,
    _check_coder_escalation_patch_pre_gate,
)
from src.graph.decision_gates import TurnAction, decide_after_turn
from src.graph.helpers import (
    MAX_CONSECUTIVE_NUDGES,
    _add_evidence,
    _build_think_harder_config,
    _check_budget_exceeded,
    _classify_error,
    _execute_turn,
    _log_escalation,
    _make_end_result,
    _record_failure,
    _record_mitigation,
    _repeated_nudge_failure,
    _rescue_from_last_output,
    _resolve_answer,
    _should_escalate,
    _should_retry,
    _should_skip_last_output_rescue_at_max_turns,
    _should_think_harder,
)
from src.graph.langgraph.state import (
    lg_to_task_state,
    snapshot_append_lengths,
    state_update_delta,
    task_state_to_lg,
)

log = logging.getLogger(__name__)

# Sentinel: when next_node is this value, the graph should terminate
END = "__end__"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _build_ctx(
    state_dict: dict[str, Any], config: RunnableConfig,
) -> tuple[Any, TaskState, TaskDeps, dict[str, int]]:
    """Build a pydantic_graph-compatible context from LangGraph state + config.

    Returns a (ctx, task_state, deps, snapshot_lengths) 4-tuple. The ``ctx``
    is a SimpleNamespace that duck-types ``GraphRunContext[TaskState, TaskDeps]``.
    ``snapshot_lengths`` captures the lengths of append-reducer list fields at
    entry so that ``_state_update`` can return only new elements (deltas).
    """
    deps: TaskDeps = config.get("configurable", {}).get("deps", TaskDeps())

    # Snapshot append-field lengths BEFORE reconstructing TaskState
    snap = snapshot_append_lengths(state_dict)

    # Reconstruct TaskState from LG state dict
    task_state = TaskState()
    lg_to_task_state(state_dict, task_state)

    # Restore config constants from configurable
    configurable = config.get("configurable", {})
    for attr in (
        "think_harder_min_expected_roi",
        "think_harder_min_samples",
        "think_harder_cooldown_turns",
        "think_harder_ema_alpha",
        "think_harder_min_marginal_utility",
    ):
        if attr in configurable:
            setattr(task_state, attr, configurable[attr])

    # Build ctx that matches Ctx = GraphRunContext[TaskState, TaskDeps]
    ctx = SimpleNamespace(state=task_state, deps=deps)
    return ctx, task_state, deps, snap


def _state_update(
    task_state: TaskState, next_node: str, snap: dict[str, int],
) -> dict[str, Any]:
    """Convert mutated TaskState back to a LangGraph state update dict.

    Trims append-reducer fields to deltas (new elements only) using the
    snapshot captured at node entry, preventing LangGraph's operator.add
    reducer from duplicating existing elements.
    """
    update = task_state_to_lg(task_state)
    state_update_delta(update, snap)
    update["next_node"] = next_node
    return update


def _record_escalation_role(state: TaskState, role: Role) -> None:
    """Record a role transition."""
    state.record_role(role)


def _handle_end(
    ctx, answer: str, success: bool, task_state: TaskState, snap: dict[str, int],
) -> dict[str, Any]:
    """Create end-of-graph state update.

    Calls ``_make_end_result`` for side effects (evidence recording, workspace
    update), then builds the terminal state dict with delta-trimmed append fields.
    """
    # _make_end_result produces side effects and applies Wave AU-3 format-prefix normalization.
    end_res = _make_end_result(ctx, answer, success)
    normalized_answer = getattr(getattr(end_res, "data", None), "answer", answer)
    if isinstance(normalized_answer, str):
        answer = normalized_answer
    update = task_state_to_lg(task_state)
    state_update_delta(update, snap)
    update["next_node"] = END
    # Store result in state for extraction by the compiled graph
    update["_result"] = {
        "answer": answer,
        "success": success,
        "role_history": list(task_state.role_history),
        "turns": task_state.turns,
        "delegation_events": list(task_state.delegation_events),
    }
    return update


# ---------------------------------------------------------------------------
# Node functions (unified via decision_gates.decide_after_turn — A2-10)
# ---------------------------------------------------------------------------


def _lg_hooks(*, use_escalation_role_helper: bool = False) -> dict[str, Any]:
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


def _check_pre_turn_limits(ctx, task_state, snap) -> dict[str, Any] | None:
    if task_state.turns >= task_state.max_turns:
        rescued = (
            None
            if _should_skip_last_output_rescue_at_max_turns(task_state)
            else _rescue_from_last_output(task_state.last_output)
        )
        if rescued:
            return _handle_end(ctx, rescued, True, task_state, snap)
        return _handle_end(
            ctx, f"[Max turns ({task_state.max_turns}) reached]", False, task_state, snap
        )

    budget_reason = _check_budget_exceeded(ctx)
    if budget_reason:
        rescued = _rescue_from_last_output(task_state.last_output)
        if rescued:
            return _handle_end(ctx, rescued, True, task_state, snap)
        return _handle_end(ctx, f"[{budget_reason}]", False, task_state, snap)
    return None


def _apply_lg_transition(
    ctx,
    task_state,
    snap,
    output: str,
    error: str | None,
    is_final: bool,
    artifacts: dict[str, Any],
    *,
    self_node: str,
    escalate_to: Role | None,
    escalate_node: str | None,
    allow_nudge_escalation: bool = False,
    record_mitigation: bool = False,
    terminal: bool = False,
    use_escalation_role_helper: bool = False,
) -> dict[str, Any]:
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
        hooks=_lg_hooks(use_escalation_role_helper=use_escalation_role_helper),
    )
    if decision.action == TurnAction.END_OK:
        return _handle_end(ctx, decision.answer, True, task_state, snap)
    if decision.action == TurnAction.END_FAIL:
        return _handle_end(ctx, decision.answer, False, task_state, snap)
    if decision.action == TurnAction.ESCALATE and escalate_node is not None:
        return _state_update(task_state, escalate_node, snap)
    return _state_update(task_state, self_node, snap)


async def frontdoor_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """Frontdoor node — entry point for unclassified requests.

    Escalates to coder_escalation on failure.
    """
    ctx, task_state, deps, snap = _build_ctx(state, config)
    limited = _check_pre_turn_limits(ctx, task_state, snap)
    if limited is not None:
        return limited

    output, error, is_final, artifacts = await _execute_turn(ctx, Role.FRONTDOOR)
    return _apply_lg_transition(
        ctx, task_state, snap, output, error, is_final, artifacts,
        self_node="frontdoor",
        escalate_to=Role.CODER_ESCALATION,
        escalate_node="coder_escalation",
        allow_nudge_escalation=True,
    )


async def worker_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """Worker node for all WORKER_* roles. Escalates to coder_escalation."""
    ctx, task_state, deps, snap = _build_ctx(state, config)
    limited = _check_pre_turn_limits(ctx, task_state, snap)
    if limited is not None:
        return limited

    output, error, is_final, artifacts = await _execute_turn(ctx, task_state.current_role)
    return _apply_lg_transition(
        ctx, task_state, snap, output, error, is_final, artifacts,
        self_node="worker",
        escalate_to=Role.CODER_ESCALATION,
        escalate_node="coder_escalation",
    )


async def coder_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """Coder node for THINKING_REASONING. Escalates to architect."""
    ctx, task_state, deps, snap = _build_ctx(state, config)
    limited = _check_pre_turn_limits(ctx, task_state, snap)
    if limited is not None:
        return limited

    output, error, is_final, artifacts = await _execute_turn(ctx, task_state.current_role)
    task_state.artifacts.update(artifacts)

    # Model-initiated escalation
    if artifacts.get("_escalation_requested"):
        artifacts.pop("_escalation_target", None)
        reason = artifacts.pop("_escalation_reason", "Model requested")
        artifacts.pop("_escalation_requested", None)
        already_logged = bool(artifacts.pop("_escalation_handoff_logged", False))
        task_state.escalation_count += 1
        task_state.consecutive_failures = 0
        from_role = str(task_state.current_role)
        _record_escalation_role(task_state, Role.ARCHITECT_GENERAL)
        if not already_logged:
            from src.orchestration.ask_telemetry import (
                ask_telemetry_enabled,
                emit_escalate_handoff,
            )

            if ask_telemetry_enabled():
                emit_escalate_handoff(
                    progress_logger=getattr(ctx.deps, "progress_logger", None),
                    task_id=task_state.task_id,
                    from_role=from_role,
                    target_role=str(Role.ARCHITECT_GENERAL),
                    reason=str(reason),
                    source="graph_handoff",
                    primitives=getattr(ctx.deps, "primitives", None),
                )
        _log_escalation(ctx, from_role, str(Role.ARCHITECT_GENERAL), f"Model-initiated: {reason}")
        return _state_update(task_state, "architect", snap)

    return _apply_lg_transition(
        ctx, task_state, snap, output, error, is_final, artifacts,
        self_node="coder",
        escalate_to=Role.ARCHITECT_GENERAL,
        escalate_node="architect",
        record_mitigation=True,
        use_escalation_role_helper=True,
    )


async def coder_escalation_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """Coder escalation node. Escalates to live architect_general."""
    ctx, task_state, deps, snap = _build_ctx(state, config)
    limited = _check_pre_turn_limits(ctx, task_state, snap)
    if limited is not None:
        return limited

    pre_gate_skip = _check_coder_escalation_patch_pre_gate(ctx)
    if pre_gate_skip is not None:
        return _handle_end(
            ctx,
            json.dumps(pre_gate_skip, sort_keys=True),
            False,
            task_state,
            snap,
        )

    output, error, is_final, artifacts = await _execute_turn(ctx, Role.CODER_ESCALATION)
    return _apply_lg_transition(
        ctx, task_state, snap, output, error, is_final, artifacts,
        self_node="coder_escalation",
        escalate_to=Role.ARCHITECT_GENERAL,
        escalate_node="architect",
        record_mitigation=True,
        use_escalation_role_helper=True,
    )


async def ingest_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """Ingest node for INGEST_LONG_CONTEXT. Escalates to architect."""
    ctx, task_state, deps, snap = _build_ctx(state, config)
    limited = _check_pre_turn_limits(ctx, task_state, snap)
    if limited is not None:
        return limited

    output, error, is_final, artifacts = await _execute_turn(ctx, Role.INGEST_LONG_CONTEXT)
    return _apply_lg_transition(
        ctx, task_state, snap, output, error, is_final, artifacts,
        self_node="ingest",
        escalate_to=Role.ARCHITECT_GENERAL,
        escalate_node="architect",
        use_escalation_role_helper=True,
    )


async def architect_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """Architect node — terminal. No further escalation."""
    ctx, task_state, deps, snap = _build_ctx(state, config)
    limited = _check_pre_turn_limits(ctx, task_state, snap)
    if limited is not None:
        return limited

    output, error, is_final, artifacts = await _execute_turn(ctx, Role.ARCHITECT_GENERAL)
    return _apply_lg_transition(
        ctx, task_state, snap, output, error, is_final, artifacts,
        self_node="architect",
        escalate_to=None,
        escalate_node=None,
        record_mitigation=True,
        terminal=True,
    )


# ---------------------------------------------------------------------------
# Node name -> role mapping (for select_start_node equivalent)
# ---------------------------------------------------------------------------

# Every LIVE routable role must appear here. ``select_start_lg_node`` degrades an
# unmapped role to "frontdoor", which is correct for RETIRED roles (thinking_reasoning
# has no weights on disk) but silently wrong for a live one: the request starts on the
# frontdoor node instead of the node that dispatches its backend.
#
# 2026-08-01 W1 cutover additions — both were live, registry-declared, routable roles
# that the cutover added to the Role enum without adding here:
#   * architect_critic — then the terminal escalation rung (122B, :8074). Unmapped,
#     the whole boosted-reasoning ladder started at the frontdoor node.
#     2026-09-27 ARCHITECT SWAP: architect_critic is now the MI210 27B (:8083) and
#     architect_general (Flash-Next, :8074) is terminal. NOTE: "architect" runs
#     Role.ARCHITECT_GENERAL, so a request STARTED as architect_critic executes on
#     architect_general's process here (pre-existing; RI-21 left open).
#   * vision_escalation — alias on worker_vision's :8086 MI210 process.
# tests/unit/test_langgraph_migration.py derives this table's completeness from the
# live stack priors so the next role addition cannot repeat the omission.
ROLE_TO_LG_NODE: dict[str, str] = {
    "frontdoor": "frontdoor",
    "worker_general": "worker",
    "worker_math": "worker",
    "worker_summarize": "worker",
    "worker_vision": "worker",
    "vision_escalation": "worker",
    "toolrunner": "worker",
    "coder_escalation": "coder_escalation",
    "ingest_long_context": "ingest",
    "architect_general": "architect",
    "architect_critic": "architect",
}


def select_start_lg_node(role: str) -> str:
    """Map a role string to the LangGraph node name."""
    resolved = Role.from_string(role)
    if resolved is not None:
        return ROLE_TO_LG_NODE.get(str(resolved), "frontdoor")
    return ROLE_TO_LG_NODE.get(role, "frontdoor")
