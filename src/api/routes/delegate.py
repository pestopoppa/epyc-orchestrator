"""Delegate endpoint: accept TaskIR, execute via ProactiveDelegator.

POST /api/delegate
    Body: TaskIR JSON with plan.steps
    Returns: DelegateResponse with wave plan and results

Feature-gated: requires parallel_execution=True
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.api.dependencies import dep_app_state
from src.api.state import AppState
from src.features import features
from src.parallel_step_executor import compute_waves

router = APIRouter()

_FORBIDDEN_DELEGATION_ACTORS = frozenset({"task", "shell", "opencode_task", "bash"})
_FORBIDDEN_DELEGATION_TOOLS = frozenset(
    {
        "task",
        "bash",
        "run_shell",
        "shell",
        "edit",
        "edit_file",
        "write",
        "write_file",
        "apply_patch",
        "patch",
        "delete_file",
        "remove_file",
        "rm",
        "mkdir",
    }
)
_READ_ONLY_EDIT_MODES = frozenset({"", "none", "read_only"})


def _extract_tool_names(raw_tools: Any) -> list[str]:
    if not isinstance(raw_tools, (list, tuple, set)):
        return []
    names: list[str] = []
    for item in raw_tools:
        if isinstance(item, str):
            name = item.strip().lower()
            if name:
                names.append(name)
        elif isinstance(item, dict):
            fn = item.get("function") if isinstance(item.get("function"), dict) else {}
            raw_name = fn.get("name") or item.get("name") or ""
            if isinstance(raw_name, str) and raw_name.strip():
                names.append(raw_name.strip().lower())
    return names


def validate_delegation_boundary(task_ir: dict[str, Any]) -> None:
    """Enforce HS-4 P4 delegation boundary: text/artifacts only, shell task denied, max_depth=1."""
    if not isinstance(task_ir, dict):
        raise ValueError("task_ir must be a JSON object")

    if task_ir.get("shell_task") or task_ir.get("allow_shell_task"):
        raise ValueError("shell 'task' tool is denied in orchestrator delegation")
    if task_ir.get("workspace_writes") or task_ir.get("allow_workspace_writes"):
        raise ValueError("delegated workers return text/artifacts only; workspace writes are denied")
    if task_ir.get("task_root"):
        raise ValueError("delegated workers return text/artifacts only; task_root workspace access is denied")
    if str(task_ir.get("tool_mode") or "").strip().lower() == "client":
        raise ValueError("delegated workers return text/artifacts only; client tool execution is denied")
    edit_mode = task_ir.get("edit_mode")
    if edit_mode is not None and str(edit_mode).strip().lower() not in _READ_ONLY_EDIT_MODES:
        raise ValueError("delegated workers return text/artifacts only; mutating edit_mode is denied")

    if task_ir.get("allow_subagent_recursion"):
        raise ValueError("delegation max_depth must be 1 (nested delegation recursion is denied)")
    max_depth = task_ir.get("max_depth", 1)
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth != 1:
        raise ValueError("delegation max_depth must be 1 (nested delegation recursion is denied)")

    for key in ("tools", "allowed_tools", "requested_tools", "tool_names"):
        for tool_name in _extract_tool_names(task_ir.get(key)):
            if tool_name in _FORBIDDEN_DELEGATION_TOOLS:
                raise ValueError(
                    f"tool {tool_name!r} is denied in orchestrator delegation "
                    "(text/artifacts only; shell 'task' denied)"
                )

    plan = task_ir.get("plan")
    steps = plan.get("steps", []) if isinstance(plan, dict) else []
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            actor = str(step.get("actor") or "").strip().lower()
            if actor in _FORBIDDEN_DELEGATION_ACTORS:
                raise ValueError(
                    f"step actor {actor!r} is denied in orchestrator delegation "
                    "(shell 'task' denied)"
                )
            if step.get("workspace_writes") or step.get("allow_workspace_writes"):
                raise ValueError("step workspace writes are denied; delegated workers return text/artifacts only")
            for key in ("tools", "allowed_tools", "requested_tools", "tool_names"):
                for tool_name in _extract_tool_names(step.get(key)):
                    if tool_name in _FORBIDDEN_DELEGATION_TOOLS:
                        raise ValueError(
                            f"step tool {tool_name!r} is denied in orchestrator delegation "
                            "(text/artifacts only; shell 'task' denied)"
                        )


def _default_execution_contract() -> dict[str, Any]:
    return {
        "text_and_artifacts_only": True,
        "workspace_writes_allowed": False,
        "shell_task_denied": True,
        "max_depth": 1,
    }


class DelegateRequest(BaseModel):
    """Request body for the delegate endpoint."""

    task_ir: dict[str, Any] = Field(
        ...,
        description="TaskIR JSON with at least 'objective' and 'plan.steps'",
    )
    dry_run: bool = Field(
        default=False,
        description="If True, return wave plan without executing steps",
    )


class DelegateResponse(BaseModel):
    """Response body for the delegate endpoint."""

    task_id: str
    objective: str
    waves: list[dict[str, Any]]
    subtask_results: list[dict[str, Any]]
    aggregated_output: str
    all_approved: bool
    elapsed_seconds: float
    delegation_events: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    execution_contract: dict[str, Any] = Field(default_factory=_default_execution_contract)


@router.post("/api/delegate", response_model=DelegateResponse)
async def delegate(
    request: DelegateRequest,
    state: AppState = Depends(dep_app_state),
) -> DelegateResponse:
    """Execute a TaskIR via wave-based delegation.

    When ``dry_run=True``, returns only the computed wave plan without
    executing any LLM calls.
    """
    if not features().parallel_execution:
        raise HTTPException(
            status_code=403,
            detail="parallel_execution feature is not enabled",
        )

    task_ir = request.task_ir
    try:
        validate_delegation_boundary(task_ir)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    plan = task_ir.get("plan", {})
    steps = plan.get("steps", [])

    if not steps:
        raise HTTPException(status_code=422, detail="TaskIR has no plan.steps")

    # Ensure task_id exists
    if "task_id" not in task_ir:
        task_ir["task_id"] = str(uuid.uuid4())

    # Compute waves
    try:
        waves = compute_waves(steps)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    wave_dicts = [{"index": w.index, "step_ids": w.step_ids} for w in waves]

    # Dry run: return wave plan only
    if request.dry_run:
        return DelegateResponse(
            task_id=task_ir["task_id"],
            objective=task_ir.get("objective", ""),
            waves=wave_dicts,
            subtask_results=[],
            aggregated_output="",
            all_approved=False,
            elapsed_seconds=0.0,
        )

    # Full execution: need LLM primitives
    if state.llm_primitives is None:
        raise HTTPException(
            status_code=503,
            detail="LLM primitives not initialized (server not ready)",
        )

    from src.proactive_delegation import ProactiveDelegator

    delegator = ProactiveDelegator(
        registry=state.registry,
        primitives=state.llm_primitives,
        progress_logger=state.progress_logger,
        hybrid_router=state.hybrid_router,
    )

    start = time.monotonic()
    result = await delegator.delegate(task_ir)
    elapsed = time.monotonic() - start

    step_outputs_by_id = {
        str(step.get("id", "")): list(step.get("outputs", []))
        for step in steps
        if isinstance(step, dict) and step.get("id")
    }
    artifacts = [
        {
            "subtask_id": sr.subtask_id,
            "role": sr.role,
            "kind": "text_artifact",
            "declared_outputs": step_outputs_by_id.get(sr.subtask_id, []),
            "content": sr.output[:2000],
            "success": sr.success,
        }
        for sr in result.subtask_results
        if sr.output
    ]

    return DelegateResponse(
        task_id=result.task_id,
        objective=result.objective,
        waves=wave_dicts,
        subtask_results=[
            {
                "subtask_id": sr.subtask_id,
                "role": sr.role,
                "output": sr.output[:2000],  # Truncate for response size
                "success": sr.success,
                "error": sr.error,
            }
            for sr in result.subtask_results
        ],
        aggregated_output=result.aggregated_output,
        all_approved=result.all_approved,
        elapsed_seconds=round(elapsed, 2),
        delegation_events=result.delegation_events,
        artifacts=artifacts,
    )
