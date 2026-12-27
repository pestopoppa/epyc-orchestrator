"""Pipeline stage 8b2: one-shot transactional file edit mode (A1-15).

Extracted from ``_handle_chat()`` so the edit transaction stage matches the
other ``chat_pipeline/*_stage.py`` modules.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import json
import logging
import os
import sqlite3
import time
from typing import Any, Callable

from fastapi import HTTPException

from src.api.models import ChatRequest, ChatResponse
from src.api.routes.chat_pipeline.direct_stage import _execute_direct
from src.features import features
from src.repl_environment import task_root as task_root_mod


logger = logging.getLogger(__name__)


EDIT_OPERATIONS_SCHEMA = {
    "type": "object", "properties": {
        "files": {"type": "array", "items": {
            "type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"], "additionalProperties": False}},
        "deletes": {"type": "array", "items": {"type": "string"}},
    }, "required": ["files", "deletes"], "additionalProperties": False,
}


def _edit_blocks(text: str) -> str:
    """Adapt JSON to the transaction parser, retaining legacy text on failure."""
    try:
        data = json.loads(text)
        files, deletes = data["files"], data["deletes"]
        if not isinstance(files, list) or not isinstance(deletes, list):
            return text
        if any(not isinstance(item, dict) or not isinstance(item.get("path"), str)
               or not isinstance(item.get("content"), str) for item in files):
            return text
        if any(not isinstance(path, str) for path in deletes):
            return text
        return "\n".join(
            [f"<<<FILE: {item['path']}>>>\n{item['content']}\n<<<END>>>" for item in files]
            + [f"<<<DELETE: {path}>>>" for path in deletes])
    except (ValueError, KeyError, TypeError):
        return text


class _EditPrimitives:
    """Preserve direct-stage behavior and tolerate older call signatures."""

    def __init__(self, inner: Any):
        self.inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def llm_call(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return self.inner.llm_call(*args, **kwargs)
        except TypeError as exc:
            if "json_schema" not in kwargs or "json_schema" not in str(exc):
                raise
            kwargs.pop("json_schema")
            return self.inner.llm_call(*args, **kwargs)


async def _execute_edit(
    request: ChatRequest,
    routing: Any,
    primitives: Any,
    state: Any,
    start_time: float,
    initial_role: Any,
    request_deadline_s: float,
    *,
    execute_direct_fn: Callable[..., ChatResponse] = _execute_direct,
) -> ChatResponse:
    """Execute Stage 8b2 edit-transaction mode and return the finalized ChatResponse.

    Raises HTTPException(412) when safety preconditions (``ORCHESTRATOR_EDIT_TRANSACTION=1``,
    scoped task root, writable edit mode) are not met, or HTTPException(422) if the
    transaction failed closed before calling the model.
    """
    from src.chat_completions_roles import chat_completions_roles
    from src.edit_transaction import edit_transaction_enabled, run_edit_transaction
    from src.repl_environment.task_root import get_task_root, task_root_active

    _et_scope = task_root_mod.request_scope()
    if _et_scope is not None and not _et_scope.can_write:
        # INF-78 OAB-1: a task_root-scoped request with edit_mode='none' cannot write.
        raise HTTPException(
            status_code=412,
            detail="force_mode='edit' requires edit_mode='direct' on a task_root-scoped request",
        )
    if not edit_transaction_enabled() or not task_root_active():
        missing = []
        if not edit_transaction_enabled():
            missing.append("ORCHESTRATOR_EDIT_TRANSACTION=1")
        if not task_root_active():
            missing.append("a scoped ORCHESTRATOR_EDIT_ROOT directory")
        raise HTTPException(
            status_code=412,
            detail="force_mode='edit' precondition not met: requires " + " and ".join(missing),
        )

    _et_cc_roles = chat_completions_roles()
    _captured: dict[str, Any] = {}

    def _edit_llm_call(edit_prompt: str) -> str:
        # Same contract as the direct branch: template orchestrator-side unless the role
        # routes through /v1/chat/completions (then llama-server --jinja applies it).
        p = edit_prompt
        if str(initial_role) not in _et_cc_roles:
            from src.api.routes.chat_utils import apply_chat_template_for_role

            p = apply_chat_template_for_role(
                str(initial_role), p, registry=getattr(state, "registry", None)
            )
        typed = os.getenv("ORCHESTRATOR_EDIT_STAGE_TYPED_SCHEMA", "1") == "1"
        if typed:
            p += '\nReturn JSON: files [{"path": "relative/path", "content": "full content"}], deletes ["relative/path"].'
        updates = {"prompt": p}
        if typed:
            updates["output_schema"] = EDIT_OPERATIONS_SCHEMA
        req2 = (
            request.model_copy(update=updates)
            if hasattr(request, "model_copy")
            else request.copy(update=updates)
        )
        resp = execute_direct_fn(
            req2, routing, _EditPrimitives(primitives) if typed else primitives,
            state, start_time, initial_role
        )
        _captured["resp"] = resp
        return _edit_blocks(resp.answer or "") if typed else resp.answer or ""

    flags = features()
    review_enabled = bool(flags.review_before_commit_consult)
    measure_review = review_enabled and flags.consult_integration_metrics
    review_before_commit = None
    review_before_commit_gate = None
    if review_enabled:

        def _review_before_commit(review_context: str) -> tuple[dict, dict]:
            from src.orchestration.consultation import consult
            from src.roles import resolve_reviewer_role

            return consult(
                consultant_role=str(resolve_reviewer_role()),
                requester_role=str(initial_role),
                skill="review_before_commit",
                context=review_context,
                primitives=primitives,
                task_id=routing.task_id,
                session_id=request.session_id,
            )

        review_before_commit = _review_before_commit
        if bool(features().review_before_commit_targeted_gate):
            from src.orchestration.review_consult_gate import (
                review_before_commit_gate_from_context,
            )

            def _targeted_review_gate(context: dict) -> dict:
                context = dict(context)
                context["signals"] = {
                    "difficulty_band": str(getattr(routing, "difficulty_band", "") or ""),
                    "factual_risk_band": str(getattr(routing, "factual_risk_band", "") or ""),
                    "factual_risk_score": float(getattr(routing, "factual_risk_score", 0.0) or 0.0),
                    "benchmark_class": str(getattr(request, "batch_id", "") or ""),
                    "latency_budget_remaining_s": max(
                        0.0, request_deadline_s - time.perf_counter()
                    ),
                }
                decision = review_before_commit_gate_from_context(context)
                return {"enabled": decision.enabled, "reasons": list(decision.reasons)}

            review_before_commit_gate = _targeted_review_gate

    def _edit_finish_reason() -> str:
        # TD-21.21: read per-context inference meta via ContextVar so concurrent
        # requests sharing state._real_primitives never leak finish_reason.
        meta = primitives.get_last_inference_meta() or {}
        return str(meta.get("completion_reason") or "")

    def _run_edit():
        from src.api.services.memrl import defer_completed_task_scoring
        from src.orchestration.consultation import resolve_consult_outcome

        scoring = (
            defer_completed_task_scoring(routing.task_id)
            if measure_review and flags.consult_reward_head
            else nullcontext()
        )
        with scoring:
            result, _ = run_edit_transaction(
                _edit_llm_call,
                request.prompt,
                get_task_root(),
                None,
                review_before_commit=review_before_commit,
                enable_review_before_commit=review_enabled,
                review_before_commit_gate=review_before_commit_gate,
                get_finish_reason=_edit_finish_reason,
            )
            if measure_review:
                scorer = getattr(state, "q_scorer", None)
                for event in result.consult_events:
                    if not event.get("success") or event.get("skipped"):
                        continue
                    try:
                        resolve_consult_outcome(
                            event,
                            # The applied and checked edit is the observable adoption signal.
                            advice_adopted_correctly=bool(
                                result.ok
                                and not result.rejected
                                and (result.written or result.deleted)
                            ),
                            metadata={
                                "edit_applied": result.ok,
                                "rerun_requested": event["rerun_requested"],
                                "parse_outcome": result.parse_outcome,
                            },
                            target=getattr(scorer, "consult_trace_path", None),
                        )
                    except (OSError, sqlite3.Error):
                        logger.warning(
                            "Could not persist consult outcome for %s",
                            routing.task_id,
                            exc_info=True,
                        )
            return result

    edit_res = await asyncio.to_thread(_run_edit)
    answer = (
        edit_res.summary + ("\n" + edit_res.change_summary if edit_res.change_summary else "")
        if edit_res.ok
        else f"[edit-transaction failed] {edit_res.error}"
    ) + (f"  (rejected unsafe paths: {edit_res.rejected})" if edit_res.rejected else "")

    if edit_res.consult_events:
        from src.orchestration.ask_telemetry import (
            ask_telemetry_enabled,
            emit_consult_event,
        )

        if ask_telemetry_enabled() and state.progress_logger is not None:
            from src.roles import resolve_reviewer_role

            _default_consultant = str(resolve_reviewer_role())
            for _ev in edit_res.consult_events:
                _skipped = bool(_ev.get("skipped", False))
                _rerun = _ev.get("rerun_requested")
                _outcome = (
                    "skipped"
                    if _skipped
                    else "rerun_requested"
                    if _rerun
                    else "advisory"
                    if _ev.get("success", False)
                    else "denied"
                )
                emit_consult_event(
                    progress_logger=state.progress_logger,
                    task_id=routing.task_id,
                    skill=str(_ev.get("skill") or "review_before_commit"),
                    consultant_role=str(_ev.get("consultant_role") or _default_consultant),
                    requester_role=str(_ev.get("requester_role") or initial_role),
                    outcome=_outcome,
                    reason=str(_ev.get("reason") or ""),
                    skipped=_skipped,
                    rerun_requested=_rerun if isinstance(_rerun, bool) else None,
                    gate_reasons=_ev.get("gate_reasons"),
                    primitives=primitives,
                )

    base = _captured.get("resp")
    if base is not None:
        diagnostics = dict(getattr(base, "delegation_diagnostics", {}) or {})
        if edit_res.consult_events:
            diagnostics["edit_transaction_consult_events"] = edit_res.consult_events
        upd = {"answer": answer, "mode": "edit", "delegation_diagnostics": diagnostics}
        return (
            base.model_copy(update=upd)
            if hasattr(base, "model_copy")
            else base.copy(update=upd)
        )

    # The model was never called (e.g., scope exceeded caps -> fail-closed); surface the
    # error instead of silently falling through to the REPL path.
    raise HTTPException(status_code=422, detail=answer)
