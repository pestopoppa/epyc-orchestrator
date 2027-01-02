"""Pipeline stage 7.5: Proactive parallel delegation.

Decomposes COMPLEX tasks into parallel-executable steps via architect,
then delegates via ProactiveDelegator for wave-based execution.
"""

from __future__ import annotations

import asyncio
import fcntl
import json as _json
import logging
import os
import re as _re
import time
from datetime import datetime, timezone
from pathlib import Path

from src.api.models import ChatRequest, ChatResponse
from src.api.routes.chat_pipeline.telemetry import (
    llm_completion_meta,
    work_completion_meta,
)
from src.api_runtime_mode import get_mode
from src.constants import TASK_IR_OBJECTIVE_LEN
from src.api.routes.chat_utils import RoutingResult
from src.api.services.memrl import failure_disposition_meta, score_completed_task
from src.api.structured_logging import task_extra
from src.features import features
from src.llm_primitives import LLMPrimitives
from src.structured_output.repair import RepairResult, parse_with_repair, primitives_completer
from src.roles import resolve_planner_role
from src.task_ir import canonicalize_task_ir

log = logging.getLogger(__name__)


#: KPF-26.1h: cap on the logged `action` text (planner steps can be long).
PLAN_STEPS_PARSED_ACTION_CAP = 2000


def _append_plan_journal(log_dir: Path, record: dict) -> None:
    """Append a complete plan under a cross-process lock and sync it to disk."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "plan_steps_parsed.jsonl"
    payload = (_json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        offset = os.lseek(fd, 0, os.SEEK_END)
        # A killed writer can leave a partial last line. Remove only that tail
        # while holding the lock, so the next record cannot join corrupt bytes.
        if offset and os.pread(fd, 1, offset - 1) != b"\n":
            cursor = offset
            while cursor:
                start = max(0, cursor - 4096)
                chunk = os.pread(fd, cursor - start, start)
                newline = chunk.rfind(b"\n")
                if newline >= 0:
                    cursor = start + newline + 1
                    break
                cursor = start
            os.ftruncate(fd, cursor)
            offset = cursor
        try:
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("plan journal write made no progress")
                view = view[written:]
            os.fsync(fd)
        except Exception:
            os.ftruncate(fd, offset)
            os.fsync(fd)
            raise
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    directory_fd = os.open(log_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _log_plan_steps_parsed(state, task_id: str, steps: list[dict]) -> None:
    """Capture parsed steps durably and emit the existing progress event.

    The journal is prospective, redacted and truncated like the progress event;
    failures are visible but do not change delegation behavior.
    """
    from orchestration.repl_memory.progress_logger import (
        DEFAULT_LOG_PATH, LOG_DIR_ENV, EventType, ProgressEntry,
    )
    from src.repl_environment.redaction import redact_if_enabled

    try:
        rows = []
        for st in steps:
            action = st.get("action")
            action = redact_if_enabled(action if isinstance(action, str) else str(action))
            rows.append({
                "step_id": str(st.get("id")),
                "action": action[:PLAN_STEPS_PARSED_ACTION_CAP],
                "action_len": len(action),
                "actor": st.get("actor"),
                "persona": st.get("persona") or st.get("persona_hint"),
            })
        data = {"plan_id": task_id, "n_steps": len(rows),
                "step_ids": [r["step_id"] for r in rows], "steps": rows}
        pl = getattr(state, "progress_logger", None)
        configured = os.environ.get(LOG_DIR_ENV)
        log_dir = Path(configured) if configured else Path(DEFAULT_LOG_PATH)
        if pl and isinstance(getattr(pl, "log_dir", None), (str, Path)):
            log_dir = Path(pl.log_dir)
        _append_plan_journal(log_dir, {
            "schema": "epyc.plan_steps_parsed.v1",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "task_id": task_id, "data": data,
        })
    except Exception:  # noqa: BLE001
        log.exception("plan_steps_parsed journal capture failed for task %s", task_id)
        return
    if pl:
        try:
            pl.log(ProgressEntry(event_type=EventType.PLAN_STEPS_PARSED,
                                 task_id=task_id, data=data))
        except Exception:  # noqa: BLE001
            log.exception("plan_steps_parsed progress event failed for task %s", task_id)


def _should_inline_plan_call_for_test(primitives: LLMPrimitives) -> bool:
    """Inline call only when the runtime mode asks for it (tests; avoids teardown hangs)."""
    return get_mode().inline_plan_calls


def _parse_plan_steps(raw: str) -> list[dict]:
    """Parse architect JSON output into validated plan step dicts.

    Tolerant of markdown fences, trailing commas, and minor formatting issues.
    Returns empty list on parse failure (caller falls through to standard flow).
    """
    text = raw.strip()

    # Strip markdown code fences if present
    text = _re.sub(r"^```(?:json)?\s*", "", text)
    text = _re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Fix trailing commas before ] (common LLM quirk)
    text = _re.sub(r",\s*]", "]", text)

    try:
        steps = _json.loads(text)
    except _json.JSONDecodeError:
        return []

    if not isinstance(steps, list):
        return []

    # Validate each step has required fields
    valid_steps = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "id" not in step or "action" not in step:
            continue
        # Ensure defaults
        step.setdefault("actor", "worker")
        step.setdefault("depends_on", [])
        step.setdefault("outputs", [])
        valid_steps.append(step)

    return valid_steps


#: TD-21.20: the architect's own prompt contract already promises exactly
#: these three actors (`_TASK_DECOMPOSITION_FALLBACK` in
#: `src/prompt_builders/builder.py`: "actor: 'worker' for
#: exploration/summarization, 'coder' for code, 'architect' for design") --
#: this is "the code's existing valid set", not an invented one.
_PLAN_STEP_ACTORS: tuple[str, ...] = ("worker", "coder", "architect")

# Primary grammar follows the decomposition prompt. Optional fields retain parser
# defaults, while an empty or one-step array can still fall through normally.
_PLAN_STEPS_SCHEMA: dict = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "action": {"type": "string"},
            "actor": {"type": "string", "enum": list(_PLAN_STEP_ACTORS)},
            "parallel_group": {"type": "string"},
            "persona": {"type": "string"},
            "persona_hint": {"type": "string"},
            "depends_on": {"type": "array", "items": {"type": "string"}},
            "outputs": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["id", "action"],
        "additionalProperties": False,
    },
}

_PLAN_STEPS_REPAIR_SCHEMA: dict = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "action": {"type": "string"},
            "actor": {"type": "string", "enum": list(_PLAN_STEP_ACTORS)},
            "depends_on": {"type": "array", "items": {"type": "string"}},
            "outputs": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["id", "action"],
        "additionalProperties": False,
    },
}

_PLAN_STEPS_REPAIR_INSTRUCTION = (
    "The reply, given as the user message, is an architect's attempt to decompose a "
    "task into parallel-executable steps as a JSON array. Re-express the steps it "
    "already gives -- the same ids, actions, dependencies and outputs, never invented "
    "or improved -- as a JSON array matching the schema. `actor` must be exactly one "
    "of worker, coder, or architect; if a step names something else, pick whichever "
    "of those three its own wording is closest to. If the reply contains no "
    "extractable steps at all, return an empty array []."
)

_PLAN_STEPS_REPAIR_SITE = "chat_pipeline.proactive_stage.plan_steps"


def _finalize_plan_step(step: dict) -> dict | None:
    """Apply the same defaults `_parse_plan_steps` applies, to a step that
    came back from the repair turn instead of the fish. `None` when the step
    is not even a dict with the two truly required fields -- defensive only;
    the repair schema's `required`/`additionalProperties: False` already
    make this unreachable for a `"repaired"` result."""
    if not isinstance(step, dict) or "id" not in step or "action" not in step:
        return None
    step = dict(step)
    step.setdefault("actor", "worker")
    step.setdefault("depends_on", [])
    step.setdefault("outputs", [])
    return step


async def _decompose_plan_steps(
    raw: str,
    *,
    primitives: LLMPrimitives,
    task_id: str,
) -> list[dict]:
    """TD-21.20: fish first via the unchanged `_parse_plan_steps` (byte-
    identical happy path, 0 repair calls); on a miss, ONE repair turn back to
    the SAME planner role (`resolve_planner_role()`) instead of the old silent `[]`
    fall-through. Every outcome is counted under
    `STRUCTURED_OUTPUT_REPAIR_COUNTS` (site `_PLAN_STEPS_REPAIR_SITE`); a
    terminal repair failure is ALSO logged explicitly here (not left to the
    caller's generic "plan has 0 steps" fallback log), since that log alone
    cannot distinguish "architect declined to decompose" from "the plan was
    lost to formatting drift" -- exactly the audit's complaint about today's
    silent `[]`.
    """
    # Nothing was produced: a repair model cannot recover an unseen plan.
    if not raw.strip():
        return []
    steps = _parse_plan_steps(raw)
    if steps:
        return steps

    # ARCHSWAP-20260927: review/plan work stays on the 27B — the repair turn goes back
    # to the SAME planner binding that produced the plan (resolve_planner_role).
    complete = primitives_completer(primitives, str(resolve_planner_role()))

    def _repair() -> RepairResult:
        return parse_with_repair(
            raw,
            schema=_PLAN_STEPS_REPAIR_SCHEMA,
            complete=complete,
            instruction=_PLAN_STEPS_REPAIR_INSTRUCTION,
            site=_PLAN_STEPS_REPAIR_SITE,
            # TD-21.34: `id`/`action`/`depends_on`/`outputs` must come from the
            # architect's own (malformed) decomposition -- an invented step id
            # or dependency would drive real parallel dispatch. `actor` is
            # exempt: the instruction explicitly allows a semantic
            # closest-match onto {worker, coder, architect} when the reply
            # names something else, so it is a classification, not a copy.
            require_evidence=True,
            evidence_exempt={"actor"},
        )

    if _should_inline_plan_call_for_test(primitives):
        result = _repair()
    else:
        # Keep the extra model I/O off the event loop, same as the primary
        # plan call above.
        result = await asyncio.to_thread(_repair)

    if result.status not in ("parsed", "repaired"):
        log.warning(
            "Proactive delegation: plan-step repair failed (status=%s, reason=%r); "
            "falling through to standard pipeline",
            result.status,
            result.reason,
            extra=task_extra(task_id=task_id, stage="execute", mode="proactive"),
        )
        return []

    return [s for s in (_finalize_plan_step(item) for item in result.value) if s is not None]


async def _request_plan_steps(primitives, plan_prompt: str, planner_role: str) -> str:
    """Use the same native planner request in production and capture."""
    from src.chat_completions_roles import thinking_off

    # RI-23 remains a no-op when the chat-lane flag is disabled. to_thread
    # copies the context, including any thinking override.
    with thinking_off():
        if _should_inline_plan_call_for_test(primitives):
            return primitives.llm_call(
                plan_prompt, role=planner_role, n_tokens=256,
                json_schema=_PLAN_STEPS_SCHEMA, skip_suffix=True,
            )
        return await asyncio.to_thread(
            primitives.llm_call, plan_prompt, role=planner_role, n_tokens=256,
            json_schema=_PLAN_STEPS_SCHEMA, skip_suffix=True,
        )


async def _execute_dispatch(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    start_time: float,
) -> ChatResponse | None:
    """HS-19d stage 2 front door A (flags ``dispatch_gate_shadow`` / ``dispatch_plan``).

    Returns None (today's path) unless the gate chose to split AND the plan ran. Any error
    degrades to None; the shadow flag records the gate decision and changes nothing."""
    if not request.real_mode:
        return None
    try:
        return await _execute_dispatch_inner(request, routing, primitives, start_time)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 -- dispatch never breaks the default path
        log.warning("dispatch stage failed (falling through to direct): %s", exc)
        return None


async def _execute_dispatch_inner(request, routing, primitives, start_time) -> ChatResponse | None:
    from src.api.routes.chat_pipeline.scout_stage import _role_url
    from src.dispatch import pipeline as dpipe
    from src.dispatch import scheduler as dsched
    from src.repl_environment import task_root as task_root_mod

    feats = features()
    consultant = str(resolve_planner_role())
    names = {"frontdoor": "frontdoor", "worker": "worker_general", "coder": "coder_escalation",
             "consultant": consultant}
    roles = dpipe.RoleMap(urls={n: _role_url(primitives, n) for n in set(names.values())},
                          consultant=consultant)

    def planner(role: str, prompt: str, fmt: dict) -> str:
        return primitives.llm_call(prompt, role=role, n_tokens=1500, skip_suffix=True,
                                   json_schema=fmt["json_schema"]["schema"])

    def transport(role: str, subtask: dict, inputs_text: str, cancel) -> str:
        if cancel.is_set():
            raise dsched.TransportError("cancelled")
        body = subtask["instruction"] + (f"\n\n## Inputs\n{inputs_text}" if inputs_text else "")
        return primitives.llm_call(body, role=role, n_tokens=1024)

    decide = dpipe.make_typed_gate_decide(primitives, "frontdoor")
    result = await asyncio.to_thread(
        dpipe.run_pipeline, request, request.prompt, roles=roles, decide=decide,
        call_planner=planner, transport=transport,
        slots_reader=dsched.resolver_slots_reader(), scheduler_on=feats.dispatch_scheduler,
        plan_on=feats.dispatch_plan, shadow_on=feats.dispatch_gate_shadow,
        scope=task_root_mod.request_scope())
    log.info("dispatch_plan record: %s", result.record,
             extra=task_extra(task_id=routing.task_id, stage="dispatch", mode="dispatch"))
    if not result.acted:
        return None
    if feats.dispatch_scout and result.gate is not None and result.gate.mode == "scout":
        return None                                     # P3c: stage 6.8 hand-off lives upstream
    synth_prompt = f"{result.block}\n\n## Task\n{request.prompt}"
    answer = await asyncio.to_thread(primitives.llm_call, synth_prompt, role="frontdoor")
    return ChatResponse(
        answer=answer, turns=1 + len(result.selections),
        tokens_used=primitives.total_tokens_generated, elapsed_seconds=time.perf_counter() - start_time,
        mock_mode=False, real_mode=True, routed_to="dispatch", role_history=["frontdoor"],
        routing_strategy="dispatch", mode="dispatch",
        tokens_generated=primitives.total_tokens_generated,
        formalization_applied=routing.formalization_applied,
        skills_retrieved=len(routing.skill_ids), skill_ids=routing.skill_ids,
    )


_DIFF_RE = _re.compile(r"(?m)^(diff --git |@@ -\d|\+\+\+ \S|--- (?:a/|/dev/null))")
_REVIEW_RE = _re.compile(
    r"\b(?:(?:code|diff|pr|pull[- ]request|patch)\s+review|review\s+(?:this|the|my)\s+"
    r"(?:diff|patch|pr|pull request|code|commit)|log\s+(?:forensics|analysis)|"
    r"(?:traceback|stack\s*trace|incident|root[- ]cause)\s+(?:forensics|analysis)|"
    r"forensics|audit\s+(?:this|the)\s+(?:diff|patch|code|log))\b",
    _re.I,
)


def _is_review_or_forensics_prompt(prompt: str) -> bool:
    """Diff/code/PR review and log/traceback forensics are single-deliverable."""
    return bool(_DIFF_RE.search(prompt) or _REVIEW_RE.search(prompt))


async def _execute_proactive(
    request: ChatRequest,
    routing: RoutingResult,
    primitives: LLMPrimitives,
    state,
    start_time: float,
) -> ChatResponse | None:
    """Proactive parallel delegation for COMPLEX tasks.

    When parallel_execution feature is enabled and the task is classified as
    COMPLEX, asks the architect to decompose it into parallel-executable steps,
    then delegates via ProactiveDelegator for wave-based parallel execution.

    Returns None to fall through to standard flow if:
    - Feature not enabled
    - Task not COMPLEX
    - Architect already selected (avoids double-entry with _execute_delegated)
    - Plan parsing fails or produces < 2 steps
    """
    feats = features()
    if not feats.hs19_interface_contract and (feats.dispatch_plan or feats.dispatch_gate_shadow):
        # HS-19d: strictly flag-guarded; flags off never reaches this branch (byte-identical).
        dispatched = await _execute_dispatch(request, routing, primitives, state, start_time)
        if dispatched is not None:
            return dispatched
    if not (features().parallel_execution and request.real_mode):
        return None
    _force_role = getattr(request, "force_role", None)
    if getattr(request, "allow_delegation", None) is False or (
        _force_role and _force_role != "proactive_delegation"
    ):
        return None
    # INF-78 (OAB-1/OAB-7/OAB-8): a task_root-scoped request is ONE agentic call in a given
    # worktree (the AutoKernel planner/author/critic), and a context_bundle request asked
    # for the REPL loop over ITS bundle. This stage runs before mode selection, ignores
    # force_mode and is not scope-aware, so a prompt classified COMPLEX (a 35-75k-char
    # planner prompt easily is) would be answered by architect decomposition instead --
    # the caller's REPL loop, its bundle and OAB-8's scouts silently dropped. Both lanes
    # found this independently; the guard is the UNION (task_root OR context_bundle).
    if (getattr(request, "task_root", None) is not None
            or getattr(request, "context_bundle", None) is not None):
        return None

    from src.proactive_delegation import classify_task_complexity, TaskComplexity
    from src.proactive_delegation.complexity import has_architect_trigger

    # Long-context guard: a large embedded document (prompt or context) without an
    # explicit architect trigger in head/tail is single-pass reading/QA, not a
    # decomposition task.
    _ctx = request.context or ""
    if len(request.prompt) + len(_ctx) > 4000:
        _p = request.prompt
        _edge = _p[:600] + "\n" + _p[-600:] + "\n" + _ctx[:600] + "\n" + _ctx[-600:]
        if not has_architect_trigger(_edge):
            return None

    if _force_role != "proactive_delegation" and _is_review_or_forensics_prompt(
        f"{request.prompt}\n{_ctx}"
    ):
        if not has_architect_trigger(request.prompt):
            return None

    complexity, _signals = classify_task_complexity(request.prompt)
    if complexity != TaskComplexity.COMPLEX:
        return None

    # Avoid double-entry: if architect was already selected by routing, let
    # _execute_delegated() handle it (sequential TOON delegation path)
    initial_role = routing.routing_decision[0] if routing.routing_decision else "frontdoor"
    # coder_escalation is Decision-Model-routed; proactive decomposition hijacks
    # it at ~3x tokens for lower accuracy. Explicit force_role still wins.
    if (
        str(initial_role) in ("architect_general", "coder_escalation")
        and _force_role != "proactive_delegation"
    ):
        return None

    log.info(
        "Proactive delegation: COMPLEX task detected, requesting plan from architect",
        extra=task_extra(task_id=routing.task_id, stage="execute", mode="proactive"),
    )

    # Ask the planner to decompose into parallel steps. ARCHSWAP-20260927:
    # review/plan work stays on the 27B (resolve_planner_role, default
    # architect_critic); only escalation targets architect_general.
    from src.prompt_builders import build_task_decomposition_prompt

    planner_role = str(resolve_planner_role())

    plan_prompt = build_task_decomposition_prompt(
        request.prompt,
        request.context or "",
    )

    try:
        plan_json_str = await _request_plan_steps(primitives, plan_prompt, planner_role)
    except Exception as e:
        log.warning(
            "Proactive delegation: architect plan call failed: %s",
            e,
            extra=task_extra(
                task_id=routing.task_id,
                stage="execute",
                mode="proactive",
                error_type=type(e).__name__,
            ),
        )
        return None

    steps = await _decompose_plan_steps(plan_json_str, primitives=primitives, task_id=routing.task_id)
    if steps:
        _log_plan_steps_parsed(state, routing.task_id, steps)
    if not steps or len(steps) < 2:
        log.info(
            "Proactive delegation: plan has %d steps (need >= 2), falling through",
            len(steps),
            extra=task_extra(task_id=routing.task_id, stage="execute", mode="proactive"),
        )
        return None

    # Build TaskIR from parsed steps
    task_ir = canonicalize_task_ir({
        "task_id": routing.task_id,
        "task_type": routing.task_ir.get("task_type", "chat"),
        "objective": request.prompt[:TASK_IR_OBJECTIVE_LEN],
        "plan": {"steps": steps},
        "context_preview": request.context or "",
    })
    # Preserve untruncated prompt/context for specialist subtasks so diffs/files are never dropped.
    task_ir["full_prompt"] = request.prompt
    if request.context:
        task_ir["context_preview"] = request.context

    from src.proactive_delegation import ProactiveDelegator

    delegator = ProactiveDelegator(
        registry=state.registry,
        primitives=primitives,
        progress_logger=state.progress_logger,
        hybrid_router=state.hybrid_router,
    )

    try:
        result = await delegator.delegate(task_ir)
    except Exception as e:
        log.warning(
            "Proactive delegation: execution failed: %s",
            e,
            extra=task_extra(
                task_id=routing.task_id,
                stage="execute",
                mode="proactive",
                error_type=type(e).__name__,
            ),
        )
        return None

    answer = result.aggregated_output.strip() if result.aggregated_output else ""
    if not answer:
        return None

    elapsed = time.perf_counter() - start_time
    n_subtasks = len(result.subtask_results)
    state.increment_request(mock_mode=False, turns=1 + n_subtasks)

    if state.progress_logger:
        state.progress_logger.log_task_completed(
            task_id=routing.task_id,
            success=result.all_approved,
            details=f"Proactive delegation: {n_subtasks} subtasks, {elapsed:.3f}s",
            completion_meta={
                # The aggregate is a concatenation of specialist outputs, not
                # a final model call by the pipeline stage. Keep observed
                # contributors in lineage; do not attribute one as producer.
                "producer_role": None,
                "producer_stage": "proactive_delegation",
                "delegation_lineage": result.roles_used,
                "final_answer_role": None,
                **llm_completion_meta(primitives),
                # M-11a2b
                **work_completion_meta(answer=answer),
                # `all_approved=False` on an in-band `[ERROR: ...]` / empty
                # answer is a backend fact, not a quality one.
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
    delegation_events = getattr(result, "delegation_events", [])
    delegation_success = result.all_approved if delegation_events else None
    return ChatResponse(
        answer=answer,
        turns=1 + n_subtasks,
        tokens_used=primitives.total_tokens_generated,
        elapsed_seconds=elapsed,
        mock_mode=False,
        real_mode=True,
        cache_stats=cache_stats,
        routed_to="proactive_delegation",
        role_history=result.roles_used or [str(resolve_planner_role())],
        routing_strategy="proactive",
        mode="proactive",
        tokens_generated=primitives.total_tokens_generated,
        formalization_applied=routing.formalization_applied,
        tools_used=0,
        delegation_events=delegation_events,
        delegation_success=delegation_success,
        prompt_eval_ms=primitives.total_prompt_eval_ms,
        generation_ms=primitives.total_generation_ms,
        predicted_tps=primitives._last_predicted_tps,
        http_overhead_ms=primitives.total_http_overhead_ms,
        skills_retrieved=len(routing.skill_ids),
        skill_ids=routing.skill_ids,
    )
