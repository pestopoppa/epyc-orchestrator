"""Decision gate helpers for orchestration graph nodes.

Implements binary state-transition decisions: escalation, retry, approval,
timeout skip, and end-result construction. Extracted from graph/helpers.py —
all callers continue to import from helpers via compatibility re-exports.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from pydantic_graph import End, GraphRunContext

from src.escalation import ErrorCategory
from src.graph.escalation_helpers import detect_role_cycle as _detect_role_cycle_impl
from src.graph.observability import _add_evidence
from src.graph.state import TaskDeps, TaskResult, TaskState
from src.graph.think_harder import _update_think_harder_stats
from src.roles import Role

log = logging.getLogger(__name__)

Ctx = GraphRunContext[TaskState, TaskDeps]


def _check_ev_depth_escalation_gate(ctx: Ctx, next_tier: Role | None = None) -> bool:
    """TOC-CMP-9: expected-value depth escalation gate hook (default off).

    Zero behavior change and zero artifact mutations when
    ``features().ev_depth_escalation_gate`` is False.
    """
    from src.features import features as _get_features

    if not getattr(_get_features(), "ev_depth_escalation_gate", False):
        return True

    resolved_tier = next_tier
    if resolved_tier is None:
        raw_role = getattr(ctx.state, "current_role", None)
        role_obj = raw_role if isinstance(raw_role, Role) else Role.from_string(str(raw_role or ""))
        if role_obj is not None:
            resolved_tier = role_obj.escalates_to()

    from src.graph.depth_escalation_gate import evaluate_ctx_depth_escalation_gate

    return evaluate_ctx_depth_escalation_gate(ctx, next_tier=resolved_tier).admitted


def _admit_early_abort_escalation(ctx: Ctx) -> bool:
    """Apply the shared budget and role-cycle gate for first-strike aborts.

    Early aborts intentionally bypass the retry-count threshold, but they may
    not bypass escalation admission controls. This predicate is side-effect
    free so both graph engines can preserve their existing fallthrough path
    when admission is denied.
    """
    state = ctx.state
    if state.escalation_count >= ctx.deps.config.max_escalations:
        return False
    # harness_failure_ratio_guard also covers first-strike aborts (they bypass _should_escalate).
    from src.features import features as _get_features

    if _get_features().harness_failure_ratio_guard and _harness_failure_ratio_tripped(state):
        return False
    if _detect_role_cycle_impl(state.role_history):
        return False
    return _check_ev_depth_escalation_gate(ctx)


def _is_infra_failure(artifacts: dict) -> bool:
    """True when this turn's ``error`` is an in-band backend/infra sentinel.

    ``_execute_turn`` (``graph/helpers.py::_backend_infra_sentinel``) tags
    ``artifacts["_infra_failure"]`` when the raw LLM-call output IS the
    orchestrator's own ``[ERROR: ...]`` string (a placement/admission timeout,
    a circuit-open refusal, a dead connection, ...) rather than genuine model
    text -- the backend denied the call before generation started. Every
    caller MUST check this FIRST, before ``_classify_error``/``_should_retry``/
    ``_should_escalate``, and end the turn immediately with ``error`` passed
    through VERBATIM (never wrapped as ``[FAILED: ...]``, which would erase
    the ``[ERROR: ...]`` prefix ``_annotate_error`` classifies into the right
    HTTP status). No retry, no escalation: the denial is a resource-contention
    fact about the host, not a capability gap a different role fixes by being
    "smarter" -- escalating just re-queues the same wait against the same
    held region.
    """
    return bool(artifacts.get("_infra_failure"))


def _regeneration_cap_reached(ctx: Ctx) -> bool:
    """True when the task-wide failed-turn budget (code regenerations) is spent."""
    cap = getattr(ctx.deps.config, "max_regenerations", 0)
    return isinstance(cap, int) and cap > 0 and ctx.state.total_repl_failures >= cap


HARNESS_FAILURE_RATIO = 0.5
HARNESS_FAILURE_MIN_TURNS = 4


def _harness_failure_ratio_tripped(state: TaskState) -> bool:
    """True when REPL+tool failures / turns >= 0.5 over >= 4 turns (pure; no flag check)."""
    turns = state.turns
    if turns < HARNESS_FAILURE_MIN_TURNS:
        return False
    failures = state.harness_repl_failures + state.harness_tool_failures
    return failures / turns >= HARNESS_FAILURE_RATIO


def _should_escalate(
    ctx: Ctx,
    error_category: ErrorCategory,
    next_tier: Role | None,
) -> bool:
    """Determine if we should escalate (vs retry or fail)."""
    cfg = ctx.deps.config
    state = ctx.state

    if _regeneration_cap_reached(ctx):
        log.warning("Regeneration cap (%d failed turns) reached; refusing escalation",
                    state.total_repl_failures)
        return False

    # harness_failure_ratio_guard: a task whose turns mostly fail in the REPL/tools is a harness
    # problem, not a model-capability gap, so a bigger tier would not fix it.
    from src.features import features as _get_features

    if _get_features().harness_failure_ratio_guard and _harness_failure_ratio_tripped(state):
        state.artifacts["harness_suspect"] = True
        log.warning(
            "Harness failure ratio %d/%d turns >= %.1f; marking harness_suspect, refusing escalation",
            state.harness_repl_failures + state.harness_tool_failures, state.turns, HARNESS_FAILURE_RATIO,
        )
        return False

    # Format errors never escalate
    if error_category in cfg.no_escalate_categories:
        return False

    # Schema errors: escalate only after retries and on capability-gap signature.
    if error_category == ErrorCategory.SCHEMA:
        if next_tier is None:
            return False
        if state.escalation_count >= cfg.max_escalations:
            return False
        if state.consecutive_failures < cfg.max_retries:
            return False
        lower = (state.last_error or "").lower()
        parser_patterns = (
            "json decode",
            "expecting value",
            "unterminated string",
            "trailing comma",
            "invalid json",
            "parse error",
        )
        if any(p in lower for p in parser_patterns):
            return False
        capability_patterns = (
            "schema mismatch",
            "validation failed",
            "does not conform",
            "required property",
            "invalid type",
            "enum",
            "oneof",
            "anyof",
            "allof",
        )
        if not any(p in lower for p in capability_patterns):
            return False
        return _check_ev_depth_escalation_gate(ctx, next_tier)

    # No target to escalate to
    if next_tier is None:
        return False

    # Max escalations reached
    if state.escalation_count >= cfg.max_escalations:
        return False

    # Cross-chain cycle detection: block A→B→A→B bouncing
    if _detect_role_cycle_impl(state.role_history):
        log.warning(
            "Escalation cycle detected, refusing escalation: %s",
            state.role_history[-6:],
        )
        return False

    # Retries exhausted → escalate
    if state.consecutive_failures < cfg.max_retries:
        return False
    return _check_ev_depth_escalation_gate(ctx, next_tier)


def _should_retry(ctx: Ctx, error_category: ErrorCategory) -> bool:
    """Determine if we should retry with the same role."""
    # Timeout retries are high-cost and commonly non-productive in current
    # infra path (e.g., repeated 90s frontdoor timeouts). Fail fast so
    # escalation/benchmark logic can move on.
    if error_category == ErrorCategory.TIMEOUT:
        return False
    if _regeneration_cap_reached(ctx):
        return False
    cfg = ctx.deps.config
    return ctx.state.consecutive_failures < cfg.max_retries


def _check_approval_gate(
    ctx: Ctx,
    from_role: str,
    to_role: str,
    reason: str,
) -> bool:
    """Check approval gate before escalation. Returns True if approved."""
    from src.features import features as _get_features

    if not _get_features().approval_gates:
        return True

    from src.graph.approval_gate import request_approval_for_escalation, ApprovalDecision

    decision = request_approval_for_escalation(ctx, from_role, to_role, reason)
    return decision == ApprovalDecision.APPROVE


_FENCED_PATCH_RE = re.compile(r"```(?:diff|patch)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_HUNK_MARKER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", re.MULTILINE)


def _extract_candidate_patch_for_pre_gate(state: TaskState) -> tuple[str | None, bool]:
    """Extract a candidate unified diff for EV-21 pre-gate evaluation.

    Returns ``(patch_text, is_explicit)``. Explicit artifact keys or fenced
    ````diff``/````patch`` blocks return ``is_explicit=True`` so malformed diffs
    still fail closed; plain non-diff prose returns ``(None, False)`` so
    non-patch escalations are never falsely gated.
    """
    artifacts = state.artifacts if isinstance(state.artifacts, dict) else {}
    for key in ("candidate_patch", "patch", "diff"):
        if key in artifacts and isinstance(artifacts[key], str):
            return artifacts[key], True

    for text in (state.last_output, state.last_code):
        if not isinstance(text, str) or not text.strip():
            continue
        fenced = _FENCED_PATCH_RE.search(text)
        if fenced is not None:
            return fenced.group(1), True
        lines = text.splitlines()
        has_old = any(line.startswith("--- ") for line in lines)
        has_new = any(line.startswith("+++ ") for line in lines)
        for idx, line in enumerate(lines):
            if (
                line.startswith("diff --git ")
                or (has_old and has_new and line.startswith("--- "))
                or _HUNK_MARKER_RE.match(line)
            ):
                return "\n".join(lines[idx:]), False

    return None, False


def _resolve_patch_base_tree(ctx: Ctx) -> Any:
    """Resolve the base tree mapping or directory path for EV-21 pre-gate checks."""
    artifacts = ctx.state.artifacts if isinstance(ctx.state.artifacts, dict) else {}
    for key in ("patch_base_tree", "base_tree", "repo_root", "worktree"):
        if key in artifacts and artifacts[key] is not None:
            return artifacts[key]

    repl = getattr(ctx.deps, "repl", None)
    if repl is not None:
        for candidate in (
            getattr(repl, "working_dir", None),
            getattr(repl, "workspace_root", None),
            getattr(getattr(repl, "config", None), "working_dir", None),
        ):
            if isinstance(candidate, (str, Path)) and str(candidate).strip():
                p = Path(candidate)
                if p.is_dir():
                    return p
    return None


def _check_coder_escalation_patch_pre_gate(ctx: Ctx) -> dict[str, Any] | None:
    """EV-21 (EV-12): execution-free static patch pre-gate before coder_escalation.

    Gated behind ``features().patch_pre_gate_dispatch`` (default OFF in test and
    prod). When OFF, returns ``None`` immediately with zero pre-gate calls and
    byte-identical legacy dispatch.

    When ON, evaluates any candidate patch via ``evaluate_patch_pre_gate``:
      * provably-broken patch (``FAIL`` / ``should_escalate=False`` or fail-closed
        gate error): logs a structured skip record (``skipped_inference=True``,
        ``gate_reasons``, ``role="coder_escalation"``), stores it in
        ``ctx.state.artifacts["patch_pre_gate"]``, and returns the skip dict so
        the caller terminates WITHOUT invoking the ``coder_escalation`` LLM.
      * clean or inconclusive patch (``should_escalate=True``): records pass
        telemetry and returns ``None`` so dispatch proceeds normally.
    """
    from src.features import features as _get_features

    if not _get_features().patch_pre_gate_dispatch:
        return None

    patch_text, _is_explicit = _extract_candidate_patch_for_pre_gate(ctx.state)
    if patch_text is None:
        return None

    from src.verification.patch_pre_gate import PreGateSignal, evaluate_patch_pre_gate
    from src.verification.patch_verifier import FAIL, INCONCLUSIVE, PatchParseError, parse_unified_diff

    artifacts = ctx.state.artifacts if isinstance(ctx.state.artifacts, dict) else {}
    base_tree = _resolve_patch_base_tree(ctx)
    run_lint = bool(artifacts.get("patch_pre_gate_run_lint", False))
    use_git = bool(artifacts.get("patch_pre_gate_use_git", True))

    signal: PreGateSignal
    try:
        if base_tree is None:
            if not patch_text.strip():
                signal = evaluate_patch_pre_gate(
                    patch_text,
                    {},
                    run_lint=run_lint,
                    use_git=False,
                    candidate_ref=ctx.state.task_id or None,
                )
            else:
                try:
                    file_patches = parse_unified_diff(patch_text)
                except PatchParseError:
                    # Malformed diff is provably non-viable regardless of base tree.
                    signal = evaluate_patch_pre_gate(
                        patch_text,
                        {},
                        run_lint=run_lint,
                        use_git=False,
                        candidate_ref=ctx.state.task_id or None,
                    )
                else:
                    if file_patches and all(fp.is_new for fp in file_patches):
                        signal = evaluate_patch_pre_gate(
                            patch_text,
                            {},
                            run_lint=run_lint,
                            use_git=False,
                            candidate_ref=ctx.state.task_id or None,
                        )
                    else:
                        signal = PreGateSignal(
                            verdict=INCONCLUSIVE,
                            certificate_type=None,
                            reason=(
                                "static verdict INCONCLUSIVE: base tree unresolved for "
                                "modifying patch — proceeding to coder-escalation inference"
                            ),
                            should_escalate=True,
                        )
        else:
            effective_use_git = use_git and not isinstance(base_tree, Mapping)
            signal = evaluate_patch_pre_gate(
                patch_text,
                base_tree,
                run_lint=run_lint,
                use_git=effective_use_git,
                candidate_ref=ctx.state.task_id or None,
            )
    except Exception as exc:
        signal = PreGateSignal(
            verdict=FAIL,
            certificate_type="gate_error",
            reason=f"patch_pre_gate fail-closed error: {type(exc).__name__}: {exc}",
            should_escalate=False,
        )

    role_name = str(Role.CODER_ESCALATION)
    gate_reasons: list[str] = []
    if signal.certificate_type:
        gate_reasons.append(f"certificate:{signal.certificate_type}")
    if signal.reason:
        gate_reasons.append(signal.reason)

    if (not signal.should_escalate) or signal.verdict == FAIL:
        skip_record: dict[str, Any] = {
            "event": "patch_pre_gate_skip",
            "role": role_name,
            "task_id": ctx.state.task_id,
            "turns": ctx.state.turns,
            "skipped_inference": True,
            "verdict": signal.verdict,
            "certificate_type": signal.certificate_type,
            "gate_reasons": gate_reasons,
            "reason": signal.reason,
            "should_escalate": False,
            "report_id": signal.report_id,
            "verdict_summary": signal.verdict_summary,
        }
        ctx.state.artifacts["patch_pre_gate"] = skip_record
        ctx.state.artifacts["patch_pre_gate_skipped"] = True
        log.warning(
            "EV-21 patch_pre_gate skipped %s inference: %s",
            role_name,
            json.dumps(skip_record, sort_keys=True),
            extra={
                "patch_pre_gate": skip_record,
                "skipped_inference": True,
                "gate_reasons": gate_reasons,
                "role": role_name,
            },
        )
        return skip_record

    ctx.state.artifacts["patch_pre_gate"] = {
        "event": "patch_pre_gate_pass",
        "role": role_name,
        "task_id": ctx.state.task_id,
        "turns": ctx.state.turns,
        "skipped_inference": False,
        "verdict": signal.verdict,
        "certificate_type": signal.certificate_type,
        "gate_reasons": gate_reasons,
        "reason": signal.reason,
        "should_escalate": True,
        "report_id": signal.report_id,
        "verdict_summary": signal.verdict_summary,
    }
    return None


def _timeout_skip(ctx: Ctx, error_msg: str) -> bool:
    """Check if a timeout error should result in a SKIP (optional gate)."""
    # For now, check if the error mentions an optional gate
    cfg = ctx.deps.config
    for gate in cfg.optional_gates:
        if gate in error_msg.lower():
            return True
    return False


def _make_end_result(ctx: Ctx, answer: str, success: bool) -> End[TaskResult]:
    """Create an End node with a TaskResult."""
    quality_monitor = ctx.state.compaction_quality_monitor
    if quality_monitor is not None:
        quality_monitor.record_task_outcome(
            answer,
            repl_mode=ctx.state.repl_executions > 0,
        )
        from src.graph.compaction_telemetry import emit_compaction_quality_record

        emit_compaction_quality_record(
            quality_monitor,
            event="task_outcome",
            task_id=ctx.state.task_id,
            session_id=getattr(ctx.state, "session_id", "") or ctx.state.task_id,
            turn=ctx.state.turns,
            role=getattr(ctx.state, "current_role", "") or "",
        )

    try:  # TOC-SP-6 trajectory artifact finalize (default off; no-op and never raises)
        from src.graph import trajectory_artifact

        trajectory_artifact.finalize(ctx.state, answer, success)
    except Exception:
        pass
    repl = ctx.deps.repl
    tool_outputs = []
    tools_used = 0
    if repl and hasattr(repl, "artifacts"):
        tool_outputs = repl.artifacts.get("_tool_outputs", [])
    if repl and hasattr(repl, "_tool_invocations"):
        tools_used = repl._tool_invocations

    # Record outcome evidence
    _add_evidence(ctx, "success" if success else "failure", 0.5 if success else -0.5)
    _update_think_harder_stats(ctx)
    ws = ctx.state.workspace_state
    if isinstance(ws, dict):
        ws.setdefault("decisions", []).append(
            {
                "id": f"d{ctx.state.turns}",
                "text": answer[:180],
                "rationale": "success" if success else "failure",
            }
        )
        if len(ws["decisions"]) > 12:
            ws["decisions"] = ws["decisions"][-12:]
        ws["updated_at"] = datetime.now(timezone.utc).isoformat()

    return End(
        TaskResult(
            answer=answer,
            success=success,
            role_history=list(ctx.state.role_history),
            tool_outputs=tool_outputs,
            tools_used=tools_used,
            turns=ctx.state.turns,
            delegation_events=list(ctx.state.delegation_events),
        )
    )
