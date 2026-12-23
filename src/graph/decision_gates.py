"""Decision gate helpers for orchestration graph nodes.

Implements binary state-transition decisions: escalation, retry, approval,
timeout skip, and end-result construction. Extracted from graph/helpers.py —
all callers continue to import from helpers via compatibility re-exports.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping

from pydantic_graph import End, GraphRunContext

from src.solo_isolation import get_strict_solo_role
from src.autopilot_core.anchoropt_boundary_guard import RAW_TOOL_GUARD as _ANCHOROPT_RAW_TOOL_GUARD
from src.autopilot_core.anchoropt_boundary_guard import guard_mode as _anchoropt_guard_mode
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
        log.warning(
            "Regeneration cap (%d failed turns) reached; refusing escalation",
            state.total_repl_failures,
        )
        return False

    # harness_failure_ratio_guard: a task whose turns mostly fail in the REPL/tools is a harness
    # problem, not a model-capability gap, so a bigger tier would not fix it.
    from src.features import features as _get_features

    if _get_features().harness_failure_ratio_guard and _harness_failure_ratio_tripped(state):
        state.artifacts["harness_suspect"] = True
        log.warning(
            "Harness failure ratio %d/%d turns >= %.1f; marking harness_suspect, refusing escalation",
            state.harness_repl_failures + state.harness_tool_failures,
            state.turns,
            HARNESS_FAILURE_RATIO,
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


# ---------------------------------------------------------------------------
# Shadow KnowLine gate logger (default OFF, fire-and-forget, never authoritative)
# ---------------------------------------------------------------------------
SHADOW_GRAMMAR = 'root ::= "escalate" | "retry" | "continue"'
SHADOW_ACTIONS = ("escalate", "retry", "continue")
SHADOW_URL = "http://127.0.0.1:8198/completion"
_SHADOW_QUEUE_MAX = 64
_SHADOW_BREAKER_THRESHOLD = 3
_SHADOW_BREAKER_COOLDOWN_S = 60.0


def shadow_knowline_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_GATE_SHADOW_KNOWLINE", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )


def shadow_state_snapshot(ctx: Ctx, error_category: Any, heuristic: str) -> dict[str, Any]:
    """Compact, frozen, side-effect-free state snapshot for the shadow call."""
    st = ctx.state
    cat = getattr(error_category, "value", error_category)
    return {
        "request_id": str(getattr(st, "task_id", "") or ""),
        "current_role": str(getattr(st, "current_role", "")),
        "turn": int(getattr(st, "turns", 0) or 0),
        "failure_category": str(cat),
        "consecutive_failures": int(getattr(st, "consecutive_failures", 0) or 0),
        "error": str(getattr(st, "last_error", "") or "")[:400],
        "heuristic_action": heuristic,
    }


def _default_shadow_transport(snapshot: dict[str, Any], timeout: float = 2.0) -> str:
    import urllib.request

    prompt = "Gate state: " + json.dumps(
        {k: v for k, v in snapshot.items() if k != "heuristic_action"}, sort_keys=True
    ) + "\nNext action (escalate|retry|continue): "
    body = json.dumps(
        {"prompt": prompt, "n_predict": 4, "temperature": 0.0, "grammar": SHADOW_GRAMMAR}
    ).encode()
    req = urllib.request.Request(SHADOW_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return str(json.loads(r.read()).get("content", "")).strip()


class ShadowGateLogger:
    """Bounded non-blocking queue + daemon worker + circuit breaker + JSONL pair log."""

    def __init__(
        self,
        transport: Callable[[dict[str, Any]], str] | None = None,
        log_path: str | Path | None = None,
        *,
        maxsize: int = _SHADOW_QUEUE_MAX,
        threshold: int = _SHADOW_BREAKER_THRESHOLD,
        cooldown_s: float = _SHADOW_BREAKER_COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
        autostart: bool = True,
    ) -> None:
        self._transport = transport or _default_shadow_transport
        self._log_path = Path(
            log_path
            or os.environ.get("ORCHESTRATOR_GATE_SHADOW_LOG", "logs/gate_shadow_knowline.jsonl")
        )
        self._q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=maxsize)
        self._threshold = threshold
        self._cooldown = cooldown_s
        self._clock = clock
        self._errors = 0
        self._open_until = 0.0
        self._lock = threading.Lock()
        self.dropped = 0
        self._autostart = autostart
        self._thread: threading.Thread | None = None

    def submit(self, snapshot: dict[str, Any]) -> bool:
        """Never blocks; drop-newest when full."""
        try:
            self._q.put_nowait(snapshot)
        except queue.Full:
            self.dropped += 1
            return False
        if self._autostart and self._thread is None:
            with self._lock:
                if self._thread is None:
                    self._thread = threading.Thread(
                        target=self._run, name="gate-shadow-knowline", daemon=True
                    )
                    self._thread.start()
        return True

    def breaker_open(self) -> bool:
        return self._clock() < self._open_until

    def _run(self) -> None:
        while True:
            self.process_one(self._q.get())

    def process_one(self, snap: dict[str, Any]) -> None:
        if self.breaker_open():
            return
        t0 = time.perf_counter()
        try:
            raw = str(self._transport(snap)).strip().lower()
            shadow = raw if raw in SHADOW_ACTIONS else None
            if shadow is None:
                raise ValueError("bad shadow output")
        except Exception:  # noqa: BLE001 - shadow must never raise
            self._errors += 1
            if self._errors >= self._threshold:
                self._open_until = self._clock() + self._cooldown
                self._errors = 0
            return
        self._errors = 0
        row = dict(snap)
        row.update(
            shadow_action=shadow,
            agreed=shadow == snap.get("heuristic_action"),
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            ts=datetime.now(timezone.utc).isoformat(),
        )
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        except Exception:  # noqa: BLE001
            log.debug("shadow gate log write failed", exc_info=True)


_SHADOW_LOGGER: ShadowGateLogger | None = None


def get_shadow_logger() -> ShadowGateLogger:
    global _SHADOW_LOGGER
    if _SHADOW_LOGGER is None:
        _SHADOW_LOGGER = ShadowGateLogger()
    return _SHADOW_LOGGER


def _shadow_wrap(fn: Callable[..., bool], positive: str, sink: ShadowGateLogger | None = None):
    """Wrap a heuristic gate; return value is always the heuristic's own."""

    def wrapped(ctx: Ctx, error_category: Any, *a: Any, **kw: Any) -> bool:
        result = fn(ctx, error_category, *a, **kw)
        try:
            snap = shadow_state_snapshot(ctx, error_category, positive if result else "continue")
            (sink or get_shadow_logger()).submit(snap)
        except Exception:  # noqa: BLE001
            pass
        return result

    return wrapped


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
    from src.verification.patch_verifier import (
        FAIL,
        INCONCLUSIVE,
        PatchParseError,
        parse_unified_diff,
    )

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


class TurnAction(str, Enum):
    """Outcome of post-turn escalation/retry evaluation (A2-10)."""

    END_OK = "end_ok"
    END_FAIL = "end_fail"
    RETRY = "retry"
    THINK_HARDER = "think_harder"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class TurnTransition:
    """Single-source-of-truth decision returned by ``decide_after_turn``."""

    action: TurnAction
    answer: str = ""
    escalate_role: Role | None = None


def _is_unrendered_tool_final(answer: str, tool_outputs: Any, invoked_tools: Any) -> str | None:
    """Return a reason when a FINAL answer is raw tool output / empty tag / raw CALL()."""
    a = (answer or "").strip()
    if a.startswith("[STDERR]"):
        return "raw tool stderr"
    if re.fullmatch(r"<answer>\s*</answer>", a, re.I):
        return "empty <answer></answer>"
    if re.match(r"""^CALL\(\s*["'][A-Za-z_][A-Za-z0-9_.:-]*["']""", a):
        return "raw CALL(...) text"
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", a, flags=re.I).strip()
    try:
        parsed = json.loads(candidate)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, list) and parsed and all(isinstance(item, dict) for item in parsed):
        search_keys = (
            {"title", "url"},
            {"title", "snippet"},
            {"title", "link"},
            {"url", "snippet"},
        )
        if all(any(keys <= item.keys() for keys in search_keys) for item in parsed):
            return "raw tool output"
    if isinstance(parsed, dict) and {"status", "tool", "results"} <= parsed.keys():
        return "raw tool output"
    if len(a) <= 160:
        return None
    raws: list[Any] = list(tool_outputs or [])
    raws += [getattr(inv, "result", None) for inv in (invoked_tools or [])]
    for r in raws:
        if r is None:
            continue
        cands = {str(r).strip()}
        if isinstance(r, (dict, list)):
            for kw in ({"indent": 2}, {}):
                try:
                    cands.add(json.dumps(r, **kw).strip())
                except (TypeError, ValueError):
                    pass
        try:
            from src.security.tool_output_envelope import strip_tool_output_envelope

            cands.add(strip_tool_output_envelope(str(r)).strip())
        except Exception:
            pass
        if a in cands:
            return "raw tool output"
    return None


def _salvage_on_repeated_nudges(ctx: Ctx, state: Any, artifacts: dict[str, Any]) -> str | None:
    """Wave CH-4: one bounded no-tools call to emit the final answer from prior work. Fail-open."""
    if os.environ.get("ORCHESTRATOR_REPL_NUDGE_SALVAGE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    try:
        primitives = getattr(ctx.deps, "primitives", None)
        if primitives is None or not callable(getattr(primitives, "llm_call", None)):
            return None
        get_deadline = getattr(primitives, "get_request_deadline_s", None)
        if callable(get_deadline):
            deadline = get_deadline()
            if isinstance(deadline, (int, float)) and not isinstance(deadline, bool) and (
                deadline - time.perf_counter() < 15.0
            ):
                return None
        last_output = str(getattr(state, "last_output", "") or "")[-3000:]
        last_code = str(getattr(state, "last_code", "") or "")[-3000:]
        repl = getattr(ctx.deps, "repl", None)
        shown: dict[str, Any] = {}
        for src_arts in (getattr(state, "artifacts", None), getattr(repl, "artifacts", None), artifacts):
            if isinstance(src_arts, dict):
                shown.update({k: v for k, v in src_arts.items() if not str(k).startswith("_")})
        art_text = repr(shown)[:3000] if shown else ""
        tool_text = ""
        tool_outs = getattr(repl, "_tool_outputs", None)
        if isinstance(tool_outs, (list, tuple)) and tool_outs:
            tool_text = "\n---\n".join(str(t) for t in tool_outs[-3:])[-2500:]
        if not last_output.strip() and not last_code.strip():
            turns = getattr(state, "history_turns", None)
            if isinstance(turns, (list, tuple)) and turns:
                tail = []
                for t in turns[-2:]:
                    if isinstance(t, dict):
                        tail.append(str(t.get("output", "") or "") + str(t.get("code", "") or ""))
                    else:
                        tail.append(
                            str(getattr(t, "output", "") or "") + str(getattr(t, "code", "") or "")
                        )
                last_output = "\n---\n".join(x for x in tail if x.strip())[-2000:]
        prompt = str(getattr(state, "prompt", "") or "")
        if not (last_output.strip() or last_code.strip() or art_text or tool_text or prompt.strip()):
            return None
        context = str(getattr(state, "context", "") or "")
        parts = [f"Task:\n{prompt}"]
        if context and len(context) <= 2000:
            parts.append(f"Context:\n{context}")
        if last_output.strip():
            parts.append(f"Your prior work (latest output):\n{last_output}")
        if last_code.strip():
            parts.append(f"Your prior code:\n{last_code}")
        if art_text:
            parts.append(f"Artifacts produced:\n{art_text}")
        if tool_text:
            parts.append(f"Tool outputs (unprinted):\n{tool_text}")
        parts.append(
            "Using your prior work above, emit ONLY the final answer or the complete runnable "
            "solution code. No REPL wrapper, no FINAL(...) boilerplate, no commentary."
        )
        from src.backends.repl_thinking_budget import thinking_controls_scope

        with thinking_controls_scope(enable_thinking=False):
            salvaged = primitives.llm_call(
                "\n\n".join(parts),
                role=str(state.current_role),
                n_tokens=2048,
                skip_suffix=True,
            )
        if not isinstance(salvaged, str):
            return None
        salvaged = salvaged.strip()
        if not salvaged or salvaged.startswith(("[ERROR:", "[FAILED:")):
            return None
        return salvaged
    except Exception:
        log.warning("Wave CH-4 nudge salvage failed; falling back to END_FAIL", exc_info=True)
        return None


def decide_after_turn(
    ctx: Ctx,
    output: str,
    error: str | None,
    is_final: bool,
    artifacts: dict[str, Any],
    *,
    escalate_to: Role | None,
    allow_nudge_escalation: bool = False,
    record_mitigation: bool = False,
    terminal: bool = False,
    hooks: Mapping[str, Callable[..., Any]] | None = None,
) -> TurnTransition:
    """Unified post-turn decision chain shared by all 6 LangGraph and pydantic_graph nodes (A2-10).

    Fixes the pre-A2-10 log bug where ``state.consecutive_failures = 0`` ran before
    logging ``Escalating after {n} failures`` (previously always logged 0).
    """
    from src.graph.answer_resolution import _resolve_answer
    from src.graph.error_classifier import classify_error as _classify_error
    from src.graph.observability import _log_escalation, _record_failure, _record_mitigation
    from src.graph.think_harder import _build_think_harder_config, _should_think_harder

    h = hooks or {}
    resolve_answer = h.get("_resolve_answer", _resolve_answer)
    classify_error = h.get("_classify_error", _classify_error)
    record_failure = h.get("_record_failure", _record_failure)
    record_mitigation_fn = h.get("_record_mitigation", _record_mitigation)
    log_escalation = h.get("_log_escalation", _log_escalation)
    admit_early_abort = h.get("_admit_early_abort_escalation", _admit_early_abort_escalation)
    should_think_harder = h.get("_should_think_harder", _should_think_harder)
    build_think_harder_config = h.get("_build_think_harder_config", _build_think_harder_config)
    should_escalate = h.get("_should_escalate", _should_escalate)
    should_retry = h.get("_should_retry", _should_retry)
    if get_strict_solo_role() is None and shadow_knowline_enabled():
        should_escalate = _shadow_wrap(should_escalate, "escalate")
        should_retry = _shadow_wrap(should_retry, "retry")
    add_evidence = h.get("_add_evidence", _add_evidence)
    repeated_nudge_failure = h.get("_repeated_nudge_failure")
    record_role_fn = h.get("_record_escalation_role")
    max_nudges = int(h.get("MAX_CONSECUTIVE_NUDGES", 3))

    def _record_target_role(target: Role) -> None:
        if record_role_fn is not None:
            record_role_fn(state, target)
        else:
            state.record_role(target)

    state = ctx.state
    state.artifacts.update(artifacts)

    if is_final:
        tool_outputs = artifacts.get("_tool_outputs", [])
        answer = resolve_answer(output, tool_outputs)
        _repl = getattr(getattr(ctx, "deps", None), "repl", None)
        _repl_inv = getattr(_repl, "_invoked_tools", None)
        _invoked = (
            _repl_inv
            if isinstance(_repl_inv, (list, tuple)) and _repl_inv
            else (artifacts.get("_invoked_tools") or state.artifacts.get("_invoked_tools"))
        )
        reason = _is_unrendered_tool_final(answer, tool_outputs, _invoked)
        _ao_sent = bool(state.artifacts.get("_raw_tool_final_nudge_sent"))
        _ao_budget = state.turns < state.max_turns
        _ao_fire = bool(reason) and _ao_budget and not _ao_sent
        _ao_active = _anchoropt_guard_mode() != "noop"
        _ao_outcome = (
            ("retry_emitted" if _ao_active else "noop_bypassed")
            if _ao_fire
            else "already_sent"
            if reason and _ao_sent
            else "budget_exhausted"
            if reason
            else "passed"
        )
        _ANCHOROPT_RAW_TOOL_GUARD.record(
            fired=_ao_fire, executed=_ao_fire and _ao_active, outcome=_ao_outcome
        )
        state.artifacts["_anchoropt_raw_tool_guard"] = _ANCHOROPT_RAW_TOOL_GUARD.snapshot()
        if _ao_fire and _ao_active:
            state.artifacts["_raw_tool_final_nudge_sent"] = True
            artifacts["_raw_tool_final_nudge_sent"] = True
            a = answer.strip()
            state.last_output = a[-2000:] if a.startswith("[STDERR]") else a[:2000]
            state.last_error = (
                f"FINAL() received {reason} instead of a synthesized answer. Read the tool output above "
                "and call FINAL(...) with a concise synthesized answer (inside <answer>...</answer> if requested)."
            )
            return TurnTransition(action=TurnAction.RETRY)
        if record_mitigation and state.escalation_count > 0:
            prev_role = state.role_history[-2] if len(state.role_history) > 1 else "unknown"
            record_mitigation_fn(ctx, prev_role, str(state.current_role))
        return TurnTransition(action=TurnAction.END_OK, answer=answer)

    if error:
        if artifacts.get("_context_budget_exhausted") or _is_infra_failure(artifacts):
            return TurnTransition(action=TurnAction.END_FAIL, answer=error)

        state.consecutive_failures += 1
        state.last_error = error
        state.last_output = output
        error_cat = classify_error(error)
        record_failure(ctx, error_cat, error)

        if (
            not terminal
            and escalate_to is not None
            and error_cat == ErrorCategory.EARLY_ABORT
            and admit_early_abort(ctx)
        ):
            state.escalation_count += 1
            state.consecutive_failures = 0
            from_role = str(state.current_role)
            _record_target_role(escalate_to)
            log_escalation(ctx, from_role, str(escalate_to), f"Early abort: {error[:100]}")
            return TurnTransition(action=TurnAction.ESCALATE, escalate_role=escalate_to)

        if should_think_harder(ctx, error_cat):
            state.think_harder_attempted = True
            state.think_harder_config = build_think_harder_config(state)
            log.info("Think-harder triggered at %s", state.current_role)
            return TurnTransition(action=TurnAction.THINK_HARDER)

        if (
            not terminal
            and escalate_to is not None
            and should_escalate(ctx, error_cat, escalate_to)
        ):
            if state.think_harder_attempted:
                state.think_harder_succeeded = False
            n_failures = state.consecutive_failures
            state.escalation_count += 1
            state.consecutive_failures = 0
            state.think_harder_attempted = False
            from_role = str(state.current_role)
            _record_target_role(escalate_to)
            log_escalation(
                ctx,
                from_role,
                str(escalate_to),
                f"Escalating after {n_failures} failures",
            )
            return TurnTransition(action=TurnAction.ESCALATE, escalate_role=escalate_to)

        if should_retry(ctx, error_cat):
            return TurnTransition(action=TurnAction.RETRY)

        if terminal:
            add_evidence(ctx, "explore_fallback", -0.3)
            return TurnTransition(
                action=TurnAction.END_FAIL,
                answer=f"[FAILED: Terminal role {state.current_role}: {error}]",
            )
        return TurnTransition(action=TurnAction.END_FAIL, answer=f"[FAILED: {error}]")

    if not allow_nudge_escalation:
        state.consecutive_failures = 0
    state.last_output = output
    if state.think_harder_attempted and state.think_harder_succeeded is None:
        state.think_harder_succeeded = True

    nudge = artifacts.get("_nudge")
    if nudge:
        state.consecutive_nudges += 1
        state.last_error = nudge
        if state.consecutive_nudges >= max_nudges:
            state.consecutive_failures += 1
            state.consecutive_nudges = 0
            if allow_nudge_escalation and escalate_to is not None:
                # Repeated no-progress turns exhaust retries for roles that opt in.
                state.consecutive_failures = max(
                    state.consecutive_failures, getattr(ctx.deps.config, "max_retries", 2)
                )
                error_cat = classify_error(nudge)
                if error_cat in ctx.deps.config.no_escalate_categories:
                    error_cat = ErrorCategory.LOGIC
                if should_escalate(ctx, error_cat, escalate_to):
                    state.escalation_count += 1
                    state.consecutive_failures = 0
                    from_role = str(state.current_role)
                    _record_target_role(escalate_to)
                    log_escalation(
                        ctx,
                        from_role,
                        str(escalate_to),
                        f"Escalating after {max_nudges} repeated nudges",
                    )
                    return TurnTransition(action=TurnAction.ESCALATE, escalate_role=escalate_to)
            salvaged = _salvage_on_repeated_nudges(ctx, state, artifacts)
            if salvaged:
                return TurnTransition(action=TurnAction.END_OK, answer=salvaged)
            msg = (
                repeated_nudge_failure(state.current_role, nudge)
                if repeated_nudge_failure is not None
                else f"[FAILED: {state.current_role} repeated nudge: {nudge}]"
            )
            return TurnTransition(action=TurnAction.END_FAIL, answer=msg)
    else:
        state.consecutive_failures = 0
        state.consecutive_nudges = 0
        state.last_error = ""
    return TurnTransition(action=TurnAction.RETRY)
