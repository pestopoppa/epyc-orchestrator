"""EV-10c — single-artifact admission prefilter (CORE pattern, intake-888).

Before a candidate skill, insight, or prompt fragment reaches the expensive
EV-10a paired per-suite gate (``scripts/autopilot/skill_efficacy.py``), re-attempt
ONLY the originating failure task(s) with ONLY that candidate artifact in
context; admit to EV-10a iff ``candidate_success_rate > pre_artifact_baseline_rate``.

Design invariants (fail-closed):
  1. **Isolated single-artifact context**: constructs a frozen evaluation context
     carrying ONLY the single candidate artifact (stripping/rejecting stacked or
     co-bundled artifacts and unrelated tasks so credit attribution is pure).
  2. **Originating-failure-only scope**: evaluates strictly on the originating
     failure task ID, bounding prefilter cost to ``n_rollouts`` (default 1,
     configurable for noisy tasks) instead of a full paired suite.
  3. **Strict improvement rule**: ``candidate_success_rate > pre_artifact_baseline_rate``.
     Ties (``delta == 0.0``), regressions (``delta < 0.0``), NaN/non-finite
     rates, empty content, missing originating task, task/artifact mismatch,
     and rollout errors all reject fail-closed before ever reaching EV-10a.
  4. **Explicit non-authoritative boundary**: ``admitted_to_ev10a=True`` NEVER
     approves deployment; it emits an admission ticket handing off to
     ``authoritative_gate="EV-10a"``.
  5. **Batch savings telemetry**: ``PrefilterBatchSummary`` quantifies rejected
     junk and ``full_suite_rollouts_avoided``.
  6. **Structured audit log sink**: optional JSONL sink using schema
     ``epyc.eval.ev10c_prefilter.v1``.

Pure module: zero live inference, zero network calls.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

ArtifactKind = Literal["skill", "insight", "prompt_fragment"]
AuthoritativeGate = Literal["EV-10a"]

EV10C_AUDIT_SCHEMA = "epyc.eval.ev10c_prefilter.v1"
AUTHORITATIVE_GATE: AuthoritativeGate = "EV-10a"
VALID_ARTIFACT_KINDS: frozenset[str] = frozenset({"skill", "insight", "prompt_fragment"})
DEFAULT_N_ROLLOUTS = 1
DEFAULT_PAIRED_SUITE_ROLLOUTS = 600

# Metadata keys that could smuggle co-bundled artifacts or unrelated tasks into a rollout.
_EXTRANEOUS_ARTIFACT_KEYS: frozenset[str] = frozenset(
    {
        "co_bundled_artifacts",
        "stacked_artifacts",
        "extra_artifacts",
        "other_artifacts",
        "bundled_artifacts",
        "injected_artifacts",
        "additional_artifacts",
        "context_artifacts",
        "prior_artifacts",
        "skills",
        "insights",
        "prompt_fragments",
        "unrelated_tasks",
        "extra_tasks",
        "additional_tasks",
        "suite_tasks",
        "eval_suites",
        "eval_tasks",
    }
)

__all__ = [
    "AUTHORITATIVE_GATE",
    "ArtifactKind",
    "AuthoritativeGate",
    "CandidateArtifact",
    "DEFAULT_N_ROLLOUTS",
    "DEFAULT_PAIRED_SUITE_ROLLOUTS",
    "EV10C_AUDIT_SCHEMA",
    "IsolatedPrefilterContext",
    "PrefilterAdmissionTicket",
    "PrefilterBatchSummary",
    "PrefilterDecision",
    "PrefilterRolloutResult",
    "SingleArtifactAdmissionPrefilter",
    "VALID_ARTIFACT_KINDS",
    "append_audit_record",
    "audit_record_to_decision",
    "build_audit_record",
    "build_isolated_context",
    "read_audit_log",
    "validate_candidate",
]


@dataclass(frozen=True)
class CandidateArtifact:
    """Candidate skill, insight, or prompt fragment proposed for EV-10c prefiltering."""

    artifact_id: str
    kind: ArtifactKind
    content: str
    originating_task_id: str
    pre_artifact_baseline_rate: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrefilterRolloutResult:
    """Single isolated rollout outcome on the originating failure task."""

    task_id: str
    artifact_id: str
    passed: bool
    score: float
    elapsed_ms: float
    error: str | None = None


@dataclass(frozen=True)
class IsolatedPrefilterContext:
    """Clean single-artifact, originating-task-only rollout context.

    ``artifacts`` is guaranteed to contain strictly one entry:
    ``((artifact_id, artifact_kind, artifact_content),)``.
    ``allowed_task_ids`` is guaranteed to contain strictly ``(task_id,)``.
    """

    task_id: str
    artifact_id: str
    artifact_kind: ArtifactKind
    artifact_content: str
    artifacts: tuple[tuple[str, ArtifactKind, str], ...]
    allowed_task_ids: tuple[str, ...]
    rollout_index: int = 0
    n_rollouts: int = DEFAULT_N_ROLLOUTS
    sanitized_metadata: dict[str, Any] = field(default_factory=dict)
    stripped_extraneous_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrefilterAdmissionTicket:
    """Non-authoritative handoff ticket emitted when EV-10c admits to EV-10a."""

    artifact_id: str
    artifact_kind: ArtifactKind
    originating_task_id: str
    candidate_success_rate: float
    baseline_success_rate: float
    delta: float
    rollouts_executed: int
    isolated_context_enforced: bool
    authoritative_gate: AuthoritativeGate = AUTHORITATIVE_GATE
    deployment_approved: bool = False
    requires_ev10a_paired_gate: bool = True


@dataclass(frozen=True)
class PrefilterDecision:
    """EV-10c single-artifact prefilter decision (never authoritative for deployment)."""

    artifact_id: str
    admitted_to_ev10a: bool
    reason: str
    candidate_success_rate: float
    baseline_success_rate: float
    delta: float
    rollouts_executed: int
    isolated_context_enforced: bool
    authoritative_gate: AuthoritativeGate = AUTHORITATIVE_GATE

    def to_ev10a_ticket(self, candidate: CandidateArtifact) -> PrefilterAdmissionTicket | None:
        """Emit an EV-10a handoff ticket iff admitted; never approves deployment."""
        if not self.admitted_to_ev10a:
            return None
        return PrefilterAdmissionTicket(
            artifact_id=self.artifact_id,
            artifact_kind=candidate.kind,
            originating_task_id=candidate.originating_task_id.strip(),
            candidate_success_rate=self.candidate_success_rate,
            baseline_success_rate=self.baseline_success_rate,
            delta=self.delta,
            rollouts_executed=self.rollouts_executed,
            isolated_context_enforced=self.isolated_context_enforced,
            authoritative_gate=AUTHORITATIVE_GATE,
            deployment_approved=False,
            requires_ev10a_paired_gate=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "admitted_to_ev10a": self.admitted_to_ev10a,
            "reason": self.reason,
            "candidate_success_rate": _json_safe_float(self.candidate_success_rate),
            "baseline_success_rate": _json_safe_float(self.baseline_success_rate),
            "delta": _json_safe_float(self.delta),
            "rollouts_executed": self.rollouts_executed,
            "isolated_context_enforced": self.isolated_context_enforced,
            "authoritative_gate": self.authoritative_gate,
        }


@dataclass(frozen=True)
class PrefilterBatchSummary:
    """Batch filtering & CORE cost-savings telemetry."""

    total_candidates: int
    admitted: int
    rejected: int
    rejection_rate: float
    rollouts_executed: int
    full_suite_rollouts_avoided: int
    paired_suite_rollouts_per_candidate: int = DEFAULT_PAIRED_SUITE_ROLLOUTS
    net_rollouts_saved: int = 0
    admitted_artifact_ids: tuple[str, ...] = ()
    rejected_artifact_ids: tuple[str, ...] = ()
    decisions: tuple[PrefilterDecision, ...] = ()
    authoritative_gate: AuthoritativeGate = AUTHORITATIVE_GATE

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_candidates": self.total_candidates,
            "admitted": self.admitted,
            "rejected": self.rejected,
            "rejection_rate": self.rejection_rate,
            "rollouts_executed": self.rollouts_executed,
            "full_suite_rollouts_avoided": self.full_suite_rollouts_avoided,
            "paired_suite_rollouts_per_candidate": self.paired_suite_rollouts_per_candidate,
            "net_rollouts_saved": self.net_rollouts_saved,
            "admitted_artifact_ids": list(self.admitted_artifact_ids),
            "rejected_artifact_ids": list(self.rejected_artifact_ids),
            "authoritative_gate": self.authoritative_gate,
            "decisions": [d.to_dict() for d in self.decisions],
        }


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json_safe_float(value: float) -> float | None:
    return float(value) if _is_finite_number(value) else None


def _safe_float_for_decision(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return float("nan")


def validate_candidate(candidate: CandidateArtifact) -> str | None:
    """Return a fail-closed rejection reason if ``candidate`` is malformed, else None."""
    if not isinstance(candidate, CandidateArtifact):
        return "invalid_candidate_type"
    if not isinstance(candidate.artifact_id, str) or not candidate.artifact_id.strip():
        return "missing_artifact_id"
    if candidate.kind not in VALID_ARTIFACT_KINDS:
        return f"invalid_artifact_kind:{candidate.kind!r}"
    if not isinstance(candidate.content, str) or not candidate.content.strip():
        return "empty_artifact_content"
    if not isinstance(candidate.originating_task_id, str) or not candidate.originating_task_id.strip():
        return "missing_originating_task_id"
    rate = candidate.pre_artifact_baseline_rate
    if not _is_finite_number(rate):
        return "nonfinite_baseline_rate"
    if not (0.0 <= float(rate) <= 1.0):
        return f"out_of_range_baseline_rate:{rate}"
    if candidate.metadata is not None and not isinstance(candidate.metadata, Mapping):
        return "invalid_metadata_type"
    from src.autopilot_core.data_admission_guard import (
        check_training_row_admission,
        has_external_dataset_provenance,
    )

    provenance_probe: dict[str, Any] = {"task_id": candidate.originating_task_id}
    if candidate.metadata:
        provenance_probe["metadata"] = dict(candidate.metadata)
    if has_external_dataset_provenance(provenance_probe):
        admission = check_training_row_admission(provenance_probe, require_spdx=True)
        if not admission.admitted:
            return f"data_admission_quarantined:{','.join(admission.reasons)}"
    return None


def build_isolated_context(
    candidate: CandidateArtifact,
    *,
    rollout_index: int = 0,
    n_rollouts: int = DEFAULT_N_ROLLOUTS,
    extra_artifacts: Sequence[Any] | None = None,
    extra_tasks: Sequence[str] | None = None,
) -> IsolatedPrefilterContext:
    """Construct a clean context carrying ONLY ``candidate`` and its originating task.

    Any stacked/co-bundled artifacts or unrelated tasks present in ``candidate.metadata``,
    ``extra_artifacts``, or ``extra_tasks`` are stripped and recorded in
    ``stripped_extraneous_keys``.
    """
    reason = validate_candidate(candidate)
    if reason is not None:
        raise ValueError(f"cannot build isolated context for invalid candidate: {reason}")

    clean_task_id = candidate.originating_task_id.strip()
    clean_artifact_id = candidate.artifact_id.strip()
    raw_meta = dict(candidate.metadata) if isinstance(candidate.metadata, Mapping) else {}

    stripped: list[str] = []
    sanitized_meta: dict[str, Any] = {}
    for key in sorted(raw_meta):
        if key in _EXTRANEOUS_ARTIFACT_KEYS:
            stripped.append(key)
        else:
            sanitized_meta[key] = raw_meta[key]

    if extra_artifacts:
        stripped.append("extra_artifacts_arg")
    if extra_tasks:
        stripped.append("extra_tasks_arg")

    return IsolatedPrefilterContext(
        task_id=clean_task_id,
        artifact_id=clean_artifact_id,
        artifact_kind=candidate.kind,
        artifact_content=candidate.content,
        artifacts=((clean_artifact_id, candidate.kind, candidate.content),),
        allowed_task_ids=(clean_task_id,),
        rollout_index=rollout_index,
        n_rollouts=n_rollouts,
        sanitized_metadata=sanitized_meta,
        stripped_extraneous_keys=tuple(stripped),
    )


def _verify_context_isolation(
    ctx: IsolatedPrefilterContext,
    candidate: CandidateArtifact,
) -> bool:
    """Verify the context strictly contains only the candidate artifact and task."""
    expected_aid = candidate.artifact_id.strip()
    expected_tid = candidate.originating_task_id.strip()
    return (
        isinstance(ctx, IsolatedPrefilterContext)
        and len(ctx.artifacts) == 1
        and ctx.artifacts[0] == (expected_aid, candidate.kind, candidate.content)
        and ctx.artifact_id == expected_aid
        and ctx.artifact_kind == candidate.kind
        and ctx.artifact_content == candidate.content
        and ctx.task_id == expected_tid
        and ctx.allowed_task_ids == (expected_tid,)
        and not any(k in ctx.sanitized_metadata for k in _EXTRANEOUS_ARTIFACT_KEYS)
    )


def _validate_rollout_result(
    result: Any,
    candidate: CandidateArtifact,
) -> str | None:
    """Validate a runner outcome fail-closed against the isolated candidate + task."""
    if not isinstance(result, PrefilterRolloutResult):
        return "invalid_rollout_result_type"
    if result.task_id != candidate.originating_task_id.strip():
        return f"rollout_task_mismatch:expected={candidate.originating_task_id.strip()},got={result.task_id}"
    if result.artifact_id != candidate.artifact_id.strip():
        return f"rollout_artifact_mismatch:expected={candidate.artifact_id.strip()},got={result.artifact_id}"
    if result.error is not None and str(result.error).strip() != "":
        return f"rollout_error:{result.error}"
    if not isinstance(result.passed, bool):
        return "invalid_rollout_passed_type"
    if not _is_finite_number(result.score):
        return "nonfinite_rollout_score"
    if not _is_finite_number(result.elapsed_ms) or float(result.elapsed_ms) < 0.0:
        return "invalid_rollout_elapsed_ms"
    return None


def _rollout_to_dict(result: PrefilterRolloutResult) -> dict[str, Any]:
    return {
        "task_id": result.task_id,
        "artifact_id": result.artifact_id,
        "passed": result.passed,
        "score": _json_safe_float(result.score),
        "elapsed_ms": _json_safe_float(result.elapsed_ms),
        "error": result.error,
    }


def build_audit_record(
    candidate: CandidateArtifact,
    decision: PrefilterDecision,
    *,
    isolated_context: IsolatedPrefilterContext | None = None,
    rollout_results: Sequence[PrefilterRolloutResult] = (),
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable audit record conforming to ``epyc.eval.ev10c_prefilter.v1``."""
    ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
    content_bytes = candidate.content.encode("utf-8") if isinstance(candidate.content, str) else b""
    return {
        "schema": EV10C_AUDIT_SCHEMA,
        "timestamp_utc": ts,
        "artifact_id": decision.artifact_id,
        "artifact_kind": candidate.kind if isinstance(candidate.kind, str) else str(candidate.kind),
        "originating_task_id": (
            candidate.originating_task_id.strip()
            if isinstance(candidate.originating_task_id, str)
            else ""
        ),
        "admitted_to_ev10a": decision.admitted_to_ev10a,
        "authoritative_gate": decision.authoritative_gate,
        "reason": decision.reason,
        "candidate_success_rate": _json_safe_float(decision.candidate_success_rate),
        "baseline_success_rate": _json_safe_float(decision.baseline_success_rate),
        "delta": _json_safe_float(decision.delta),
        "rollouts_executed": decision.rollouts_executed,
        "isolated_context_enforced": decision.isolated_context_enforced,
        "stripped_extraneous_keys": (
            list(isolated_context.stripped_extraneous_keys)
            if isolated_context is not None
            else []
        ),
        "content_sha256": hashlib.sha256(content_bytes).hexdigest(),
        "rollout_results": [_rollout_to_dict(r) for r in rollout_results],
    }


def append_audit_record(path: Path | str, record: Mapping[str, Any]) -> None:
    """Append one strict JSON line (``allow_nan=False``) to the audit log sink."""
    if record.get("schema") != EV10C_AUDIT_SCHEMA:
        raise ValueError(
            f"unexpected audit record schema {record.get('schema')!r}; expected {EV10C_AUDIT_SCHEMA!r}"
        )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), sort_keys=True, separators=(",", ":"), allow_nan=False)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_audit_log(path: Path | str) -> list[dict[str, Any]]:
    """Read and validate all ``epyc.eval.ev10c_prefilter.v1`` records from a JSONL file."""
    target = Path(path)
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict) or record.get("schema") != EV10C_AUDIT_SCHEMA:
                raise ValueError(
                    f"{target}:{lineno}: invalid schema {record.get('schema') if isinstance(record, dict) else type(record).__name__!r}"
                )
            records.append(record)
    return records


def audit_record_to_decision(record: Mapping[str, Any]) -> PrefilterDecision:
    """Reconstruct a ``PrefilterDecision`` from an ``epyc.eval.ev10c_prefilter.v1`` record."""
    if record.get("schema") != EV10C_AUDIT_SCHEMA:
        raise ValueError(f"unsupported schema {record.get('schema')!r}")
    gate = record.get("authoritative_gate")
    if gate != AUTHORITATIVE_GATE:
        raise ValueError(f"invalid authoritative_gate {gate!r}; must be {AUTHORITATIVE_GATE!r}")

    def _to_float(val: Any) -> float:
        return float(val) if val is not None else float("nan")

    return PrefilterDecision(
        artifact_id=str(record["artifact_id"]),
        admitted_to_ev10a=bool(record["admitted_to_ev10a"]),
        reason=str(record["reason"]),
        candidate_success_rate=_to_float(record.get("candidate_success_rate")),
        baseline_success_rate=_to_float(record.get("baseline_success_rate")),
        delta=_to_float(record.get("delta")),
        rollouts_executed=int(record["rollouts_executed"]),
        isolated_context_enforced=bool(record["isolated_context_enforced"]),
        authoritative_gate=AUTHORITATIVE_GATE,
    )


class SingleArtifactAdmissionPrefilter:
    """EV-10c CORE-pattern single-artifact prefilter sitting in front of EV-10a.

    Re-attempts ONLY the originating failure task with ONLY the single candidate
    artifact in context, admitting to EV-10a iff ``candidate_success_rate``
    strictly exceeds ``pre_artifact_baseline_rate`` (plus ``min_delta``).
    """

    def __init__(
        self,
        *,
        n_rollouts: int = DEFAULT_N_ROLLOUTS,
        min_delta: float = 0.0,
        paired_suite_rollouts_per_candidate: int = DEFAULT_PAIRED_SUITE_ROLLOUTS,
        reject_if_extraneous_bundled: bool = False,
        audit_log_path: Path | str | None = None,
    ) -> None:
        self.n_rollouts = n_rollouts
        self.min_delta = min_delta
        self.paired_suite_rollouts_per_candidate = paired_suite_rollouts_per_candidate
        self.reject_if_extraneous_bundled = reject_if_extraneous_bundled
        self.audit_log_path = Path(audit_log_path) if audit_log_path is not None else None

    def evaluate(
        self,
        candidate: CandidateArtifact,
        runner: Callable[[IsolatedPrefilterContext], PrefilterRolloutResult],
        *,
        n_rollouts: int | None = None,
        audit_log_path: Path | str | None = None,
        extra_artifacts: Sequence[Any] | None = None,
        extra_tasks: Sequence[str] | None = None,
    ) -> PrefilterDecision:
        """Prefilter one candidate artifact on its originating failure task only."""
        effective_n = self.n_rollouts if n_rollouts is None else n_rollouts
        sink_path = self.audit_log_path if audit_log_path is None else Path(audit_log_path)
        baseline_rate = _safe_float_for_decision(
            getattr(candidate, "pre_artifact_baseline_rate", float("nan"))
        )
        aid = (
            candidate.artifact_id.strip()
            if isinstance(getattr(candidate, "artifact_id", None), str)
            else ""
        )

        def _finalize(
            decision: PrefilterDecision,
            *,
            ctx: IsolatedPrefilterContext | None = None,
            rollouts: Sequence[PrefilterRolloutResult] = (),
        ) -> PrefilterDecision:
            if sink_path is not None:
                record = build_audit_record(
                    candidate,
                    decision,
                    isolated_context=ctx,
                    rollout_results=rollouts,
                )
                append_audit_record(sink_path, record)
            return decision

        def _reject(
            reason: str,
            *,
            candidate_rate: float = 0.0,
            rollouts_executed: int = 0,
            isolated: bool = True,
            ctx: IsolatedPrefilterContext | None = None,
            rollouts: Sequence[PrefilterRolloutResult] = (),
        ) -> PrefilterDecision:
            delta = (
                candidate_rate - baseline_rate
                if _is_finite_number(candidate_rate) and _is_finite_number(baseline_rate)
                else float("nan")
            )
            return _finalize(
                PrefilterDecision(
                    artifact_id=aid,
                    admitted_to_ev10a=False,
                    reason=reason,
                    candidate_success_rate=candidate_rate,
                    baseline_success_rate=baseline_rate,
                    delta=delta,
                    rollouts_executed=rollouts_executed,
                    isolated_context_enforced=isolated,
                    authoritative_gate=AUTHORITATIVE_GATE,
                ),
                ctx=ctx,
                rollouts=rollouts,
            )

        if not _is_finite_number(self.min_delta) or float(self.min_delta) < 0.0:
            return _reject("invalid_min_delta")

        if not isinstance(effective_n, int) or isinstance(effective_n, bool) or effective_n < 1:
            return _reject(f"invalid_n_rollouts:{effective_n!r}")

        if not callable(runner):
            return _reject("invalid_rollout_runner")

        validation_err = validate_candidate(candidate)
        if validation_err is not None:
            return _reject(validation_err)

        first_ctx = build_isolated_context(
            candidate,
            rollout_index=0,
            n_rollouts=effective_n,
            extra_artifacts=extra_artifacts,
            extra_tasks=extra_tasks,
        )
        if self.reject_if_extraneous_bundled and first_ctx.stripped_extraneous_keys:
            return _reject(
                "rejected_cobundled_artifacts:" + ",".join(first_ctx.stripped_extraneous_keys),
                ctx=first_ctx,
            )

        if not _verify_context_isolation(first_ctx, candidate):
            return _reject("context_isolation_verification_failed", isolated=False, ctx=first_ctx)

        executed: list[PrefilterRolloutResult] = []
        last_ctx = first_ctx
        for idx in range(effective_n):
            ctx = (
                first_ctx
                if idx == 0
                else build_isolated_context(
                    candidate,
                    rollout_index=idx,
                    n_rollouts=effective_n,
                    extra_artifacts=extra_artifacts,
                    extra_tasks=extra_tasks,
                )
            )
            last_ctx = ctx
            if not _verify_context_isolation(ctx, candidate):
                return _reject(
                    "context_isolation_verification_failed",
                    rollouts_executed=len(executed),
                    isolated=False,
                    ctx=ctx,
                    rollouts=executed,
                )
            try:
                res = runner(ctx)
            except Exception as exc:
                err_result = PrefilterRolloutResult(
                    task_id=ctx.task_id,
                    artifact_id=ctx.artifact_id,
                    passed=False,
                    score=0.0,
                    elapsed_ms=0.0,
                    error=f"{type(exc).__name__}:{exc}",
                )
                executed.append(err_result)
                return _reject(
                    f"rollout_exception:{type(exc).__name__}:{exc}",
                    rollouts_executed=len(executed),
                    ctx=ctx,
                    rollouts=executed,
                )

            result_err = _validate_rollout_result(res, candidate)
            if isinstance(res, PrefilterRolloutResult):
                executed.append(res)
            if result_err is not None:
                return _reject(
                    result_err,
                    rollouts_executed=len(executed),
                    ctx=ctx,
                    rollouts=executed,
                )

        candidate_rate = sum(1 for r in executed if r.passed) / len(executed)
        delta = candidate_rate - baseline_rate

        if delta < 0.0:
            return _reject(
                f"regression:candidate_rate={candidate_rate:.4f}<baseline={baseline_rate:.4f}"
                f"(delta={delta:+.4f})",
                candidate_rate=candidate_rate,
                rollouts_executed=len(executed),
                ctx=last_ctx,
                rollouts=executed,
            )
        if delta == 0.0:
            return _reject(
                f"no_improvement_tie:candidate_rate={candidate_rate:.4f}==baseline={baseline_rate:.4f}",
                candidate_rate=candidate_rate,
                rollouts_executed=len(executed),
                ctx=last_ctx,
                rollouts=executed,
            )
        if delta <= float(self.min_delta):
            return _reject(
                f"below_min_delta:delta={delta:+.4f}<=min_delta={float(self.min_delta):.4f}",
                candidate_rate=candidate_rate,
                rollouts_executed=len(executed),
                ctx=last_ctx,
                rollouts=executed,
            )

        decision = PrefilterDecision(
            artifact_id=aid,
            admitted_to_ev10a=True,
            reason=(
                f"admitted_to_ev10a:delta={delta:+.4f}"
                f"({baseline_rate:.4f}->{candidate_rate:.4f})"
            ),
            candidate_success_rate=candidate_rate,
            baseline_success_rate=baseline_rate,
            delta=delta,
            rollouts_executed=len(executed),
            isolated_context_enforced=True,
            authoritative_gate=AUTHORITATIVE_GATE,
        )
        return _finalize(decision, ctx=last_ctx, rollouts=executed)

    def evaluate_batch(
        self,
        candidates: Sequence[CandidateArtifact],
        runner: Callable[[IsolatedPrefilterContext], PrefilterRolloutResult],
        *,
        n_rollouts: int | None = None,
        paired_suite_rollouts_per_candidate: int | None = None,
        audit_log_path: Path | str | None = None,
    ) -> PrefilterBatchSummary:
        """Evaluate a batch of candidate artifacts and compute CORE rollout savings."""
        suite_cost = (
            self.paired_suite_rollouts_per_candidate
            if paired_suite_rollouts_per_candidate is None
            else paired_suite_rollouts_per_candidate
        )
        if not isinstance(suite_cost, int) or isinstance(suite_cost, bool) or suite_cost < 0:
            raise ValueError(
                f"paired_suite_rollouts_per_candidate must be a non-negative int, got {suite_cost!r}"
            )

        decisions: list[PrefilterDecision] = []
        admitted_ids: list[str] = []
        rejected_ids: list[str] = []
        total_rollouts = 0

        for candidate in candidates:
            decision = self.evaluate(
                candidate,
                runner,
                n_rollouts=n_rollouts,
                audit_log_path=audit_log_path,
            )
            decisions.append(decision)
            total_rollouts += decision.rollouts_executed
            if decision.admitted_to_ev10a:
                admitted_ids.append(decision.artifact_id)
            else:
                rejected_ids.append(decision.artifact_id)

        total = len(decisions)
        admitted_count = len(admitted_ids)
        rejected_count = len(rejected_ids)
        rejection_rate = (rejected_count / total) if total > 0 else 0.0
        full_suite_avoided = rejected_count * suite_cost
        net_saved = full_suite_avoided - total_rollouts

        return PrefilterBatchSummary(
            total_candidates=total,
            admitted=admitted_count,
            rejected=rejected_count,
            rejection_rate=rejection_rate,
            rollouts_executed=total_rollouts,
            full_suite_rollouts_avoided=full_suite_avoided,
            paired_suite_rollouts_per_candidate=suite_cost,
            net_rollouts_saved=net_saved,
            admitted_artifact_ids=tuple(admitted_ids),
            rejected_artifact_ids=tuple(rejected_ids),
            decisions=tuple(decisions),
            authoritative_gate=AUTHORITATIVE_GATE,
        )
