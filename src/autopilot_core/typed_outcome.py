"""Typed eval outcomes, canonical SHA-256 suite digests, and descriptive stratified regression.

Implements ``EV-TYPED-OUTCOME`` (``intake-2791`` / nanoeval patterns) cleanly on top
of EPYC's existing measurement-guard and clean-room statistics infrastructure:

1. **Typed outcomes with structured error classes:** Every attempt is classified as
   ``passed``, ``failed``, or ``errored`` (never silently folding infrastructure or
   verifier errors into ``failed``). Errored attempts are excluded from pass-rate
   denominators and tallied by structured ``error_class`` and coarse bucket.
   Aligns with ``measurement_guards.py`` and ETR-1: ``DISPOSITION_TASK_FAILED``
   (agent/model failure) stays in the denominator as ``failed``, whereas
   ``DISPOSITION_INFRA_FAILED`` and ``DISPOSITION_SCORING_FAILED`` (and legacy
   unstamped ``error=True`` rows) are ``errored`` and excluded.
2. **Canonical SHA-256 suite digest:** Deterministic order-independent SHA-256 over
   sorted canonical task definitions (task IDs, prompts/hashes, expected/oracle,
   verifier config) plus optional pinned source metadata, stamped onto run records
   with an explicit mismatch warning / strict refusal guard on cross-run comparisons.
3. **Descriptive stratified exact one-sided regression report + per-task Fisher call:**
   - Per-task exact one-sided Fisher test over the 2x2 ``passed``/``failed`` counts
     (errored attempts excluded), classifying each task as ``lost``, ``gained``, or
     ``unchanged`` at declared ``alpha``.
   - Exact stratified one-sided test (exact Cochran-Mantel-Haenszel hypergeometric
     convolution across matched strata) so a single lost task does not by itself
     trigger an overall regression call.
   - Explicitly marked ``decision_authority="descriptive_only"`` and
     ``gate_class="futility_only"`` pending ``OP-ABSEQ`` / ``OP-PQP`` /
     ``OP-ALPHAWIN``; never alters existing formal accept/reject gates.

Stdlib + internal pure-math dependencies only. No inference, no network, no I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from src.autopilot_core.measurement_guards import (
    CANDIDATE_CRASH,
    DISPOSITION_INFRA_FAILED,
    DISPOSITION_SCORING_FAILED,
    DISPOSITION_TASK_FAILED,
    infra_failure_reason,
)
from src.llm_primitives.stat_tests import (
    exact_prob_le_alpha,
    fisher_exact_one_sided,
    fisher_minimum_p_floor,
    stratified_exact_one_sided,
)

__all__ = [
    "DECISION_AUTHORITY",
    "DEFAULT_ALPHA",
    "ERROR_CLASSES",
    "ERROR_CLASS_BUCKET",
    "GATE_CLASS",
    "INFRA_REASON_TO_ERROR_CLASS",
    "OUTCOME_ERRORED",
    "OUTCOME_FAILED",
    "OUTCOME_PASSED",
    "PENDING_OPERATOR_DECISIONS",
    "PROVENANCE_CLASS_TO_ERROR_CLASS",
    "REPORT_SCHEMA",
    "SUITE_DIGEST_SCHEMA",
    "TASK_DIGEST_SCHEMA",
    "VALID_OUTCOMES",
    "RunOutcomeSummary",
    "RunRecord",
    "SuiteDigestMismatchError",
    "TaskOutcomeCounts",
    "TypedAttempt",
    "build_run_record",
    "canonical_json",
    "check_suite_digest_match",
    "classify_attempt_outcome",
    "classify_error_class",
    "classify_task_fisher",
    "descriptive_stratified_regression_report",
    "format_suite_ref",
    "format_typed_outcome_summary",
    "normalize_error_class",
    "normalize_outcome",
    "parse_suite_ref",
    "stamp_run_record_suite_digest",
    "suite_definition_sha256",
    "suite_task_digests",
    "summarize_attempts",
    "task_definition_sha256",
]

# ── Governance & schema constants ────────────────────────────────────────────

REPORT_SCHEMA = "epyc.typed_outcome_regression.v1"
SUITE_DIGEST_SCHEMA = "epyc-suite-digest-v1"
TASK_DIGEST_SCHEMA = "epyc-task-digest-v1"

DECISION_AUTHORITY = "descriptive_only"
GATE_CLASS = "futility_only"
PENDING_OPERATOR_DECISIONS: tuple[str, ...] = ("OP-ABSEQ", "OP-PQP", "OP-ALPHAWIN")
GOVERNANCE_NOTE = (
    "Descriptive / futility-only stratified regression report (intake-2791). "
    "Must not be used as a formal accept/reject gate until OP-ABSEQ, OP-PQP, "
    "and OP-ALPHAWIN are decided."
)

DEFAULT_ALPHA = 0.05

# ── Outcome & error-class taxonomy ───────────────────────────────────────────

OUTCOME_PASSED = "passed"
OUTCOME_FAILED = "failed"
OUTCOME_ERRORED = "errored"
VALID_OUTCOMES = frozenset({OUTCOME_PASSED, OUTCOME_FAILED, OUTCOME_ERRORED})

_OUTCOME_ALIASES: dict[str, str] = {
    "pass": OUTCOME_PASSED,
    "passed": OUTCOME_PASSED,
    "fail": OUTCOME_FAILED,
    "failed": OUTCOME_FAILED,
    "error": OUTCOME_ERRORED,
    "errored": OUTCOME_ERRORED,
}

# Canonical structured error classes unifying EPYC's measurement_guards reasons
# and intake-2791 (nanoeval) failure classes.
ERROR_CLASSES: tuple[str, ...] = (
    "timeout",
    "agent_timeout",
    "verifier_timeout",
    "infra",
    "environment",
    "sandbox_error",
    "verifier",
    "parse_error",
    "budget",
    "cancelled",
    "internal",
    "unknown_error",
)
VALID_ERROR_CLASSES = frozenset(ERROR_CLASSES)

_ERROR_CLASS_ALIASES: dict[str, str] = {
    "infrastructure": "infra",
    "infra_failed": "infra",
    "transport": "infra",
    "network": "infra",
    "sandbox": "sandbox_error",
    "container": "sandbox_error",
    "isolation": "sandbox_error",
    "parse": "parse_error",
    "parse_failed": "parse_error",
    "unparseable": "parse_error",
    "scoring_failed": "verifier",
    "scoring_unavailable": "verifier",
    "scoring_error": "verifier",
    "verifier_limit": "verifier_timeout",
    "agent_out_of_memory": "environment",
    "oom": "environment",
    "unscheduled": "infra",
    "unknown": "unknown_error",
    "unclassified": "unknown_error",
}

ERROR_CLASS_BUCKET: dict[str, str] = {
    "timeout": "timeout",
    "agent_timeout": "timeout",
    "verifier_timeout": "timeout",
    "infra": "infrastructure",
    "environment": "infrastructure",
    "sandbox_error": "sandbox",
    "verifier": "verifier",
    "parse_error": "parse",
    "budget": "budget",
    "cancelled": "cancelled",
    "internal": "internal",
    "unknown_error": "unknown",
}

# Total map over measurement_guards.INFRA_FAILURE_REASONS.
INFRA_REASON_TO_ERROR_CLASS: dict[str, str] = {
    "connect_error": "infra",
    "connection_error": "infra",
    "connect_timeout": "timeout",
    "read_timeout": "timeout",
    "write_timeout": "timeout",
    "pool_timeout": "timeout",
    "socket_timeout": "timeout",
    "timeout": "timeout",
    "request_error": "infra",
    "http_status": "infra",
    "invalid_json": "parse_error",
    "api_unreachable_after_backoff": "infra",
    "deadline_starved": "budget",
    "forced_role_fallback": "infra",
    "inband_error": "infra",
    "empty_response": "infra",
    "answer_without_generation": "infra",
    "eval_backend_drain_unproven": "infra",
    "eval_orphan_contamination": "infra",
    "eval_batch_failure": "infra",
    "eval_no_progress_timeout": "timeout",
    "eval_cancelled_after_no_progress_timeout": "cancelled",
    "eval_cancelled_after_backend_drain_failure": "cancelled",
    "context_overflow": "infra",
    "server_error": "infra",
    "lock_unavailable": "infra",
    "admission_denied": "infra",
    "contention_denied": "infra",
    "role_parked": "infra",
    "vision_unavailable": "infra",
    "oom": "environment",
    "legacy_error_text_match": "infra",
}

# Total map over measurement_guards.INFRA_PROVENANCE_CLASSES.
PROVENANCE_CLASS_TO_ERROR_CLASS: dict[str, str] = {
    "client_transport_timeout": "timeout",
    "admission_timeout": "timeout",
    "admission_denied": "infra",
    "placement_timeout": "timeout",
    "backend_request_rejected": "infra",
    "backend_timeout": "timeout",
    "backend_failure": "infra",
    "circuit_open": "infra",
    "inband_error": "infra",
    "slot_erase_timeout": "timeout",
    "lock_unavailable": "infra",
    "region_lock_timeout": "timeout",
    "context_overflow": "infra",
    "role_parked": "infra",
    "eval_harness_failure": "infra",
    "vision_unavailable": "infra",
}

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_REF_HEX_RE = re.compile(r"^[0-9a-f]{8,64}$")


def normalize_outcome(raw: Any) -> str:
    """Normalize an outcome token to ``passed``, ``failed``, or ``errored``."""
    text = str(raw or "").strip().lower()
    mapped = _OUTCOME_ALIASES.get(text)
    if mapped is None:
        raise ValueError(
            f"invalid attempt outcome {raw!r}; expected one of passed/failed/errored (or pass/fail/error)"
        )
    return mapped


def normalize_error_class(raw: Any) -> str:
    """Normalize an error-class token to a canonical ``ERROR_CLASSES`` entry."""
    text = str(raw or "").strip().lower()
    if not text:
        return "unknown_error"
    if text in VALID_ERROR_CLASSES:
        return text
    if text in _ERROR_CLASS_ALIASES:
        return _ERROR_CLASS_ALIASES[text]
    if text in INFRA_REASON_TO_ERROR_CLASS:
        return INFRA_REASON_TO_ERROR_CLASS[text]
    if text in PROVENANCE_CLASS_TO_ERROR_CLASS:
        return PROVENANCE_CLASS_TO_ERROR_CLASS[text]
    return "unknown_error"


def classify_error_class(
    *,
    error_class: Any = None,
    disposition: Any = None,
    infra_reason: Any = None,
    failure_provenance: Mapping[str, Any] | None = None,
    error: Any = None,
) -> str:
    """Deterministically map structural failure fields onto a canonical ``ErrorClass``.

    Precedence:
      1. Explicit ``error_class`` (if recognized or canonical).
      2. ``failure_provenance["class"]`` (epyc.failure_provenance.v1).
      3. Structural ``infra_reason`` (measurement_guards.INFRA_FAILURE_REASONS).
      4. ``DISPOSITION_SCORING_FAILED`` -> ``parse_error`` / ``verifier_timeout`` / ``verifier``.
      5. ``measurement_guards.infra_failure_reason`` over error text (with timeout refinement).
      6. Structured error-text keyword hints (sandbox / verifier / parse / budget / cancelled / internal).
      7. Fallback ``"unknown_error"``.
    """
    explicit = str(error_class or "").strip().lower()
    if explicit:
        mapped = normalize_error_class(explicit)
        if mapped != "unknown_error" or explicit in ("unknown", "unknown_error", "unclassified"):
            return mapped

    if isinstance(failure_provenance, Mapping):
        prov_cls = str(failure_provenance.get("class") or "").strip().lower()
        if prov_cls in PROVENANCE_CLASS_TO_ERROR_CLASS:
            return PROVENANCE_CLASS_TO_ERROR_CLASS[prov_cls]
        if prov_cls:
            mapped_prov = normalize_error_class(prov_cls)
            if mapped_prov != "unknown_error":
                return mapped_prov

    reason_text = str(infra_reason or "").strip().lower()
    if reason_text:
        if reason_text in INFRA_REASON_TO_ERROR_CLASS:
            return INFRA_REASON_TO_ERROR_CLASS[reason_text]
        if reason_text in PROVENANCE_CLASS_TO_ERROR_CLASS:
            return PROVENANCE_CLASS_TO_ERROR_CLASS[reason_text]
        mapped_reason = normalize_error_class(reason_text)
        if mapped_reason != "unknown_error":
            return mapped_reason

    disp = str(disposition or "").strip().lower()
    err_text = "" if error is None or isinstance(error, bool) else str(error).strip()
    err_lower = err_text.lower()

    if disp == DISPOSITION_SCORING_FAILED:
        if any(tok in err_lower for tok in ("timeout", "timed out")):
            return "verifier_timeout"
        if any(tok in err_lower for tok in ("parse", "unparseable", "jsondecode", "invalid_json")):
            return "parse_error"
        return "verifier"

    if err_lower:
        if "verifier_timeout" in err_lower or ("verifier" in err_lower and "timeout" in err_lower):
            return "verifier_timeout"
        if "agent_timeout" in err_lower:
            return "agent_timeout"
        if any(
            tok in err_lower
            for tok in ("sandbox", "bwrap", "bubblewrap", "cgroup", "landlock", "seccomp", "container")
        ):
            return "sandbox_error"
        if any(tok in err_lower for tok in ("cancelled", "canceled", "keyboardinterrupt", "aborted")):
            return "cancelled"
        if any(tok in err_lower for tok in ("budget", "deadline_starved", "quota exceeded")):
            return "budget"
        if any(
            tok in err_lower
            for tok in (
                "no space left on device",
                "out of memory",
                "oom_kill",
                "environment setup",
            )
        ):
            return "environment"
        if any(
            tok in err_lower
            for tok in (
                "parse_error",
                "parse_fail",
                "unparseable",
                "jsondecodeerror",
                "invalid_json",
                "expecting value: line",
            )
        ):
            return "parse_error"
        if any(tok in err_lower for tok in ("scoring_unavailable", "scoring_error", "verifier")):
            return "verifier"

    if err_text:
        mg_reason = infra_failure_reason(None, error=err_text)
        if mg_reason is not None and mg_reason != CANDIDATE_CRASH:
            if mg_reason in ("inband_error", "legacy_error_text_match") and (
                "timeout" in err_lower or "timed out" in err_lower
            ):
                return "timeout"
            mapped_mg = INFRA_REASON_TO_ERROR_CLASS.get(mg_reason)
            if mapped_mg is not None:
                return mapped_mg

    if disp == DISPOSITION_INFRA_FAILED:
        return "infra"

    if err_lower and any(
        tok in err_lower
        for tok in (
            "not supported between instances",
            "typeerror",
            "attributeerror",
            "keyerror",
            "runtimeerror",
            "assertionerror",
            "traceback",
            "internal error",
        )
    ):
        return "internal"

    return "unknown_error"


def classify_attempt_outcome(
    *,
    outcome: Any = None,
    correct: Any = None,
    disposition: Any = None,
    error: Any = None,
    error_detail: Any = None,
    infra_reason: Any = None,
    failure_provenance: Mapping[str, Any] | None = None,
    error_class: Any = None,
) -> tuple[str, str | None]:
    """Classify a single eval attempt into ``(outcome, error_class)``.

    Returns ``("passed", None)``, ``("failed", None)``, or
    ``("errored", canonical_error_class)``.

    ETR-1 alignment:
      * ``DISPOSITION_TASK_FAILED`` is quality-admissible (agent/model failure)
        and classifies as ``("failed", None)``.
      * ``DISPOSITION_INFRA_FAILED`` and ``DISPOSITION_SCORING_FAILED`` carry
        no quality signal and classify as ``("errored", error_class)``.
      * Pre-ETR-1 rows with absent/``scored`` disposition and a truthy ``error``
        field classify as ``("errored", error_class)`` so infrastructure faults
        are never folded into ``failed``.
    """
    err_signal = error_detail if (isinstance(error, bool) and error and error_detail) else error
    if err_signal is None and error_detail:
        err_signal = error_detail

    if outcome is not None and str(outcome).strip():
        norm = normalize_outcome(outcome)
        if norm == OUTCOME_ERRORED:
            cls = classify_error_class(
                error_class=error_class,
                disposition=disposition,
                infra_reason=infra_reason,
                failure_provenance=failure_provenance,
                error=err_signal,
            )
            return OUTCOME_ERRORED, cls
        return norm, None

    disp = str(disposition or "").strip().lower()
    if disp in (DISPOSITION_INFRA_FAILED, DISPOSITION_SCORING_FAILED):
        cls = classify_error_class(
            error_class=error_class,
            disposition=disp,
            infra_reason=infra_reason,
            failure_provenance=failure_provenance,
            error=err_signal,
        )
        return OUTCOME_ERRORED, cls

    if disp == DISPOSITION_TASK_FAILED:
        return OUTCOME_FAILED, None

    # Scored or legacy unstamped disposition: an active error flag excludes the row.
    has_error = bool(error) if isinstance(error, bool) else bool(str(error or "").strip())
    if has_error:
        cls = classify_error_class(
            error_class=error_class,
            disposition=disp or None,
            infra_reason=infra_reason,
            failure_provenance=failure_provenance,
            error=err_signal,
        )
        return OUTCOME_ERRORED, cls

    return (OUTCOME_PASSED if bool(correct) else OUTCOME_FAILED), None


# ── Core dataclasses ─────────────────────────────────────────────────────────


def _canonical_task_key(task_id: str, suite: str) -> str:
    tid = str(task_id).strip()
    su = str(suite).strip()
    if not su:
        return tid
    if tid.startswith(f"{su}/") or tid.startswith(f"{su}:"):
        return tid
    return f"{su}/{tid}"


@dataclass(frozen=True)
class TypedAttempt:
    """One typed evaluation attempt (``passed``, ``failed``, or ``errored``)."""

    task_id: str
    outcome: str
    suite: str = ""
    error_class: str | None = None
    attempt_index: int = 0
    qid: str = ""
    error_detail: str | None = None
    disposition: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        tid = str(self.task_id or "").strip()
        if not tid:
            raise ValueError("TypedAttempt.task_id must be non-empty")
        object.__setattr__(self, "task_id", tid)
        object.__setattr__(self, "suite", str(self.suite or "").strip())
        norm_outcome = normalize_outcome(self.outcome)
        object.__setattr__(self, "outcome", norm_outcome)
        if norm_outcome == OUTCOME_ERRORED:
            norm_cls = normalize_error_class(self.error_class)
            object.__setattr__(self, "error_class", norm_cls)
        else:
            object.__setattr__(self, "error_class", None)
        if not str(self.qid or "").strip():
            object.__setattr__(self, "qid", tid)

    @property
    def task_key(self) -> str:
        """Stable cross-suite task key."""
        return _canonical_task_key(self.task_id, self.suite)

    @property
    def is_scored(self) -> bool:
        """True iff this attempt enters the pass-rate denominator."""
        return self.outcome != OUTCOME_ERRORED

    @property
    def error_bucket(self) -> str | None:
        """Coarse error bucket when ``outcome == 'errored'``, else ``None``."""
        if self.outcome != OUTCOME_ERRORED or self.error_class is None:
            return None
        return ERROR_CLASS_BUCKET.get(self.error_class, "unknown")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task_id": self.task_id,
            "task_key": self.task_key,
            "suite": self.suite,
            "qid": self.qid,
            "attempt_index": self.attempt_index,
            "outcome": self.outcome,
        }
        if self.error_class is not None:
            out["error_class"] = self.error_class
            out["error_bucket"] = self.error_bucket
        if self.error_detail:
            out["error_detail"] = self.error_detail
        if self.disposition:
            out["disposition"] = self.disposition
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_eval_row(
        cls,
        row: "TypedAttempt | Mapping[str, Any] | Any",
        *,
        attempt_index: int = 0,
        fallback_task_id: str | None = None,
    ) -> "TypedAttempt":
        """Build a :class:`TypedAttempt` from a ``QuestionResult``, dict, or namespace."""
        if isinstance(row, TypedAttempt):
            return row
        if isinstance(row, Mapping):
            get = row.get
        else:
            get = lambda k, default=None: getattr(row, k, default)  # noqa: E731

        qid = str(get("qid") or "").strip()
        task_id = str(
            get("task_id") or get("question_id") or qid or get("id") or fallback_task_id or ""
        ).strip()
        if not task_id:
            raise ValueError(f"eval row is missing task_id/question_id/qid: {row!r}")
        suite = str(get("suite") or "").strip()
        raw_idx = get("attempt_index")
        idx = int(raw_idx) if raw_idx is not None else int(attempt_index)
        disposition = get("disposition")
        infra_reason = get("infra_reason")
        failure_provenance = get("failure_provenance")
        error = get("error")
        error_detail = get("error_detail")
        if error_detail is None and isinstance(error, str) and error.strip():
            error_detail = error.strip()
        outcome, error_class = classify_attempt_outcome(
            outcome=get("outcome"),
            correct=get("correct"),
            disposition=disposition,
            error=error,
            error_detail=error_detail,
            infra_reason=infra_reason,
            failure_provenance=failure_provenance if isinstance(failure_provenance, Mapping) else None,
            error_class=get("error_class"),
        )
        return cls(
            task_id=task_id,
            suite=suite,
            outcome=outcome,
            error_class=error_class,
            attempt_index=idx,
            qid=qid or task_id,
            error_detail=str(error_detail)[:200] if error_detail else None,
            disposition=str(disposition).strip() if disposition else None,
        )


@dataclass(frozen=True)
class TaskOutcomeCounts:
    """Aggregated typed counts for a single task (errored kept separate from failed)."""

    task_key: str
    task_id: str
    suite: str
    passed: int
    failed: int
    errored: int
    error_class_counts: dict[str, int] = field(default_factory=dict)

    @property
    def scored(self) -> int:
        return self.passed + self.failed

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errored

    @property
    def pass_rate(self) -> float | None:
        return (self.passed / self.scored) if self.scored > 0 else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_key": self.task_key,
            "task_id": self.task_id,
            "suite": self.suite,
            "passed": self.passed,
            "failed": self.failed,
            "errored": self.errored,
            "scored": self.scored,
            "total": self.total,
            "pass_rate": self.pass_rate,
            "error_class_counts": dict(sorted(self.error_class_counts.items())),
        }


@dataclass(frozen=True)
class RunOutcomeSummary:
    """Aggregate pass-rate and error-class accounting over a sequence of attempts."""

    n_total: int
    n_scored: int
    n_passed: int
    n_failed: int
    n_errored: int
    pass_rate: float | None
    macro_pass_rate: float | None
    error_rate: float | None
    error_class_counts: dict[str, int]
    error_bucket_counts: dict[str, int]
    tasks_total: int
    tasks_scored: int
    tasks_all_errored: int
    per_task: dict[str, TaskOutcomeCounts]
    per_suite: dict[str, dict[str, Any]]
    errored_excluded_from_pass_rate: bool = True

    def to_dict(self, *, include_per_task: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_total": self.n_total,
            "n_scored": self.n_scored,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "n_errored": self.n_errored,
            "pass_rate": self.pass_rate,
            "macro_pass_rate": self.macro_pass_rate,
            "error_rate": self.error_rate,
            "error_class_counts": dict(sorted(self.error_class_counts.items())),
            "error_bucket_counts": dict(sorted(self.error_bucket_counts.items())),
            "tasks_total": self.tasks_total,
            "tasks_scored": self.tasks_scored,
            "tasks_all_errored": self.tasks_all_errored,
            "errored_excluded_from_pass_rate": self.errored_excluded_from_pass_rate,
            "per_suite": dict(sorted(self.per_suite.items())),
        }
        if include_per_task:
            out["per_task"] = {k: v.to_dict() for k, v in sorted(self.per_task.items())}
        return out


def summarize_attempts(
    attempts: Sequence[TypedAttempt | Mapping[str, Any] | Any],
) -> RunOutcomeSummary:
    """Aggregate typed attempts, excluding ``errored`` rows from pass-rate denominators."""
    typed = [TypedAttempt.from_eval_row(a, attempt_index=i) for i, a in enumerate(attempts)]
    n_passed = 0
    n_failed = 0
    n_errored = 0
    error_class_counts: dict[str, int] = {}
    error_bucket_counts: dict[str, int] = {}
    by_task: dict[str, list[TypedAttempt]] = {}
    by_suite: dict[str, list[TypedAttempt]] = {}

    for att in typed:
        if att.outcome == OUTCOME_PASSED:
            n_passed += 1
        elif att.outcome == OUTCOME_FAILED:
            n_failed += 1
        else:
            n_errored += 1
            cls = att.error_class or "unknown_error"
            error_class_counts[cls] = error_class_counts.get(cls, 0) + 1
            bucket = att.error_bucket or "unknown"
            error_bucket_counts[bucket] = error_bucket_counts.get(bucket, 0) + 1
        by_task.setdefault(att.task_key, []).append(att)
        by_suite.setdefault(att.suite or "_default", []).append(att)

    per_task: dict[str, TaskOutcomeCounts] = {}
    for task_key in sorted(by_task):
        rows = by_task[task_key]
        t_passed = sum(1 for r in rows if r.outcome == OUTCOME_PASSED)
        t_failed = sum(1 for r in rows if r.outcome == OUTCOME_FAILED)
        t_errored = sum(1 for r in rows if r.outcome == OUTCOME_ERRORED)
        t_err_cls: dict[str, int] = {}
        for r in rows:
            if r.outcome == OUTCOME_ERRORED:
                c = r.error_class or "unknown_error"
                t_err_cls[c] = t_err_cls.get(c, 0) + 1
        per_task[task_key] = TaskOutcomeCounts(
            task_key=task_key,
            task_id=rows[0].task_id,
            suite=rows[0].suite,
            passed=t_passed,
            failed=t_failed,
            errored=t_errored,
            error_class_counts=dict(sorted(t_err_cls.items())),
        )

    per_suite: dict[str, dict[str, Any]] = {}
    for suite_name in sorted(by_suite):
        s_rows = by_suite[suite_name]
        s_passed = sum(1 for r in s_rows if r.outcome == OUTCOME_PASSED)
        s_failed = sum(1 for r in s_rows if r.outcome == OUTCOME_FAILED)
        s_errored = sum(1 for r in s_rows if r.outcome == OUTCOME_ERRORED)
        s_scored = s_passed + s_failed
        s_err_cls: dict[str, int] = {}
        for r in s_rows:
            if r.outcome == OUTCOME_ERRORED:
                c = r.error_class or "unknown_error"
                s_err_cls[c] = s_err_cls.get(c, 0) + 1
        per_suite[suite_name] = {
            "n_total": len(s_rows),
            "n_scored": s_scored,
            "n_passed": s_passed,
            "n_failed": s_failed,
            "n_errored": s_errored,
            "pass_rate": (s_passed / s_scored) if s_scored > 0 else None,
            "error_class_counts": dict(sorted(s_err_cls.items())),
        }

    n_total = len(typed)
    n_scored = n_passed + n_failed
    scored_tasks = [t for t in per_task.values() if t.scored > 0]
    pass_rate = (n_passed / n_scored) if n_scored > 0 else None
    macro_pass_rate = (
        sum(t.passed / t.scored for t in scored_tasks) / len(scored_tasks)
        if scored_tasks
        else None
    )
    error_rate = (n_errored / n_total) if n_total > 0 else None

    return RunOutcomeSummary(
        n_total=n_total,
        n_scored=n_scored,
        n_passed=n_passed,
        n_failed=n_failed,
        n_errored=n_errored,
        pass_rate=pass_rate,
        macro_pass_rate=macro_pass_rate,
        error_rate=error_rate,
        error_class_counts=dict(sorted(error_class_counts.items())),
        error_bucket_counts=dict(sorted(error_bucket_counts.items())),
        tasks_total=len(per_task),
        tasks_scored=len(scored_tasks),
        tasks_all_errored=len(per_task) - len(scored_tasks),
        per_task=per_task,
        per_suite=per_suite,
    )


def format_typed_outcome_summary(summary: RunOutcomeSummary | Mapping[str, Any]) -> str:
    """Format a compact one-line summary showing pass rate (excluding errors) and error classes."""
    data = summary.to_dict(include_per_task=False) if isinstance(summary, RunOutcomeSummary) else dict(summary)
    pr = data.get("pass_rate")
    pr_text = "undefined (0 scored)" if pr is None else f"{100.0 * float(pr):.2f}%"
    n_passed = int(data.get("n_passed", 0))
    n_scored = int(data.get("n_scored", 0))
    n_errored = int(data.get("n_errored", 0))
    n_total = int(data.get("n_total", n_scored + n_errored))
    err_counts = data.get("error_class_counts") or {}
    if err_counts:
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(err_counts.items()))
        err_part = f"errored={n_errored} ({breakdown})"
    else:
        err_part = f"errored={n_errored}"
    return (
        f"pass_rate={pr_text} ({n_passed}/{n_scored} scored, "
        f"{err_part}, total={n_total}; errored excluded from denominator)"
    )


# ── Canonical SHA-256 suite digest & mismatch guard ──────────────────────────


class SuiteDigestMismatchError(ValueError):
    """Raised in strict mode when two compared runs disagree on ``suite_digest``."""


def _canonicalize_value(value: Any) -> Any:
    """Normalize nested values into deterministic JSON-compatible primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float cannot be canonically hashed: {value!r}")
        return value
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            if v is not None
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize_value(v) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")))
    return str(value)


def canonical_json(value: Any) -> str:
    """Compact, key-sorted, UTF-8 canonical JSON string."""
    return json.dumps(
        _canonicalize_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _normalize_task_definition(task: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Extract canonical identity fields from a task/question definition."""
    if isinstance(task, Mapping):
        get = task.get
    else:
        get = lambda k, default=None: getattr(task, k, default)  # noqa: E731

    task_id = str(get("task_id") or get("id") or get("qid") or get("question_id") or "").strip()
    suite = str(get("suite") or "").strip()
    desc: dict[str, Any] = {
        "task_id": task_id,
        "suite": suite,
    }

    # Prompt identity: accept explicit prompt_sha256 or hash/include raw prompt.
    prompt_sha = get("prompt_sha256")
    prompt = get("prompt")
    if prompt_sha is not None and str(prompt_sha).strip():
        desc["prompt_sha256"] = str(prompt_sha).strip()
    elif prompt is not None:
        desc["prompt_sha256"] = hashlib.sha256(str(prompt).encode("utf-8", "replace")).hexdigest()

    # Expected / oracle identity.
    expected_sha = get("expected_sha256")
    expected = get("expected")
    if expected_sha is not None and str(expected_sha).strip():
        desc["expected_sha256"] = str(expected_sha).strip()
    elif expected is not None:
        desc["expected_sha256"] = hashlib.sha256(
            _canonical_text(expected).encode("utf-8", "replace")
        ).hexdigest()

    # Verifier / scoring identity.
    scoring_method = get("scoring_method")
    if scoring_method is not None and str(scoring_method).strip():
        desc["scoring_method"] = str(scoring_method).strip()

    verifier_cfg = get("verifier_config")
    if verifier_cfg is None:
        verifier_cfg = get("scoring_config")
    if verifier_cfg is not None:
        if isinstance(verifier_cfg, Mapping):
            verifier_cfg = {k: v for k, v in verifier_cfg.items() if k != "_eval_batch_id"}
        desc["verifier_config"] = _canonicalize_value(verifier_cfg)

    checksum = get("checksum")
    if checksum is not None and str(checksum).strip():
        desc["checksum"] = str(checksum).strip()

    # Preserve any explicit task-level source/pin metadata if declared.
    task_source = get("source")
    if isinstance(task_source, Mapping) and task_source:
        desc["source"] = _canonicalize_value(task_source)

    return desc


def _canonical_text(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return canonical_json(value)
    return str(value)


def task_definition_sha256(task: Mapping[str, Any] | Any) -> str:
    """Deterministic SHA-256 hex digest over one canonicalized task definition."""
    payload = TASK_DIGEST_SCHEMA + "\0" + canonical_json(_normalize_task_definition(task))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def suite_task_digests(tasks: Sequence[Mapping[str, Any] | Any]) -> dict[str, str]:
    """Return sorted ``{task_key: task_sha256}`` map for a suite's task definitions."""
    pairs: list[tuple[str, str]] = []
    for task in tasks:
        norm = _normalize_task_definition(task)
        tkey = _canonical_task_key(norm["task_id"], norm["suite"])
        pairs.append((tkey, task_definition_sha256(task)))
    pairs.sort()
    return dict(pairs)


def suite_definition_sha256(
    tasks: Sequence[Mapping[str, Any] | Any],
    *,
    suite_name: str = "",
    source: Mapping[str, Any] | None = None,
    verifier_config: Mapping[str, Any] | None = None,
    strict_unique_ids: bool = False,
) -> str:
    """Deterministic, order-independent SHA-256 digest over a sorted suite definition.

    Unlike ``eval_tower.dataset_content_sha256`` (which is intentionally draw-order
    sensitive), this digest sorts task entries canonically by
    ``(suite, task_id, task_digest)`` so permuting task rows or dict keys yields
    the exact same 64-char hex digest, while any edit to task IDs, prompts/hashes,
    expected oracles, verifier configs, or pinned source metadata changes it.
    """
    entries: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    for task in tasks:
        norm = _normalize_task_definition(task)
        key_pair = (norm["suite"], norm["task_id"])
        if strict_unique_ids and key_pair in seen_keys:
            raise ValueError(f"duplicate task identity in suite definition: {key_pair!r}")
        seen_keys.add(key_pair)
        entries.append(
            {
                "suite": norm["suite"],
                "task_id": norm["task_id"],
                "digest": task_definition_sha256(task),
            }
        )
    entries.sort(key=lambda e: (e["suite"], e["task_id"], e["digest"]))
    body: dict[str, Any] = {
        "suite_name": str(suite_name or "").strip(),
        "source": _canonicalize_value(source) if source else {},
        "verifier_config": _canonicalize_value(verifier_config) if verifier_config else {},
        "tasks": entries,
    }
    payload = SUITE_DIGEST_SCHEMA + "\0" + canonical_json(body)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def format_suite_ref(suite_name: str, digest: str, *, short: bool = False) -> str:
    """Format a pinned suite reference as ``NAME@DIGEST`` (or 12-char short prefix)."""
    name = str(suite_name or "").strip() or "unnamed"
    dig = str(digest or "").strip().lower()
    if not _SHA256_HEX_RE.match(dig):
        raise ValueError(f"suite digest must be 64 lowercase hex chars, got {digest!r}")
    return f"{name}@{dig[:12] if short else dig}"


def parse_suite_ref(ref: str) -> tuple[str, str | None]:
    """Parse ``NAME`` or ``NAME@DIGEST`` (8..64 hex chars)."""
    text = str(ref or "").strip()
    if not text:
        raise ValueError("suite ref must be non-empty")
    parts = text.split("@")
    if len(parts) == 1:
        return parts[0], None
    if len(parts) != 2 or not parts[0] or not _REF_HEX_RE.match(parts[1].lower()):
        raise ValueError(f"invalid suite ref {ref!r}; expected NAME or NAME@<8..64 hex>")
    return parts[0], parts[1].lower()


def check_suite_digest_match(
    baseline_digest: str | None,
    candidate_digest: str | None,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Check whether two compared runs share an identical non-empty ``suite_digest``.

    Returns a structured status dict with ``matched``, ``status``, digests, and
    ``warning``. When ``strict=True`` and ``status != 'matched'``, raises
    :class:`SuiteDigestMismatchError`.
    """
    b = str(baseline_digest).strip().lower() if baseline_digest else None
    c = str(candidate_digest).strip().lower() if candidate_digest else None

    if not b and not c:
        status = "missing_both"
        warning: str | None = (
            "suite_digest missing on both baseline and candidate runs; "
            "suite equivalence is unverified"
        )
    elif not b:
        status = "missing_baseline"
        warning = (
            f"suite_digest missing on baseline run (candidate={c}); "
            "suite equivalence is unverified"
        )
    elif not c:
        status = "missing_candidate"
        warning = (
            f"suite_digest missing on candidate run (baseline={b}); "
            "suite equivalence is unverified"
        )
    elif b != c:
        status = "mismatch"
        warning = (
            f"suite_digest mismatch between baseline ({b}) and candidate ({c}); "
            "runs were not evaluated on the exact same suite definition"
        )
    else:
        status = "matched"
        warning = None

    result = {
        "matched": status == "matched",
        "status": status,
        "baseline_suite_digest": b,
        "candidate_suite_digest": c,
        "warning": warning,
    }
    if strict and not result["matched"]:
        raise SuiteDigestMismatchError(warning or f"suite_digest check failed: {status}")
    return result


def stamp_run_record_suite_digest(
    record: dict[str, Any],
    tasks: Sequence[Mapping[str, Any] | Any],
    *,
    suite_name: str = "",
    source: Mapping[str, Any] | None = None,
    verifier_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``record`` stamped with canonical ``suite_digest`` and ``suite_ref``."""
    digest = suite_definition_sha256(
        tasks,
        suite_name=suite_name,
        source=source,
        verifier_config=verifier_config,
    )
    resolved_name = str(suite_name or record.get("suite_name") or "").strip() or "unnamed"
    stamped = dict(record)
    stamped["suite_name"] = resolved_name
    stamped["suite_digest"] = digest
    stamped["suite_ref"] = format_suite_ref(resolved_name, digest)
    stamped["task_digests"] = suite_task_digests(tasks)
    return stamped


@dataclass(frozen=True)
class RunRecord:
    """Immutable run record carrying typed attempts, summary, and SHA-256 suite digest."""

    run_id: str
    suite_name: str
    suite_digest: str
    attempts: tuple[TypedAttempt, ...]
    summary: RunOutcomeSummary
    task_digests: dict[str, str] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.run_id or "").strip():
            raise ValueError("RunRecord.run_id must be non-empty")
        dig = str(self.suite_digest or "").strip().lower()
        if not _SHA256_HEX_RE.match(dig):
            raise ValueError(f"RunRecord.suite_digest must be 64-hex SHA-256, got {self.suite_digest!r}")
        object.__setattr__(self, "suite_digest", dig)

    @property
    def suite_ref(self) -> str:
        return format_suite_ref(self.suite_name, self.suite_digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "suite_name": self.suite_name,
            "suite_digest": self.suite_digest,
            "suite_ref": self.suite_ref,
            "source": dict(self.source),
            "task_digests": dict(sorted(self.task_digests.items())),
            "summary": self.summary.to_dict(),
            "attempts": [a.to_dict() for a in self.attempts],
            "metadata": dict(self.metadata),
        }


def build_run_record(
    *,
    run_id: str,
    attempts: Sequence[TypedAttempt | Mapping[str, Any] | Any],
    tasks: Sequence[Mapping[str, Any] | Any] | None = None,
    suite_name: str = "",
    suite_digest: str | None = None,
    source: Mapping[str, Any] | None = None,
    verifier_config: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> RunRecord:
    """Construct a digest-pinned :class:`RunRecord` with typed-outcome summary."""
    typed = tuple(TypedAttempt.from_eval_row(a, attempt_index=i) for i, a in enumerate(attempts))
    if tasks is not None:
        digest = suite_definition_sha256(
            tasks,
            suite_name=suite_name,
            source=source,
            verifier_config=verifier_config,
        )
        t_digests = suite_task_digests(tasks)
    elif suite_digest is not None:
        digest = suite_digest
        t_digests = {}
    else:
        raise ValueError("build_run_record requires either `tasks` or an explicit `suite_digest`")
    summary = summarize_attempts(typed)
    return RunRecord(
        run_id=str(run_id),
        suite_name=str(suite_name or "").strip() or "unnamed",
        suite_digest=digest,
        attempts=typed,
        summary=summary,
        task_digests=t_digests,
        source=dict(source or {}),
        metadata=dict(metadata or {}),
    )


# ── Per-task Fisher & descriptive stratified regression report ───────────────


def classify_task_fisher(
    baseline_passed: int,
    baseline_scored: int,
    candidate_passed: int,
    candidate_scored: int,
    *,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Per-task exact one-sided Fisher classification (``lost`` / ``gained`` / ``unchanged``).

    Operates strictly on scored attempts (``errored`` attempts are already
    excluded from ``baseline_scored`` and ``candidate_scored``). Uses exact
    rational threshold comparison (``<= alpha``) so boundary outcomes like
    ``3/3 -> 0/3`` (``p = 1/20 = 0.05``) classify cleanly without float drift.
    """
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    if baseline_scored <= 0 or candidate_scored <= 0:
        return {
            "call": "unscored",
            "direction": "none",
            "p_value": 1.0,
            "p_worse": 1.0,
            "p_better": 1.0,
            "p_floor": 1.0,
            "powered_at_alpha": False,
            "baseline_passed": baseline_passed,
            "baseline_scored": baseline_scored,
            "candidate_passed": candidate_passed,
            "candidate_scored": candidate_scored,
            "baseline_rate": (baseline_passed / baseline_scored) if baseline_scored > 0 else None,
            "candidate_rate": (
                (candidate_passed / candidate_scored) if candidate_scored > 0 else None
            ),
            "rate_delta": None,
        }

    fisher = fisher_exact_one_sided(
        baseline_passed, baseline_scored, candidate_passed, candidate_scored
    )
    # Exact integer cross-multiplication avoids float error on rate equality.
    rate_diff_num = candidate_passed * baseline_scored - baseline_passed * candidate_scored
    if rate_diff_num < 0:
        direction = "down"
        p_active = fisher["p_worse"]
        is_sig = exact_prob_le_alpha(fisher["p_worse"], alpha, fisher["p_worse_exact"])
        call = "lost" if is_sig else "unchanged"
    elif rate_diff_num > 0:
        direction = "up"
        p_active = fisher["p_better"]
        is_sig = exact_prob_le_alpha(fisher["p_better"], alpha, fisher["p_better_exact"])
        call = "gained" if is_sig else "unchanged"
    else:
        direction = "same"
        p_active = 1.0
        call = "unchanged"

    p_floor_exact = (1, math.comb(baseline_scored + candidate_scored, candidate_scored))
    powered = exact_prob_le_alpha(fisher["p_floor"], alpha, p_floor_exact)
    b_rate = baseline_passed / baseline_scored
    c_rate = candidate_passed / candidate_scored

    return {
        "call": call,
        "direction": direction,
        "p_value": p_active,
        "p_worse": fisher["p_worse"],
        "p_better": fisher["p_better"],
        "p_worse_exact": list(fisher["p_worse_exact"]),
        "p_better_exact": list(fisher["p_better_exact"]),
        "p_floor": fisher["p_floor"],
        "powered_at_alpha": powered,
        "baseline_passed": baseline_passed,
        "baseline_scored": baseline_scored,
        "candidate_passed": candidate_passed,
        "candidate_scored": candidate_scored,
        "baseline_rate": b_rate,
        "candidate_rate": c_rate,
        "rate_delta": c_rate - b_rate,
    }


def _extract_side_inputs(
    side: RunRecord | Sequence[TypedAttempt | Mapping[str, Any] | Any],
    *,
    explicit_digest: str | None,
    explicit_task_digests: Mapping[str, str] | None,
) -> tuple[RunOutcomeSummary, str | None, dict[str, str]]:
    if isinstance(side, RunRecord):
        digest = explicit_digest if explicit_digest is not None else side.suite_digest
        t_digests = (
            dict(explicit_task_digests)
            if explicit_task_digests is not None
            else dict(side.task_digests)
        )
        return side.summary, digest, t_digests
    summary = summarize_attempts(side)
    return summary, explicit_digest, dict(explicit_task_digests or {})


def _descriptive_signal_from_stratified(
    strat: Mapping[str, Any],
    *,
    alpha: float,
) -> str:
    if int(strat.get("strata_used", 0)) <= 0:
        return "none"
    worse_sig = exact_prob_le_alpha(
        float(strat["p_worse"]), alpha, strat.get("p_worse_exact")
    )
    better_sig = exact_prob_le_alpha(
        float(strat["p_better"]), alpha, strat.get("p_better_exact")
    )
    if worse_sig and not better_sig:
        return "regression"
    if better_sig and not worse_sig:
        return "improvement"
    return "none"


def descriptive_stratified_regression_report(
    baseline: RunRecord | Sequence[TypedAttempt | Mapping[str, Any] | Any],
    candidate: RunRecord | Sequence[TypedAttempt | Mapping[str, Any] | Any],
    *,
    alpha: float = DEFAULT_ALPHA,
    stratify_by: Literal["task", "suite"] = "task",
    strict_digest: bool = False,
    baseline_suite_digest: str | None = None,
    candidate_suite_digest: str | None = None,
    baseline_task_digests: Mapping[str, str] | None = None,
    candidate_task_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Generate a descriptive-only / futility-only stratified exact regression report.

    Combines:
      1. Typed outcome summaries for both arms (``errored`` attempts excluded from
         pass-rate denominators and counted per error class).
      2. SHA-256 ``suite_digest`` verification (structured warning by default; raises
         :class:`SuiteDigestMismatchError` when ``strict_digest=True``).
      3. Per-task one-sided Fisher exact ``lost`` / ``gained`` / ``unchanged`` calls.
      4. Stratified exact one-sided hypergeometric convolution test across matched
         tasks (default, per ``intake-2791`` / nanoeval) or matched suites.

    **Governance:** Explicitly stamped ``decision_authority="descriptive_only"`` and
    ``gate_class="futility_only"`` pending ``OP-ABSEQ`` / ``OP-PQP`` / ``OP-ALPHAWIN``.
    Must not be wired as an automatic formal accept/reject gate.
    """
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    if stratify_by not in ("task", "suite"):
        raise ValueError(f"stratify_by must be 'task' or 'suite', got {stratify_by!r}")

    base_summary, base_digest, base_tdig = _extract_side_inputs(
        baseline,
        explicit_digest=baseline_suite_digest,
        explicit_task_digests=baseline_task_digests,
    )
    cand_summary, cand_digest, cand_tdig = _extract_side_inputs(
        candidate,
        explicit_digest=candidate_suite_digest,
        explicit_task_digests=candidate_task_digests,
    )

    digest_check = check_suite_digest_match(base_digest, cand_digest, strict=strict_digest)
    warnings: list[str] = []
    if digest_check["warning"]:
        warnings.append(digest_check["warning"])

    all_task_keys = sorted(set(base_summary.per_task) | set(cand_summary.per_task))
    per_task_report: dict[str, dict[str, Any]] = {}
    matched_task_strata: list[tuple[int, int, int, int]] = []
    matched_by_suite: dict[str, list[tuple[int, int, int, int]]] = {}
    lost_tasks: list[str] = []
    gained_tasks: list[str] = []
    unchanged_tasks: list[str] = []
    unscored_tasks: list[str] = []
    changed_tasks: list[str] = []
    only_baseline_tasks: list[str] = []
    only_candidate_tasks: list[str] = []
    max_b_scored = 0
    max_c_scored = 0

    for tkey in all_task_keys:
        b_cnt = base_summary.per_task.get(tkey)
        c_cnt = cand_summary.per_task.get(tkey)
        suite_label = (b_cnt.suite if b_cnt else c_cnt.suite if c_cnt else "") or "_default"
        task_id_label = b_cnt.task_id if b_cnt else (c_cnt.task_id if c_cnt else tkey)

        if b_cnt is None and c_cnt is not None:
            only_candidate_tasks.append(tkey)
            per_task_report[tkey] = {
                "task_key": tkey,
                "task_id": task_id_label,
                "suite": suite_label,
                "call": "only_candidate",
                "direction": "none",
                "baseline": None,
                "candidate": c_cnt.to_dict(),
            }
            continue
        if c_cnt is None and b_cnt is not None:
            only_baseline_tasks.append(tkey)
            per_task_report[tkey] = {
                "task_key": tkey,
                "task_id": task_id_label,
                "suite": suite_label,
                "call": "only_baseline",
                "direction": "none",
                "baseline": b_cnt.to_dict(),
                "candidate": None,
            }
            continue

        assert b_cnt is not None and c_cnt is not None
        b_td = base_tdig.get(tkey)
        c_td = cand_tdig.get(tkey)
        if b_td is not None and c_td is not None and b_td != c_td:
            changed_tasks.append(tkey)
            per_task_report[tkey] = {
                "task_key": tkey,
                "task_id": task_id_label,
                "suite": suite_label,
                "call": "changed",
                "direction": "none",
                "baseline_task_digest": b_td,
                "candidate_task_digest": c_td,
                "baseline": b_cnt.to_dict(),
                "candidate": c_cnt.to_dict(),
            }
            continue

        if b_cnt.scored == 0 or c_cnt.scored == 0:
            unscored_tasks.append(tkey)
            per_task_report[tkey] = {
                "task_key": tkey,
                "task_id": task_id_label,
                "suite": suite_label,
                "call": "unscored",
                "direction": "none",
                "baseline": b_cnt.to_dict(),
                "candidate": c_cnt.to_dict(),
            }
            continue

        fisher_call = classify_task_fisher(
            b_cnt.passed,
            b_cnt.scored,
            c_cnt.passed,
            c_cnt.scored,
            alpha=alpha,
        )
        call = fisher_call["call"]
        if call == "lost":
            lost_tasks.append(tkey)
        elif call == "gained":
            gained_tasks.append(tkey)
        else:
            unchanged_tasks.append(tkey)

        max_b_scored = max(max_b_scored, b_cnt.scored)
        max_c_scored = max(max_c_scored, c_cnt.scored)
        stratum = (b_cnt.passed, b_cnt.scored, c_cnt.passed, c_cnt.scored)
        matched_task_strata.append(stratum)
        matched_by_suite.setdefault(suite_label, []).append(stratum)
        per_task_report[tkey] = {
            "task_key": tkey,
            "task_id": task_id_label,
            "suite": suite_label,
            **fisher_call,
            "baseline_errored": b_cnt.errored,
            "candidate_errored": c_cnt.errored,
            "baseline_error_classes": dict(b_cnt.error_class_counts),
            "candidate_error_classes": dict(c_cnt.error_class_counts),
        }

    if changed_tasks:
        warnings.append(
            f"{len(changed_tasks)} task(s) had differing task digests and were excluded "
            f"from the stratified comparison: {', '.join(changed_tasks[:5])}"
        )

    if stratify_by == "task":
        active_strata = matched_task_strata
    else:
        # Pool matched task counts within each suite to form one 2x2 stratum per suite.
        active_strata = []
        for suite_name in sorted(matched_by_suite):
            rows = matched_by_suite[suite_name]
            active_strata.append(
                (
                    sum(r[0] for r in rows),
                    sum(r[1] for r in rows),
                    sum(r[2] for r in rows),
                    sum(r[3] for r in rows),
                )
            )

    strat = stratified_exact_one_sided(active_strata)
    descriptive_signal = _descriptive_signal_from_stratified(strat, alpha=alpha)

    per_suite_stratified: dict[str, dict[str, Any]] = {}
    for suite_name, rows in sorted(matched_by_suite.items()):
        s_strat = stratified_exact_one_sided(rows)
        per_suite_stratified[suite_name] = {
            "tasks_matched": len(rows),
            "p_worse": s_strat["p_worse"],
            "p_better": s_strat["p_better"],
            "p_worse_exact": (
                list(s_strat["p_worse_exact"]) if s_strat["p_worse_exact"] is not None else None
            ),
            "p_better_exact": (
                list(s_strat["p_better_exact"]) if s_strat["p_better_exact"] is not None else None
            ),
            "observed_candidate_passed": s_strat["observed_candidate_passed"],
            "expected_candidate_passed": s_strat["expected_candidate_passed"],
            "descriptive_signal": _descriptive_signal_from_stratified(s_strat, alpha=alpha),
        }

    per_task_min_floor = fisher_minimum_p_floor(max_b_scored, max_c_scored)
    per_task_powered = (
        exact_prob_le_alpha(
            per_task_min_floor,
            alpha,
            (1, math.comb(max_b_scored + max_c_scored, max_c_scored)),
        )
        if (max_b_scored > 0 and max_c_scored > 0)
        else False
    )

    return {
        "schema": REPORT_SCHEMA,
        "decision_authority": DECISION_AUTHORITY,
        "gate_class": GATE_CLASS,
        "formal_gate_eligible": False,
        "pending_operator_decisions": list(PENDING_OPERATOR_DECISIONS),
        "governance_note": GOVERNANCE_NOTE,
        "alpha": alpha,
        "stratify_by": stratify_by,
        "suite_digest_check": digest_check,
        "warnings": warnings,
        "baseline_summary": base_summary.to_dict(include_per_task=False),
        "candidate_summary": cand_summary.to_dict(include_per_task=False),
        "stratified_test": {
            "method": "exact_stratified_hypergeometric_convolution",
            "stratify_by": stratify_by,
            "strata_used": strat["strata_used"],
            "strata_informative": strat["strata_informative"],
            "strata_skipped": strat["strata_skipped"],
            "observed_candidate_passed": strat["observed_candidate_passed"],
            "expected_candidate_passed": strat["expected_candidate_passed"],
            "support_min": strat["support_min"],
            "support_max": strat["support_max"],
            "p_worse": strat["p_worse"],
            "p_better": strat["p_better"],
            "p_worse_exact": (
                list(strat["p_worse_exact"]) if strat["p_worse_exact"] is not None else None
            ),
            "p_better_exact": (
                list(strat["p_better_exact"]) if strat["p_better_exact"] is not None else None
            ),
            "exact_arithmetic": strat["exact_arithmetic"],
            "descriptive_signal": descriptive_signal,
            "per_task_min_p_floor": per_task_min_floor,
            "per_task_powered_at_alpha": per_task_powered,
        },
        "descriptive_signal": descriptive_signal,
        "per_suite_stratified": per_suite_stratified,
        "task_classification_counts": {
            "matched_scored": len(matched_task_strata),
            "lost": len(lost_tasks),
            "gained": len(gained_tasks),
            "unchanged": len(unchanged_tasks),
            "unscored": len(unscored_tasks),
            "changed": len(changed_tasks),
            "only_baseline": len(only_baseline_tasks),
            "only_candidate": len(only_candidate_tasks),
        },
        "lost_tasks": lost_tasks,
        "gained_tasks": gained_tasks,
        "unchanged_tasks": unchanged_tasks,
        "unscored_tasks": unscored_tasks,
        "changed_tasks": changed_tasks,
        "only_baseline_tasks": only_baseline_tasks,
        "only_candidate_tasks": only_candidate_tasks,
        "per_task": per_task_report,
    }
