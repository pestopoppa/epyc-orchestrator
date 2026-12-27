"""URE-2 — Approval / escalation decisions as first-class harness state.

Persists every escalation and approval decision into the canonical unified trace
store (`events.sqlite` -> ``approval_record`` + ``behavior_signature`` tables,
NO duplicate SQLite DB) with:

* A typed, frozen, schema-versioned :class:`EscalationApprovalRecord` covering
  all 11 required URE-2 fields:
  1. ``request_id``
  2. ``task_signature``
  3. ``selected_role`` / ``selected_model``
  4. ``alternatives_considered``
  5. ``quality_score``
  6. ``uncertainty_score`` + ``uncertainty_components``
  7. ``trigger_reason``
  8. ``approval_boundary`` ("what this approval permits")
  9. ``actor`` (human or system actor)
  10. ``downstream_outcome``
  11. ``behavior_signature`` (linked to ``behavior_signature`` / EXM-3 governance)
* Query/retrieval APIs by ``request_id``, ``task_signature``,
  ``behavior_signature``, ``actor``, and additional structured filters.
* Safe downstream outcome backfill (:func:`update_downstream_outcome`) enforcing
  valid lifecycle transitions (``pending -> approved/rejected/reverted/completed``
  and ``approved -> completed/reverted/failed``) with strict DB-enforced and
  in-memory immutability of all prior audit fields.

Spec: ``handoffs/active/routing-program.md`` (URE-2) &
``unified-trace-memory-service.md`` (EXM-3).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.trace.harness_schema import (
    SCHEMA_VERSION,
    ApprovalRecord,
    BehaviorSignature,
    GovernanceLevel,
    ensure_harness_schema,
    insert_approval_record,
    insert_behavior_signature,
)
from src.trace.store import DEFAULT_DB_PATH, ensure_schema

ESCALATION_APPROVAL_SCHEMA_VERSION: int = SCHEMA_VERSION
ESCALATION_APPROVAL_SCHEMA_ID: str = "ure2.escalation_approval.v1"

#: Logical 11-field minimum record specification from URE-2.
MINIMUM_REQUIRED_FIELDS: tuple[str, ...] = (
    "request_id",
    "task_signature",
    "selected_role_and_model",
    "alternatives_considered",
    "quality_score",
    "uncertainty_score_and_components",
    "trigger_reason",
    "approval_boundary",
    "actor",
    "downstream_outcome",
    "behavior_signature",
)

#: Decision-time audit fields that remain strictly immutable across outcome backfill.
IMMUTABLE_AUDIT_FIELDS: tuple[str, ...] = (
    "request_id",
    "event_id",
    "task_signature",
    "selected_role",
    "selected_model",
    "alternatives_considered",
    "quality_score",
    "uncertainty_score",
    "uncertainty_components",
    "trigger_reason",
    "approval_boundary",
    "actor",
    "behavior_signature",
    "behavior_signature_id",
    "escalation_id",
    "metadata",
    "schema_version",
    "schema_id",
    "created_ts_utc",
)


class DownstreamOutcome:
    """Canonical lifecycle states for URE-2 escalation/approval outcomes."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVERTED = "reverted"
    COMPLETED = "completed"
    FAILED = "failed"
    ABANDONED = "abandoned"
    SUPERSEDED = "superseded"
    REPLANNED = "replanned"

    #: Legacy pending marker written by ``approval_live.record_live_escalation``.
    LIVE_PENDING = "selected_pending_execution"

    CANONICAL: frozenset[str] = frozenset(
        {
            PENDING,
            APPROVED,
            REJECTED,
            REVERTED,
            COMPLETED,
            FAILED,
            ABANDONED,
            SUPERSEDED,
            REPLANNED,
        }
    )

    OPEN: frozenset[str] = frozenset({PENDING, LIVE_PENDING})

    TERMINAL: frozenset[str] = frozenset(
        {
            REJECTED,
            REVERTED,
            COMPLETED,
            FAILED,
            ABANDONED,
            SUPERSEDED,
            REPLANNED,
        }
    )

    ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
        PENDING: frozenset(
            {
                APPROVED,
                REJECTED,
                REVERTED,
                COMPLETED,
                FAILED,
                ABANDONED,
                SUPERSEDED,
                REPLANNED,
            }
        ),
        LIVE_PENDING: frozenset(
            {
                APPROVED,
                REJECTED,
                REVERTED,
                COMPLETED,
                FAILED,
                ABANDONED,
                SUPERSEDED,
                REPLANNED,
            }
        ),
        APPROVED: frozenset({COMPLETED, REVERTED, FAILED}),
    }

    @classmethod
    def is_open(cls, outcome: str | None) -> bool:
        return outcome is None or outcome in cls.OPEN

    @classmethod
    def is_terminal(cls, outcome: str | None) -> bool:
        return outcome in cls.TERMINAL

    @classmethod
    def can_transition(cls, current: str | None, target: str) -> bool:
        if target not in cls.CANONICAL:
            return False
        effective_current = cls.PENDING if current is None else current
        allowed = cls.ALLOWED_TRANSITIONS.get(effective_current)
        return allowed is not None and target in allowed


#: Canonical mapping from CP3 ``EscalationSink`` resolution codes to URE-2 outcomes.
RESOLUTION_CODE_TO_OUTCOME: dict[str, str] = {
    "RESOLVED_APPROVED": DownstreamOutcome.APPROVED,
    "RESOLVED_REJECTED": DownstreamOutcome.REJECTED,
    "RESOLVED_HUMAN": DownstreamOutcome.COMPLETED,
    "RESOLVED_AUTOMATED": DownstreamOutcome.COMPLETED,
    "RESOLVED_SUPERSEDED": DownstreamOutcome.REVERTED,
    "RESOLVED_REPLANNED": DownstreamOutcome.REVERTED,
    "RESOLVED_ABANDONED": DownstreamOutcome.ABANDONED,
}


class EscalationApprovalValidationError(ValueError):
    """Raised when an :class:`EscalationApprovalRecord` violates the URE-2 schema."""


class EscalationApprovalNotFound(LookupError):
    """Raised when an escalation/approval record cannot be located for backfill."""


class OutcomeTransitionError(ValueError):
    """Raised on illegal or terminal downstream-outcome transitions."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EscalationApprovalValidationError(
            f"{field_name} must be a non-empty string, got {value!r}"
        )
    return value.strip()


def _optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise EscalationApprovalValidationError(
            f"{field_name} must be None or a non-empty string, got {value!r}"
        )
    return value.strip()


def _validate_finite_float(
    value: Any,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EscalationApprovalValidationError(
            f"{field_name} must be a finite number or None, got {value!r}"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise EscalationApprovalValidationError(
            f"{field_name} must be finite, got {value!r}"
        )
    if min_val is not None and fval < min_val:
        raise EscalationApprovalValidationError(
            f"{field_name} must be >= {min_val}, got {fval}"
        )
    if max_val is not None and fval > max_val:
        raise EscalationApprovalValidationError(
            f"{field_name} must be <= {max_val}, got {fval}"
        )
    return fval


def _validate_alternatives(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise EscalationApprovalValidationError(
            f"alternatives_considered must be a sequence of strings, got {type(value).__name__}"
        )
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise EscalationApprovalValidationError(
                f"alternatives_considered[{idx}] must be a non-empty string, got {item!r}"
            )
        out.append(item.strip())
    return tuple(out)


def _validate_uncertainty_components(value: Any) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise EscalationApprovalValidationError(
            f"uncertainty_components must be a mapping of str->float, got {type(value).__name__}"
        )
    out: dict[str, float] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not k.strip():
            raise EscalationApprovalValidationError(
                f"uncertainty_components key must be a non-empty string, got {k!r}"
            )
        fval = _validate_finite_float(v, f"uncertainty_components[{k!r}]")
        if fval is None:
            raise EscalationApprovalValidationError(
                f"uncertainty_components[{k!r}] cannot be None"
            )
        out[k.strip()] = fval
    return out


def _validate_metadata(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise EscalationApprovalValidationError(
            f"metadata must be a mapping, got {type(value).__name__}"
        )
    return dict(value)


def _validate_outcome_history(value: Any) -> tuple[dict[str, Any], ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise EscalationApprovalValidationError(
            f"outcome_history must be a sequence of mappings, got {type(value).__name__}"
        )
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(value):
        if not isinstance(entry, Mapping):
            raise EscalationApprovalValidationError(
                f"outcome_history[{idx}] must be a mapping, got {type(entry).__name__}"
            )
        out.append(dict(entry))
    return tuple(out)


def _decode_json_field(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def compute_escalation_behavior_signature(
    *,
    task_signature: str,
    selected_role: str,
    selected_model: str | None = None,
    alternatives_considered: Sequence[str] = (),
    trigger_reason: str = "",
    approval_boundary: str = "",
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 behavior signature fingerprint for an escalation decision."""
    payload: dict[str, Any] = {
        "schema": ESCALATION_APPROVAL_SCHEMA_ID,
        "task_signature": task_signature,
        "selected_role": selected_role,
        "selected_model": selected_model,
        "alternatives_considered": list(alternatives_considered),
        "trigger_reason": trigger_reason,
        "approval_boundary": approval_boundary,
    }
    if extra:
        payload["extra"] = dict(extra)
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EscalationApprovalRecord:
    """Typed, schema-versioned URE-2 approval/escalation harness-state record.

    All 11 URE-2 minimum fields are first-class typed attributes:
      1. ``request_id``
      2. ``task_signature``
      3. ``selected_role`` / ``selected_model``
      4. ``alternatives_considered``
      5. ``quality_score``
      6. ``uncertainty_score`` / ``uncertainty_components``
      7. ``trigger_reason``
      8. ``approval_boundary`` ("what this approval permits")
      9. ``actor`` (human or system actor)
      10. ``downstream_outcome``
      11. ``behavior_signature`` (plus EXM-3 ``behavior_signature_id`` & ``governance_level``)
    """

    request_id: str
    task_signature: str
    selected_role: str
    selected_model: str | None = None
    alternatives_considered: tuple[str, ...] = ()
    quality_score: float | None = None
    uncertainty_score: float | None = None
    uncertainty_components: dict[str, float] = field(default_factory=dict)
    trigger_reason: str = ""
    approval_boundary: str = ""
    actor: str = "system"
    downstream_outcome: str = DownstreamOutcome.PENDING
    behavior_signature: str | None = None

    # EXM-3 / canonical trace-store linkage & audit metadata
    behavior_signature_id: int | None = None
    event_id: int | None = None
    escalation_id: str | None = None
    governance_level: str = GovernanceLevel.RAW
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = ESCALATION_APPROVAL_SCHEMA_VERSION
    schema_id: str = ESCALATION_APPROVAL_SCHEMA_ID
    created_ts_utc: str = field(default_factory=_now_iso)
    record_id: int | None = None
    outcome_updated_ts_utc: str | None = None
    outcome_actor: str | None = None
    outcome_history: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "request_id", _require_non_empty_str(self.request_id, "request_id")
        )
        object.__setattr__(
            self,
            "task_signature",
            _require_non_empty_str(self.task_signature, "task_signature"),
        )
        object.__setattr__(
            self,
            "selected_role",
            _require_non_empty_str(self.selected_role, "selected_role"),
        )
        object.__setattr__(
            self,
            "selected_model",
            _optional_non_empty_str(self.selected_model, "selected_model"),
        )
        object.__setattr__(
            self,
            "alternatives_considered",
            _validate_alternatives(self.alternatives_considered),
        )
        object.__setattr__(
            self,
            "quality_score",
            _validate_finite_float(self.quality_score, "quality_score"),
        )
        object.__setattr__(
            self,
            "uncertainty_score",
            _validate_finite_float(
                self.uncertainty_score,
                "uncertainty_score",
                min_val=0.0,
                max_val=1.0,
            ),
        )
        object.__setattr__(
            self,
            "uncertainty_components",
            _validate_uncertainty_components(self.uncertainty_components),
        )
        object.__setattr__(
            self,
            "trigger_reason",
            _require_non_empty_str(self.trigger_reason, "trigger_reason"),
        )
        object.__setattr__(
            self,
            "approval_boundary",
            _require_non_empty_str(self.approval_boundary, "approval_boundary"),
        )
        object.__setattr__(
            self, "actor", _require_non_empty_str(self.actor, "actor")
        )
        outcome = _require_non_empty_str(self.downstream_outcome, "downstream_outcome")
        if outcome not in DownstreamOutcome.CANONICAL:
            raise EscalationApprovalValidationError(
                f"downstream_outcome must be one of {sorted(DownstreamOutcome.CANONICAL)}, "
                f"got {outcome!r}"
            )
        object.__setattr__(self, "downstream_outcome", outcome)
        object.__setattr__(
            self,
            "behavior_signature",
            _optional_non_empty_str(self.behavior_signature, "behavior_signature"),
        )
        if self.behavior_signature_id is not None and (
            isinstance(self.behavior_signature_id, bool)
            or not isinstance(self.behavior_signature_id, int)
            or self.behavior_signature_id <= 0
        ):
            raise EscalationApprovalValidationError(
                f"behavior_signature_id must be a positive int or None, got {self.behavior_signature_id!r}"
            )
        if self.event_id is not None and (
            isinstance(self.event_id, bool)
            or not isinstance(self.event_id, int)
            or self.event_id <= 0
        ):
            raise EscalationApprovalValidationError(
                f"event_id must be a positive int or None, got {self.event_id!r}"
            )
        object.__setattr__(
            self,
            "escalation_id",
            _optional_non_empty_str(self.escalation_id, "escalation_id"),
        )
        if self.governance_level not in GovernanceLevel.ALL:
            raise EscalationApprovalValidationError(
                f"governance_level must be one of {GovernanceLevel.ALL}, got {self.governance_level!r}"
            )
        object.__setattr__(self, "metadata", _validate_metadata(self.metadata))
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version <= 0
        ):
            raise EscalationApprovalValidationError(
                f"schema_version must be a positive int, got {self.schema_version!r}"
            )
        object.__setattr__(
            self, "schema_id", _require_non_empty_str(self.schema_id, "schema_id")
        )
        object.__setattr__(
            self,
            "created_ts_utc",
            _require_non_empty_str(self.created_ts_utc, "created_ts_utc"),
        )
        if self.record_id is not None and (
            isinstance(self.record_id, bool)
            or not isinstance(self.record_id, int)
            or self.record_id <= 0
        ):
            raise EscalationApprovalValidationError(
                f"record_id must be a positive int or None, got {self.record_id!r}"
            )
        object.__setattr__(
            self,
            "outcome_updated_ts_utc",
            _optional_non_empty_str(
                self.outcome_updated_ts_utc, "outcome_updated_ts_utc"
            ),
        )
        object.__setattr__(
            self,
            "outcome_actor",
            _optional_non_empty_str(self.outcome_actor, "outcome_actor"),
        )
        object.__setattr__(
            self,
            "outcome_history",
            _validate_outcome_history(self.outcome_history),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary containing all 11+ fields."""
        return {
            "record_id": self.record_id,
            "request_id": self.request_id,
            "task_signature": self.task_signature,
            "selected_role": self.selected_role,
            "selected_model": self.selected_model,
            "alternatives_considered": list(self.alternatives_considered),
            "quality_score": self.quality_score,
            "uncertainty_score": self.uncertainty_score,
            "uncertainty_components": dict(self.uncertainty_components),
            "trigger_reason": self.trigger_reason,
            "approval_boundary": self.approval_boundary,
            "actor": self.actor,
            "downstream_outcome": self.downstream_outcome,
            "behavior_signature": self.behavior_signature,
            "behavior_signature_id": self.behavior_signature_id,
            "event_id": self.event_id,
            "escalation_id": self.escalation_id,
            "governance_level": self.governance_level,
            "metadata": dict(self.metadata),
            "schema_version": self.schema_version,
            "schema_id": self.schema_id,
            "created_ts_utc": self.created_ts_utc,
            "outcome_updated_ts_utc": self.outcome_updated_ts_utc,
            "outcome_actor": self.outcome_actor,
            "outcome_history": [dict(entry) for entry in self.outcome_history],
        }

    def audit_snapshot(self) -> dict[str, Any]:
        """Return a snapshot of all immutable decision-time audit fields."""
        d = self.to_dict()
        return {k: d[k] for k in IMMUTABLE_AUDIT_FIELDS}

    def to_approval_record(self) -> ApprovalRecord:
        """Project onto the underlying ``harness_schema.ApprovalRecord`` carrier."""
        return ApprovalRecord(
            request_id=self.request_id,
            event_id=self.event_id,
            task_signature=self.task_signature,
            selected_role=self.selected_role,
            selected_model=self.selected_model,
            alternatives=list(self.alternatives_considered),
            quality_score=self.quality_score,
            uncertainty_score=self.uncertainty_score,
            uncertainty_components=dict(self.uncertainty_components),
            trigger_reason=self.trigger_reason,
            approval_boundary=self.approval_boundary,
            actor=self.actor,
            downstream_outcome=self.downstream_outcome,
            behavior_signature_id=self.behavior_signature_id,
            behavior_signature=self.behavior_signature,
            escalation_id=self.escalation_id,
            governance_level=self.governance_level,
            metadata=dict(self.metadata) if self.metadata else None,
            outcome_updated_ts_utc=self.outcome_updated_ts_utc,
            outcome_actor=self.outcome_actor,
            outcome_history=list(self.outcome_history) if self.outcome_history else None,
            record_schema=self.schema_id,
            schema_version=self.schema_version,
            created_ts_utc=self.created_ts_utc,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EscalationApprovalRecord:
        """Construct and strictly validate from a dictionary."""
        if not isinstance(data, Mapping):
            raise EscalationApprovalValidationError(
                f"data must be a mapping, got {type(data).__name__}"
            )
        return cls(
            request_id=data.get("request_id"),  # type: ignore[arg-type]
            task_signature=data.get("task_signature"),  # type: ignore[arg-type]
            selected_role=data.get("selected_role"),  # type: ignore[arg-type]
            selected_model=data.get("selected_model"),
            alternatives_considered=data.get("alternatives_considered")
            if "alternatives_considered" in data
            else data.get("alternatives") or (),
            quality_score=data.get("quality_score"),
            uncertainty_score=data.get("uncertainty_score"),
            uncertainty_components=data.get("uncertainty_components") or {},
            trigger_reason=data.get("trigger_reason"),  # type: ignore[arg-type]
            approval_boundary=data.get("approval_boundary"),  # type: ignore[arg-type]
            actor=data.get("actor", "system"),
            downstream_outcome=data.get("downstream_outcome", DownstreamOutcome.PENDING),
            behavior_signature=data.get("behavior_signature"),
            behavior_signature_id=data.get("behavior_signature_id"),
            event_id=data.get("event_id"),
            escalation_id=data.get("escalation_id"),
            governance_level=data.get("governance_level") or GovernanceLevel.RAW,
            metadata=data.get("metadata") or {},
            schema_version=data.get("schema_version", ESCALATION_APPROVAL_SCHEMA_VERSION),
            schema_id=data.get("schema_id", ESCALATION_APPROVAL_SCHEMA_ID),
            created_ts_utc=data.get("created_ts_utc") or _now_iso(),
            record_id=data.get("record_id"),
            outcome_updated_ts_utc=data.get("outcome_updated_ts_utc"),
            outcome_actor=data.get("outcome_actor"),
            outcome_history=data.get("outcome_history") or (),
        )

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
        *,
        strict: bool = False,
    ) -> EscalationApprovalRecord:
        """Hydrate from an ``approval_record`` SQLite row (optionally joined with ``behavior_signature``).

        When ``strict=False`` (default for read-side queries), legacy v2 rows written by
        ``approval_live`` or ``uncertainty_shadow`` (which may carry NULL ``task_signature``
        or live outcomes like ``"returned"`` / ``"raised:TimeoutError"``) are preserved
        faithfully without failing hydration.
        """
        alts_raw = _decode_json_field(row.get("alternatives"), [])
        if isinstance(alts_raw, str):
            alts: tuple[str, ...] = (alts_raw,) if alts_raw.strip() else ()
        elif isinstance(alts_raw, Sequence):
            alts = tuple(str(x) for x in alts_raw if x is not None)
        else:
            alts = ()

        ucomp_raw = _decode_json_field(row.get("uncertainty_components"), {})
        ucomp: dict[str, float] = {}
        if isinstance(ucomp_raw, Mapping):
            for k, v in ucomp_raw.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    ucomp[str(k)] = float(v)

        meta_raw = _decode_json_field(row.get("metadata_json"), {})
        metadata = dict(meta_raw) if isinstance(meta_raw, Mapping) else {}

        hist_raw = _decode_json_field(row.get("outcome_history"), [])
        if isinstance(hist_raw, Sequence) and not isinstance(hist_raw, (str, bytes)):
            history = tuple(dict(x) for x in hist_raw if isinstance(x, Mapping))
        else:
            history = ()

        behavior_sig = row.get("behavior_signature") or row.get("_linked_bs_hash")
        governance = row.get("governance_level") or GovernanceLevel.RAW
        schema_id = row.get("record_schema") or ESCALATION_APPROVAL_SCHEMA_ID

        if strict:
            return cls(
                record_id=row.get("id"),
                request_id=row.get("request_id"),  # type: ignore[arg-type]
                task_signature=row.get("task_signature"),  # type: ignore[arg-type]
                selected_role=row.get("selected_role"),  # type: ignore[arg-type]
                selected_model=row.get("selected_model"),
                alternatives_considered=alts,
                quality_score=row.get("quality_score"),
                uncertainty_score=row.get("uncertainty_score"),
                uncertainty_components=ucomp,
                trigger_reason=row.get("trigger_reason"),  # type: ignore[arg-type]
                approval_boundary=row.get("approval_boundary"),  # type: ignore[arg-type]
                actor=row.get("actor"),  # type: ignore[arg-type]
                downstream_outcome=row.get("downstream_outcome") or DownstreamOutcome.PENDING,
                behavior_signature=behavior_sig,
                behavior_signature_id=row.get("behavior_signature_id"),
                event_id=row.get("event_id"),
                escalation_id=row.get("escalation_id"),
                governance_level=governance,
                metadata=metadata,
                schema_version=row.get("schema_version") or ESCALATION_APPROVAL_SCHEMA_VERSION,
                schema_id=schema_id,
                created_ts_utc=row.get("created_ts_utc") or _now_iso(),
                outcome_updated_ts_utc=row.get("outcome_updated_ts_utc"),
                outcome_actor=row.get("outcome_actor"),
                outcome_history=history,
            )

        obj = object.__new__(cls)
        object.__setattr__(obj, "record_id", row.get("id"))
        object.__setattr__(obj, "request_id", row.get("request_id") or "")
        object.__setattr__(obj, "task_signature", row.get("task_signature") or "")
        object.__setattr__(obj, "selected_role", row.get("selected_role") or "")
        object.__setattr__(obj, "selected_model", row.get("selected_model"))
        object.__setattr__(obj, "alternatives_considered", alts)
        object.__setattr__(
            obj,
            "quality_score",
            float(row["quality_score"]) if row.get("quality_score") is not None else None,
        )
        object.__setattr__(
            obj,
            "uncertainty_score",
            float(row["uncertainty_score"]) if row.get("uncertainty_score") is not None else None,
        )
        object.__setattr__(obj, "uncertainty_components", ucomp)
        object.__setattr__(obj, "trigger_reason", row.get("trigger_reason") or "")
        object.__setattr__(obj, "approval_boundary", row.get("approval_boundary") or "")
        object.__setattr__(obj, "actor", row.get("actor") or "")
        object.__setattr__(
            obj,
            "downstream_outcome",
            row.get("downstream_outcome") or DownstreamOutcome.PENDING,
        )
        object.__setattr__(obj, "behavior_signature", behavior_sig)
        object.__setattr__(obj, "behavior_signature_id", row.get("behavior_signature_id"))
        object.__setattr__(obj, "event_id", row.get("event_id"))
        object.__setattr__(obj, "escalation_id", row.get("escalation_id"))
        object.__setattr__(obj, "governance_level", governance)
        object.__setattr__(obj, "metadata", metadata)
        object.__setattr__(
            obj,
            "schema_version",
            int(row.get("schema_version") or ESCALATION_APPROVAL_SCHEMA_VERSION),
        )
        object.__setattr__(obj, "schema_id", schema_id)
        object.__setattr__(obj, "created_ts_utc", row.get("created_ts_utc") or "")
        object.__setattr__(obj, "outcome_updated_ts_utc", row.get("outcome_updated_ts_utc"))
        object.__setattr__(obj, "outcome_actor", row.get("outcome_actor"))
        object.__setattr__(obj, "outcome_history", history)
        return obj


# ─── Internal SQLite Helpers ─────────────────────────────────────────────────────


class _Transaction:
    """Keep legacy insert helpers' commits inside a single outer transaction."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.execute = conn.execute

    def commit(self) -> None:
        pass


def _resolve_conn(
    target: EscalationTraceStore | sqlite3.Connection | Path | str | None,
    *,
    write: bool,
) -> tuple[sqlite3.Connection | None, bool]:
    """Return ``(conn, owns_conn)`` for a store, connection, or DB path."""
    if isinstance(target, EscalationTraceStore):
        return target.conn, False
    if isinstance(target, sqlite3.Connection):
        if write:
            ensure_harness_schema(target)
        return target, False
    path = Path(target) if target is not None else Path(DEFAULT_DB_PATH)
    if write:
        return ensure_schema(path), True
    if not path.exists():
        return None, False
    conn = sqlite3.connect(str(path))
    return conn, True


def _approval_columns(conn: sqlite3.Connection) -> set[str]:
    return {row[1] for row in conn.execute("PRAGMA table_info(approval_record)").fetchall()}


def _has_table(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def _select_approval_row_by_id(conn: sqlite3.Connection, record_id: int) -> dict[str, Any] | None:
    if not _has_table(conn, "approval_record"):
        return None
    has_bs = _has_table(conn, "behavior_signature")
    if has_bs:
        sql = (
            "SELECT ar.*, bs.signature_hash AS _linked_bs_hash "
            "FROM approval_record ar "
            "LEFT JOIN behavior_signature bs ON bs.id = ar.behavior_signature_id "
            "WHERE ar.id = ? LIMIT 1"
        )
    else:
        sql = "SELECT ar.*, NULL AS _linked_bs_hash FROM approval_record ar WHERE ar.id = ? LIMIT 1"
    cur = conn.execute(sql, (record_id,))
    row = cur.fetchone()
    if row is None:
        return None
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, row))


# ─── Persistence, Query, and Outcome Backfill API ───────────────────────────────


def persist_escalation_approval(
    target: EscalationTraceStore | sqlite3.Connection | Path | str | None,
    record: EscalationApprovalRecord,
    *,
    behavior_signature_obj: BehaviorSignature | None = None,
    auto_behavior_signature: bool = True,
    ensure_behavior_signature_row: bool = True,
) -> EscalationApprovalRecord:
    """Persist one :class:`EscalationApprovalRecord` atomically into the canonical trace store.

    Links ``behavior_signature`` / ``behavior_signature_id`` into the EXM-3 / BSV-1
    ``behavior_signature`` table within the same SQLite transaction so approval
    records and behavior signatures never drift or orphan.
    """
    if not isinstance(record, EscalationApprovalRecord):
        raise EscalationApprovalValidationError(
            f"expected EscalationApprovalRecord, got {type(record).__name__}"
        )
    conn, owns = _resolve_conn(target, write=True)
    assert conn is not None
    try:
        with conn:
            tx = _Transaction(conn)
            bs_id = record.behavior_signature_id
            bs_hash = record.behavior_signature

            if behavior_signature_obj is not None:
                if not behavior_signature_obj.signature_hash:
                    computed = bs_hash or compute_escalation_behavior_signature(
                        task_signature=record.task_signature,
                        selected_role=record.selected_role,
                        selected_model=record.selected_model,
                        alternatives_considered=record.alternatives_considered,
                        trigger_reason=record.trigger_reason,
                        approval_boundary=record.approval_boundary,
                    )
                    behavior_signature_obj = BehaviorSignature(
                        archive_member_id=behavior_signature_obj.archive_member_id,
                        trial_id=behavior_signature_obj.trial_id,
                        event_id=behavior_signature_obj.event_id or record.event_id,
                        sentinel_outcomes=behavior_signature_obj.sentinel_outcomes,
                        answer_hash=behavior_signature_obj.answer_hash,
                        route_path_hash=behavior_signature_obj.route_path_hash,
                        tool_sequence_hash=behavior_signature_obj.tool_sequence_hash,
                        escalation_path_hash=behavior_signature_obj.escalation_path_hash,
                        latency_bucket=behavior_signature_obj.latency_bucket,
                        token_bucket=behavior_signature_obj.token_bucket,
                        harness_metrics_id=behavior_signature_obj.harness_metrics_id,
                        oracle_adequacy_version=behavior_signature_obj.oracle_adequacy_version,
                        signature_hash=computed,
                        signature_confidence=behavior_signature_obj.signature_confidence,
                        schema_version=behavior_signature_obj.schema_version,
                        created_ts_utc=behavior_signature_obj.created_ts_utc,
                    )
                bs_id = insert_behavior_signature(tx, behavior_signature_obj)
                bs_hash = behavior_signature_obj.signature_hash
            elif bs_id is not None:
                row = conn.execute(
                    "SELECT signature_hash FROM behavior_signature WHERE id = ? LIMIT 1",
                    (bs_id,),
                ).fetchone()
                if row is None:
                    raise EscalationApprovalValidationError(
                        f"behavior_signature_id={bs_id} does not exist in behavior_signature"
                    )
                existing_hash = row[0]
                if bs_hash is not None and existing_hash is not None and bs_hash != existing_hash:
                    raise EscalationApprovalValidationError(
                        f"behavior_signature ({bs_hash!r}) disagrees with "
                        f"behavior_signature_id={bs_id} ({existing_hash!r})"
                    )
                bs_hash = bs_hash or existing_hash
            else:
                if bs_hash is None and auto_behavior_signature:
                    bs_hash = compute_escalation_behavior_signature(
                        task_signature=record.task_signature,
                        selected_role=record.selected_role,
                        selected_model=record.selected_model,
                        alternatives_considered=record.alternatives_considered,
                        trigger_reason=record.trigger_reason,
                        approval_boundary=record.approval_boundary,
                    )
                if bs_hash is not None and ensure_behavior_signature_row:
                    existing = conn.execute(
                        "SELECT id FROM behavior_signature WHERE signature_hash = ? "
                        "ORDER BY id DESC LIMIT 1",
                        (bs_hash,),
                    ).fetchone()
                    if existing is not None:
                        bs_id = int(existing[0])
                    else:
                        route_hash = hashlib.sha256(
                            _canonical_json(
                                [record.selected_role, list(record.alternatives_considered)]
                            ).encode("utf-8")
                        ).hexdigest()
                        bs_id = insert_behavior_signature(
                            tx,
                            BehaviorSignature(
                                event_id=record.event_id,
                                route_path_hash=route_hash,
                                escalation_path_hash=route_hash,
                                signature_hash=bs_hash,
                                signature_confidence="partial",
                            ),
                        )

            approval_row = record.to_approval_record()
            approval_row.behavior_signature_id = bs_id
            approval_row.behavior_signature = bs_hash
            row_id = insert_approval_record(tx, approval_row)

        stored = _select_approval_row_by_id(conn, row_id)
        assert stored is not None
        return EscalationApprovalRecord.from_row(stored, strict=True)
    finally:
        if owns:
            conn.close()


def get_escalation_approval(
    target: EscalationTraceStore | sqlite3.Connection | Path | str | None,
    record_id: int,
) -> EscalationApprovalRecord | None:
    """Fetch a single escalation/approval record by integer ``record_id``."""
    if isinstance(record_id, bool) or not isinstance(record_id, int) or record_id <= 0:
        raise ValueError(f"record_id must be a positive int, got {record_id!r}")
    conn, owns = _resolve_conn(target, write=False)
    if conn is None:
        return None
    try:
        row = _select_approval_row_by_id(conn, record_id)
        return EscalationApprovalRecord.from_row(row) if row is not None else None
    finally:
        if owns:
            conn.close()


def _build_approval_where(
    conn: sqlite3.Connection,
    *,
    request_id: str | None = None,
    task_signature: str | None = None,
    behavior_signature: str | None = None,
    behavior_signature_id: int | None = None,
    actor: str | None = None,
    selected_role: str | None = None,
    selected_model: str | None = None,
    trigger_reason: str | None = None,
    downstream_outcome: str | None = None,
    governance_level: str | None = None,
    escalation_id: str | None = None,
) -> tuple[str, list[Any], bool] | None:
    if not _has_table(conn, "approval_record"):
        return None
    cols = _approval_columns(conn)
    has_bs = _has_table(conn, "behavior_signature")
    clauses: list[str] = ["1=1"]
    params: list[Any] = []

    if request_id is not None:
        clauses.append("ar.request_id = ?")
        params.append(request_id)
    if task_signature is not None:
        clauses.append("ar.task_signature = ?")
        params.append(task_signature)
    if behavior_signature is not None:
        if "behavior_signature" in cols and has_bs:
            clauses.append("(ar.behavior_signature = ? OR bs.signature_hash = ?)")
            params.extend([behavior_signature, behavior_signature])
        elif "behavior_signature" in cols:
            clauses.append("ar.behavior_signature = ?")
            params.append(behavior_signature)
        elif has_bs:
            clauses.append("bs.signature_hash = ?")
            params.append(behavior_signature)
        else:
            return None
    if behavior_signature_id is not None:
        clauses.append("ar.behavior_signature_id = ?")
        params.append(behavior_signature_id)
    if actor is not None:
        clauses.append("ar.actor = ?")
        params.append(actor)
    if selected_role is not None:
        clauses.append("ar.selected_role = ?")
        params.append(selected_role)
    if selected_model is not None:
        clauses.append("ar.selected_model = ?")
        params.append(selected_model)
    if trigger_reason is not None:
        clauses.append("ar.trigger_reason = ?")
        params.append(trigger_reason)
    if downstream_outcome is not None:
        clauses.append("ar.downstream_outcome = ?")
        params.append(downstream_outcome)
    if governance_level is not None:
        if "governance_level" not in cols:
            return None
        clauses.append("ar.governance_level = ?")
        params.append(governance_level)
    if escalation_id is not None:
        if "escalation_id" not in cols:
            return None
        clauses.append("ar.escalation_id = ?")
        params.append(escalation_id)

    join_sql = (
        "LEFT JOIN behavior_signature bs ON bs.id = ar.behavior_signature_id "
        if has_bs
        else ""
    )
    return f"FROM approval_record ar {join_sql}WHERE {' AND '.join(clauses)}", params, has_bs


def query_escalation_approvals(
    target: EscalationTraceStore | sqlite3.Connection | Path | str | None,
    *,
    request_id: str | None = None,
    task_signature: str | None = None,
    behavior_signature: str | None = None,
    behavior_signature_id: int | None = None,
    actor: str | None = None,
    selected_role: str | None = None,
    selected_model: str | None = None,
    trigger_reason: str | None = None,
    downstream_outcome: str | None = None,
    governance_level: str | None = None,
    escalation_id: str | None = None,
    limit: int | None = 100,
    offset: int = 0,
    order: str = "desc",
) -> list[EscalationApprovalRecord]:
    """Query persisted URE-2 approval/escalation records from the canonical trace store."""
    if order not in ("asc", "desc"):
        raise ValueError(f"order must be 'asc' or 'desc', got {order!r}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"offset must be a non-negative int, got {offset!r}")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError(f"limit must be a non-negative int or None, got {limit!r}")

    conn, owns = _resolve_conn(target, write=False)
    if conn is None:
        return []
    try:
        built = _build_approval_where(
            conn,
            request_id=request_id,
            task_signature=task_signature,
            behavior_signature=behavior_signature,
            behavior_signature_id=behavior_signature_id,
            actor=actor,
            selected_role=selected_role,
            selected_model=selected_model,
            trigger_reason=trigger_reason,
            downstream_outcome=downstream_outcome,
            governance_level=governance_level,
            escalation_id=escalation_id,
        )
        if built is None:
            return []
        from_where, params, has_bs = built
        linked_col = "bs.signature_hash AS _linked_bs_hash" if has_bs else "NULL AS _linked_bs_hash"
        direction = "ASC" if order == "asc" else "DESC"
        sql = (
            f"SELECT ar.*, {linked_col} {from_where} "
            f"ORDER BY ar.created_ts_utc {direction}, ar.id {direction}"
        )
        if limit is not None:
            if offset > 0:
                sql += " LIMIT ? OFFSET ?"
                params.extend([int(limit), int(offset)])
            else:
                sql += " LIMIT ?"
                params.append(int(limit))
        elif offset > 0:
            sql += " LIMIT -1 OFFSET ?"
            params.append(int(offset))
        cur = conn.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [
            EscalationApprovalRecord.from_row(dict(zip(cols, row)))
            for row in cur.fetchall()
        ]
    finally:
        if owns:
            conn.close()


def count_escalation_approvals(
    target: EscalationTraceStore | sqlite3.Connection | Path | str | None,
    *,
    request_id: str | None = None,
    task_signature: str | None = None,
    behavior_signature: str | None = None,
    behavior_signature_id: int | None = None,
    actor: str | None = None,
    selected_role: str | None = None,
    selected_model: str | None = None,
    trigger_reason: str | None = None,
    downstream_outcome: str | None = None,
    governance_level: str | None = None,
    escalation_id: str | None = None,
) -> int:
    """Count matching URE-2 approval/escalation records."""
    conn, owns = _resolve_conn(target, write=False)
    if conn is None:
        return 0
    try:
        built = _build_approval_where(
            conn,
            request_id=request_id,
            task_signature=task_signature,
            behavior_signature=behavior_signature,
            behavior_signature_id=behavior_signature_id,
            actor=actor,
            selected_role=selected_role,
            selected_model=selected_model,
            trigger_reason=trigger_reason,
            downstream_outcome=downstream_outcome,
            governance_level=governance_level,
            escalation_id=escalation_id,
        )
        if built is None:
            return 0
        from_where, params, _ = built
        row = conn.execute(f"SELECT COUNT(*) {from_where}", params).fetchone()
        return int(row[0]) if row is not None else 0
    finally:
        if owns:
            conn.close()


DISAGREEMENT_CAUSES: frozenset[str] = frozenset(
    {"missing_context", "policy_ambiguity", "model_error", "infra_failure"}
)
RETRAINING_ELIGIBLE_DISAGREEMENT_CAUSE = "model_error"


def validate_disagreement_cause(value: str | None) -> str | None:
    """Strictly validate a disagreement cause. ``None`` passes through.

    Matching is exact and case-sensitive: no stripping or case folding, so
    ``" model_error"``, ``"MODEL_ERROR"`` and ``""`` all raise.
    """
    if value is None:
        return None
    if not isinstance(value, str) or value not in DISAGREEMENT_CAUSES:
        raise EscalationApprovalValidationError(
            f"invalid disagreement_cause {value!r}; must be one of "
            f"{sorted(DISAGREEMENT_CAUSES)}"
        )
    return value


def _history_cause(record: Any) -> str | None:
    """Latest ``disagreement_cause`` recorded in a record's outcome_history."""
    if isinstance(record, EscalationApprovalRecord):
        history: Any = record.outcome_history
    elif isinstance(record, dict):
        history = record.get("outcome_history")
        if isinstance(history, str):
            history = _decode_json_field(history, [])
    else:
        return None
    if not isinstance(history, (list, tuple)):
        return None
    for entry in reversed(history):
        if isinstance(entry, dict) and "disagreement_cause" in entry:
            cause = entry["disagreement_cause"]
            return cause if isinstance(cause, str) else None
    return None


def is_retraining_eligible_disagreement(record: Any) -> bool:
    """Fail-closed: True only if the recorded cause is exactly ``model_error``."""
    return _history_cause(record) == RETRAINING_ELIGIBLE_DISAGREEMENT_CAUSE


def filter_model_error_retraining_candidates(records: Any) -> list[Any]:
    """Keep only ``model_error`` rows as label-correction candidates."""
    return [r for r in (records or ()) if is_retraining_eligible_disagreement(r)]


def update_downstream_outcome(
    target: EscalationTraceStore | sqlite3.Connection | Path | str | None,
    request_id: str,
    downstream_outcome: str,
    *,
    actor: str | None = None,
    note: str | None = None,
    record_id: int | None = None,
    escalation_id: str | None = None,
    governance_level: str | None = None,
    updated_ts_utc: str | None = None,
    disagreement_cause: str | None = None,
) -> EscalationApprovalRecord:
    """Backfill ``downstream_outcome`` on an existing approval record while preserving all audit fields.

    Allowed transitions:
      * ``pending`` / ``selected_pending_execution`` -> ``approved``, ``rejected``,
        ``reverted``, ``completed``, ``failed``, ``abandoned``, ``superseded``, ``replanned``
      * ``approved`` -> ``completed``, ``reverted``, ``failed``
      * Terminal outcomes (``rejected``, ``reverted``, ``completed``, ``failed``,
        ``abandoned``, ``superseded``, ``replanned``) cannot be transitioned further.

    All original decision-time audit fields remain strictly immutable (guarded both
    by the narrow ``UPDATE`` column list and the SQLite ``approval_record_immutable_audit``
    ``BEFORE UPDATE`` trigger).
    """
    outcome = _require_non_empty_str(downstream_outcome, "downstream_outcome")
    if outcome not in DownstreamOutcome.CANONICAL:
        raise OutcomeTransitionError(
            f"unknown downstream_outcome {outcome!r}; must be one of "
            f"{sorted(DownstreamOutcome.CANONICAL)}"
        )
    if governance_level is not None and governance_level not in GovernanceLevel.ALL:
        raise EscalationApprovalValidationError(
            f"invalid governance_level: {governance_level!r}"
        )
    norm_cause = validate_disagreement_cause(disagreement_cause)
    norm_actor = _optional_non_empty_str(actor, "actor")
    norm_note = _optional_non_empty_str(note, "note")
    ts = _optional_non_empty_str(updated_ts_utc, "updated_ts_utc") or _now_iso()

    conn, owns = _resolve_conn(target, write=True)
    assert conn is not None
    try:
        with conn:
            target_row = _locate_backfill_row(
                conn,
                request_id=request_id,
                record_id=record_id,
                escalation_id=escalation_id,
            )
            if target_row is None:
                ident = (
                    f"record_id={record_id}"
                    if record_id is not None
                    else f"escalation_id={escalation_id}"
                    if escalation_id is not None
                    else f"request_id={request_id!r}"
                )
                raise EscalationApprovalNotFound(
                    f"no approval_record found for {ident}"
                )

            current = target_row.get("downstream_outcome")
            if not DownstreamOutcome.can_transition(current, outcome):
                raise OutcomeTransitionError(
                    f"illegal downstream_outcome transition {current!r} -> {outcome!r} "
                    f"for approval_record id={target_row['id']}"
                )

            existing_history = _decode_json_field(target_row.get("outcome_history"), [])
            if not isinstance(existing_history, list):
                existing_history = []
            entry: dict[str, Any] = {
                "from": current or DownstreamOutcome.PENDING,
                "to": outcome,
                "ts_utc": ts,
            }
            if norm_actor is not None:
                entry["actor"] = norm_actor
            if norm_note is not None:
                entry["note"] = norm_note
            if norm_cause is not None:
                entry["disagreement_cause"] = norm_cause
            new_history = [*existing_history, entry]

            if governance_level is not None:
                conn.execute(
                    "UPDATE approval_record "
                    "SET downstream_outcome = ?, outcome_updated_ts_utc = ?, "
                    "outcome_actor = ?, outcome_history = ?, governance_level = ? "
                    "WHERE id = ?",
                    (
                        outcome,
                        ts,
                        norm_actor,
                        _canonical_json(new_history),
                        governance_level,
                        int(target_row["id"]),
                    ),
                )
            else:
                conn.execute(
                    "UPDATE approval_record "
                    "SET downstream_outcome = ?, outcome_updated_ts_utc = ?, "
                    "outcome_actor = ?, outcome_history = ? "
                    "WHERE id = ?",
                    (
                        outcome,
                        ts,
                        norm_actor,
                        _canonical_json(new_history),
                        int(target_row["id"]),
                    ),
                )

        refreshed = _select_approval_row_by_id(conn, int(target_row["id"]))
        assert refreshed is not None
        return EscalationApprovalRecord.from_row(refreshed)
    finally:
        if owns:
            conn.close()


def _locate_backfill_row(
    conn: sqlite3.Connection,
    *,
    request_id: str | None,
    record_id: int | None,
    escalation_id: str | None,
) -> dict[str, Any] | None:
    if record_id is not None:
        row = _select_approval_row_by_id(conn, record_id)
        if row is None:
            return None
        if request_id and row.get("request_id") != request_id:
            return None
        return row

    if escalation_id is not None:
        cur = conn.execute(
            "SELECT * FROM approval_record WHERE escalation_id = ? ORDER BY id DESC LIMIT 1",
            (escalation_id,),
        )
        found = cur.fetchone()
        if found is None:
            return None
        row = dict(zip([d[0] for d in cur.description], found))
        if request_id and row.get("request_id") != request_id:
            return None
        return row

    if not request_id:
        raise EscalationApprovalValidationError(
            "request_id, record_id, or escalation_id is required"
        )

    # Prefer the latest non-terminal record for this request_id; fall back to the
    # latest row overall so terminal-state attempts raise OutcomeTransitionError.
    cur = conn.execute(
        "SELECT * FROM approval_record WHERE request_id = ? ORDER BY id DESC",
        (request_id,),
    )
    rows = cur.fetchall()
    if not rows:
        return None
    cols = [d[0] for d in cur.description]
    dicts = [dict(zip(cols, r)) for r in rows]
    for item in dicts:
        if not DownstreamOutcome.is_terminal(item.get("downstream_outcome")):
            return item
    return dicts[0]


# ─── Store Facade ───────────────────────────────────────────────────────────────


class EscalationTraceStore:
    """Thin facade over the canonical unified trace store for URE-2 approval state.

    Shares ``events.sqlite`` (via :func:`src.trace.store.ensure_schema`) — never
    creates a second SQLite database.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        self._owns_conn = conn is None
        if conn is not None:
            self._conn = ensure_harness_schema(conn)
            self._db_path = Path(db_path) if db_path is not None else None
        else:
            self._db_path = Path(db_path) if db_path is not None else Path(DEFAULT_DB_PATH)
            self._conn = ensure_schema(self._db_path)

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def close(self) -> None:
        if self._owns_conn:
            try:
                self._conn.close()
            except Exception:  # pragma: no cover - defensive
                pass

    def __enter__(self) -> EscalationTraceStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def record(
        self,
        approval: EscalationApprovalRecord,
        *,
        behavior_signature_obj: BehaviorSignature | None = None,
        auto_behavior_signature: bool = True,
        ensure_behavior_signature_row: bool = True,
    ) -> EscalationApprovalRecord:
        return persist_escalation_approval(
            self._conn,
            approval,
            behavior_signature_obj=behavior_signature_obj,
            auto_behavior_signature=auto_behavior_signature,
            ensure_behavior_signature_row=ensure_behavior_signature_row,
        )

    def get(self, record_id: int) -> EscalationApprovalRecord | None:
        return get_escalation_approval(self._conn, record_id)

    def get_by_request_id(
        self, request_id: str, *, order: str = "desc"
    ) -> list[EscalationApprovalRecord]:
        return query_escalation_approvals(
            self._conn, request_id=request_id, order=order, limit=None
        )

    def get_by_escalation_id(
        self, escalation_id: str
    ) -> EscalationApprovalRecord | None:
        rows = query_escalation_approvals(
            self._conn, escalation_id=escalation_id, limit=1
        )
        return rows[0] if rows else None

    def query(
        self,
        *,
        request_id: str | None = None,
        task_signature: str | None = None,
        behavior_signature: str | None = None,
        behavior_signature_id: int | None = None,
        actor: str | None = None,
        selected_role: str | None = None,
        selected_model: str | None = None,
        trigger_reason: str | None = None,
        downstream_outcome: str | None = None,
        governance_level: str | None = None,
        escalation_id: str | None = None,
        limit: int | None = 100,
        offset: int = 0,
        order: str = "desc",
    ) -> list[EscalationApprovalRecord]:
        return query_escalation_approvals(
            self._conn,
            request_id=request_id,
            task_signature=task_signature,
            behavior_signature=behavior_signature,
            behavior_signature_id=behavior_signature_id,
            actor=actor,
            selected_role=selected_role,
            selected_model=selected_model,
            trigger_reason=trigger_reason,
            downstream_outcome=downstream_outcome,
            governance_level=governance_level,
            escalation_id=escalation_id,
            limit=limit,
            offset=offset,
            order=order,
        )

    def count(
        self,
        *,
        request_id: str | None = None,
        task_signature: str | None = None,
        behavior_signature: str | None = None,
        behavior_signature_id: int | None = None,
        actor: str | None = None,
        selected_role: str | None = None,
        selected_model: str | None = None,
        trigger_reason: str | None = None,
        downstream_outcome: str | None = None,
        governance_level: str | None = None,
        escalation_id: str | None = None,
    ) -> int:
        return count_escalation_approvals(
            self._conn,
            request_id=request_id,
            task_signature=task_signature,
            behavior_signature=behavior_signature,
            behavior_signature_id=behavior_signature_id,
            actor=actor,
            selected_role=selected_role,
            selected_model=selected_model,
            trigger_reason=trigger_reason,
            downstream_outcome=downstream_outcome,
            governance_level=governance_level,
            escalation_id=escalation_id,
        )

    def update_downstream_outcome(
        self,
        request_id: str,
        downstream_outcome: str,
        *,
        actor: str | None = None,
        note: str | None = None,
        record_id: int | None = None,
        escalation_id: str | None = None,
        governance_level: str | None = None,
        updated_ts_utc: str | None = None,
        disagreement_cause: str | None = None,
    ) -> EscalationApprovalRecord:
        return update_downstream_outcome(
            self._conn,
            request_id,
            downstream_outcome,
            actor=actor,
            note=note,
            record_id=record_id,
            escalation_id=escalation_id,
            governance_level=governance_level,
            updated_ts_utc=updated_ts_utc,
            disagreement_cause=disagreement_cause,
        )


# ─── Structured Builders for HG-2 & HG-3 Escalation Payloads ───────────────────


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def build_hg2_escalation_record(
    *,
    request_id: str,
    task_signature: str,
    selected_role: str,
    selected_model: str | None,
    original_decision: str,
    disagreement_dict: Mapping[str, Any],
    trigger_reason: str,
    quality_score: float | None = None,
    reviewer_confidence: float | None = None,
    alternatives_considered: Sequence[str] | None = None,
    uncertainty_score: float | None = None,
    uncertainty_components: Mapping[str, float] | None = None,
    approval_boundary: str | None = None,
    actor: str = "system:review_service",
    behavior_signature: str | None = None,
    escalation_id: str | None = None,
    event_id: int | None = None,
    report_id: str | None = None,
    subtask_id: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> EscalationApprovalRecord:
    """Build a schema-validated URE-2 record for an HG-2 verifier-disagreement escalation."""
    conclusive_conflicts = list(disagreement_dict.get("conflicting_conclusive_checks") or [])
    disagreement_event = disagreement_dict.get("disagreement_event")

    comps: dict[str, float] = dict(uncertainty_components or {})
    if reviewer_confidence is not None and "reviewer_uncertainty" not in comps:
        comps["reviewer_uncertainty"] = round(_clamp01(1.0 - float(reviewer_confidence)), 6)
    comps.setdefault("conclusive_verifier_conflict", 1.0)
    comps.setdefault("conflicting_check_count", float(len(conclusive_conflicts)))

    u_score = uncertainty_score
    if u_score is None:
        base_signals = [comps["conclusive_verifier_conflict"]]
        if "reviewer_uncertainty" in comps:
            base_signals.append(comps["reviewer_uncertainty"])
        u_score = round(_clamp01(sum(base_signals) / len(base_signals)), 6)

    alts = tuple(alternatives_considered) if alternatives_considered is not None else (
        original_decision,
        "escalate_adjudication",
    )
    boundary = (
        approval_boundary
        or "adjudicate single reviewer-vs-conclusive-verifier disagreement; "
        "blocks silent auto-approve until resolved"
    )
    metadata: dict[str, Any] = {
        "rule": "HG-2",
        "original_decision": original_decision,
        "disagreement_event": disagreement_event,
        "disposition": disagreement_dict.get("disposition"),
        "report_id": report_id,
        "subtask_id": subtask_id,
        "conflicting_conclusive_checks": conclusive_conflicts,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    sig = behavior_signature or compute_escalation_behavior_signature(
        task_signature=task_signature,
        selected_role=selected_role,
        selected_model=selected_model,
        alternatives_considered=alts,
        trigger_reason=trigger_reason,
        approval_boundary=boundary,
        extra={
            "rule": "HG-2",
            "disagreement_event": disagreement_event,
            "original_decision": original_decision,
        },
    )
    return EscalationApprovalRecord(
        request_id=request_id,
        task_signature=task_signature,
        selected_role=selected_role,
        selected_model=selected_model,
        alternatives_considered=alts,
        quality_score=quality_score,
        uncertainty_score=u_score,
        uncertainty_components=comps,
        trigger_reason=trigger_reason,
        approval_boundary=boundary,
        actor=actor,
        downstream_outcome=DownstreamOutcome.PENDING,
        behavior_signature=sig,
        escalation_id=escalation_id,
        event_id=event_id,
        governance_level=GovernanceLevel.RAW,
        metadata=metadata,
    )


def build_hg3_escalation_record(
    *,
    request_id: str,
    task_signature: str,
    selected_role: str,
    selected_model: str | None,
    original_decision: str,
    protected_assessment_dict: Mapping[str, Any],
    trigger_reason: str = "PROTECTED_ACTION_GATE",
    quality_score: float | None = None,
    reviewer_confidence: float | None = None,
    alternatives_considered: Sequence[str] | None = None,
    uncertainty_score: float | None = None,
    uncertainty_components: Mapping[str, float] | None = None,
    approval_boundary: str | None = None,
    actor: str = "system:review_service",
    downstream_outcome: str = DownstreamOutcome.PENDING,
    governance_level: str = GovernanceLevel.RAW,
    behavior_signature: str | None = None,
    escalation_id: str | None = None,
    event_id: int | None = None,
    subtask_id: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> EscalationApprovalRecord:
    """Build a schema-validated URE-2 record for an HG-3 protected-action gate decision."""
    matched_classes = list(protected_assessment_dict.get("matched_classes") or [])
    contract_digest = protected_assessment_dict.get("contract_digest")
    matches = list(protected_assessment_dict.get("matches") or [])

    comps: dict[str, float] = dict(uncertainty_components or {})
    if reviewer_confidence is not None and "reviewer_uncertainty" not in comps:
        comps["reviewer_uncertainty"] = round(_clamp01(1.0 - float(reviewer_confidence)), 6)
    comps.setdefault("protected_action_risk", 1.0)
    comps.setdefault("matched_protected_class_count", float(len(matched_classes)))

    u_score = uncertainty_score
    if u_score is None:
        u_score = round(_clamp01(comps["protected_action_risk"]), 6)

    alts = tuple(alternatives_considered) if alternatives_considered is not None else (
        "escalate_human_approval",
        "reject_protected_action",
    )
    class_label = ",".join(matched_classes) if matched_classes else "protected_action"
    boundary = (
        approval_boundary
        or f"permit single protected action ({class_label}) only with explicit human approval; "
        "silent auto-approve prohibited"
    )
    metadata: dict[str, Any] = {
        "rule": "HG-3",
        "original_decision": original_decision,
        "matched_classes": matched_classes,
        "contract_digest": contract_digest,
        "matches": matches,
        "subtask_id": subtask_id,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    sig = behavior_signature or compute_escalation_behavior_signature(
        task_signature=task_signature,
        selected_role=selected_role,
        selected_model=selected_model,
        alternatives_considered=alts,
        trigger_reason=trigger_reason,
        approval_boundary=boundary,
        extra={
            "rule": "HG-3",
            "matched_classes": matched_classes,
            "contract_digest": contract_digest,
        },
    )
    return EscalationApprovalRecord(
        request_id=request_id,
        task_signature=task_signature,
        selected_role=selected_role,
        selected_model=selected_model,
        alternatives_considered=alts,
        quality_score=quality_score,
        uncertainty_score=u_score,
        uncertainty_components=comps,
        trigger_reason=trigger_reason,
        approval_boundary=boundary,
        actor=actor,
        downstream_outcome=downstream_outcome,
        behavior_signature=sig,
        escalation_id=escalation_id,
        event_id=event_id,
        governance_level=governance_level,
        metadata=metadata,
    )


__all__ = [
    "DISAGREEMENT_CAUSES",
    "RETRAINING_ELIGIBLE_DISAGREEMENT_CAUSE",
    "filter_model_error_retraining_candidates",
    "is_retraining_eligible_disagreement",
    "validate_disagreement_cause",
    "ESCALATION_APPROVAL_SCHEMA_ID",
    "ESCALATION_APPROVAL_SCHEMA_VERSION",
    "IMMUTABLE_AUDIT_FIELDS",
    "MINIMUM_REQUIRED_FIELDS",
    "RESOLUTION_CODE_TO_OUTCOME",
    "DownstreamOutcome",
    "EscalationApprovalNotFound",
    "EscalationApprovalRecord",
    "EscalationApprovalValidationError",
    "EscalationTraceStore",
    "OutcomeTransitionError",
    "build_hg2_escalation_record",
    "build_hg3_escalation_record",
    "compute_escalation_behavior_signature",
    "count_escalation_approvals",
    "get_escalation_approval",
    "persist_escalation_approval",
    "query_escalation_approvals",
    "update_downstream_outcome",
]
