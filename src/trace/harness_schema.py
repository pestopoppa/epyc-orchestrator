"""Shared harness / trace schema — the single event family for the intake-607 cluster.

Per `handoffs/active/unified-trace-memory-service.md` § "Shared Harness/Trace Schema"
(owner of record) and `routing-and-optimization-index.md` P24 implementation spine,
this module is the **build-first foundation** that HLE / BSV / URE / EXM all write to:

| family             | task   | producer                         |
|--------------------|--------|----------------------------------|
| harness_metrics    | HLE-1  | eval tower / trace ingest        |
| oracle_adequacy    | HLE-2  | suite registration               |
| behavior_signature | BSV-1  | autopilot archive accept path    |
| approval_record    | URE-2  | router / escalation              |
| failure_case       | EXM-1  | trace ingest                     |
| working_state      | EXM-2  | orchestrator working memory      |
| consult_integration_quality | P4-1 | consult lifecycle / harness     |

Contract (from the handoff):
1. every record carries `schema_version` and is keyed by a stable integer `id`;
2. cross-references use ids (`event_id`, `harness_metrics_id`, ...), never duplicated payloads;
3. schema changes are additive + versioned — no silent field repurposing;
4. consumers tolerate missing fields (`signature_confidence='partial'` for backfilled rows).

These tables live alongside the `event` table in the same SQLite store
(`src/trace/store.py`); `store.ensure_schema()` also applies this schema so a single
`ensure_schema()` yields the complete store.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Bumped only on additive, backward-compatible schema changes.
# v3 (URE-2): additive columns + audit-immutability trigger + query indices on approval_record.
# v4 (P4-1): additive consult_integration_quality table.
SCHEMA_VERSION = 4
CONSULT_INTEGRATION_QUALITY_SCHEMA_ID: str = "epyc.trace.consult_integration_quality.v1"


class GovernanceLevel:
    """Experience-governance tiers (EXM-3 / MemGovern). Higher = more trusted."""

    RAW = "raw"
    AUTO_VERIFIED = "auto_verified"
    HUMAN_REVIEWED = "human_reviewed"
    APPROVED_BASELINE = "approved_baseline"
    DEPRECATED = "deprecated"

    #: rank for relevance scoring; DEPRECATED is intentionally below RAW.
    ORDER = {
        DEPRECATED: -1,
        RAW: 0,
        AUTO_VERIFIED: 1,
        HUMAN_REVIEWED: 2,
        APPROVED_BASELINE: 3,
    }

    ALL = (RAW, AUTO_VERIFIED, HUMAN_REVIEWED, APPROVED_BASELINE, DEPRECATED)


class WorkingStateScope:
    REQUEST = "request"
    TRIAL = "trial"
    SESSION = "session"
    HANDOFF = "handoff"
    ALL = (REQUEST, TRIAL, SESSION, HANDOFF)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jdump(value: object) -> str | None:
    """Encode a list/dict to canonical JSON; pass through None and str."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, default=str, sort_keys=True)


# ─── dataclasses ────────────────────────────────────────────────────────────────


@dataclass
class HarnessMetrics:
    """HLE-1: per-trial scores on the named harness axes (rule-based, evidence-linked)."""

    suite: str | None = None
    trial_id: int | None = None
    event_id: int | None = None
    execution_fidelity: float | None = None
    feedback_interpretation: float | None = None
    planning_stability: float | None = None
    memory_coherence: float | None = None
    recovery_rate: float | None = None
    evidence_event_ids: list | str | None = None
    confidence: float | None = None
    schema_version: int = SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)


@dataclass
class OracleAdequacy:
    """HLE-2: whether a suite's success oracle actually covers the failure modes."""

    suite: str = ""
    oracle_type: str | None = None
    coverage_claim: str | None = None
    known_blind_spots: list | str | None = None
    shortcut_risk: str | None = None
    requires_external_answer: bool | None = None
    deterministic: bool | None = None
    reviewed_by: str | None = None
    schema_version: int = SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)


@dataclass
class BehaviorSignature:
    """BSV-1: behavioral fingerprint of an archive member for silent-regression diffing."""

    archive_member_id: str | None = None
    trial_id: int | None = None
    event_id: int | None = None
    sentinel_outcomes: list | dict | str | None = None
    answer_hash: str | None = None
    route_path_hash: str | None = None
    tool_sequence_hash: str | None = None
    escalation_path_hash: str | None = None
    latency_bucket: str | None = None
    token_bucket: str | None = None
    harness_metrics_id: int | None = None
    oracle_adequacy_version: int | None = None
    signature_hash: str | None = None
    signature_confidence: str = "full"  # 'full' | 'partial'
    schema_version: int = SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)


@dataclass
class ApprovalRecord:
    """URE-2: an escalation/approval decision recorded as first-class harness state."""

    request_id: str | None = None
    event_id: int | None = None
    task_signature: str | None = None
    selected_role: str | None = None
    selected_model: str | None = None
    alternatives: list | tuple | str | None = None
    quality_score: float | None = None
    uncertainty_score: float | None = None
    uncertainty_components: dict | str | None = None
    trigger_reason: str | None = None
    approval_boundary: str | None = None
    actor: str | None = None
    downstream_outcome: str | None = None
    behavior_signature_id: int | None = None
    behavior_signature: str | None = None
    escalation_id: str | None = None
    governance_level: str | None = None
    metadata: dict | str | None = None
    outcome_updated_ts_utc: str | None = None
    outcome_actor: str | None = None
    outcome_history: list | tuple | str | None = None
    record_schema: str | None = None
    schema_version: int = SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)


@dataclass
class FailureCase:
    """EXM-1: a failed trajectory stored for pattern-matched avoidance."""

    failure_id: str | None = None
    task_signature: str | None = None
    suite: str | None = None
    role_path: str | None = None
    tool_sequence_hash: str | None = None
    files_touched: list | str | None = None
    error_class: str | None = None
    root_cause_label: str | None = None
    avoidance_advice: str | None = None
    evidence_event_ids: list | str | None = None
    resolved_by_event_id: int | None = None
    governance_level: str = GovernanceLevel.RAW
    validity_score: float | None = None
    schema_version: int = SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)


@dataclass
class WorkingState:
    """EXM-2: externalized mid-task working memory (LLMs fail at latent-state persistence)."""

    key: str = ""
    scope: str = WorkingStateScope.REQUEST
    owner: str | None = None
    state_id: str | None = None
    value_json: dict | list | str | None = None
    created_from_event_id: int | None = None
    expires_at: str | None = None
    supersedes_state_id: str | None = None
    superseded: int = 0
    schema_version: int = SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)


def _validate_optional_bool(value: Any, field_name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must be bool or None, got {type(value).__name__}")


def _validate_optional_float(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be float or None, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{field_name} must be <= {max_value}, got {fval}")
    return fval


def _parse_metadata(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError("metadata JSON must decode to a dict")
        return parsed
    if isinstance(value, Mapping):
        return dict(value)
    raise ValueError(f"metadata must be a mapping, JSON str, or None, got {type(value).__name__}")


@dataclass
class ConsultIntegrationQualityRecord:
    """P4-1: consult integration-quality metrics persisted as harness trace state.

    Captures all five P4-1 metrics without blending into MemRL delegation reward:
    1. ``advice_adopted_correctly`` — did the requester act on the advice?
    2. ``issue_catch_rate`` — did consult catch real issues missed by delegation alone?
    3. ``false_block_rate`` — did consult flag a non-issue and block unnecessarily?
    4. ``downstream_answer_quality_delta`` — quality delta vs no-consult baseline
    5. ``contention_impact_tax`` — cross-role latency cost of running consults
    """

    advice_adopted_correctly: bool | None = None
    issue_catch_rate: float | None = None
    false_block_rate: float | None = None
    downstream_answer_quality_delta: float | None = None
    contention_impact_tax: float | None = None
    requester_role: str | None = None
    consult_role: str | None = None
    task_id: str | None = None
    session_id: str | None = None
    record_source: str = "harness_schema"
    record_schema: str = CONSULT_INTEGRATION_QUALITY_SCHEMA_ID
    event_id: int | None = None
    skill: str | None = None
    metadata: dict[str, Any] | str | None = None
    schema_version: int = SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)
    record_id: int | None = None

    def __post_init__(self) -> None:
        self.advice_adopted_correctly = _validate_optional_bool(
            self.advice_adopted_correctly, "advice_adopted_correctly"
        )
        self.issue_catch_rate = _validate_optional_float(
            self.issue_catch_rate, "issue_catch_rate", min_value=0.0, max_value=1.0
        )
        self.false_block_rate = _validate_optional_float(
            self.false_block_rate, "false_block_rate", min_value=0.0, max_value=1.0
        )
        self.downstream_answer_quality_delta = _validate_optional_float(
            self.downstream_answer_quality_delta, "downstream_answer_quality_delta"
        )
        self.contention_impact_tax = _validate_optional_float(
            self.contention_impact_tax, "contention_impact_tax"
        )
        self.record_source = str(self.record_source or "").strip() or "harness_schema"
        self.record_schema = (
            str(self.record_schema or "").strip() or CONSULT_INTEGRATION_QUALITY_SCHEMA_ID
        )
        for attr in ("requester_role", "consult_role", "task_id", "session_id", "skill"):
            raw = getattr(self, attr)
            if raw is not None:
                cleaned = str(raw).strip()
                setattr(self, attr, cleaned or None)
        if self.metadata is not None:
            self.metadata = _parse_metadata(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "record_schema": self.record_schema,
            "record_source": self.record_source,
            "schema_version": self.schema_version,
            "created_ts_utc": self.created_ts_utc,
            "event_id": self.event_id,
            "task_id": self.task_id,
            "session_id": self.session_id,
            "requester_role": self.requester_role,
            "consult_role": self.consult_role,
            "skill": self.skill,
            "advice_adopted_correctly": self.advice_adopted_correctly,
            "issue_catch_rate": self.issue_catch_rate,
            "false_block_rate": self.false_block_rate,
            "downstream_answer_quality_delta": self.downstream_answer_quality_delta,
            "contention_impact_tax": self.contention_impact_tax,
            "metadata": dict(self.metadata) if isinstance(self.metadata, dict) else self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConsultIntegrationQualityRecord:
        raw_adopted = data.get("advice_adopted_correctly")
        if raw_adopted in (0, 1) and not isinstance(raw_adopted, bool):
            raw_adopted = bool(raw_adopted)
        raw_meta = data.get("metadata")
        if raw_meta is None and "metadata_json" in data:
            raw_meta = data.get("metadata_json")
        return cls(
            record_id=data.get("record_id") if data.get("record_id") is not None else data.get("id"),
            advice_adopted_correctly=raw_adopted,
            issue_catch_rate=data.get("issue_catch_rate"),
            false_block_rate=data.get("false_block_rate"),
            downstream_answer_quality_delta=data.get("downstream_answer_quality_delta"),
            contention_impact_tax=data.get("contention_impact_tax"),
            requester_role=data.get("requester_role"),
            consult_role=data.get("consult_role"),
            task_id=data.get("task_id"),
            session_id=data.get("session_id"),
            record_source=str(data.get("record_source") or "harness_schema"),
            record_schema=str(
                data.get("record_schema") or CONSULT_INTEGRATION_QUALITY_SCHEMA_ID
            ),
            event_id=data.get("event_id"),
            skill=data.get("skill"),
            metadata=raw_meta,
            schema_version=int(data.get("schema_version") or SCHEMA_VERSION),
            created_ts_utc=str(data.get("created_ts_utc") or _now_iso()),
        )

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> ConsultIntegrationQualityRecord:
        return cls.from_dict(row)


# ─── DDL ──────────────────────────────────────────────────────────────────────


_HARNESS_SCHEMA = """
CREATE TABLE IF NOT EXISTS harness_metrics (
  id INTEGER PRIMARY KEY,
  event_id INTEGER,
  trial_id INTEGER,
  suite TEXT,
  execution_fidelity REAL,
  feedback_interpretation REAL,
  planning_stability REAL,
  memory_coherence REAL,
  recovery_rate REAL,
  evidence_event_ids TEXT,
  confidence REAL,
  schema_version INTEGER NOT NULL,
  created_ts_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS hm_trial ON harness_metrics(trial_id);
CREATE INDEX IF NOT EXISTS hm_suite ON harness_metrics(suite);
CREATE INDEX IF NOT EXISTS hm_event ON harness_metrics(event_id);

CREATE TABLE IF NOT EXISTS oracle_adequacy (
  id INTEGER PRIMARY KEY,
  suite TEXT NOT NULL,
  oracle_type TEXT,
  coverage_claim TEXT,
  known_blind_spots TEXT,
  shortcut_risk TEXT,
  requires_external_answer INTEGER,
  deterministic INTEGER,
  reviewed_by TEXT,
  schema_version INTEGER NOT NULL,
  created_ts_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS oa_suite ON oracle_adequacy(suite);

CREATE TABLE IF NOT EXISTS behavior_signature (
  id INTEGER PRIMARY KEY,
  archive_member_id TEXT,
  trial_id INTEGER,
  event_id INTEGER,
  sentinel_outcomes TEXT,
  answer_hash TEXT,
  route_path_hash TEXT,
  tool_sequence_hash TEXT,
  escalation_path_hash TEXT,
  latency_bucket TEXT,
  token_bucket TEXT,
  harness_metrics_id INTEGER,
  oracle_adequacy_version INTEGER,
  signature_hash TEXT,
  signature_confidence TEXT NOT NULL DEFAULT 'full',
  schema_version INTEGER NOT NULL,
  created_ts_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS bs_archive ON behavior_signature(archive_member_id);
CREATE INDEX IF NOT EXISTS bs_trial ON behavior_signature(trial_id);
CREATE INDEX IF NOT EXISTS bs_hash ON behavior_signature(signature_hash);

CREATE TABLE IF NOT EXISTS approval_record (
  id INTEGER PRIMARY KEY,
  request_id TEXT,
  event_id INTEGER,
  task_signature TEXT,
  selected_role TEXT,
  selected_model TEXT,
  alternatives TEXT,
  quality_score REAL,
  uncertainty_score REAL,
  uncertainty_components TEXT,
  trigger_reason TEXT,
  approval_boundary TEXT,
  actor TEXT,
  downstream_outcome TEXT,
  behavior_signature_id INTEGER,
  behavior_signature TEXT,
  escalation_id TEXT,
  governance_level TEXT,
  metadata_json TEXT,
  outcome_updated_ts_utc TEXT,
  outcome_actor TEXT,
  outcome_history TEXT,
  record_schema TEXT,
  schema_version INTEGER NOT NULL,
  created_ts_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ar_request ON approval_record(request_id);
CREATE INDEX IF NOT EXISTS ar_task ON approval_record(task_signature);

CREATE TABLE IF NOT EXISTS failure_case (
  id INTEGER PRIMARY KEY,
  failure_id TEXT,
  task_signature TEXT,
  suite TEXT,
  role_path TEXT,
  tool_sequence_hash TEXT,
  files_touched TEXT,
  error_class TEXT,
  root_cause_label TEXT,
  avoidance_advice TEXT,
  evidence_event_ids TEXT,
  resolved_by_event_id INTEGER,
  governance_level TEXT NOT NULL DEFAULT 'raw',
  validity_score REAL,
  schema_version INTEGER NOT NULL,
  created_ts_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS fc_task ON failure_case(task_signature);
CREATE INDEX IF NOT EXISTS fc_suite ON failure_case(suite);
CREATE INDEX IF NOT EXISTS fc_error ON failure_case(error_class);
CREATE INDEX IF NOT EXISTS fc_gov ON failure_case(governance_level);
CREATE VIRTUAL TABLE IF NOT EXISTS failure_case_fts USING fts5(
  task_signature,
  suite,
  role_path,
  files_touched,
  error_class,
  root_cause_label,
  avoidance_advice,
  content='failure_case',
  content_rowid='id'
);

CREATE TABLE IF NOT EXISTS working_state (
  id INTEGER PRIMARY KEY,
  state_id TEXT,
  scope TEXT NOT NULL,
  owner TEXT,
  key TEXT NOT NULL,
  value_json TEXT,
  created_from_event_id INTEGER,
  expires_at TEXT,
  supersedes_state_id TEXT,
  superseded INTEGER NOT NULL DEFAULT 0,
  schema_version INTEGER NOT NULL,
  created_ts_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ws_lookup ON working_state(scope, owner, key, superseded);
CREATE INDEX IF NOT EXISTS ws_state_id ON working_state(state_id);

CREATE TABLE IF NOT EXISTS consult_integration_quality (
  id INTEGER PRIMARY KEY,
  event_id INTEGER,
  task_id TEXT,
  session_id TEXT,
  requester_role TEXT,
  consult_role TEXT,
  skill TEXT,
  advice_adopted_correctly INTEGER,
  issue_catch_rate REAL,
  false_block_rate REAL,
  downstream_answer_quality_delta REAL,
  contention_impact_tax REAL,
  record_source TEXT NOT NULL DEFAULT 'harness_schema',
  record_schema TEXT NOT NULL DEFAULT 'epyc.trace.consult_integration_quality.v1',
  metadata_json TEXT,
  schema_version INTEGER NOT NULL,
  created_ts_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ciq_task ON consult_integration_quality(task_id);
CREATE INDEX IF NOT EXISTS ciq_session ON consult_integration_quality(session_id);
CREATE INDEX IF NOT EXISTS ciq_consult_role ON consult_integration_quality(consult_role);
CREATE INDEX IF NOT EXISTS ciq_requester_role ON consult_integration_quality(requester_role);
"""


_APPROVAL_RECORD_V3_COLUMNS: tuple[tuple[str, str], ...] = (
    ("behavior_signature", "TEXT"),
    ("escalation_id", "TEXT"),
    ("governance_level", "TEXT"),
    ("metadata_json", "TEXT"),
    ("outcome_updated_ts_utc", "TEXT"),
    ("outcome_actor", "TEXT"),
    ("outcome_history", "TEXT"),
    ("record_schema", "TEXT"),
)

_APPROVAL_RECORD_V3_INDICES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS ar_behavior_sig ON approval_record(behavior_signature)",
    "CREATE INDEX IF NOT EXISTS ar_behavior_sig_id ON approval_record(behavior_signature_id)",
    "CREATE INDEX IF NOT EXISTS ar_actor ON approval_record(actor)",
    "CREATE INDEX IF NOT EXISTS ar_escalation ON approval_record(escalation_id)",
    "CREATE INDEX IF NOT EXISTS ar_outcome ON approval_record(downstream_outcome)",
)

# URE-2 audit-immutability guard: downstream outcome backfill may update ONLY
# downstream_outcome, outcome_updated_ts_utc, outcome_actor, outcome_history,
# and governance_level. All original decision-time audit fields are immutable.
_APPROVAL_RECORD_IMMUTABLE_TRIGGER = """
CREATE TRIGGER IF NOT EXISTS approval_record_immutable_audit
BEFORE UPDATE ON approval_record
WHEN
  NEW.request_id IS NOT OLD.request_id OR
  NEW.event_id IS NOT OLD.event_id OR
  NEW.task_signature IS NOT OLD.task_signature OR
  NEW.selected_role IS NOT OLD.selected_role OR
  NEW.selected_model IS NOT OLD.selected_model OR
  NEW.alternatives IS NOT OLD.alternatives OR
  NEW.quality_score IS NOT OLD.quality_score OR
  NEW.uncertainty_score IS NOT OLD.uncertainty_score OR
  NEW.uncertainty_components IS NOT OLD.uncertainty_components OR
  NEW.trigger_reason IS NOT OLD.trigger_reason OR
  NEW.approval_boundary IS NOT OLD.approval_boundary OR
  NEW.actor IS NOT OLD.actor OR
  NEW.behavior_signature_id IS NOT OLD.behavior_signature_id OR
  NEW.behavior_signature IS NOT OLD.behavior_signature OR
  NEW.escalation_id IS NOT OLD.escalation_id OR
  NEW.metadata_json IS NOT OLD.metadata_json OR
  NEW.record_schema IS NOT OLD.record_schema OR
  NEW.schema_version IS NOT OLD.schema_version OR
  NEW.created_ts_utc IS NOT OLD.created_ts_utc
BEGIN
  SELECT RAISE(ABORT, 'approval_record audit fields are immutable');
END;
"""


def ensure_harness_schema(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Create the harness/memory record tables if absent. Idempotent."""
    conn.executescript(_HARNESS_SCHEMA)
    _ensure_column(conn, "behavior_signature", "event_id", "INTEGER")
    conn.execute("CREATE INDEX IF NOT EXISTS bs_event ON behavior_signature(event_id)")
    for col_name, col_type in _APPROVAL_RECORD_V3_COLUMNS:
        _ensure_column(conn, "approval_record", col_name, col_type)
    for idx_sql in _APPROVAL_RECORD_V3_INDICES:
        conn.execute(idx_sql)
    conn.execute(_APPROVAL_RECORD_IMMUTABLE_TRIGGER)
    conn.execute("INSERT INTO failure_case_fts(failure_case_fts) VALUES('rebuild')")
    conn.commit()
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, column_type: str) -> None:
    columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "duplicate column" in msg or "readonly" in msg or "read-only" in msg:
                return
            raise


# ─── insert helpers ─────────────────────────────────────────────────────────────


def _insert(conn: sqlite3.Connection, table: str, cols: list[str], values: list) -> int:
    placeholders = ", ".join("?" for _ in cols)
    cur = conn.execute(
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})",
        values,
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_harness_metrics(conn: sqlite3.Connection, m: HarnessMetrics) -> int:
    return _insert(
        conn,
        "harness_metrics",
        [
            "event_id",
            "trial_id",
            "suite",
            "execution_fidelity",
            "feedback_interpretation",
            "planning_stability",
            "memory_coherence",
            "recovery_rate",
            "evidence_event_ids",
            "confidence",
            "schema_version",
            "created_ts_utc",
        ],
        [
            m.event_id,
            m.trial_id,
            m.suite,
            m.execution_fidelity,
            m.feedback_interpretation,
            m.planning_stability,
            m.memory_coherence,
            m.recovery_rate,
            _jdump(m.evidence_event_ids),
            m.confidence,
            m.schema_version,
            m.created_ts_utc,
        ],
    )


def insert_oracle_adequacy(conn: sqlite3.Connection, o: OracleAdequacy) -> int:
    return _insert(
        conn,
        "oracle_adequacy",
        [
            "suite",
            "oracle_type",
            "coverage_claim",
            "known_blind_spots",
            "shortcut_risk",
            "requires_external_answer",
            "deterministic",
            "reviewed_by",
            "schema_version",
            "created_ts_utc",
        ],
        [
            o.suite,
            o.oracle_type,
            o.coverage_claim,
            _jdump(o.known_blind_spots),
            o.shortcut_risk,
            None if o.requires_external_answer is None else int(o.requires_external_answer),
            None if o.deterministic is None else int(o.deterministic),
            o.reviewed_by,
            o.schema_version,
            o.created_ts_utc,
        ],
    )


def insert_behavior_signature(conn: sqlite3.Connection, b: BehaviorSignature) -> int:
    return _insert(
        conn,
        "behavior_signature",
        [
            "archive_member_id",
            "trial_id",
            "event_id",
            "sentinel_outcomes",
            "answer_hash",
            "route_path_hash",
            "tool_sequence_hash",
            "escalation_path_hash",
            "latency_bucket",
            "token_bucket",
            "harness_metrics_id",
            "oracle_adequacy_version",
            "signature_hash",
            "signature_confidence",
            "schema_version",
            "created_ts_utc",
        ],
        [
            b.archive_member_id,
            b.trial_id,
            b.event_id,
            _jdump(b.sentinel_outcomes),
            b.answer_hash,
            b.route_path_hash,
            b.tool_sequence_hash,
            b.escalation_path_hash,
            b.latency_bucket,
            b.token_bucket,
            b.harness_metrics_id,
            b.oracle_adequacy_version,
            b.signature_hash,
            b.signature_confidence,
            b.schema_version,
            b.created_ts_utc,
        ],
    )


def insert_approval_record(conn: sqlite3.Connection, a: ApprovalRecord) -> int:
    if a.governance_level is not None and a.governance_level not in GovernanceLevel.ALL:
        raise ValueError(f"invalid governance_level: {a.governance_level!r}")
    return _insert(
        conn,
        "approval_record",
        [
            "request_id",
            "event_id",
            "task_signature",
            "selected_role",
            "selected_model",
            "alternatives",
            "quality_score",
            "uncertainty_score",
            "uncertainty_components",
            "trigger_reason",
            "approval_boundary",
            "actor",
            "downstream_outcome",
            "behavior_signature_id",
            "behavior_signature",
            "escalation_id",
            "governance_level",
            "metadata_json",
            "outcome_updated_ts_utc",
            "outcome_actor",
            "outcome_history",
            "record_schema",
            "schema_version",
            "created_ts_utc",
        ],
        [
            a.request_id,
            a.event_id,
            a.task_signature,
            a.selected_role,
            a.selected_model,
            _jdump(a.alternatives),
            a.quality_score,
            a.uncertainty_score,
            _jdump(a.uncertainty_components),
            a.trigger_reason,
            a.approval_boundary,
            a.actor,
            a.downstream_outcome,
            a.behavior_signature_id,
            a.behavior_signature,
            a.escalation_id,
            a.governance_level,
            _jdump(a.metadata),
            a.outcome_updated_ts_utc,
            a.outcome_actor,
            _jdump(a.outcome_history),
            a.record_schema,
            a.schema_version,
            a.created_ts_utc,
        ],
    )


def insert_failure_case(conn: sqlite3.Connection, f: FailureCase) -> int:
    if f.governance_level not in GovernanceLevel.ALL:
        raise ValueError(f"invalid governance_level: {f.governance_level!r}")
    row_id = _insert(
        conn,
        "failure_case",
        [
            "failure_id",
            "task_signature",
            "suite",
            "role_path",
            "tool_sequence_hash",
            "files_touched",
            "error_class",
            "root_cause_label",
            "avoidance_advice",
            "evidence_event_ids",
            "resolved_by_event_id",
            "governance_level",
            "validity_score",
            "schema_version",
            "created_ts_utc",
        ],
        [
            f.failure_id,
            f.task_signature,
            f.suite,
            f.role_path,
            f.tool_sequence_hash,
            _jdump(f.files_touched),
            f.error_class,
            f.root_cause_label,
            f.avoidance_advice,
            _jdump(f.evidence_event_ids),
            f.resolved_by_event_id,
            f.governance_level,
            f.validity_score,
            f.schema_version,
            f.created_ts_utc,
        ],
    )
    _index_failure_case_fts(conn, row_id, f)
    return row_id


def set_working_state(conn: sqlite3.Connection, w: WorkingState) -> int:
    """Insert a working-state record; supersede any prior live row for (scope, owner, key).

    Returns the new row id. Prior rows for the same key are marked superseded=1
    (history is preserved, not deleted).
    """
    if w.scope not in WorkingStateScope.ALL:
        raise ValueError(f"invalid scope: {w.scope!r}")
    _expire_working_state(conn)
    conn.execute(
        "UPDATE working_state SET superseded = 1 "
        "WHERE scope = ? AND owner IS ? AND key = ? AND superseded = 0",
        (w.scope, w.owner, w.key),
    )
    return _insert(
        conn,
        "working_state",
        [
            "state_id",
            "scope",
            "owner",
            "key",
            "value_json",
            "created_from_event_id",
            "expires_at",
            "supersedes_state_id",
            "superseded",
            "schema_version",
            "created_ts_utc",
        ],
        [
            w.state_id,
            w.scope,
            w.owner,
            w.key,
            _jdump(w.value_json),
            w.created_from_event_id,
            w.expires_at,
            w.supersedes_state_id,
            w.superseded,
            w.schema_version,
            w.created_ts_utc,
        ],
    )


def insert_consult_integration_quality(
    conn: sqlite3.Connection, c: ConsultIntegrationQualityRecord
) -> int:
    """Insert a P4-1 ConsultIntegrationQualityRecord row and return its integer id."""
    row_id = _insert(
        conn,
        "consult_integration_quality",
        [
            "event_id",
            "task_id",
            "session_id",
            "requester_role",
            "consult_role",
            "skill",
            "advice_adopted_correctly",
            "issue_catch_rate",
            "false_block_rate",
            "downstream_answer_quality_delta",
            "contention_impact_tax",
            "record_source",
            "record_schema",
            "metadata_json",
            "schema_version",
            "created_ts_utc",
        ],
        [
            c.event_id,
            c.task_id,
            c.session_id,
            c.requester_role,
            c.consult_role,
            c.skill,
            None if c.advice_adopted_correctly is None else int(c.advice_adopted_correctly),
            c.issue_catch_rate,
            c.false_block_rate,
            c.downstream_answer_quality_delta,
            c.contention_impact_tax,
            c.record_source,
            c.record_schema,
            _jdump(c.metadata),
            c.schema_version,
            c.created_ts_utc,
        ],
    )
    c.record_id = row_id
    return row_id


def _has_table(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
        (table_name,),
    ).fetchone()
    return row is not None


def _resolve_consult_conn(
    target: sqlite3.Connection | Path | str | None, *, write: bool
) -> tuple[sqlite3.Connection | None, bool]:
    if isinstance(target, sqlite3.Connection):
        if write and not _has_table(target, "consult_integration_quality"):
            ensure_harness_schema(target)
        return target, False
    if target is None:
        from src.trace.store import DEFAULT_DB_PATH

        path = DEFAULT_DB_PATH
    else:
        path = Path(target)
    if write:
        from src.trace.store import ensure_schema

        return ensure_schema(path), True
    if not path.exists():
        return None, False
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    return conn, True


def emit_consult_integration_quality(
    target: sqlite3.Connection | Path | str | ConsultIntegrationQualityRecord | None = None,
    record: ConsultIntegrationQualityRecord | None = None,
    *,
    advice_adopted_correctly: bool | None = None,
    issue_catch_rate: float | None = None,
    false_block_rate: float | None = None,
    downstream_answer_quality_delta: float | None = None,
    contention_impact_tax: float | None = None,
    requester_role: str | None = None,
    consult_role: str | None = None,
    task_id: str | None = None,
    session_id: str | None = None,
    event_id: int | None = None,
    skill: str | None = None,
    metadata: dict[str, Any] | str | None = None,
    record_source: str = "harness_schema",
    enabled: bool | None = None,
) -> ConsultIntegrationQualityRecord | None:
    """Emit a P4-1 consult integration-quality record into the canonical trace store.

    Gated behind ``features().consult_integration_metrics`` (default ``False``).
    When disabled, performs zero DB opens, zero schema writes, and zero inserts.
    """
    if isinstance(target, ConsultIntegrationQualityRecord) and record is None:
        record = target
        target = None

    if enabled is None:
        from src.features import features

        is_enabled = bool(features().consult_integration_metrics)
    else:
        is_enabled = bool(enabled)
    if not is_enabled:
        return None

    if record is None:
        record = ConsultIntegrationQualityRecord(
            advice_adopted_correctly=advice_adopted_correctly,
            issue_catch_rate=issue_catch_rate,
            false_block_rate=false_block_rate,
            downstream_answer_quality_delta=downstream_answer_quality_delta,
            contention_impact_tax=contention_impact_tax,
            requester_role=requester_role,
            consult_role=consult_role,
            task_id=task_id,
            session_id=session_id,
            record_source=record_source,
            event_id=event_id,
            skill=skill,
            metadata=metadata,
        )

    conn, owns = _resolve_consult_conn(target, write=True)
    assert conn is not None
    try:
        row_id = insert_consult_integration_quality(conn, record)
        row = conn.execute(
            "SELECT * FROM consult_integration_quality WHERE id = ? LIMIT 1",
            (row_id,),
        ).fetchone()
        if row is None:
            return record
        cols = [
            d[0]
            for d in conn.execute("SELECT * FROM consult_integration_quality LIMIT 0").description
        ]
        return ConsultIntegrationQualityRecord.from_row(dict(zip(cols, row)))
    finally:
        if owns:
            conn.close()


def query_consult_integration_quality(
    target: sqlite3.Connection | Path | str | None = None,
    *,
    task_id: str | None = None,
    session_id: str | None = None,
    requester_role: str | None = None,
    consult_role: str | None = None,
    skill: str | None = None,
    limit: int | None = 100,
    offset: int = 0,
    order: str = "desc",
) -> list[ConsultIntegrationQualityRecord]:
    """Read-only query over persisted P4-1 consult integration-quality records."""
    if order not in ("asc", "desc"):
        raise ValueError(f"order must be 'asc' or 'desc', got {order!r}")
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")

    conn, owns = _resolve_consult_conn(target, write=False)
    if conn is None:
        return []
    try:
        if not _has_table(conn, "consult_integration_quality"):
            return []
        clauses = ["1=1"]
        params: list[Any] = []
        if task_id is not None:
            clauses.append("task_id = ?")
            params.append(task_id)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if requester_role is not None:
            clauses.append("requester_role = ?")
            params.append(requester_role)
        if consult_role is not None:
            clauses.append("consult_role = ?")
            params.append(consult_role)
        if skill is not None:
            clauses.append("skill = ?")
            params.append(skill)
        sql = (
            f"SELECT * FROM consult_integration_quality WHERE {' AND '.join(clauses)} "
            f"ORDER BY id {'ASC' if order == 'asc' else 'DESC'}"
        )
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)
        rows = conn.execute(sql, params).fetchall()
        cols = [
            d[0]
            for d in conn.execute("SELECT * FROM consult_integration_quality LIMIT 0").description
        ]
        return [ConsultIntegrationQualityRecord.from_row(dict(zip(cols, row))) for row in rows]
    finally:
        if owns:
            conn.close()


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _aggregate_consult_records(records: list[ConsultIntegrationQualityRecord]) -> dict[str, Any]:
    adopted_vals = [
        r.advice_adopted_correctly for r in records if r.advice_adopted_correctly is not None
    ]
    adopted_true = sum(1 for v in adopted_vals if v)
    catch_vals = [r.issue_catch_rate for r in records if r.issue_catch_rate is not None]
    false_block_vals = [r.false_block_rate for r in records if r.false_block_rate is not None]
    quality_delta_vals = [
        r.downstream_answer_quality_delta
        for r in records
        if r.downstream_answer_quality_delta is not None
    ]
    contention_vals = [
        r.contention_impact_tax for r in records if r.contention_impact_tax is not None
    ]
    return {
        "count": len(records),
        "advice_adopted_correctly_count": len(adopted_vals),
        "advice_adopted_correctly_true_count": adopted_true,
        "advice_adopted_correctly_rate": (
            adopted_true / len(adopted_vals) if adopted_vals else None
        ),
        "mean_issue_catch_rate": _mean_or_none(catch_vals),
        "mean_false_block_rate": _mean_or_none(false_block_vals),
        "mean_downstream_answer_quality_delta": _mean_or_none(quality_delta_vals),
        "mean_contention_impact_tax": _mean_or_none(contention_vals),
        "metric_counts": {
            "advice_adopted_correctly": len(adopted_vals),
            "issue_catch_rate": len(catch_vals),
            "false_block_rate": len(false_block_vals),
            "downstream_answer_quality_delta": len(quality_delta_vals),
            "contention_impact_tax": len(contention_vals),
        },
    }


def summarize_consult_integration_quality(
    records_or_target: (
        Iterable[ConsultIntegrationQualityRecord | Mapping[str, Any]]
        | sqlite3.Connection
        | Path
        | str
        | None
    ) = None,
    *,
    task_id: str | None = None,
    session_id: str | None = None,
    requester_role: str | None = None,
    consult_role: str | None = None,
    skill: str | None = None,
) -> dict[str, Any]:
    """Aggregate P4-1 consult integration-quality metrics across records or a trace store."""
    if records_or_target is None or isinstance(
        records_or_target, (sqlite3.Connection, Path, str)
    ):
        records = query_consult_integration_quality(
            records_or_target,
            task_id=task_id,
            session_id=session_id,
            requester_role=requester_role,
            consult_role=consult_role,
            skill=skill,
            limit=None,
        )
    else:
        parsed: list[ConsultIntegrationQualityRecord] = []
        for item in records_or_target:
            rec = (
                item
                if isinstance(item, ConsultIntegrationQualityRecord)
                else ConsultIntegrationQualityRecord.from_dict(item)
            )
            if task_id is not None and rec.task_id != task_id:
                continue
            if session_id is not None and rec.session_id != session_id:
                continue
            if requester_role is not None and rec.requester_role != requester_role:
                continue
            if consult_role is not None and rec.consult_role != consult_role:
                continue
            if skill is not None and rec.skill != skill:
                continue
            parsed.append(rec)
        records = parsed

    summary = _aggregate_consult_records(records)
    by_consult_role: dict[str, list[ConsultIntegrationQualityRecord]] = {}
    by_requester_role: dict[str, list[ConsultIntegrationQualityRecord]] = {}
    for rec in records:
        by_consult_role.setdefault(rec.consult_role or "unknown", []).append(rec)
        by_requester_role.setdefault(rec.requester_role or "unknown", []).append(rec)

    summary.update(
        {
            "record_schema": CONSULT_INTEGRATION_QUALITY_SCHEMA_ID,
            "record_source": "harness_schema",
            "by_consult_role": {
                role: _aggregate_consult_records(group)
                for role, group in sorted(by_consult_role.items())
            },
            "by_requester_role": {
                role: _aggregate_consult_records(group)
                for role, group in sorted(by_requester_role.items())
            },
        }
    )
    return summary


# ─── retrieval helpers ───────────────────────────────────────────────────────────


def find_failure_cases(
    conn: sqlite3.Connection,
    task_signature: str,
    *,
    suite: str | None = None,
    exclude_deprecated: bool = True,
    limit: int = 10,
) -> list[dict]:
    """EXM-1 cheap first pass: retrieve prior failures by exact or lexical task match.

    Ordered by exact match, governance trust (approved_baseline first), then recency.
    Embedding refinement is layered on top by the caller per the handoff.
    """
    fts_query = _failure_case_fts_query(task_signature)
    clauses = ["(task_signature = ?"]
    params: list = [task_signature]
    if fts_query:
        clauses[0] += (
            " OR id IN (SELECT rowid FROM failure_case_fts WHERE failure_case_fts MATCH ?)"
        )
        params.append(fts_query)
    clauses[0] += ")"
    if suite is not None:
        clauses.append("suite = ?")
        params.append(suite)
    if exclude_deprecated:
        clauses.append("governance_level != ?")
        params.append(GovernanceLevel.DEPRECATED)
    where = " AND ".join(clauses)
    order = (
        "CASE WHEN task_signature = ? THEN 1 ELSE 0 END DESC, "
        "CASE governance_level "
        "WHEN 'approved_baseline' THEN 3 WHEN 'human_reviewed' THEN 2 "
        "WHEN 'auto_verified' THEN 1 WHEN 'raw' THEN 0 ELSE -1 END DESC, "
        "created_ts_utc DESC"
    )
    params.append(task_signature)
    rows = conn.execute(
        f"SELECT * FROM failure_case WHERE {where} ORDER BY {order} LIMIT ?",
        (*params, limit),
    ).fetchall()
    cols = [d[0] for d in conn.execute("SELECT * FROM failure_case LIMIT 0").description]
    annotated_rows = [
        _annotate_failure_case_match(dict(zip(cols, row)), task_signature) for row in rows
    ]
    return _annotate_failure_case_governance(annotated_rows)


def _index_failure_case_fts(conn: sqlite3.Connection, row_id: int, f: FailureCase) -> None:
    conn.execute(
        "INSERT INTO failure_case_fts("
        "rowid, task_signature, suite, role_path, files_touched, error_class, "
        "root_cause_label, avoidance_advice"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            row_id,
            f.task_signature,
            f.suite,
            f.role_path,
            _jdump(f.files_touched),
            f.error_class,
            f.root_cause_label,
            f.avoidance_advice,
        ),
    )
    conn.commit()


def _failure_case_fts_query(task_signature: str) -> str:
    tokens = _failure_case_match_tokens(task_signature)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens[:8])


def _annotate_failure_case_match(row: dict, task_signature: str) -> dict:
    query_terms = set(_failure_case_match_tokens(task_signature))
    searchable_text = " ".join(
        str(row.get(field) or "")
        for field in (
            "task_signature",
            "suite",
            "role_path",
            "files_touched",
            "error_class",
            "root_cause_label",
            "avoidance_advice",
        )
    )
    row_terms = set(_failure_case_match_tokens(searchable_text))
    matched_terms = sorted(query_terms & row_terms)
    row["_match_type"] = "exact" if row.get("task_signature") == task_signature else "lexical"
    row["_matched_terms"] = matched_terms
    return row


def _annotate_failure_case_governance(rows: list[dict]) -> list[dict]:
    governed_signatures = {
        row.get("task_signature")
        for row in rows
        if row.get("governance_level")
        in {
            GovernanceLevel.AUTO_VERIFIED,
            GovernanceLevel.HUMAN_REVIEWED,
            GovernanceLevel.APPROVED_BASELINE,
        }
    }
    for row in rows:
        governance_level = str(row.get("governance_level") or GovernanceLevel.RAW)
        row["_governance_rank"] = GovernanceLevel.ORDER.get(governance_level, -1)
        if governance_level == GovernanceLevel.DEPRECATED:
            row["_governance_warning"] = "deprecated_advice"
        elif (
            governance_level == GovernanceLevel.RAW
            and row.get("task_signature") in governed_signatures
        ):
            row["_governance_warning"] = "raw_advice_has_governed_alternative"
        else:
            row["_governance_warning"] = None
    return rows


def _failure_case_match_tokens(text: str | None) -> list[str]:
    return [token.lower() for token in re.findall(r"[A-Za-z0-9_/-]{3,}", text or "")]


def get_working_state(
    conn: sqlite3.Connection, scope: str, key: str, *, owner: str | None = None
) -> dict | None:
    """Return the current (non-superseded) working-state row for (scope, owner, key), or None."""
    _expire_working_state(conn)
    row = conn.execute(
        "SELECT * FROM working_state "
        "WHERE scope = ? AND owner IS ? AND key = ? AND superseded = 0 "
        "ORDER BY id DESC LIMIT 1",
        (scope, owner, key),
    ).fetchone()
    if row is None:
        return None
    cols = [d[0] for d in conn.execute("SELECT * FROM working_state LIMIT 0").description]
    return dict(zip(cols, row))


def _expire_working_state(conn: sqlite3.Connection, now_iso: str | None = None) -> int:
    """Mark expired live working-state rows superseded while preserving history."""
    cur = conn.execute(
        "UPDATE working_state SET superseded = 1 "
        "WHERE superseded = 0 AND expires_at IS NOT NULL AND expires_at <= ?",
        (now_iso or _now_iso(),),
    )
    conn.commit()
    return int(cur.rowcount)


def latest_behavior_signature(conn: sqlite3.Connection, archive_member_id: str) -> dict | None:
    """Most-recent behavior signature for an archive member (for BSV-2 diffing)."""
    row = conn.execute(
        "SELECT * FROM behavior_signature WHERE archive_member_id = ? ORDER BY id DESC LIMIT 1",
        (archive_member_id,),
    ).fetchone()
    if row is None:
        return None
    cols = [d[0] for d in conn.execute("SELECT * FROM behavior_signature LIMIT 0").description]
    return dict(zip(cols, row))


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Row counts for every harness table (diagnostics / tests)."""
    tables = [
        "harness_metrics",
        "oracle_adequacy",
        "behavior_signature",
        "approval_record",
        "failure_case",
        "working_state",
        "consult_integration_quality",
    ]
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
