"""Unified trace / memory service.

Read-only query layer over fragmented audit/trace formats:
- /workspace/logs/agent_audit*.log — per-agent shards + frozen legacy file (JSON + legacy text)
- /workspace/progress/YYYY-MM/*.md (+ .jsonl when present)
- orchestration/autopilot_journal.{tsv,jsonl} + autopilot_state.json

Source files keep their existing writers. This package ingests them
into a SQLite store with FTS5 indices for cross-source queries.

Per handoffs/active/unified-trace-memory-service.md.
"""

from src.trace.store import (
    DEFAULT_DB_PATH,
    EVENT_SCHEMA_VERSION,
    Event,
    EventCategory,
    EventSource,
    ensure_schema,
    merge_trace_dbs,
    upsert_events,
)
from src.trace.pairing import (
    CorpusBridge,
    load_corpus_bridge,
    normalize_task_text,
    task_fingerprint,
)
from src.trace.query import paired_runs, query, trial_context
from src.trace.harness_schema import (
    SCHEMA_VERSION,
    GovernanceLevel,
    WorkingStateScope,
    HarnessMetrics,
    OracleAdequacy,
    BehaviorSignature,
    ApprovalRecord,
    FailureCase,
    WorkingState,
    ensure_harness_schema,
    insert_harness_metrics,
    insert_oracle_adequacy,
    insert_behavior_signature,
    insert_approval_record,
    insert_failure_case,
    set_working_state,
    find_failure_cases,
    get_working_state,
    latest_behavior_signature,
    table_counts,
)
from src.trace.escalation_state import (
    ESCALATION_APPROVAL_SCHEMA_ID,
    ESCALATION_APPROVAL_SCHEMA_VERSION,
    IMMUTABLE_AUDIT_FIELDS,
    MINIMUM_REQUIRED_FIELDS,
    RESOLUTION_CODE_TO_OUTCOME,
    DownstreamOutcome,
    EscalationApprovalNotFound,
    EscalationApprovalRecord,
    EscalationApprovalValidationError,
    EscalationTraceStore,
    OutcomeTransitionError,
    build_hg2_escalation_record,
    build_hg3_escalation_record,
    compute_escalation_behavior_signature,
    count_escalation_approvals,
    get_escalation_approval,
    persist_escalation_approval,
    query_escalation_approvals,
    update_downstream_outcome,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "EVENT_SCHEMA_VERSION",
    "Event",
    "EventCategory",
    "EventSource",
    "ensure_schema",
    "merge_trace_dbs",
    "upsert_events",
    "CorpusBridge",
    "load_corpus_bridge",
    "normalize_task_text",
    "task_fingerprint",
    "paired_runs",
    "query",
    "trial_context",
    # shared harness/trace schema (intake-607 cluster)
    "SCHEMA_VERSION",
    "GovernanceLevel",
    "WorkingStateScope",
    "HarnessMetrics",
    "OracleAdequacy",
    "BehaviorSignature",
    "ApprovalRecord",
    "FailureCase",
    "WorkingState",
    "ensure_harness_schema",
    "insert_harness_metrics",
    "insert_oracle_adequacy",
    "insert_behavior_signature",
    "insert_approval_record",
    "insert_failure_case",
    "set_working_state",
    "find_failure_cases",
    "get_working_state",
    "latest_behavior_signature",
    "table_counts",
    # URE-2 approval/escalation harness state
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
