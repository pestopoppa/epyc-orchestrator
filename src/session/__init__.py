"""Session persistence module for conversation continuity.

This module provides:
- SessionStore abstract interface (alias of BaseSessionStore)
- SQLiteSessionStore implementation
- Session, Finding, Checkpoint models
- DocumentCache for OCR result caching
- SessionPersister for checkpoint/resume logic
- IdleMonitor for background session monitoring

Storage location: /workspace/orchestration/repl_memory/sessions/
"""

from __future__ import annotations

import logging

from src.session.document_cache import DocumentCache, get_document_cache
from src.session.models import (
    Checkpoint,
    ConversationRetentionReport,
    ConversationSemanticState,
    DocumentChangeInfo,
    Finding,
    FindingSource,
    ResumeContext,
    Session,
    SessionConversationSummary,
    SessionMessage,
    SessionDocument,
    SessionStatus,
)
from src.session.persister import IdleMonitor, SessionPersister
from src.session.protocol import SessionStore
from src.session.side_effect_journal import (
    ActionExecutionResult,
    ActionState,
    CallbackResult,
    DuplicateSideEffectError,
    InvalidTransitionError,
    JournalEntry,
    ProbeResult,
    ReconciliationPolicy,
    ReconciliationRecord,
    ResolutionDecision,
    ResumeGateResult,
    SideEffectConflictError,
    SideEffectJournal,
    SideEffectJournalError,
    UncertainSideEffectError,
    compute_idempotency_key,
    hash_normalized_args,
    normalize_args,
)
from src.session.dc1_resume_telemetry import (
    DC1_TELEMETRY_SCHEMA,
    DECISION_CLOSE_NEGLIGIBLE,
    DECISION_DESIGN_CODE_LOG,
    attribute_post_resume_rederivation,
    compute_paired_preamble_sizing,
    emit_dc1_telemetry_record,
    record_post_resume_attribution,
    record_resume_preamble_event,
    render_code_log_preamble,
    summarize_dc1_telemetry,
)
from src.session.sqlite_store import SessionEmbeddingsRefused, SQLiteSessionStore

logger = logging.getLogger(__name__)

__all__ = [
    # Protocol
    "SessionStore",
    # Implementation
    "SQLiteSessionStore",
    "SessionEmbeddingsRefused",
    # Side-effect journal (D-g)
    "SideEffectJournal",
    "ActionState",
    "ReconciliationPolicy",
    "ResolutionDecision",
    "JournalEntry",
    "ProbeResult",
    "CallbackResult",
    "ReconciliationRecord",
    "ResumeGateResult",
    "ActionExecutionResult",
    "SideEffectJournalError",
    "UncertainSideEffectError",
    "DuplicateSideEffectError",
    "SideEffectConflictError",
    "InvalidTransitionError",
    "normalize_args",
    "hash_normalized_args",
    "compute_idempotency_key",
    # Document caching
    "DocumentCache",
    "get_document_cache",
    # Persistence management
    "SessionPersister",
    "IdleMonitor",
    # Models
    "Session",
    "SessionConversationSummary",
    "ConversationRetentionReport",
    "ConversationSemanticState",
    "SessionMessage",
    "SessionDocument",
    "SessionStatus",
    "Finding",
    "FindingSource",
    "Checkpoint",
    "ResumeContext",
    "DocumentChangeInfo",
    # D-c1 resume preamble & re-derivation telemetry
    "DC1_TELEMETRY_SCHEMA",
    "DECISION_CLOSE_NEGLIGIBLE",
    "DECISION_DESIGN_CODE_LOG",
    "attribute_post_resume_rederivation",
    "compute_paired_preamble_sizing",
    "emit_dc1_telemetry_record",
    "record_post_resume_attribution",
    "record_resume_preamble_event",
    "render_code_log_preamble",
    "summarize_dc1_telemetry",
]
