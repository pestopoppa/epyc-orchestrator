"""Session persistence module for conversation continuity.

This module provides:
- SessionStore protocol (ChromaDB-ready abstract interface)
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
]
