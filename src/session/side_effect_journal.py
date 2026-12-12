"""Durable per-action side-effect journal for crash-safe resume (D-g).

Tracks external and mutating actions across process crashes so resume never
blindly replays an action whose external effect may already have occurred.

Lifecycle & invariants
----------------------
1. **Persist before dispatch**: ``prepare()`` durably commits a ``prepared`` row
   (SQLite WAL + ``PRAGMA synchronous=FULL``) BEFORE dispatch begins, then
   ``mark_dispatched()`` durably commits ``dispatched`` BEFORE calling the
   external side effect, and ``confirm()`` / ``fail()`` commits terminal
   evidence AFTER return.
2. **Append-only history**: Every transition appends a new immutable row with
   its own ``entry_id`` and monotonic ``seq``. Crash recovery marks
   in-flight ``dispatched`` actions as ``uncertain``; reconciliation appends a
   ``reconciled`` row and RETAINS the original ``uncertain`` row untouched.
3. **Never blindly replay**: When an action is ``uncertain``, ``resume_gate()`` /
   ``reconcile_pending()`` either runs a registered read-only external-state
   ``probe`` (for ``probe`` policy) or refuses automatic replay until an
   explicit ``retry`` / ``skip`` resolution is recorded (mandatory for
   ``require_explicit_resolution`` non-idempotent mutating tools).
4. **Idempotent callback deduplication**: Duplicate terminal callbacks do not
   mutate or overwrite original terminal evidence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import uuid
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator

from src.session.lease import check_fence

logger = logging.getLogger(__name__)


class ActionState(str, Enum):
    """Lifecycle states for a journaled external side effect."""

    PREPARED = "prepared"
    DISPATCHED = "dispatched"
    CONFIRMED = "confirmed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    RECONCILED = "reconciled"


class ReconciliationPolicy(str, Enum):
    """How crash recovery resolves an ``uncertain`` action."""

    PROBE = "probe"
    REQUIRE_EXPLICIT_RESOLUTION = "require_explicit_resolution"
    SAFE_RETRY_IDEMPOTENT = "safe_retry_idempotent"


class ResolutionDecision(str, Enum):
    """Outcome recorded on a ``reconciled`` journal row."""

    RETRY = "retry"
    SKIP = "skip"
    CONFIRMED_EXTERNAL = "confirmed_external"
    FAILED_EXTERNAL = "failed_external"
    ABORTED_UNSENT = "aborted_unsent"
    ABSENT_EXTERNAL_SAFE_TO_RETRY = "absent_external_safe_to_retry"


_RETRYABLE_RESOLUTIONS = frozenset({
    ResolutionDecision.RETRY.value,
    ResolutionDecision.ABSENT_EXTERNAL_SAFE_TO_RETRY.value,
})

_TERMINAL_CONFIRMED_RESOLUTIONS = frozenset({
    ResolutionDecision.CONFIRMED_EXTERNAL.value,
})

_TERMINAL_NON_RETRYABLE_RESOLUTIONS = frozenset({
    ResolutionDecision.SKIP.value,
    ResolutionDecision.CONFIRMED_EXTERNAL.value,
    ResolutionDecision.FAILED_EXTERNAL.value,
    ResolutionDecision.ABORTED_UNSENT.value,
})


class SideEffectJournalError(RuntimeError):
    """Base error for durable side-effect journal operations."""


class UncertainSideEffectError(SideEffectJournalError):
    """Raised when attempting to replay an unresolved ``uncertain`` or ``dispatched`` action."""

    def __init__(self, entry: "JournalEntry", message: str | None = None) -> None:
        self.entry = entry
        super().__init__(
            message
            or (
                f"Action {entry.action_id!r} (tool={entry.tool!r}, state={entry.state.value}) "
                "cannot be blindly replayed; reconcile via probe or explicit resolution first."
            )
        )


class DuplicateSideEffectError(SideEffectJournalError):
    """Raised when preparing an action whose idempotency key already completed."""

    def __init__(self, entry: "JournalEntry", message: str | None = None) -> None:
        self.entry = entry
        super().__init__(
            message
            or (
                f"Action {entry.action_id!r} (idempotency_key={entry.idempotency_key!r}) "
                f"already reached {entry.state.value}."
            )
        )


class SideEffectConflictError(SideEffectJournalError):
    """Raised when an existing action/idempotency key is reused with different tool or args."""


class InvalidTransitionError(SideEffectJournalError):
    """Raised on an invalid state transition in the side-effect journal."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_args(args: Any) -> str:
    """Serialize tool arguments canonically for stable hashing."""
    payload = {} if args is None else args
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )


def hash_normalized_args(args: Any) -> str:
    """Compute canonical SHA-256 hex digest of normalized tool arguments."""
    return hashlib.sha256(normalize_args(args).encode("utf-8")).hexdigest()


def compute_idempotency_key(
    session_id: str,
    tool: str,
    normalized_args_hash: str,
    *,
    scope_key: str = "",
) -> str:
    """Derive a deterministic idempotency key from session, tool, args hash, and optional scope."""
    raw = json.dumps(
        {
            "session_id": session_id,
            "tool": tool,
            "normalized_args_hash": normalized_args_hash,
            "scope_key": scope_key,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return f"idem_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:32]}"


@dataclass(frozen=True)
class JournalEntry:
    """One immutable append-only row in ``side_effect_journal``."""

    seq: int
    entry_id: str
    action_id: str
    idempotency_key: str
    session_id: str
    tool: str
    normalized_args_hash: str
    attempt_number: int
    state: ActionState
    reconciliation_policy: ReconciliationPolicy
    created_at: str
    updated_at: str
    result_ref: str | None = None
    evidence_ref: str | None = None
    resolution: str | None = None
    fencing_token: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "entry_id": self.entry_id,
            "action_id": self.action_id,
            "idempotency_key": self.idempotency_key,
            "session_id": self.session_id,
            "tool": self.tool,
            "normalized_args_hash": self.normalized_args_hash,
            "attempt_number": self.attempt_number,
            "state": self.state.value,
            "reconciliation_policy": self.reconciliation_policy.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "result_ref": self.result_ref,
            "evidence_ref": self.evidence_ref,
            "resolution": self.resolution,
            "fencing_token": self.fencing_token,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "JournalEntry":
        raw_meta = row["metadata_json"] or "{}"
        try:
            meta = json.loads(raw_meta)
            if not isinstance(meta, dict):
                meta = {}
        except Exception:
            meta = {}
        return cls(
            seq=int(row["seq"]),
            entry_id=str(row["entry_id"]),
            action_id=str(row["action_id"]),
            idempotency_key=str(row["idempotency_key"]),
            session_id=str(row["session_id"]),
            tool=str(row["tool"]),
            normalized_args_hash=str(row["normalized_args_hash"]),
            attempt_number=int(row["attempt_number"]),
            state=ActionState(str(row["state"])),
            reconciliation_policy=ReconciliationPolicy(str(row["reconciliation_policy"])),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            result_ref=row["result_ref"],
            evidence_ref=row["evidence_ref"],
            resolution=row["resolution"],
            fencing_token=row["fencing_token"],
            metadata=meta,
        )


@dataclass(frozen=True)
class ProbeResult:
    """Outcome returned by a read-only external-state probe during crash recovery."""

    observed: bool | None
    result_ref: str | None = None
    evidence_ref: str | None = None
    resolution: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


ProbeFn = Callable[[JournalEntry], ProbeResult]


@dataclass(frozen=True)
class CallbackResult:
    """Return payload for ``confirm()`` / ``fail()`` including duplicate-delivery detection."""

    entry: JournalEntry
    deduplicated: bool
    conflict: bool = False


@dataclass(frozen=True)
class ReconciliationRecord:
    """Per-action outcome produced during ``reconcile_pending()`` / ``resume_gate()``."""

    action_id: str
    prior_state: ActionState
    uncertain_entry: JournalEntry | None
    reconciled_entry: JournalEntry | None
    final_state: ActionState
    outcome: str


@dataclass(frozen=True)
class ResumeGateResult:
    """Summary returned by ``reconcile_pending()`` and ``resume_gate()``."""

    session_id: str | None
    allowed: bool
    uncertain_actions: list[JournalEntry]
    prepared_actions: list[JournalEntry]
    reconciled_actions: list[JournalEntry]
    records: list[ReconciliationRecord]


@dataclass(frozen=True)
class ActionExecutionResult:
    """Return payload of ``execute_action()``."""

    executed: bool
    deduplicated: bool
    entry: JournalEntry
    result: Any = None


def _coerce_policy(policy: ReconciliationPolicy | str) -> ReconciliationPolicy:
    if isinstance(policy, ReconciliationPolicy):
        return policy
    return ReconciliationPolicy(str(policy))


def _coerce_resolution(decision: ResolutionDecision | str) -> ResolutionDecision:
    if isinstance(decision, ResolutionDecision):
        return decision
    return ResolutionDecision(str(decision))


class SideEffectJournal:
    """SQLite WAL-backed durable append-only journal for external side effects."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SideEffectJournalError(f"Journal unavailable; refusing execution: {exc}") from exc
        self._lock = threading.RLock()
        self._probes: dict[str, ProbeFn] = {}
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Refuse on storage errors, including connect, BEGIN, INSERT and COMMIT.

        A failure after dispatch leaves the action in flight for reconciliation;
        it must never be reported as a successful or safely retryable execution.
        """
        try:
            with closing(sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout=30000")
                conn.execute("PRAGMA synchronous=FULL")
                yield conn
        except (OSError, sqlite3.Error) as exc:
            raise SideEffectJournalError(
                f"Journal storage failure at {self.db_path}; refusing execution: {exc}"
            ) from exc

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS side_effect_journal (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT UNIQUE NOT NULL,
                    action_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    normalized_args_hash TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    reconciliation_policy TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    result_ref TEXT,
                    evidence_ref TEXT,
                    resolution TEXT,
                    fencing_token INTEGER,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sej_action_seq "
                "ON side_effect_journal(action_id, seq)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sej_session_seq "
                "ON side_effect_journal(session_id, seq)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sej_idemp_seq "
                "ON side_effect_journal(idempotency_key, seq)"
            )

    def register_probe(self, tool: str, probe: ProbeFn) -> None:
        """Register a read-only external-state probe for ``tool``."""
        with self._lock:
            self._probes[tool] = probe

    def _maybe_check_fence(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        fencing_token: int | None,
        enforce_fence: bool,
    ) -> None:
        if not enforce_fence:
            return
        has_lease_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_leases'"
        ).fetchone()
        if has_lease_table is not None:
            check_fence(conn, session_id, fencing_token)

    def _latest_row_conn(
        self, conn: sqlite3.Connection, *, action_id: str | None = None, idempotency_key: str | None = None
    ) -> JournalEntry | None:
        if action_id is not None:
            row = conn.execute(
                "SELECT * FROM side_effect_journal WHERE action_id = ? ORDER BY seq DESC LIMIT 1",
                (action_id,),
            ).fetchone()
            if row is not None:
                return JournalEntry.from_row(row)
        if idempotency_key is not None:
            row = conn.execute(
                "SELECT * FROM side_effect_journal WHERE idempotency_key = ? ORDER BY seq DESC LIMIT 1",
                (idempotency_key,),
            ).fetchone()
            if row is not None:
                return JournalEntry.from_row(row)
        return None

    def _insert_row_conn(
        self,
        conn: sqlite3.Connection,
        *,
        action_id: str,
        idempotency_key: str,
        session_id: str,
        tool: str,
        normalized_args_hash: str,
        attempt_number: int,
        state: ActionState,
        reconciliation_policy: ReconciliationPolicy,
        created_at: str,
        updated_at: str,
        result_ref: str | None = None,
        evidence_ref: str | None = None,
        resolution: str | None = None,
        fencing_token: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> JournalEntry:
        entry_id = f"sej_{uuid.uuid4().hex}"
        meta_json = json.dumps(metadata or {}, sort_keys=True, default=str)
        cur = conn.execute(
            """
            INSERT INTO side_effect_journal (
                entry_id, action_id, idempotency_key, session_id, tool,
                normalized_args_hash, attempt_number, state, reconciliation_policy,
                created_at, updated_at, result_ref, evidence_ref, resolution,
                fencing_token, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry_id,
                action_id,
                idempotency_key,
                session_id,
                tool,
                normalized_args_hash,
                attempt_number,
                state.value,
                reconciliation_policy.value,
                created_at,
                updated_at,
                result_ref,
                evidence_ref,
                resolution,
                fencing_token,
                meta_json,
            ),
        )
        row = conn.execute(
            "SELECT * FROM side_effect_journal WHERE seq = ?",
            (cur.lastrowid,),
        ).fetchone()
        assert row is not None
        return JournalEntry.from_row(row)

    def prepare(
        self,
        *,
        session_id: str,
        tool: str,
        args: Any = None,
        normalized_args_hash: str | None = None,
        action_id: str | None = None,
        idempotency_key: str | None = None,
        reconciliation_policy: ReconciliationPolicy | str = ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
        evidence_ref: str | None = None,
        fencing_token: int | None = None,
        enforce_fence: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> JournalEntry:
        """Durably persist a ``prepared`` record BEFORE any dispatch."""
        policy = _coerce_policy(reconciliation_policy)
        args_hash = normalized_args_hash or hash_normalized_args(args)
        if action_id is None and idempotency_key is None:
            generated = f"act_{uuid.uuid4().hex}"
            action_id = generated
            idempotency_key = generated
        elif action_id is None:
            action_id = idempotency_key
        elif idempotency_key is None:
            idempotency_key = action_id

        assert action_id is not None and idempotency_key is not None
        now = _utc_now_iso()

        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._maybe_check_fence(conn, session_id, fencing_token, enforce_fence)
                existing = self._latest_row_conn(
                    conn, action_id=action_id, idempotency_key=idempotency_key
                )
                if existing is not None:
                    if existing.tool != tool or existing.normalized_args_hash != args_hash:
                        raise SideEffectConflictError(
                            f"Conflict for action_id={action_id!r} / idempotency_key={idempotency_key!r}: "
                            f"existing=({existing.tool}, {existing.normalized_args_hash}) "
                            f"!= requested=({tool}, {args_hash})"
                        )
                    if existing.state == ActionState.CONFIRMED or (
                        existing.state == ActionState.RECONCILED
                        and existing.resolution in _TERMINAL_NON_RETRYABLE_RESOLUTIONS
                    ):
                        raise DuplicateSideEffectError(existing)
                    if existing.state in (ActionState.DISPATCHED, ActionState.UNCERTAIN):
                        raise UncertainSideEffectError(existing)
                    if existing.state == ActionState.PREPARED:
                        conn.execute("COMMIT")
                        return existing
                    # FAILED or RECONCILED(retry): start a new attempt
                    attempt_number = existing.attempt_number + 1
                    created_at = existing.created_at
                    resolved_action_id = existing.action_id
                    resolved_idemp = existing.idempotency_key
                else:
                    attempt_number = 1
                    created_at = now
                    resolved_action_id = action_id
                    resolved_idemp = idempotency_key

                entry = self._insert_row_conn(
                    conn,
                    action_id=resolved_action_id,
                    idempotency_key=resolved_idemp,
                    session_id=session_id,
                    tool=tool,
                    normalized_args_hash=args_hash,
                    attempt_number=attempt_number,
                    state=ActionState.PREPARED,
                    reconciliation_policy=policy,
                    created_at=created_at,
                    updated_at=now,
                    evidence_ref=evidence_ref,
                    fencing_token=fencing_token,
                    metadata=metadata,
                )
                conn.execute("COMMIT")
                return entry
            except Exception:
                # Disk-full may already have rolled back; preserve the primary error.
                with suppress(OSError, sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise

    def mark_dispatched(
        self,
        action_id: str,
        *,
        attempt_number: int | None = None,
        evidence_ref: str | None = None,
        fencing_token: int | None = None,
        enforce_fence: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> JournalEntry:
        """Transition a ``prepared`` action to ``dispatched`` BEFORE external invocation."""
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                latest = self._latest_row_conn(conn, action_id=action_id)
                if latest is None:
                    raise InvalidTransitionError(f"Unknown action_id {action_id!r}")
                self._maybe_check_fence(conn, latest.session_id, fencing_token, enforce_fence)
                if latest.state != ActionState.PREPARED:
                    raise InvalidTransitionError(
                        f"Cannot mark_dispatched from state {latest.state.value} for {action_id!r}"
                    )
                if attempt_number is not None and latest.attempt_number != attempt_number:
                    raise InvalidTransitionError(
                        f"Attempt mismatch for {action_id!r}: expected {attempt_number}, got {latest.attempt_number}"
                    )
                merged_meta = dict(latest.metadata)
                if metadata:
                    merged_meta.update(metadata)
                entry = self._insert_row_conn(
                    conn,
                    action_id=latest.action_id,
                    idempotency_key=latest.idempotency_key,
                    session_id=latest.session_id,
                    tool=latest.tool,
                    normalized_args_hash=latest.normalized_args_hash,
                    attempt_number=latest.attempt_number,
                    state=ActionState.DISPATCHED,
                    reconciliation_policy=latest.reconciliation_policy,
                    created_at=latest.created_at,
                    updated_at=now,
                    evidence_ref=evidence_ref if evidence_ref is not None else latest.evidence_ref,
                    fencing_token=fencing_token if fencing_token is not None else latest.fencing_token,
                    metadata=merged_meta,
                )
                conn.execute("COMMIT")
                return entry
            except Exception:
                # Disk-full may already have rolled back; preserve the primary error.
                with suppress(OSError, sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise

    def confirm(
        self,
        action_id: str,
        *,
        result_ref: str | None = None,
        evidence_ref: str | None = None,
        callback_id: str | None = None,
        fencing_token: int | None = None,
        enforce_fence: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> CallbackResult:
        """Record terminal ``confirmed`` evidence; deduplicate duplicate callback deliveries."""
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                latest = self._latest_row_conn(conn, action_id=action_id)
                if latest is None:
                    raise InvalidTransitionError(f"Unknown action_id {action_id!r}")
                self._maybe_check_fence(conn, latest.session_id, fencing_token, enforce_fence)

                if latest.state == ActionState.CONFIRMED or (
                    latest.state == ActionState.RECONCILED
                    and latest.resolution in _TERMINAL_CONFIRMED_RESOLUTIONS
                ):
                    conn.execute("COMMIT")
                    return CallbackResult(entry=latest, deduplicated=True, conflict=False)

                if latest.state == ActionState.FAILED or (
                    latest.state == ActionState.RECONCILED
                    and latest.resolution in _TERMINAL_NON_RETRYABLE_RESOLUTIONS
                ):
                    conn.execute("COMMIT")
                    return CallbackResult(entry=latest, deduplicated=True, conflict=True)

                if latest.state != ActionState.DISPATCHED:
                    raise InvalidTransitionError(
                        f"Cannot confirm from state {latest.state.value} for {action_id!r}"
                    )

                merged_meta = dict(latest.metadata)
                if metadata:
                    merged_meta.update(metadata)
                if callback_id is not None:
                    merged_meta["callback_id"] = callback_id

                entry = self._insert_row_conn(
                    conn,
                    action_id=latest.action_id,
                    idempotency_key=latest.idempotency_key,
                    session_id=latest.session_id,
                    tool=latest.tool,
                    normalized_args_hash=latest.normalized_args_hash,
                    attempt_number=latest.attempt_number,
                    state=ActionState.CONFIRMED,
                    reconciliation_policy=latest.reconciliation_policy,
                    created_at=latest.created_at,
                    updated_at=now,
                    result_ref=result_ref,
                    evidence_ref=evidence_ref,
                    fencing_token=fencing_token if fencing_token is not None else latest.fencing_token,
                    metadata=merged_meta,
                )
                conn.execute("COMMIT")
                return CallbackResult(entry=entry, deduplicated=False, conflict=False)
            except Exception:
                # Disk-full may already have rolled back; preserve the primary error.
                with suppress(OSError, sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise

    def fail(
        self,
        action_id: str,
        *,
        result_ref: str | None = None,
        evidence_ref: str | None = None,
        error: str | None = None,
        fencing_token: int | None = None,
        enforce_fence: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> CallbackResult:
        """Record terminal ``failed`` evidence; preserve existing terminal evidence on duplicates."""
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                latest = self._latest_row_conn(conn, action_id=action_id)
                if latest is None:
                    raise InvalidTransitionError(f"Unknown action_id {action_id!r}")
                self._maybe_check_fence(conn, latest.session_id, fencing_token, enforce_fence)

                if latest.state == ActionState.FAILED or (
                    latest.state == ActionState.RECONCILED
                    and latest.resolution == ResolutionDecision.FAILED_EXTERNAL.value
                ):
                    conn.execute("COMMIT")
                    return CallbackResult(entry=latest, deduplicated=True, conflict=False)

                if latest.state == ActionState.CONFIRMED or (
                    latest.state == ActionState.RECONCILED
                    and latest.resolution in _TERMINAL_NON_RETRYABLE_RESOLUTIONS
                ):
                    conn.execute("COMMIT")
                    return CallbackResult(entry=latest, deduplicated=True, conflict=True)

                if latest.state not in (ActionState.PREPARED, ActionState.DISPATCHED):
                    raise InvalidTransitionError(
                        f"Cannot fail from state {latest.state.value} for {action_id!r}"
                    )

                merged_meta = dict(latest.metadata)
                if metadata:
                    merged_meta.update(metadata)
                if error is not None:
                    merged_meta["error"] = error

                entry = self._insert_row_conn(
                    conn,
                    action_id=latest.action_id,
                    idempotency_key=latest.idempotency_key,
                    session_id=latest.session_id,
                    tool=latest.tool,
                    normalized_args_hash=latest.normalized_args_hash,
                    attempt_number=latest.attempt_number,
                    state=ActionState.FAILED,
                    reconciliation_policy=latest.reconciliation_policy,
                    created_at=latest.created_at,
                    updated_at=now,
                    result_ref=result_ref,
                    evidence_ref=evidence_ref,
                    fencing_token=fencing_token if fencing_token is not None else latest.fencing_token,
                    metadata=merged_meta,
                )
                conn.execute("COMMIT")
                return CallbackResult(entry=entry, deduplicated=False, conflict=False)
            except Exception:
                # Disk-full may already have rolled back; preserve the primary error.
                with suppress(OSError, sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise

    def mark_uncertain(
        self,
        action_id: str,
        *,
        evidence_ref: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> JournalEntry:
        """Mark an in-flight ``dispatched`` action as ``uncertain`` (append-only)."""
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                latest = self._latest_row_conn(conn, action_id=action_id)
                if latest is None:
                    raise InvalidTransitionError(f"Unknown action_id {action_id!r}")
                if latest.state == ActionState.UNCERTAIN:
                    conn.execute("COMMIT")
                    return latest
                if latest.state != ActionState.DISPATCHED:
                    raise InvalidTransitionError(
                        f"Cannot mark_uncertain from state {latest.state.value} for {action_id!r}"
                    )
                merged_meta = dict(latest.metadata)
                if metadata:
                    merged_meta.update(metadata)
                entry = self._insert_row_conn(
                    conn,
                    action_id=latest.action_id,
                    idempotency_key=latest.idempotency_key,
                    session_id=latest.session_id,
                    tool=latest.tool,
                    normalized_args_hash=latest.normalized_args_hash,
                    attempt_number=latest.attempt_number,
                    state=ActionState.UNCERTAIN,
                    reconciliation_policy=latest.reconciliation_policy,
                    created_at=latest.created_at,
                    updated_at=now,
                    result_ref=latest.result_ref,
                    evidence_ref=evidence_ref or "crash_recovery:dispatched_without_confirmation",
                    fencing_token=latest.fencing_token,
                    metadata=merged_meta,
                )
                conn.execute("COMMIT")
                return entry
            except Exception:
                # Disk-full may already have rolled back; preserve the primary error.
                with suppress(OSError, sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise

    def _append_reconciled(
        self,
        action_id: str,
        *,
        expected_state: ActionState,
        decision: ResolutionDecision | str,
        result_ref: str | None = None,
        evidence_ref: str | None = None,
        operator: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> JournalEntry:
        resolved = _coerce_resolution(decision)
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                latest = self._latest_row_conn(conn, action_id=action_id)
                if latest is None:
                    raise InvalidTransitionError(f"Unknown action_id {action_id!r}")
                if latest.state != expected_state:
                    raise InvalidTransitionError(
                        f"Expected {expected_state.value} for {action_id!r}, got {latest.state.value}"
                    )
                merged_meta = dict(latest.metadata)
                if metadata:
                    merged_meta.update(metadata)
                if operator is not None:
                    merged_meta["operator"] = operator
                entry = self._insert_row_conn(
                    conn,
                    action_id=latest.action_id,
                    idempotency_key=latest.idempotency_key,
                    session_id=latest.session_id,
                    tool=latest.tool,
                    normalized_args_hash=latest.normalized_args_hash,
                    attempt_number=latest.attempt_number,
                    state=ActionState.RECONCILED,
                    reconciliation_policy=latest.reconciliation_policy,
                    created_at=latest.created_at,
                    updated_at=now,
                    result_ref=result_ref if result_ref is not None else latest.result_ref,
                    evidence_ref=evidence_ref,
                    resolution=resolved.value,
                    fencing_token=latest.fencing_token,
                    metadata=merged_meta,
                )
                conn.execute("COMMIT")
                return entry
            except Exception:
                # Disk-full may already have rolled back; preserve the primary error.
                with suppress(OSError, sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise

    def resolve_uncertain(
        self,
        action_id: str,
        *,
        decision: ResolutionDecision | str,
        result_ref: str | None = None,
        evidence_ref: str | None = None,
        operator: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> JournalEntry:
        """Explicitly reconcile an ``uncertain`` action, appending ``reconciled`` and keeping ``uncertain``."""
        resolved = _coerce_resolution(decision)
        if resolved not in (
            ResolutionDecision.RETRY,
            ResolutionDecision.SKIP,
            ResolutionDecision.CONFIRMED_EXTERNAL,
            ResolutionDecision.FAILED_EXTERNAL,
            ResolutionDecision.ABSENT_EXTERNAL_SAFE_TO_RETRY,
        ):
            raise InvalidTransitionError(f"Unsupported uncertain resolution: {resolved.value}")
        return self._append_reconciled(
            action_id,
            expected_state=ActionState.UNCERTAIN,
            decision=resolved,
            result_ref=result_ref,
            evidence_ref=evidence_ref,
            operator=operator,
            metadata=metadata,
        )

    def abort_prepared(
        self,
        action_id: str,
        *,
        evidence_ref: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> JournalEntry:
        """Abort an unsent ``prepared`` action cleanly without dispatch."""
        return self._append_reconciled(
            action_id,
            expected_state=ActionState.PREPARED,
            decision=ResolutionDecision.ABORTED_UNSENT,
            evidence_ref=evidence_ref or "crash_recovery:aborted_before_dispatch",
            metadata=metadata,
        )

    def get_latest(self, action_id: str) -> JournalEntry | None:
        with self._lock, self._connect() as conn:
            return self._latest_row_conn(conn, action_id=action_id)

    def get_by_idempotency_key(self, idempotency_key: str) -> list[JournalEntry]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM side_effect_journal WHERE idempotency_key = ? ORDER BY seq ASC",
                (idempotency_key,),
            ).fetchall()
            return [JournalEntry.from_row(r) for r in rows]

    def get_history(self, action_id: str) -> list[JournalEntry]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM side_effect_journal WHERE action_id = ? ORDER BY seq ASC",
                (action_id,),
            ).fetchall()
            return [JournalEntry.from_row(r) for r in rows]

    def list_actions(
        self,
        session_id: str | None = None,
        *,
        states: tuple[ActionState, ...] | None = None,
    ) -> list[JournalEntry]:
        """Return the latest row per ``action_id`` (optionally filtered by session and states)."""
        with self._lock, self._connect() as conn:
            where_parts = []
            params: list[Any] = []
            if session_id is not None:
                where_parts.append("session_id = ?")
                params.append(session_id)
            where_sql = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
            rows = conn.execute(
                f"""
                SELECT s.*
                FROM side_effect_journal s
                INNER JOIN (
                    SELECT action_id, MAX(seq) AS max_seq
                    FROM side_effect_journal
                    {where_sql}
                    GROUP BY action_id
                ) latest ON s.action_id = latest.action_id AND s.seq = latest.max_seq
                ORDER BY s.seq ASC
                """,
                params,
            ).fetchall()
        entries = [JournalEntry.from_row(r) for r in rows]
        if states is not None:
            wanted = set(states)
            entries = [e for e in entries if e.state in wanted]
        return entries

    def can_dispatch(self, action_id: str) -> tuple[bool, str]:
        """Return whether ``action_id`` is eligible to dispatch now."""
        latest = self.get_latest(action_id)
        if latest is None:
            return True, "new_action"
        if latest.state == ActionState.PREPARED:
            return True, "prepared_never_dispatched"
        if latest.state == ActionState.DISPATCHED:
            return False, "dispatched_in_flight"
        if latest.state == ActionState.UNCERTAIN:
            return False, "uncertain_requires_reconciliation"
        if latest.state == ActionState.CONFIRMED:
            return False, "already_confirmed"
        if latest.state == ActionState.FAILED:
            return True, "retry_after_failure"
        if latest.state == ActionState.RECONCILED:
            if latest.resolution in _RETRYABLE_RESOLUTIONS:
                return True, f"reconciled_{latest.resolution}"
            return False, f"reconciled_{latest.resolution or 'terminal'}"
        return False, f"unknown_state_{latest.state.value}"

    def reconcile_pending(
        self,
        session_id: str | None = None,
        *,
        probes: dict[str, ProbeFn] | None = None,
        allow_safe_idempotent_retry: bool = False,
        abort_prepared: bool = False,
    ) -> ResumeGateResult:
        """Recover pending actions after a crash without blindly replaying uncertain effects."""
        pending = self.list_actions(
            session_id,
            states=(ActionState.PREPARED, ActionState.DISPATCHED, ActionState.UNCERTAIN),
        )
        uncertain_actions: list[JournalEntry] = []
        prepared_actions: list[JournalEntry] = []
        reconciled_actions: list[JournalEntry] = []
        records: list[ReconciliationRecord] = []

        for entry in pending:
            prior_state = entry.state

            if entry.state == ActionState.PREPARED:
                if abort_prepared:
                    rec_entry = self.abort_prepared(entry.action_id)
                    reconciled_actions.append(rec_entry)
                    records.append(
                        ReconciliationRecord(
                            action_id=entry.action_id,
                            prior_state=prior_state,
                            uncertain_entry=None,
                            reconciled_entry=rec_entry,
                            final_state=ActionState.RECONCILED,
                            outcome="aborted_unsent",
                        )
                    )
                else:
                    prepared_actions.append(entry)
                    records.append(
                        ReconciliationRecord(
                            action_id=entry.action_id,
                            prior_state=prior_state,
                            uncertain_entry=None,
                            reconciled_entry=None,
                            final_state=ActionState.PREPARED,
                            outcome="safe_to_resume",
                        )
                    )
                continue

            uncertain_entry = entry
            if entry.state == ActionState.DISPATCHED:
                uncertain_entry = self.mark_uncertain(entry.action_id)

            probe_fn = (probes or {}).get(uncertain_entry.tool) or self._probes.get(uncertain_entry.tool)
            policy = uncertain_entry.reconciliation_policy

            if policy == ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION:
                uncertain_actions.append(uncertain_entry)
                records.append(
                    ReconciliationRecord(
                        action_id=uncertain_entry.action_id,
                        prior_state=prior_state,
                        uncertain_entry=uncertain_entry,
                        reconciled_entry=None,
                        final_state=ActionState.UNCERTAIN,
                        outcome="awaiting_explicit_resolution",
                    )
                )
                continue

            if policy == ReconciliationPolicy.PROBE or (
                policy == ReconciliationPolicy.SAFE_RETRY_IDEMPOTENT and probe_fn is not None
            ):
                if probe_fn is None:
                    uncertain_actions.append(uncertain_entry)
                    records.append(
                        ReconciliationRecord(
                            action_id=uncertain_entry.action_id,
                            prior_state=prior_state,
                            uncertain_entry=uncertain_entry,
                            reconciled_entry=None,
                            final_state=ActionState.UNCERTAIN,
                            outcome="missing_probe",
                        )
                    )
                    continue

                try:
                    probe_res = probe_fn(uncertain_entry)
                except SideEffectJournalError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Side-effect probe failed for action_id=%s tool=%s: %s",
                        uncertain_entry.action_id,
                        uncertain_entry.tool,
                        exc,
                    )
                    uncertain_actions.append(uncertain_entry)
                    records.append(
                        ReconciliationRecord(
                            action_id=uncertain_entry.action_id,
                            prior_state=prior_state,
                            uncertain_entry=uncertain_entry,
                            reconciled_entry=None,
                            final_state=ActionState.UNCERTAIN,
                            outcome="probe_error",
                        )
                    )
                    continue

                if probe_res.observed is True:
                    decision = probe_res.resolution or ResolutionDecision.CONFIRMED_EXTERNAL.value
                    rec_entry = self.resolve_uncertain(
                        uncertain_entry.action_id,
                        decision=decision,
                        result_ref=probe_res.result_ref,
                        evidence_ref=probe_res.evidence_ref or "probe:observed_external_effect",
                        metadata=probe_res.metadata,
                    )
                    reconciled_actions.append(rec_entry)
                    records.append(
                        ReconciliationRecord(
                            action_id=uncertain_entry.action_id,
                            prior_state=prior_state,
                            uncertain_entry=uncertain_entry,
                            reconciled_entry=rec_entry,
                            final_state=ActionState.RECONCILED,
                            outcome="confirmed_external",
                        )
                    )
                elif probe_res.observed is False:
                    decision = (
                        probe_res.resolution
                        or ResolutionDecision.ABSENT_EXTERNAL_SAFE_TO_RETRY.value
                    )
                    rec_entry = self.resolve_uncertain(
                        uncertain_entry.action_id,
                        decision=decision,
                        result_ref=probe_res.result_ref,
                        evidence_ref=probe_res.evidence_ref or "probe:absent_external_effect",
                        metadata=probe_res.metadata,
                    )
                    reconciled_actions.append(rec_entry)
                    records.append(
                        ReconciliationRecord(
                            action_id=uncertain_entry.action_id,
                            prior_state=prior_state,
                            uncertain_entry=uncertain_entry,
                            reconciled_entry=rec_entry,
                            final_state=ActionState.RECONCILED,
                            outcome="safe_to_retry",
                        )
                    )
                else:
                    uncertain_actions.append(uncertain_entry)
                    records.append(
                        ReconciliationRecord(
                            action_id=uncertain_entry.action_id,
                            prior_state=prior_state,
                            uncertain_entry=uncertain_entry,
                            reconciled_entry=None,
                            final_state=ActionState.UNCERTAIN,
                            outcome="probe_inconclusive",
                        )
                    )
                continue

            # SAFE_RETRY_IDEMPOTENT without probe
            if allow_safe_idempotent_retry:
                rec_entry = self.resolve_uncertain(
                    uncertain_entry.action_id,
                    decision=ResolutionDecision.RETRY,
                    evidence_ref="policy:safe_retry_idempotent",
                )
                reconciled_actions.append(rec_entry)
                records.append(
                    ReconciliationRecord(
                        action_id=uncertain_entry.action_id,
                        prior_state=prior_state,
                        uncertain_entry=uncertain_entry,
                        reconciled_entry=rec_entry,
                        final_state=ActionState.RECONCILED,
                        outcome="safe_to_retry",
                    )
                )
            else:
                uncertain_actions.append(uncertain_entry)
                records.append(
                    ReconciliationRecord(
                        action_id=uncertain_entry.action_id,
                        prior_state=prior_state,
                        uncertain_entry=uncertain_entry,
                        reconciled_entry=None,
                        final_state=ActionState.UNCERTAIN,
                        outcome="awaiting_explicit_resolution",
                    )
                )

        return ResumeGateResult(
            session_id=session_id,
            allowed=len(uncertain_actions) == 0,
            uncertain_actions=uncertain_actions,
            prepared_actions=prepared_actions,
            reconciled_actions=reconciled_actions,
            records=records,
        )

    def resume_gate(
        self,
        session_id: str | None = None,
        *,
        probes: dict[str, ProbeFn] | None = None,
        allow_safe_idempotent_retry: bool = False,
        abort_prepared: bool = False,
    ) -> ResumeGateResult:
        """Gate session resume on reconciling any pending/uncertain side effects."""
        return self.reconcile_pending(
            session_id,
            probes=probes,
            allow_safe_idempotent_retry=allow_safe_idempotent_retry,
            abort_prepared=abort_prepared,
        )

    def execute_action(
        self,
        *,
        session_id: str,
        tool: str,
        args: Any,
        fn: Callable[[], Any],
        action_id: str | None = None,
        idempotency_key: str | None = None,
        reconciliation_policy: ReconciliationPolicy | str = ReconciliationPolicy.REQUIRE_EXPLICIT_RESOLUTION,
        result_ref_fn: Callable[[Any], str | None] | None = None,
        evidence_ref_fn: Callable[[Any], str | None] | None = None,
        is_failure_fn: Callable[[Any], bool] | None = None,
        fencing_token: int | None = None,
        enforce_fence: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> ActionExecutionResult:
        """Execute ``fn`` guarded by durable ``prepared -> dispatched -> confirmed|failed`` journaling."""
        args_hash = hash_normalized_args(args)
        lookup_key = idempotency_key or action_id
        lookup_action = action_id or idempotency_key

        if lookup_action is not None or lookup_key is not None:
            with self._lock, self._connect() as conn:
                existing = self._latest_row_conn(
                    conn, action_id=lookup_action, idempotency_key=lookup_key
                )
            if existing is not None:
                if existing.tool != tool or existing.normalized_args_hash != args_hash:
                    raise SideEffectConflictError(
                        f"Conflict for action_id={lookup_action!r} / idempotency_key={lookup_key!r}"
                    )
                if existing.state == ActionState.CONFIRMED or (
                    existing.state == ActionState.RECONCILED
                    and existing.resolution in _TERMINAL_NON_RETRYABLE_RESOLUTIONS
                ):
                    return ActionExecutionResult(
                        executed=False,
                        deduplicated=True,
                        entry=existing,
                        result=None,
                    )
                if existing.state in (ActionState.DISPATCHED, ActionState.UNCERTAIN):
                    raise UncertainSideEffectError(existing)

        prep = self.prepare(
            session_id=session_id,
            tool=tool,
            normalized_args_hash=args_hash,
            action_id=action_id,
            idempotency_key=idempotency_key,
            reconciliation_policy=reconciliation_policy,
            fencing_token=fencing_token,
            enforce_fence=enforce_fence,
            metadata=metadata,
        )
        self.mark_dispatched(
            prep.action_id,
            attempt_number=prep.attempt_number,
            fencing_token=fencing_token,
            enforce_fence=enforce_fence,
        )

        try:
            result = fn()
        except Exception as exc:
            cb = self.fail(
                prep.action_id,
                evidence_ref=f"exception:{type(exc).__name__}",
                error=str(exc)[:500],
                fencing_token=fencing_token,
                enforce_fence=enforce_fence,
            )
            raise

        failed = is_failure_fn(result) if is_failure_fn is not None else _default_is_failure(result)
        r_ref = result_ref_fn(result) if result_ref_fn is not None else None
        e_ref = evidence_ref_fn(result) if evidence_ref_fn is not None else None

        if failed:
            cb = self.fail(
                prep.action_id,
                result_ref=r_ref,
                evidence_ref=e_ref or "tool_returned_failure",
                fencing_token=fencing_token,
                enforce_fence=enforce_fence,
            )
        else:
            cb = self.confirm(
                prep.action_id,
                result_ref=r_ref,
                evidence_ref=e_ref or "tool_returned_ok",
                fencing_token=fencing_token,
                enforce_fence=enforce_fence,
            )
        return ActionExecutionResult(
            executed=True,
            deduplicated=False,
            entry=cb.entry,
            result=result,
        )


def _default_is_failure(result: Any) -> bool:
    if getattr(result, "ok", True) is False:
        return True
    return isinstance(result, str) and result.lstrip().startswith("[ERROR")
