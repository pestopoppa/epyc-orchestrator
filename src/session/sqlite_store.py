"""SQLite-backed SessionStore implementation.

Follows the EpisodicStore pattern:
- SQLite for metadata (WAL mode for crash safety)
- Numpy array for embeddings (memory-mapped for efficiency)

Storage location: /workspace/orchestration/repl_memory/sessions/
"""

from __future__ import annotations

from src.embedding_dims import marker_dim, resolve_store_embedding_dim
import json
import logging
import math
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:
    from src.models.document import DocumentPreprocessResult
    from src.session.document_cache import DocumentCache

from src.session.models import (
    Checkpoint,
    ConversationRetentionReport,
    ConversationSemanticState,
    Finding,
    FindingSource,
    ResumeContext,
    Session,
    SessionConversationSummary,
    SessionMessage,
    SessionDocument,
    SessionStatus,
)
from src.session.lease import SessionLeaseManager, check_fence
from src.session.protocol import BaseSessionStore, WhereFilter
from src.session.side_effect_journal import SideEffectJournal

logger = logging.getLogger(__name__)
MAX_CONVERSATION_MESSAGES = 200
DEFAULT_CONVERSATION_RETENTION_MAX_TURNS = MAX_CONVERSATION_MESSAGES
DEFAULT_CONVERSATION_SUMMARY_MAX_CHARS = 1200
DEFAULT_CONVERSATION_SUMMARY_KEEP_RECENT_TURNS = 4


def _normalize_summary_text(text: str) -> str:
    return " ".join(text.split())


def _clip_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def _format_turn_snippet(message: SessionMessage, *, item_budget: int) -> str:
    text = _normalize_summary_text(message.text)
    if not text and message.spoken_text:
        text = _normalize_summary_text(message.spoken_text)
    suffix = ""
    if isinstance(message.display, dict) and message.display:
        keys = ",".join(sorted(str(k) for k in message.display.keys())[:4])
        suffix = f" [display:{keys}]"
    prefix = f"[{message.turn_id}] {message.role}: "
    body_budget = max(1, item_budget - len(prefix) - len(suffix))
    snippet = _clip_text(text, body_budget)
    return _clip_text(f"{prefix}{snippet}{suffix}", item_budget)


def _build_deterministic_compact_summary(
    prior: SessionConversationSummary | None,
    older_turns: list[SessionMessage],
    recent_turns: list[SessionMessage],
    *,
    max_chars: int,
    has_pruned_history: bool,
) -> str:
    """Build a deterministic, strictly bounded semantic summary without inference."""
    if max_chars <= 0:
        return ""
    parts: list[str] = []
    source_turns = older_turns if older_turns else recent_turns

    if has_pruned_history and prior is not None and prior.summary.strip():
        prior_clean = _normalize_summary_text(prior.summary)
        if prior_clean.startswith("Prior: "):
            prior_clean = prior_clean[len("Prior: ") :]
        parts.append(f"Prior: {prior_clean}")

    turns_to_summarize = (
        [m for m in source_turns if prior is None or m.id > prior.through_message_id]
        if has_pruned_history and prior is not None
        else list(source_turns)
    )

    if not parts and not turns_to_summarize:
        if prior is not None and prior.summary.strip():
            return _clip_text(_normalize_summary_text(prior.summary), max_chars)
        return ""

    sep = " | "
    min_slot_chars = 24
    max_items = max(1, (max_chars + len(sep)) // (min_slot_chars + len(sep)))
    selected_turns = list(turns_to_summarize)
    omitted_count = 0
    turn_slots = max(0, max_items - len(parts)) if parts else max_items
    if len(selected_turns) > turn_slots:
        if turn_slots == 0:
            omitted_count = len(selected_turns)
            selected_turns = []
        elif turn_slots == 1:
            omitted_count = len(selected_turns) - 1
            selected_turns = selected_turns[-1:]
        else:
            omitted_count = len(selected_turns) - turn_slots
            selected_turns = [selected_turns[0], *selected_turns[-(turn_slots - 1) :]]

    entries: list[str] = []
    slot_count = len(parts) + len(selected_turns) + (1 if omitted_count > 0 else 0)
    usable = max(1, max_chars - len(sep) * max(0, slot_count - 1))
    per_item = max(8, usable // max(1, slot_count))

    if parts:
        entries.append(_clip_text(parts[0], per_item))
    if selected_turns:
        if omitted_count > 0 and len(selected_turns) >= 2:
            entries.append(_format_turn_snippet(selected_turns[0], item_budget=per_item))
            entries.append(f"[+{omitted_count} earlier]")
            for msg in selected_turns[1:]:
                entries.append(_format_turn_snippet(msg, item_budget=per_item))
        else:
            if omitted_count > 0:
                entries.append(f"[+{omitted_count} earlier]")
            for msg in selected_turns:
                entries.append(_format_turn_snippet(msg, item_budget=per_item))

    joined = sep.join(entry for entry in entries if entry)
    return _clip_text(joined, max_chars)


class SummaryBacklogExceeded(ValueError):
    """Raised rather than silently omitting messages during summary refresh."""


class SessionEmbeddingsRefused(RuntimeError):
    """The on-disk session embeddings file was REFUSED and left untouched.

    Raised when an existing, non-empty ``session_embeddings.npy`` cannot be used
    as-is: its stored vector dimension differs from the store's expected
    dimension (``reason="dim_mismatch"``, e.g. 1024-d BGE -> 256-d
    EmbeddingGemma 2), or it cannot be parsed (``reason="unreadable"``).

    The store NEVER deletes, truncates or overwrites such a file: the bytes in
    it may be the only copy of every session embedding. Changing the embedding
    dimension is a migration (a separate tool), not something a constructor may
    do by throwing the old vectors away.
    """

    def __init__(
        self,
        path: Path,
        reason: str,
        *,
        stored_dim: int | None = None,
        expected_dim: int | None = None,
        detail: str = "",
    ) -> None:
        self.path = Path(path)
        self.reason = reason
        self.stored_dim = stored_dim
        self.expected_dim = expected_dim
        self.detail = detail
        if reason == "dim_mismatch":
            what = f"stored dimension {stored_dim} != expected dimension {expected_dim}"
            if detail:  # e.g. the embedding_model.json pin that names the migration (B-4)
                what += f" ({detail})"
        else:
            what = f"file is unreadable ({detail}); expected dimension {expected_dim}"
        super().__init__(
            f"Refusing session embeddings file {self.path}: {what}. The file was "
            "left untouched (never deleted or overwritten); session embedding "
            "store/search are DISABLED until it is migrated or moved aside "
            "explicitly (migration is a separate tool)."
        )

    def clone(self) -> "SessionEmbeddingsRefused":
        """Fresh instance with the same facts (no accumulated traceback)."""
        return SessionEmbeddingsRefused(
            self.path,
            self.reason,
            stored_dim=self.stored_dim,
            expected_dim=self.expected_dim,
            detail=self.detail,
        )


def _json_col(row: Any, name: str) -> dict:
    """Read a JSON dict column, tolerating rows from before the column existed."""
    try:
        raw = row[name]
    except (IndexError, KeyError):
        return {}
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _optional_json_dict_col(row: Any, name: str) -> dict[str, str] | None:
    """Read an optional JSON dict column where SQL NULL means absent (None)."""
    try:
        raw = row[name]
    except (IndexError, KeyError):
        return None
    if raw is None or raw == "":
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    return {str(k): str(v) for k, v in value.items()}


def _json_list_col(row: Any, name: str) -> list:
    """Read a JSON list column, tolerating rows from before the column existed."""
    try:
        raw = row[name]
    except (IndexError, KeyError):
        return []
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return value if isinstance(value, list) else []


# Default paths — sourced from centralized config (on RAID array per CLAUDE.md)
from src.config import get_config as _get_config

DEFAULT_SESSIONS_DIR = _get_config().paths.sessions_dir
DEFAULT_DB_PATH = DEFAULT_SESSIONS_DIR / "sessions.db"
DEFAULT_EMBEDDINGS_PATH = DEFAULT_SESSIONS_DIR / "session_embeddings.npy"
DEFAULT_GRAPH_SNAPSHOT_RETENTION_RUNS = 100
DEFAULT_GRAPH_SNAPSHOT_RETENTION_PER_RUN = 100


class _ClosingSQLiteConnection(sqlite3.Connection):
    """SQLite connection that closes on context-manager exit.

    sqlite3.Connection.__exit__ commits/rolls back but does not close.
    This wrapper keeps existing call sites (`with self._get_connection()`) and
    guarantees file descriptors are released deterministically.
    """

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> bool | None:
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class SQLiteSessionStore(BaseSessionStore):
    """SQLite-backed session store with numpy embeddings.

    Memory layout:
    - SQLite: Session metadata, documents, findings, checkpoints, tags
    - Numpy: Embeddings (memory-mapped for efficient similarity search)

    Features:
    - WAL mode for crash safety
    - ChromaDB-compatible where filters
    - Embedding storage for future semantic search
    """

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        embeddings_path: Path | str = DEFAULT_EMBEDDINGS_PATH,
        embedding_dim: int | None = None,  # None: marker > env > 1024
        graph_snapshot_retention_runs: int = DEFAULT_GRAPH_SNAPSHOT_RETENTION_RUNS,
        graph_snapshot_retention_per_run: int = DEFAULT_GRAPH_SNAPSHOT_RETENTION_PER_RUN,
        conversation_retention_max_turns: int | None = None,
        conversation_retention_max_age_days: float | None = None,
    ):
        for name, value in (
            ("graph_snapshot_retention_runs", graph_snapshot_retention_runs),
            ("graph_snapshot_retention_per_run", graph_snapshot_retention_per_run),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if conversation_retention_max_turns is not None and (
            isinstance(conversation_retention_max_turns, bool)
            or not isinstance(conversation_retention_max_turns, int)
            or conversation_retention_max_turns <= 0
        ):
            raise ValueError("conversation_retention_max_turns must be a positive integer")
        if conversation_retention_max_age_days is not None and (
            isinstance(conversation_retention_max_age_days, bool)
            or not isinstance(conversation_retention_max_age_days, (int, float))
            or not math.isfinite(float(conversation_retention_max_age_days))
            or float(conversation_retention_max_age_days) < 0.0
        ):
            raise ValueError("conversation_retention_max_age_days must be a finite non-negative number")
        self.db_path = Path(db_path)
        self.embeddings_path = Path(embeddings_path)
        self.embedding_dim = resolve_store_embedding_dim(self.embeddings_path.parent, embedding_dim)
        self.graph_snapshot_retention_runs = graph_snapshot_retention_runs
        self.graph_snapshot_retention_per_run = graph_snapshot_retention_per_run
        self.conversation_retention_max_turns = conversation_retention_max_turns
        self.conversation_retention_max_age_days = (
            float(conversation_retention_max_age_days)
            if conversation_retention_max_age_days is not None
            else None
        )
        self._embeddings_lock = threading.Lock()

        # Ensure directories exist
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize database
        self._init_db()

        # Cross-process ownership (D-f): uvicorn runs several worker processes,
        # so session ownership lives in the shared database, not in a mutex.
        self.leases = SessionLeaseManager(self.db_path)
        # Durable uncertain external side-effect journal (D-g).
        self.side_effects = SideEffectJournal(self.db_path)

        # Load or create embeddings array. A refused file (dimension mismatch /
        # unreadable) is KEPT UNTOUCHED and the store opens with embeddings
        # disabled: session metadata lives in SQLite and must stay usable, and
        # nothing here may delete or overwrite the existing vectors.
        self._embeddings: np.ndarray | None = None
        self._next_embedding_idx = 0
        self.embeddings_refusal: SessionEmbeddingsRefused | None = None
        try:
            self._load_embeddings()
        except SessionEmbeddingsRefused as exc:
            self.embeddings_refusal = exc
            logger.error(
                "SQLiteSessionStore at %s opened WITHOUT session embeddings "
                "(store_embedding raises SessionEmbeddingsRefused, "
                "search_by_embedding returns []): %s",
                self.db_path,
                exc,
            )

        logger.info(f"SQLiteSessionStore initialized at {self.db_path}")

    @property
    def embeddings_available(self) -> bool:
        """False when the embeddings file was refused at load (see ``embeddings_refusal``)."""
        return self._embeddings is not None

    def _init_db(self) -> None:
        """Initialize SQLite database schema with WAL mode."""
        with sqlite3.connect(self.db_path, factory=_ClosingSQLiteConnection) as conn:
            # Enable WAL mode for better concurrency and crash safety
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

            # Sessions table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    name TEXT,
                    project TEXT,
                    status TEXT DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    last_active TEXT NOT NULL,
                    last_checkpoint_at TEXT,
                    message_count INTEGER DEFAULT 0,
                    working_directory TEXT,
                    task_id TEXT,
                    resume_count INTEGER DEFAULT 0,
                    lineage TEXT,
                    embedding_id INTEGER,
                    summary TEXT,
                    last_topic TEXT
                )
            """)

            # Documents table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS session_documents (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    file_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    processed_at TEXT NOT NULL,
                    total_pages INTEGER DEFAULT 0,
                    cache_path TEXT
                )
            """)

            # Findings table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS findings (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    confidence REAL DEFAULT 1.0,
                    confirmed INTEGER DEFAULT 0,
                    tags TEXT,
                    source_file TEXT,
                    source_section_id TEXT,
                    source_page INTEGER,
                    source_turn INTEGER
                )
            """)

            # Checkpoints table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    context_hash TEXT NOT NULL,
                    artifacts TEXT NOT NULL,
                    execution_count INTEGER DEFAULT 0,
                    exploration_calls INTEGER DEFAULT 0,
                    message_count INTEGER DEFAULT 0,
                    trigger TEXT NOT NULL,
                    user_globals TEXT DEFAULT '{}',
                    variable_lineage TEXT DEFAULT '{}',
                    skipped_user_globals TEXT DEFAULT '[]',
                    pickled_globals TEXT DEFAULT '{}',
                    code_log TEXT DEFAULT '[]',
                    code_log_metrics TEXT DEFAULT '{}',
                    handle_store TEXT DEFAULT NULL
                )
            """)

            # Voice/chat transcript persistence is additive; existing session
            # metadata and the read-only trace event store remain separate.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    spoken_text TEXT,
                    display_json TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_messages_session_created "
                "ON session_messages(session_id, created_at, id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_messages_session_turn "
                "ON session_messages(session_id, turn_id, id)"
            )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS session_conversation_summaries (
                    session_id TEXT PRIMARY KEY,
                    through_message_id INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    covered_count INTEGER
                )
            """)

            # Graph snapshots (D-f3): bounded observational history written
            # by the graph layer. Retention is global across sessions and
            # applies only to this table; these rows are not REPL checkpoints
            # or native measurement/result records.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS graph_snapshots (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    session_id TEXT,
                    snapshot_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    fencing_token INTEGER,
                    data TEXT NOT NULL
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_graph_snapshots_run "
                "ON graph_snapshots(run_id, created_at)"
            )

            # Tags table (many-to-many)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS session_tags (
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    tag TEXT NOT NULL,
                    PRIMARY KEY (session_id, tag)
                )
            """)

            # Embeddings metadata table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            # Indexes
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status, last_active DESC)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_session ON session_documents(session_id)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_findings_session ON findings(session_id)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_checkpoints_session ON checkpoints(session_id, created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_embeddings_type ON embeddings(content_type)"
            )

            conn.commit()
            self._migrate_schema(conn)

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """Apply additive schema migrations for existing databases."""
        columns = {
            (row["name"] if isinstance(row, sqlite3.Row) else row[1])
            for row in conn.execute("PRAGMA table_info(checkpoints)").fetchall()
        }
        if "user_globals" not in columns:
            conn.execute("ALTER TABLE checkpoints ADD COLUMN user_globals TEXT DEFAULT '{}'")
        if "variable_lineage" not in columns:
            conn.execute("ALTER TABLE checkpoints ADD COLUMN variable_lineage TEXT DEFAULT '{}'")
        if "skipped_user_globals" not in columns:
            conn.execute("ALTER TABLE checkpoints ADD COLUMN skipped_user_globals TEXT DEFAULT '[]'")
        if "pickled_globals" not in columns:
            conn.execute("ALTER TABLE checkpoints ADD COLUMN pickled_globals TEXT DEFAULT '{}'")
        if "code_log" not in columns:
            conn.execute("ALTER TABLE checkpoints ADD COLUMN code_log TEXT DEFAULT '[]'")
        if "code_log_metrics" not in columns:
            conn.execute("ALTER TABLE checkpoints ADD COLUMN code_log_metrics TEXT DEFAULT '{}'")
        if "handle_store" not in columns:
            conn.execute("ALTER TABLE checkpoints ADD COLUMN handle_store TEXT DEFAULT NULL")

        msg_columns = {
            (row["name"] if isinstance(row, sqlite3.Row) else row[1])
            for row in conn.execute("PRAGMA table_info(session_messages)").fetchall()
        }
        if msg_columns and "metadata_json" not in msg_columns:
            conn.execute("ALTER TABLE session_messages ADD COLUMN metadata_json TEXT")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_messages_session_turn "
            "ON session_messages(session_id, turn_id, id)"
        )

        summary_columns = {
            (row["name"] if isinstance(row, sqlite3.Row) else row[1])
            for row in conn.execute("PRAGMA table_info(session_conversation_summaries)").fetchall()
        }
        if summary_columns and "covered_count" not in summary_columns:
            conn.execute(
                "ALTER TABLE session_conversation_summaries ADD COLUMN covered_count INTEGER"
            )
        conn.commit()

    def _embeddings_unavailable(self) -> SessionEmbeddingsRefused:
        """Fresh refusal describing why embeddings are disabled (never logs)."""
        if self.embeddings_refusal is not None:
            return self.embeddings_refusal.clone()
        return SessionEmbeddingsRefused(
            self.embeddings_path,
            "unreadable",
            expected_dim=self.embedding_dim,
            detail="embeddings array not loaded",
        )

    def _refuse_embeddings(
        self,
        reason: str,
        *,
        stored_dim: int | None = None,
        detail: str = "",
    ) -> SessionEmbeddingsRefused:
        """Build the refusal for the existing embeddings file and log it loudly."""
        exc = SessionEmbeddingsRefused(
            self.embeddings_path,
            reason,
            stored_dim=stored_dim,
            expected_dim=self.embedding_dim,
            detail=detail,
        )
        logger.error("%s", exc)
        return exc

    def _load_embeddings(self) -> None:
        """Load or create embeddings array (memory-mapped).

        A missing or zero-byte file is created fresh (no data to lose). An
        existing non-empty file is loaded when its dimension matches; otherwise
        this raises ``SessionEmbeddingsRefused`` and leaves the file byte-for-byte
        untouched. This method never deletes or overwrites an existing non-empty
        file (a dimension change is a migration, handled by a separate tool).

        Raises:
            SessionEmbeddingsRefused: stored dimension != ``embedding_dim``, or
                the file cannot be parsed as a 2-D ``.npy`` array.
        """
        pinned = marker_dim(self.embeddings_path.parent)
        if pinned is not None and pinned != self.embedding_dim:
            # REPL-EMB-2.10 B-4: the directory's embedding_model.json names the migration.
            raise self._refuse_embeddings(
                "dim_mismatch",
                stored_dim=pinned,
                detail="embedding_model.json (scripts/migration/reembed_stores_eg2.py) pins "
                f"dim={pinned}; configure the store for it or roll the migration back",
            )
        if self.embeddings_path.exists() and self.embeddings_path.stat().st_size > 0:
            # Probe READ-ONLY first so a refused file is never even opened for write.
            try:
                probe = np.load(self.embeddings_path, mmap_mode="r")
            except (EOFError, ValueError) as e:
                raise self._refuse_embeddings(
                    "unreadable", detail=f"{type(e).__name__}: {e}"
                ) from e
            shape = getattr(probe, "shape", None)
            del probe
            if shape is None or len(shape) != 2:
                raise self._refuse_embeddings("unreadable", detail=f"array shape {shape}")
            if shape[1] != self.embedding_dim:
                raise self._refuse_embeddings("dim_mismatch", stored_dim=int(shape[1]))

            self._embeddings = np.load(self.embeddings_path, mmap_mode="r+")
            self._next_embedding_idx = len(self._embeddings)
            return

        # Create new embeddings array (start with 1000 slots)
        initial_size = 1000
        self._embeddings = np.zeros((initial_size, self.embedding_dim), dtype=np.float32)
        np.save(self.embeddings_path, self._embeddings)
        self._embeddings = np.load(self.embeddings_path, mmap_mode="r+")
        self._next_embedding_idx = 0

    def _grow_embeddings(self) -> None:
        """Double the embeddings array size when full.

        Must be called under ``_embeddings_lock``.
        """
        current_size = len(self._embeddings)
        new_size = current_size * 2

        # Create new array
        new_embeddings = np.zeros((new_size, self.embedding_dim), dtype=np.float32)
        new_embeddings[:current_size] = self._embeddings[:]

        # Save and reload
        np.save(self.embeddings_path, new_embeddings)
        self._embeddings = np.load(self.embeddings_path, mmap_mode="r+")
        logger.info(f"Grew embeddings array from {current_size} to {new_size}")

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with row factory."""
        conn = sqlite3.connect(
            self.db_path, timeout=30.0, factory=_ClosingSQLiteConnection
        )
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _require_fenced_existing_session(
        conn: sqlite3.Connection,
        session_id: str,
        fencing_token: int | None,
    ) -> None:
        """Enforce active lease fence and verify parent session row exists inside a tx."""
        check_fence(conn, session_id, fencing_token)
        existing = conn.execute(
            "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if existing is None:
            raise ValueError(f"Session {session_id} does not exist")

    def _apply_where_filter(
        self, query: str, where: WhereFilter | None, params: list[Any]
    ) -> tuple[str, list[Any]]:
        """Apply ChromaDB-style where filter to query.

        Supports:
        - {"field": "value"} -> field = value
        - {"field": {"$in": [...]}} -> field IN (...)
        - {"field": {"$gte": N}} -> field >= N
        - {"field": {"$lte": N}} -> field <= N
        - {"field": {"$ne": "value"}} -> field != value
        """
        if not where:
            return query, params

        conditions = []
        for field, value in where.items():
            if isinstance(value, dict):
                # Operator filter
                for op, operand in value.items():
                    if op == "$in":
                        placeholders = ",".join("?" * len(operand))
                        conditions.append(f"{field} IN ({placeholders})")
                        params.extend(operand)
                    elif op == "$gte":
                        conditions.append(f"{field} >= ?")
                        params.append(operand)
                    elif op == "$lte":
                        conditions.append(f"{field} <= ?")
                        params.append(operand)
                    elif op == "$ne":
                        conditions.append(f"{field} != ?")
                        params.append(operand)
                    elif op == "$gt":
                        conditions.append(f"{field} > ?")
                        params.append(operand)
                    elif op == "$lt":
                        conditions.append(f"{field} < ?")
                        params.append(operand)
            else:
                # Simple equality
                conditions.append(f"{field} = ?")
                params.append(value)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        return query, params

    # =========================================================================
    # Session CRUD
    # =========================================================================

    def create_session(self, session: Session) -> Session:
        """Create a new session."""
        with self._get_connection() as conn:
            # Check for duplicate
            existing = conn.execute(
                "SELECT id FROM sessions WHERE id = ?", (session.id,)
            ).fetchone()
            if existing:
                raise ValueError(f"Session {session.id} already exists")

            conn.execute(
                """
                INSERT INTO sessions (
                    id, name, project, status, created_at, last_active,
                    last_checkpoint_at, message_count, working_directory,
                    task_id, resume_count, lineage, embedding_id, summary, last_topic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.id,
                    session.name,
                    session.project,
                    session.status.value,
                    session.created_at.isoformat(),
                    session.last_active.isoformat(),
                    session.last_checkpoint_at.isoformat() if session.last_checkpoint_at else None,
                    session.message_count,
                    session.working_directory,
                    session.task_id,
                    session.resume_count,
                    json.dumps(session.lineage),
                    session.embedding_id,
                    session.summary,
                    session.last_topic,
                ),
            )

            # Insert tags
            for tag in session.tags:
                conn.execute(
                    "INSERT OR IGNORE INTO session_tags (session_id, tag) VALUES (?, ?)",
                    (session.id, tag),
                )

            conn.commit()

        logger.debug(f"Created session {session.id}")
        return session

    def get_session(self, session_id: str) -> Session | None:
        """Get a session by ID."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()

            if not row:
                return None

            # Get tags
            tags = [
                r["tag"]
                for r in conn.execute(
                    "SELECT tag FROM session_tags WHERE session_id = ?", (session_id,)
                )
            ]

            return self._row_to_session(row, tags)

    def _row_to_session(self, row: sqlite3.Row, tags: list[str]) -> Session:
        """Convert a database row to a Session object."""
        return Session(
            id=row["id"],
            name=row["name"],
            project=row["project"],
            tags=tags,
            status=SessionStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_active=datetime.fromisoformat(row["last_active"]),
            last_checkpoint_at=(
                datetime.fromisoformat(row["last_checkpoint_at"])
                if row["last_checkpoint_at"]
                else None
            ),
            message_count=row["message_count"],
            working_directory=row["working_directory"],
            task_id=row["task_id"],
            resume_count=row["resume_count"],
            lineage=json.loads(row["lineage"]) if row["lineage"] else [],
            embedding_id=row["embedding_id"],
            summary=row["summary"],
            last_topic=row["last_topic"],
        )

    def update_session(
        self, session: Session, *, fencing_token: int | None = None
    ) -> Session:
        """Update an existing session.

        ``fencing_token`` must be the live lease token when the session is
        leased; see :func:`src.session.lease.check_fence`.
        """
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            check_fence(conn, session.id, fencing_token)
            existing = conn.execute(
                "SELECT id FROM sessions WHERE id = ?", (session.id,)
            ).fetchone()
            if not existing:
                raise ValueError(f"Session {session.id} does not exist")

            conn.execute(
                """
                UPDATE sessions SET
                    name = ?, project = ?, status = ?, last_active = ?,
                    last_checkpoint_at = ?, message_count = ?, working_directory = ?,
                    task_id = ?, resume_count = ?, lineage = ?, embedding_id = ?,
                    summary = ?, last_topic = ?
                WHERE id = ?
                """,
                (
                    session.name,
                    session.project,
                    session.status.value,
                    session.last_active.isoformat(),
                    session.last_checkpoint_at.isoformat() if session.last_checkpoint_at else None,
                    session.message_count,
                    session.working_directory,
                    session.task_id,
                    session.resume_count,
                    json.dumps(session.lineage),
                    session.embedding_id,
                    session.summary,
                    session.last_topic,
                    session.id,
                ),
            )

            # Update tags
            conn.execute("DELETE FROM session_tags WHERE session_id = ?", (session.id,))
            for tag in session.tags:
                conn.execute(
                    "INSERT INTO session_tags (session_id, tag) VALUES (?, ?)",
                    (session.id, tag),
                )

            conn.commit()

        return session

    def delete_session(self, session_id: str, *, fencing_token: int | None = None) -> bool:
        """Delete a session and all associated data (refused while leased by another)."""
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            check_fence(conn, session_id, fencing_token)
            existing = conn.execute(
                "SELECT id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if not existing:
                return False

            # Remove child rows explicitly. Existing SQLite connections do
            # not globally enable foreign-key enforcement.
            conn.execute("DELETE FROM session_documents WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM findings WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM checkpoints WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM session_tags WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            conn.execute(
                "DELETE FROM session_conversation_summaries WHERE session_id = ?",
                (session_id,),
            )
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.commit()

        logger.info(f"Deleted session {session_id}")
        return True

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> SessionMessage:
        raw_meta = row["metadata_json"] if "metadata_json" in row.keys() else None
        return SessionMessage(
            id=int(row["id"]),
            session_id=str(row["session_id"]),
            turn_id=str(row["turn_id"]),
            role=str(row["role"]),
            text=str(row["text"]),
            spoken_text=row["spoken_text"],
            display=json.loads(row["display_json"]) if row["display_json"] else None,
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            metadata=json.loads(raw_meta) if raw_meta else None,
        )

    @staticmethod
    def _validate_retention_args(
        max_turns_per_session: int | None,
        max_age_days: float | None,
    ) -> tuple[int | None, float | None]:
        if max_turns_per_session is not None and (
            isinstance(max_turns_per_session, bool)
            or not isinstance(max_turns_per_session, int)
            or max_turns_per_session <= 0
        ):
            raise ValueError("max_turns_per_session must be a positive integer")
        if max_age_days is not None and (
            isinstance(max_age_days, bool)
            or not isinstance(max_age_days, (int, float))
            or not math.isfinite(float(max_age_days))
            or float(max_age_days) < 0.0
        ):
            raise ValueError("max_age_days must be a finite non-negative number")
        return (
            max_turns_per_session,
            float(max_age_days) if max_age_days is not None else None,
        )

    def ensure_session(
        self,
        session_id: str,
        *,
        name: str | None = None,
        project: str | None = None,
    ) -> Session:
        """Idempotently ensure a session row exists for ``session_id``."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        now = datetime.now(timezone.utc)
        now_text = now.isoformat()
        task_id = str(uuid.uuid4())
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sessions (
                        id, name, project, status, created_at, last_active,
                        last_checkpoint_at, message_count, working_directory,
                        task_id, resume_count, lineage, embedding_id, summary, last_topic
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        name,
                        project,
                        SessionStatus.ACTIVE.value,
                        now_text,
                        now_text,
                        None,
                        0,
                        None,
                        task_id,
                        0,
                        json.dumps([task_id]),
                        None,
                        None,
                        None,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM sessions WHERE id = ?", (session_id,)
                ).fetchone()
            tags = [
                r["tag"]
                for r in conn.execute(
                    "SELECT tag FROM session_tags WHERE session_id = ?", (session_id,)
                )
            ]
            conn.commit()
        return self._row_to_session(row, tags)

    def _prune_session_messages_in_tx(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        *,
        max_turns: int | None,
        max_age_days: float | None,
        now_utc: datetime,
    ) -> tuple[int, int, int]:
        """Prune expired/excess rows for one session inside an open transaction.

        Returns ``(pruned_expired, pruned_excess, remaining)``.
        """
        rows = conn.execute(
            "SELECT id, created_at FROM session_messages WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        if not rows:
            return 0, 0, 0

        parsed: list[tuple[datetime, int]] = []
        for row in rows:
            dt = datetime.fromisoformat(str(row["created_at"]))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            parsed.append((dt, int(row["id"])))

        expired_ids: list[int] = []
        live: list[tuple[datetime, int]] = parsed
        if max_age_days is not None:
            cutoff = now_utc - timedelta(days=max_age_days)
            expired_ids = [msg_id for dt, msg_id in parsed if dt < cutoff]
            live = [(dt, msg_id) for dt, msg_id in parsed if dt >= cutoff]
            if expired_ids:
                placeholders = ",".join("?" for _ in expired_ids)
                conn.execute(
                    f"DELETE FROM session_messages WHERE id IN ({placeholders})",
                    expired_ids,
                )

        excess_ids: list[int] = []
        if max_turns is not None and len(live) > max_turns:
            # Deterministic recency order: newest (created_at, id) kept; oldest pruned.
            live.sort(key=lambda item: (item[0], item[1]), reverse=True)
            excess_ids = [msg_id for _, msg_id in live[max_turns:]]
            live = live[:max_turns]
            placeholders = ",".join("?" for _ in excess_ids)
            conn.execute(
                f"DELETE FROM session_messages WHERE id IN ({placeholders})",
                excess_ids,
            )

        return len(expired_ids), len(excess_ids), len(live)

    def append_message(
        self,
        session_id: str,
        turn_id: str,
        role: str,
        text: str,
        *,
        spoken_text: str | None = None,
        display: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: datetime | None = None,
        updated_at: datetime | None = None,
        fencing_token: int | None = None,
        auto_create_session: bool = False,
        max_turns_per_session: int | None = None,
        max_age_days: float | None = None,
    ) -> SessionMessage:
        """Append a message without changing the legacy REPL message_count."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if not isinstance(turn_id, str) or not turn_id.strip():
            raise ValueError("turn_id must be a non-empty string")
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role must be a non-empty string")
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if spoken_text is not None and not isinstance(spoken_text, str):
            raise ValueError("spoken_text must be a string or None")
        if display is not None and not isinstance(display, dict):
            raise ValueError("display must be a JSON object or None")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object or None")
        ret_turns, ret_age = self._validate_retention_args(max_turns_per_session, max_age_days)
        effective_turns = (
            ret_turns if ret_turns is not None else self.conversation_retention_max_turns
        )
        effective_age = (
            ret_age if ret_age is not None else self.conversation_retention_max_age_days
        )

        stamp = created_at or datetime.now(timezone.utc)
        if not isinstance(stamp, datetime) or stamp.tzinfo is None:
            raise ValueError("created_at must be a timezone-aware datetime")
        stamp = stamp.astimezone(timezone.utc)
        upd = updated_at or stamp
        if not isinstance(upd, datetime) or upd.tzinfo is None:
            raise ValueError("updated_at must be a timezone-aware datetime")
        upd = upd.astimezone(timezone.utc)

        display_json = (
            json.dumps(display, ensure_ascii=False, allow_nan=False, sort_keys=True)
            if display is not None
            else None
        )
        metadata_json = (
            json.dumps(metadata, ensure_ascii=False, allow_nan=False, sort_keys=True)
            if metadata is not None
            else None
        )
        stamp_text = stamp.isoformat()
        upd_text = upd.isoformat()
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            check_fence(conn, session_id, fencing_token)
            exists = conn.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if exists is None:
                if auto_create_session:
                    now_text = stamp_text
                    task_id = str(uuid.uuid4())
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO sessions (
                            id, name, project, status, created_at, last_active,
                            last_checkpoint_at, message_count, working_directory,
                            task_id, resume_count, lineage, embedding_id, summary, last_topic
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            session_id,
                            None,
                            None,
                            SessionStatus.ACTIVE.value,
                            now_text,
                            now_text,
                            None,
                            0,
                            None,
                            task_id,
                            0,
                            json.dumps([task_id]),
                            None,
                            None,
                            None,
                        ),
                    )
                else:
                    raise ValueError(f"Session {session_id} does not exist")
            cursor = conn.execute(
                """INSERT INTO session_messages (
                       session_id, turn_id, role, text, spoken_text, display_json,
                       metadata_json, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    turn_id,
                    role,
                    text,
                    spoken_text,
                    display_json,
                    metadata_json,
                    stamp_text,
                    upd_text,
                ),
            )
            message_id = int(cursor.lastrowid)
            if effective_turns is not None or effective_age is not None:
                self._prune_session_messages_in_tx(
                    conn,
                    session_id,
                    max_turns=effective_turns,
                    max_age_days=effective_age,
                    now_utc=datetime.now(timezone.utc),
                )
            conn.commit()
        return SessionMessage(
            id=message_id,
            session_id=session_id,
            turn_id=turn_id,
            role=role,
            text=text,
            spoken_text=spoken_text,
            display=json.loads(display_json) if display_json else None,
            created_at=stamp,
            updated_at=upd,
            metadata=json.loads(metadata_json) if metadata_json else None,
        )

    def append_conversation_turn(
        self,
        session_id: str,
        role: str,
        text: str,
        *,
        turn_id: str | None = None,
        spoken_text: str | None = None,
        display: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: datetime | None = None,
        updated_at: datetime | None = None,
        fencing_token: int | None = None,
        auto_create_session: bool = False,
        max_turns_per_session: int | None = None,
        max_age_days: float | None = None,
    ) -> SessionMessage:
        """Append one session-keyed conversation turn to the canonical ``session_messages`` table."""
        resolved_turn_id = turn_id if turn_id is not None else uuid.uuid4().hex
        return self.append_message(
            session_id,
            resolved_turn_id,
            role,
            text,
            spoken_text=spoken_text,
            display=display,
            metadata=metadata,
            created_at=created_at,
            updated_at=updated_at,
            fencing_token=fencing_token,
            auto_create_session=auto_create_session,
            max_turns_per_session=max_turns_per_session,
            max_age_days=max_age_days,
        )

    def get_messages(
        self, session_id: str, *, limit: int = MAX_CONVERSATION_MESSAGES
    ) -> list[SessionMessage]:
        """Return the newest message window for a session, oldest first."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_CONVERSATION_MESSAGES
        ):
            raise ValueError(f"limit must be between 1 and {MAX_CONVERSATION_MESSAGES}")
        with self._get_connection() as conn:
            rows = conn.execute(
                """SELECT id, session_id, turn_id, role, text, spoken_text,
                          display_json, metadata_json, created_at, updated_at
                   FROM (
                       SELECT id, session_id, turn_id, role, text, spoken_text,
                              display_json, metadata_json, created_at, updated_at
                       FROM session_messages WHERE session_id = ?
                       ORDER BY created_at DESC, id DESC LIMIT ?
                   ) ORDER BY created_at ASC, id ASC""",
                (session_id, limit),
            ).fetchall()
        return [self._row_to_message(row) for row in rows]

    def get_conversation_turns(
        self,
        session_id: str,
        *,
        limit: int | None = MAX_CONVERSATION_MESSAGES,
        after_turn_id: str | None = None,
        after_message_id: int | None = None,
    ) -> list[SessionMessage]:
        """Query turns from the canonical ``session_messages`` table in chronological order.

        - Without a cursor: returns the newest ``limit`` turns (oldest first), or all
          turns when ``limit is None``.
        - With ``after_turn_id``: returns turns strictly after the latest row with that
          ``turn_id`` in ``(created_at, id)`` order (fail-closed ``[]`` if not found).
        - With ``after_message_id``: returns turns with ``id > after_message_id``.
        """
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
            raise ValueError("limit must be a positive integer or None")
        if after_turn_id is not None and after_message_id is not None:
            raise ValueError("after_turn_id and after_message_id are mutually exclusive")
        if after_turn_id is not None and (
            not isinstance(after_turn_id, str) or not after_turn_id.strip()
        ):
            raise ValueError("after_turn_id must be a non-empty string")
        if after_message_id is not None and (
            isinstance(after_message_id, bool)
            or not isinstance(after_message_id, int)
            or after_message_id < 0
        ):
            raise ValueError("after_message_id must be a non-negative integer")

        cols = (
            "id, session_id, turn_id, role, text, spoken_text, "
            "display_json, metadata_json, created_at, updated_at"
        )
        with self._get_connection() as conn:
            if after_turn_id is not None:
                anchor = conn.execute(
                    """SELECT id, created_at FROM session_messages
                       WHERE session_id = ? AND turn_id = ?
                       ORDER BY created_at DESC, id DESC LIMIT 1""",
                    (session_id, after_turn_id),
                ).fetchone()
                if anchor is None:
                    return []
                sql = (
                    f"SELECT {cols} FROM session_messages "
                    "WHERE session_id = ? AND (created_at > ? OR (created_at = ? AND id > ?)) "
                    "ORDER BY created_at ASC, id ASC"
                )
                params: list[Any] = [
                    session_id,
                    anchor["created_at"],
                    anchor["created_at"],
                    int(anchor["id"]),
                ]
                if limit is not None:
                    sql += " LIMIT ?"
                    params.append(limit)
                rows = conn.execute(sql, params).fetchall()
            elif after_message_id is not None:
                sql = (
                    f"SELECT {cols} FROM session_messages "
                    "WHERE session_id = ? AND id > ? "
                    "ORDER BY created_at ASC, id ASC"
                )
                params = [session_id, after_message_id]
                if limit is not None:
                    sql += " LIMIT ?"
                    params.append(limit)
                rows = conn.execute(sql, params).fetchall()
            elif limit is not None:
                rows = conn.execute(
                    f"""SELECT {cols} FROM (
                            SELECT {cols} FROM session_messages
                            WHERE session_id = ?
                            ORDER BY created_at DESC, id DESC LIMIT ?
                        ) ORDER BY created_at ASC, id ASC""",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {cols} FROM session_messages "
                    "WHERE session_id = ? ORDER BY created_at ASC, id ASC",
                    (session_id,),
                ).fetchall()
        return [self._row_to_message(row) for row in rows]

    def enforce_conversation_retention(
        self,
        session_id: str | None = None,
        *,
        max_turns_per_session: int | None = None,
        max_age_days: float | None = None,
        now: datetime | None = None,
        fencing_token: int | None = None,
    ) -> ConversationRetentionReport:
        """Prune expired and excess rows in ``session_messages`` deterministically.

        Supports count-based caps (``max_turns_per_session``), age-TTL expiry
        (``max_age_days``), or both (age expiry runs first, then count cap).
        When ``session_id`` is supplied, active session leases are enforced via
        ``fencing_token``. During a global sweep (``session_id is None``), any
        session holding a live lease is skipped rather than bypassing its fence.
        """
        if session_id is not None and (
            not isinstance(session_id, str) or not session_id.strip()
        ):
            raise ValueError("session_id must be a non-empty string or None")

        if max_turns_per_session is None and max_age_days is None:
            eff_turns = self.conversation_retention_max_turns
            eff_age = self.conversation_retention_max_age_days
            if eff_turns is None and eff_age is None:
                eff_turns = DEFAULT_CONVERSATION_RETENTION_MAX_TURNS
        else:
            eff_turns, eff_age = self._validate_retention_args(
                max_turns_per_session, max_age_days
            )

        now_utc = now or datetime.now(timezone.utc)
        if not isinstance(now_utc, datetime) or now_utc.tzinfo is None:
            raise ValueError("now must be a timezone-aware datetime")
        now_utc = now_utc.astimezone(timezone.utc)

        total_expired = 0
        total_excess = 0
        sessions_affected = 0
        remaining_total = 0
        skipped_leased = 0

        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if session_id is not None:
                check_fence(conn, session_id, fencing_token)
                target_sessions = [session_id]
            else:
                active_leased: set[str] = set()
                has_leases_table = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'session_leases'"
                ).fetchone()
                if has_leases_table is not None:
                    active_leased = {
                        str(r["session_id"])
                        for r in conn.execute(
                            "SELECT session_id FROM session_leases "
                            "WHERE released_at IS NULL AND expires_at > ?",
                            (time.time(),),
                        ).fetchall()
                    }
                all_sessions = [
                    str(r["session_id"])
                    for r in conn.execute(
                        "SELECT DISTINCT session_id FROM session_messages ORDER BY session_id ASC"
                    ).fetchall()
                ]
                target_sessions = []
                for sid in all_sessions:
                    if sid in active_leased:
                        skipped_leased += 1
                        remaining_total += int(
                            conn.execute(
                                "SELECT COUNT(*) FROM session_messages WHERE session_id = ?",
                                (sid,),
                            ).fetchone()[0]
                        )
                    else:
                        target_sessions.append(sid)

            for sid in target_sessions:
                pruned_exp, pruned_exc, remaining = self._prune_session_messages_in_tx(
                    conn,
                    sid,
                    max_turns=eff_turns,
                    max_age_days=eff_age,
                    now_utc=now_utc,
                )
                total_expired += pruned_exp
                total_excess += pruned_exc
                remaining_total += remaining
                if pruned_exp > 0 or pruned_exc > 0:
                    sessions_affected += 1
            conn.commit()

        return ConversationRetentionReport(
            session_id=session_id,
            pruned_expired=total_expired,
            pruned_excess=total_excess,
            pruned_total=total_expired + total_excess,
            sessions_affected=sessions_affected,
            remaining_turns=remaining_total,
            skipped_leased_sessions=skipped_leased,
        )

    def save_conversation_summary(
        self,
        session_id: str,
        through_message_id: int,
        summary: str,
        *,
        updated_at: datetime | None = None,
        fencing_token: int | None = None,
    ) -> SessionConversationSummary:
        """Store caller-produced semantic state without changing source messages."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if (
            isinstance(through_message_id, bool)
            or not isinstance(through_message_id, int)
            or through_message_id <= 0
        ):
            raise ValueError("through_message_id must be a positive message id")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary must be a non-empty string")
        stamp = updated_at or datetime.now(timezone.utc)
        if not isinstance(stamp, datetime) or stamp.tzinfo is None:
            raise ValueError("updated_at must be a timezone-aware datetime")
        stamp = stamp.astimezone(timezone.utc)
        stamp_text = stamp.isoformat()
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            check_fence(conn, session_id, fencing_token)
            session_exists = conn.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if session_exists is None:
                raise ValueError(f"Session {session_id} does not exist")
            message_exists = conn.execute(
                "SELECT 1 FROM session_messages WHERE session_id = ? AND id = ?",
                (session_id, through_message_id),
            ).fetchone()
            if message_exists is None:
                raise ValueError("through_message_id does not belong to the session")
            current = conn.execute(
                "SELECT through_message_id, summary, updated_at, covered_count "
                "FROM session_conversation_summaries WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if current is not None and int(current["through_message_id"]) > through_message_id:
                result = SessionConversationSummary(
                    session_id=session_id,
                    through_message_id=int(current["through_message_id"]),
                    summary=str(current["summary"]),
                    updated_at=datetime.fromisoformat(str(current["updated_at"])),
                )
                conn.rollback()
                return result
            covered_now = int(
                conn.execute(
                    "SELECT COUNT(*) FROM session_messages WHERE session_id = ? AND id <= ?",
                    (session_id, through_message_id),
                ).fetchone()[0]
            )
            prior_covered = (
                int(current["covered_count"])
                if current is not None and current["covered_count"] is not None
                else 0
            )
            covered_count = max(prior_covered, covered_now)
            conn.execute(
                """INSERT INTO session_conversation_summaries (
                       session_id, through_message_id, summary, updated_at, covered_count
                   ) VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                       through_message_id = excluded.through_message_id,
                       summary = excluded.summary,
                       updated_at = excluded.updated_at,
                       covered_count = excluded.covered_count""",
                (session_id, through_message_id, summary.strip(), stamp_text, covered_count),
            )
            conn.commit()
        return SessionConversationSummary(
            session_id=session_id,
            through_message_id=through_message_id,
            summary=summary.strip(),
            updated_at=stamp,
        )

    def get_conversation_summary(
        self, session_id: str
    ) -> SessionConversationSummary | None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        with self._get_connection() as conn:
            row = conn.execute(
                """SELECT session_id, through_message_id, summary, updated_at
                   FROM session_conversation_summaries WHERE session_id = ?""",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return SessionConversationSummary(
            session_id=str(row["session_id"]),
            through_message_id=int(row["through_message_id"]),
            summary=str(row["summary"]),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )

    def refresh_conversation_summary(
        self,
        session_id: str,
        summarize: Callable[
            [SessionConversationSummary | None, list[SessionMessage]], str
        ]
        | None = None,
        *,
        max_chars: int = DEFAULT_CONVERSATION_SUMMARY_MAX_CHARS,
        keep_recent_turns: int = DEFAULT_CONVERSATION_SUMMARY_KEEP_RECENT_TURNS,
        fencing_token: int | None = None,
    ) -> SessionConversationSummary | ConversationSemanticState | None:
        """Refresh compact semantic state for a session.

        Two modes are supported on the single canonical store:
        - **Callback mode** (``summarize`` provided): preserves the incremental
          frontier contract — passes ``(prior_summary, unseen_suffix)`` to the
          caller-supplied summarizer, refuses backlogs exceeding
          ``MAX_CONVERSATION_MESSAGES`` via ``SummaryBacklogExceeded``, and
          returns ``SessionConversationSummary | None``.
        - **Deterministic context-trim mode** (``summarize is None``, CS-15 / CS-25):
          builds a bounded, deterministic ``ConversationSemanticState``
          (``compact_summary <= max_chars`` plus verbatim ``recent_turns`` tail)
          with zero model calls, and persists the frontier covering trimmed
          older turns into ``session_conversation_summaries``.
        """
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")

        if summarize is not None:
            if not callable(summarize):
                raise ValueError("summarize must be callable")
            with self._get_connection() as conn:
                conn.execute("BEGIN")
                if (
                    conn.execute(
                        "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
                    ).fetchone()
                    is None
                ):
                    raise ValueError(f"Session {session_id} does not exist")
                prior_row = conn.execute(
                    "SELECT session_id, through_message_id, summary, updated_at "
                    "FROM session_conversation_summaries WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                previous = (
                    SessionConversationSummary(
                        session_id=str(prior_row["session_id"]),
                        through_message_id=int(prior_row["through_message_id"]),
                        summary=str(prior_row["summary"]),
                        updated_at=datetime.fromisoformat(str(prior_row["updated_at"])),
                    )
                    if prior_row is not None
                    else None
                )
                frontier = previous.through_message_id if previous is not None else 0
                unseen_count = conn.execute(
                    "SELECT COUNT(*) FROM session_messages WHERE session_id = ? AND id > ?",
                    (session_id, frontier),
                ).fetchone()[0]
                if unseen_count > MAX_CONVERSATION_MESSAGES:
                    conn.rollback()
                    raise SummaryBacklogExceeded(
                        f"{unseen_count} unseen messages exceed refresh cap "
                        f"{MAX_CONVERSATION_MESSAGES}; prior summary retained"
                    )
                rows = conn.execute(
                    """SELECT id, session_id, turn_id, role, text, spoken_text,
                              display_json, metadata_json, created_at, updated_at
                       FROM session_messages WHERE session_id = ? AND id > ?
                       ORDER BY created_at ASC, id ASC""",
                    (session_id, frontier),
                ).fetchall()
                conn.commit()
            messages = [self._row_to_message(row) for row in rows]
            if not messages:
                return previous
            summary = summarize(previous, messages)
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("summary callback must return non-empty text")
            return self.save_conversation_summary(
                session_id,
                # IDs are the monotonic append frontier even when caller-supplied
                # timestamps make chronological output order differ from insert order.
                through_message_id=max(message.id for message in messages),
                summary=summary,
                fencing_token=fencing_token,
            )

        # Deterministic CS-15 / CS-25 compact semantic state mode (zero inference)
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
            raise ValueError("max_chars must be a positive integer")
        if (
            isinstance(keep_recent_turns, bool)
            or not isinstance(keep_recent_turns, int)
            or keep_recent_turns < 0
        ):
            raise ValueError("keep_recent_turns must be a non-negative integer")

        refreshed_at = datetime.now(timezone.utc)
        refreshed_text = refreshed_at.isoformat()
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            check_fence(conn, session_id, fencing_token)
            if (
                conn.execute(
                    "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
                ).fetchone()
                is None
            ):
                raise ValueError(f"Session {session_id} does not exist")
            prior_row = conn.execute(
                "SELECT session_id, through_message_id, summary, updated_at, covered_count "
                "FROM session_conversation_summaries WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            prior = (
                SessionConversationSummary(
                    session_id=str(prior_row["session_id"]),
                    through_message_id=int(prior_row["through_message_id"]),
                    summary=str(prior_row["summary"]),
                    updated_at=datetime.fromisoformat(str(prior_row["updated_at"])),
                )
                if prior_row is not None
                else None
            )
            prior_covered = (
                int(prior_row["covered_count"])
                if prior_row is not None and prior_row["covered_count"] is not None
                else None
            )
            rows = conn.execute(
                """SELECT id, session_id, turn_id, role, text, spoken_text,
                          display_json, metadata_json, created_at, updated_at
                   FROM session_messages WHERE session_id = ?
                   ORDER BY created_at ASC, id ASC""",
                (session_id,),
            ).fetchall()
            messages = [self._row_to_message(row) for row in rows]

            if prior is None:
                has_pruned_history = False
            elif not messages or messages[0].id > prior.through_message_id:
                has_pruned_history = True
            elif prior_covered is not None:
                retained_at_or_before = sum(
                    1 for msg in messages if msg.id <= prior.through_message_id
                )
                has_pruned_history = retained_at_or_before < prior_covered
            else:
                has_pruned_history = False

            if keep_recent_turns == 0:
                older_turns = list(messages)
                recent_turns: list[SessionMessage] = []
            else:
                older_turns = messages[:-keep_recent_turns]
                recent_turns = messages[-keep_recent_turns:]

            compact_summary = _build_deterministic_compact_summary(
                prior,
                older_turns,
                recent_turns,
                max_chars=max_chars,
                has_pruned_history=has_pruned_history,
            )

            persist_frontier: int | None = None
            if older_turns and compact_summary.strip():
                candidate_frontier = max(msg.id for msg in older_turns)
                effective_frontier = (
                    max(prior.through_message_id, candidate_frontier)
                    if prior is not None
                    else candidate_frontier
                )
                covered_now = sum(
                    1 for msg in messages if msg.id <= effective_frontier
                )
                covered_count = max(prior_covered or 0, covered_now)
                conn.execute(
                    """INSERT INTO session_conversation_summaries (
                           session_id, through_message_id, summary, updated_at, covered_count
                       ) VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(session_id) DO UPDATE SET
                           through_message_id = excluded.through_message_id,
                           summary = excluded.summary,
                           updated_at = excluded.updated_at,
                           covered_count = excluded.covered_count""",
                    (
                        session_id,
                        effective_frontier,
                        compact_summary.strip(),
                        refreshed_text,
                        covered_count,
                    ),
                )
                persist_frontier = effective_frontier
            elif prior is not None:
                persist_frontier = prior.through_message_id
            conn.commit()

        retained_turn_ids: list[str] = []
        seen_turn_ids: set[str] = set()
        for msg in messages:
            if msg.turn_id not in seen_turn_ids:
                seen_turn_ids.add(msg.turn_id)
                retained_turn_ids.append(msg.turn_id)

        return ConversationSemanticState(
            session_id=session_id,
            turn_count=len(messages),
            retained_turn_ids=retained_turn_ids,
            compact_summary=compact_summary,
            recent_turns=recent_turns,
            last_turn_id=messages[-1].turn_id if messages else None,
            refreshed_at=refreshed_at,
            through_message_id=persist_frontier,
        )

    # Valid column names for ORDER BY (whitelist to prevent SQL injection)
    _VALID_ORDER_COLUMNS = frozenset(
        {
            "id",
            "name",
            "project",
            "status",
            "created_at",
            "last_active",
            "last_checkpoint_at",
            "message_count",
            "working_directory",
            "task_id",
            "resume_count",
            "last_topic",
        }
    )

    def list_sessions(
        self,
        where: WhereFilter | None = None,
        order_by: str = "last_active",
        descending: bool = True,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Session]:
        """List sessions with optional filtering."""
        if order_by not in self._VALID_ORDER_COLUMNS:
            raise ValueError(
                f"Invalid order_by column: {order_by!r}. "
                f"Must be one of: {sorted(self._VALID_ORDER_COLUMNS)}"
            )

        query = "SELECT * FROM sessions"
        params: list[Any] = []

        query, params = self._apply_where_filter(query, where, params)

        order_dir = "DESC" if descending else "ASC"
        query += f" ORDER BY {order_by} {order_dir}"

        if limit:
            query += f" LIMIT {limit} OFFSET {offset}"

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()

            if not rows:
                return []

            # Batch-fetch all tags in one query instead of N+1
            session_ids = [row["id"] for row in rows]
            placeholders = ",".join("?" * len(session_ids))
            tag_rows = conn.execute(
                f"SELECT session_id, tag FROM session_tags WHERE session_id IN ({placeholders})",
                session_ids,
            ).fetchall()

            tags_by_session: dict[str, list[str]] = {}
            for tr in tag_rows:
                tags_by_session.setdefault(tr["session_id"], []).append(tr["tag"])

        return [
            self._row_to_session(row, tags_by_session.get(row["id"], []))
            for row in rows
        ]

    # =========================================================================
    # Documents
    # =========================================================================

    def add_document(
        self, document: SessionDocument, *, fencing_token: int | None = None
    ) -> SessionDocument:
        """Add a document to a session, honoring any active session lease."""
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._require_fenced_existing_session(conn, document.session_id, fencing_token)
            conn.execute(
                """
                INSERT INTO session_documents (
                    id, session_id, file_path, file_hash, processed_at, total_pages, cache_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.id,
                    document.session_id,
                    document.file_path,
                    document.file_hash,
                    document.processed_at.isoformat(),
                    document.total_pages,
                    document.cache_path,
                ),
            )
            conn.commit()

        return document

    def get_documents(self, session_id: str) -> list[SessionDocument]:
        """Get all documents for a session."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM session_documents WHERE session_id = ?", (session_id,)
            ).fetchall()

        return [
            SessionDocument(
                id=row["id"],
                session_id=row["session_id"],
                file_path=row["file_path"],
                file_hash=row["file_hash"],
                processed_at=datetime.fromisoformat(row["processed_at"]),
                total_pages=row["total_pages"],
                cache_path=row["cache_path"],
            )
            for row in rows
        ]

    def update_document(self, document: SessionDocument) -> SessionDocument:
        """Update document metadata."""
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE session_documents SET
                    file_hash = ?, processed_at = ?, total_pages = ?, cache_path = ?
                WHERE id = ?
                """,
                (
                    document.file_hash,
                    document.processed_at.isoformat(),
                    document.total_pages,
                    document.cache_path,
                    document.id,
                ),
            )
            conn.commit()

        return document

    # =========================================================================
    # Findings
    # =========================================================================

    def add_finding(
        self, finding: Finding, *, fencing_token: int | None = None
    ) -> Finding:
        """Add a key finding to a session, honoring any active session lease."""
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._require_fenced_existing_session(conn, finding.session_id, fencing_token)
            conn.execute(
                """
                INSERT INTO findings (
                    id, session_id, content, source, created_at, confidence, confirmed,
                    tags, source_file, source_section_id, source_page, source_turn
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    finding.id,
                    finding.session_id,
                    finding.content,
                    finding.source.value,
                    finding.created_at.isoformat(),
                    finding.confidence,
                    1 if finding.confirmed else 0,
                    json.dumps(finding.tags),
                    finding.source_file,
                    finding.source_section_id,
                    finding.source_page,
                    finding.source_turn,
                ),
            )
            conn.commit()

        return finding

    def get_findings(self, session_id: str) -> list[Finding]:
        """Get all findings for a session."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM findings WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()

        return [
            Finding(
                id=row["id"],
                session_id=row["session_id"],
                content=row["content"],
                source=FindingSource(row["source"]),
                created_at=datetime.fromisoformat(row["created_at"]),
                confidence=row["confidence"],
                confirmed=bool(row["confirmed"]),
                tags=json.loads(row["tags"]) if row["tags"] else [],
                source_file=row["source_file"],
                source_section_id=row["source_section_id"],
                source_page=row["source_page"],
                source_turn=row["source_turn"],
            )
            for row in rows
        ]

    def update_finding(self, finding: Finding) -> Finding:
        """Update a finding."""
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE findings SET
                    content = ?, confidence = ?, confirmed = ?, tags = ?
                WHERE id = ?
                """,
                (
                    finding.content,
                    finding.confidence,
                    1 if finding.confirmed else 0,
                    json.dumps(finding.tags),
                    finding.id,
                ),
            )
            conn.commit()

        return finding

    def delete_finding(self, finding_id: str) -> bool:
        """Delete a finding."""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM findings WHERE id = ?", (finding_id,))
            conn.commit()
            return cursor.rowcount > 0

    # =========================================================================
    # Checkpoints
    # =========================================================================

    def save_checkpoint(
        self, checkpoint: Checkpoint, *, fencing_token: int | None = None
    ) -> Checkpoint:
        """Save a checkpoint for crash recovery.

        The fence check, the checkpoint insert and the session's
        ``last_checkpoint_at`` bump happen in ONE write transaction, so a
        delayed writer holding a stale lease token cannot land either half.
        """
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            check_fence(conn, checkpoint.session_id, fencing_token)
            conn.execute(
                """
                INSERT INTO checkpoints (
                    id, session_id, created_at, context_hash, artifacts,
                    execution_count, exploration_calls, message_count, trigger,
                    user_globals, variable_lineage, skipped_user_globals,
                    pickled_globals, code_log, code_log_metrics, handle_store
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint.id,
                    checkpoint.session_id,
                    checkpoint.created_at.isoformat(),
                    checkpoint.context_hash,
                    json.dumps(checkpoint.artifacts),
                    checkpoint.execution_count,
                    checkpoint.exploration_calls,
                    checkpoint.message_count,
                    checkpoint.trigger,
                    json.dumps(checkpoint.user_globals),
                    json.dumps(checkpoint.variable_lineage),
                    json.dumps(checkpoint.skipped_user_globals),
                    json.dumps(checkpoint.pickled_globals),
                    json.dumps(checkpoint.code_log),
                    json.dumps(checkpoint.code_log_metrics),
                    (
                        json.dumps(checkpoint.handle_store)
                        if checkpoint.handle_store is not None
                        else None
                    ),
                ),
            )
            conn.execute(
                "UPDATE sessions SET last_checkpoint_at = ? WHERE id = ?",
                (checkpoint.created_at.isoformat(), checkpoint.session_id),
            )
            conn.commit()

        return checkpoint

    def save_graph_snapshot(
        self,
        run_id: str,
        data: str,
        snapshot_type: str,
        *,
        session_id: str | None = None,
        fencing_token: int | None = None,
    ) -> str:
        """Append one graph-layer TaskState snapshot (D-f3); return its id.

        ``run_id`` is the graph run (the task id). When the run belongs to a
        session, pass ``session_id`` and the live lease ``fencing_token``: the
        fence check and the insert share one write transaction, so a turn that
        lost its lease cannot attribute snapshots to the session. With no
        ``session_id`` the row is run-scoped and unfenced. The same transaction
        enforces global table-history retention: the newest configured number
        of runs are kept, with at most the configured number of newest rows per
        run. This history is separate from checkpoints and result/measurement
        artifacts.
        """
        snapshot_id = str(uuid.uuid4())
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if session_id is not None:
                check_fence(conn, session_id, fencing_token)
            conn.execute(
                """
                INSERT INTO graph_snapshots (
                    id, run_id, session_id, snapshot_type, created_at,
                    fencing_token, data
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    run_id,
                    session_id,
                    snapshot_type,
                    datetime.now(timezone.utc).isoformat(),
                    fencing_token,
                    data,
                ),
            )
            self._prune_graph_snapshots(conn)
            conn.commit()
        return snapshot_id

    def _prune_graph_snapshots(self, conn: sqlite3.Connection) -> None:
        """Bound observational history globally, preserving newest rows.

        Call only inside the ``save_graph_snapshot`` write transaction, after
        its optional session fence check and insert. First discard runs outside
        the global run window, then cap every retained run (including rows
        predating this policy) to its newest snapshots. ``created_at`` is the
        primary recency key; SQLite ``rowid`` breaks ties deterministically in
        favor of the latest inserted snapshot/run. This policy can prune rows
        belonging to other sessions because retention is deliberately global
        to ``graph_snapshots``.
        """
        conn.execute(
            """
            DELETE FROM graph_snapshots WHERE run_id NOT IN (
                SELECT run_id FROM graph_snapshots
                GROUP BY run_id
                ORDER BY MAX(created_at) DESC, MAX(rowid) DESC
                LIMIT ?
            )
            """,
            (self.graph_snapshot_retention_runs,),
        )
        conn.execute(
            """
            DELETE FROM graph_snapshots
            WHERE rowid IN (
                SELECT rowid FROM (
                    SELECT rowid,
                           ROW_NUMBER() OVER (
                               PARTITION BY run_id
                               ORDER BY created_at DESC, rowid DESC
                           ) AS run_rank
                    FROM graph_snapshots
                )
                WHERE run_rank > ?
            )
            """,
            (self.graph_snapshot_retention_per_run,),
        )

    def get_graph_snapshots(self, run_id: str, limit: int = 100) -> list[dict]:
        """Return a run's graph snapshots, oldest first."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM graph_snapshots WHERE run_id = ?
                ORDER BY created_at ASC, rowid ASC LIMIT ?
                """,
                (run_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "run_id": r["run_id"],
                "session_id": r["session_id"],
                "snapshot_type": r["snapshot_type"],
                "created_at": r["created_at"],
                "fencing_token": r["fencing_token"],
                "data": json.loads(r["data"]),
            }
            for r in rows
        ]

    @staticmethod
    def _checkpoint_from_row(row: Any) -> Checkpoint:
        return Checkpoint(
            id=row["id"],
            session_id=row["session_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            context_hash=row["context_hash"],
            artifacts=json.loads(row["artifacts"]),
            execution_count=row["execution_count"],
            exploration_calls=row["exploration_calls"],
            message_count=row["message_count"],
            trigger=row["trigger"],
            user_globals=json.loads(row["user_globals"]) if row["user_globals"] else {},
            variable_lineage=(
                json.loads(row["variable_lineage"]) if row["variable_lineage"] else {}
            ),
            skipped_user_globals=(
                json.loads(row["skipped_user_globals"]) if row["skipped_user_globals"] else []
            ),
            pickled_globals=_json_col(row, "pickled_globals"),
            code_log=_json_list_col(row, "code_log"),
            code_log_metrics=_json_col(row, "code_log_metrics"),
            handle_store=_optional_json_dict_col(row, "handle_store"),
        )

    def get_latest_checkpoint(self, session_id: str) -> Checkpoint | None:
        """Get the most recent checkpoint for a session."""
        with self._get_connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM checkpoints
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()

        if not row:
            return None

        return self._checkpoint_from_row(row)

    def get_checkpoints(self, session_id: str, limit: int = 10) -> list[Checkpoint]:
        """Get recent checkpoints for a session."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM checkpoints
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()

        return [self._checkpoint_from_row(row) for row in rows]

    # =========================================================================
    # Search
    # =========================================================================

    def search_sessions(
        self,
        query: str,
        search_in: list[str] | None = None,
        limit: int = 10,
    ) -> list[Session]:
        """Search sessions by text query (simple LIKE search)."""
        if search_in is None:
            search_in = ["name", "summary", "last_topic"]

        conditions = []
        params: list[Any] = []
        for field in search_in:
            conditions.append(f"{field} LIKE ?")
            params.append(f"%{query}%")

        sql = f"SELECT * FROM sessions WHERE {' OR '.join(conditions)} LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            rows = conn.execute(sql, params).fetchall()

            if not rows:
                return []

            # Batch-fetch all tags in one query instead of N+1
            session_ids = [row["id"] for row in rows]
            placeholders = ",".join("?" * len(session_ids))
            tag_rows = conn.execute(
                f"SELECT session_id, tag FROM session_tags WHERE session_id IN ({placeholders})",
                session_ids,
            ).fetchall()

            tags_by_session: dict[str, list[str]] = {}
            for tr in tag_rows:
                tags_by_session.setdefault(tr["session_id"], []).append(tr["tag"])

        return [
            self._row_to_session(row, tags_by_session.get(row["id"], []))
            for row in rows
        ]

    def search_findings(
        self,
        query: str,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[Finding]:
        """Search findings by text query."""
        sql = "SELECT * FROM findings WHERE content LIKE ?"
        params: list[Any] = [f"%{query}%"]

        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)

        sql += " LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            Finding(
                id=row["id"],
                session_id=row["session_id"],
                content=row["content"],
                source=FindingSource(row["source"]),
                created_at=datetime.fromisoformat(row["created_at"]),
                confidence=row["confidence"],
                confirmed=bool(row["confirmed"]),
                tags=json.loads(row["tags"]) if row["tags"] else [],
                source_file=row["source_file"],
                source_section_id=row["source_section_id"],
                source_page=row["source_page"],
                source_turn=row["source_turn"],
            )
            for row in rows
        ]

    # =========================================================================
    # Embeddings
    # =========================================================================

    def store_embedding(
        self,
        session_id: str,
        embedding: np.ndarray,
        content_type: str = "session",
    ) -> int:
        """Store an embedding for semantic search.

        Raises:
            SessionEmbeddingsRefused: the embeddings file was refused at load
                (dimension mismatch / unreadable). Nothing is written, so the
                caller cannot believe a dropped vector was saved.
        """
        with self._embeddings_lock:
            if self._embeddings is None:
                raise self._embeddings_unavailable()

            # Ensure we have space
            if self._next_embedding_idx >= len(self._embeddings):
                self._grow_embeddings()

            # Store embedding
            idx = self._next_embedding_idx
            self._embeddings[idx] = embedding
            self._next_embedding_idx += 1

        # Save metadata
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO embeddings (id, session_id, content_type, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (idx, session_id, content_type, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()

        return idx

    def search_by_embedding(
        self,
        embedding: np.ndarray,
        content_type: str = "session",
        limit: int = 10,
        min_similarity: float = 0.3,
    ) -> list[tuple[str, float]]:
        """Search by embedding similarity using cosine similarity.

        Returns ``[]`` (with a warning) when the embeddings file was refused at
        load: a search is read-only and advisory, so there is no data to lose.
        """
        embeddings = self._embeddings
        if embeddings is None:
            logger.warning(
                "search_by_embedding: session embeddings disabled, returning no results: %s",
                self._embeddings_unavailable(),
            )
            return []

        # Get valid embedding indices for this content type
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT id, session_id FROM embeddings WHERE content_type = ?",
                (content_type,),
            ).fetchall()

        if not rows:
            return []

        # Compute similarities
        indices = [r["id"] for r in rows]
        session_ids = [r["session_id"] for r in rows]

        # Normalize query embedding
        query_norm = embedding / (np.linalg.norm(embedding) + 1e-8)

        results = []
        for idx, sid in zip(indices, session_ids):
            stored_emb = embeddings[idx]
            stored_norm = stored_emb / (np.linalg.norm(stored_emb) + 1e-8)
            similarity = float(np.dot(query_norm, stored_norm))

            if similarity >= min_similarity:
                results.append((sid, similarity))

        # Sort by similarity descending
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:limit]

    # =========================================================================
    # Tags
    # =========================================================================

    def add_tag(
        self, session_id: str, tag: str, *, fencing_token: int | None = None
    ) -> bool:
        """Add a tag to a session, honoring any active session lease."""
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._require_fenced_existing_session(conn, session_id, fencing_token)
            cursor = conn.execute(
                "INSERT OR IGNORE INTO session_tags (session_id, tag) VALUES (?, ?)",
                (session_id, tag),
            )
            conn.commit()
            return cursor.rowcount > 0

    def remove_tag(self, session_id: str, tag: str) -> bool:
        """Remove a tag from a session."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM session_tags WHERE session_id = ? AND tag = ?",
                (session_id, tag),
            )
            conn.commit()
            return cursor.rowcount > 0

    def get_sessions_by_tag(self, tag: str) -> list[Session]:
        """Get all sessions with a specific tag."""
        with self._get_connection() as conn:
            # Single JOIN query instead of 2N+1 separate queries
            rows = conn.execute(
                """
                SELECT s.* FROM sessions s
                INNER JOIN session_tags st ON s.id = st.session_id
                WHERE st.tag = ?
                """,
                (tag,),
            ).fetchall()

            if not rows:
                return []

            # Batch-fetch all tags for matched sessions
            session_ids = [row["id"] for row in rows]
            placeholders = ",".join("?" * len(session_ids))
            tag_rows = conn.execute(
                f"SELECT session_id, tag FROM session_tags WHERE session_id IN ({placeholders})",
                session_ids,
            ).fetchall()

            tags_by_session: dict[str, list[str]] = {}
            for tr in tag_rows:
                tags_by_session.setdefault(tr["session_id"], []).append(tr["tag"])

        return [
            self._row_to_session(row, tags_by_session.get(row["id"], []))
            for row in rows
        ]

    # =========================================================================
    # Document Caching Integration
    # =========================================================================

    def get_document_cache(self, session_id: str) -> "DocumentCache":
        """Get or create a document cache for a session.

        Args:
            session_id: The session ID.

        Returns:
            DocumentCache instance configured for this session.
        """
        from src.session.document_cache import DocumentCache

        return DocumentCache(session_id, session_store=self)

    def get_cached_preprocess_result(
        self, session_id: str, file_path: str
    ) -> "DocumentPreprocessResult | None":
        """Get cached preprocessing result for a document.

        This is a convenience method that checks if the source file
        is unchanged and returns the cached result if available.

        Args:
            session_id: The session ID.
            file_path: Path to the source document.

        Returns:
            Cached result if valid, None if not cached or stale.
        """
        from src.session.document_cache import DocumentCache

        cache = DocumentCache(session_id, session_store=self)
        return cache.get_cached(file_path)

    def cache_preprocess_result(
        self,
        session_id: str,
        file_path: str,
        result: "DocumentPreprocessResult",
    ) -> str:
        """Cache a preprocessing result for a document.

        This is a convenience method that stores the result and
        tracks the document in the session.

        Args:
            session_id: The session ID.
            file_path: Path to the source document.
            result: The preprocessing result to cache.

        Returns:
            File hash used as cache key.
        """
        from src.session.document_cache import DocumentCache

        cache = DocumentCache(session_id, session_store=self)
        return cache.cache_result(file_path, result, track_in_session=True)

    # =========================================================================
    # Resume & Lifecycle
    # =========================================================================

    def build_resume_context(self, session_id: str) -> ResumeContext | None:
        """Build resume context and surface any pending uncertain side effects (D-g)."""
        context = super().build_resume_context(session_id)
        if context is None:
            return None
        from src.features import features

        if features().side_effect_journal:
            gate = self.side_effects.resume_gate(session_id)
            if not gate.allowed:
                for entry in gate.uncertain_actions:
                    context.warnings.append(
                        f"Uncertain external side effect pending reconciliation: "
                        f"action_id={entry.action_id} tool={entry.tool} "
                        f"policy={entry.reconciliation_policy.value}"
                    )
                context.context_summary = context.format_for_injection()
        if features().dc1_resume_preamble_telemetry:
            from src.session.dc1_resume_telemetry import record_resume_preamble_event

            record_resume_preamble_event(context)
        return context

    def close(self) -> None:
        """Close the store and flush embeddings to disk."""
        # Flush embeddings
        if getattr(self, "_embeddings", None) is not None:
            self._embeddings.flush()
        logger.info("SQLiteSessionStore closed")
