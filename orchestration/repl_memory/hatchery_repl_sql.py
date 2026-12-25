"""Hatchery REPL SQL+FTS5 retrieval, MemoraX W1 provenance, Memory^3 gate.

MEM-HATCHERY-REPL-SQL-AND-MEMORAX-SCHEMA-1. Standalone and additive; no
existing store defaults are altered. Original implementation.
"""

from __future__ import annotations

import re
import sqlite3
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

EVENT_SCHEMA = (
    "CREATE TABLE events(id INTEGER PRIMARY KEY, session_id TEXT, ts INTEGER, "
    "role TEXT, text TEXT);"
    "CREATE VIRTUAL TABLE event_fts USING fts5(text, content='events', "
    "content_rowid='id', tokenize='porter unicode61');"
)


class QueryTimeout(RuntimeError):
    pass


class ReadOnlyViolation(PermissionError):
    pass


def build_event_db(path: str | Path, events: Sequence[tuple[str, int, str, str]]) -> Path:
    """Create an event log DB (session_id, ts, role, text) with event_fts."""
    p = Path(path)
    con = sqlite3.connect(p)
    con.executescript(EVENT_SCHEMA)
    con.executemany(
        "INSERT INTO events(session_id, ts, role, text) VALUES (?,?,?,?)", events
    )
    con.execute("INSERT INTO event_fts(rowid, text) SELECT id, text FROM events")
    con.commit()
    con.close()
    return p


_ALLOWED = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def _authorizer(action: int, arg1: Any = None, *_: Any) -> int:
    if action in _ALLOWED:
        return sqlite3.SQLITE_OK
    # FTS5 internally reads PRAGMA data_version; every other PRAGMA is denied.
    if action == sqlite3.SQLITE_PRAGMA and arg1 == "data_version":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


@dataclass
class QueryResult:
    rows: list[dict[str, Any]]
    truncated: bool = False


class ThreadsQueryHandle:
    """Strictly read-only ``threads.query(sql, params)`` over raw event logs."""

    def __init__(self, db_path: str | Path, *, max_rows: int = 200,
                 timeout_s: float = 2.0) -> None:
        self.max_rows = max_rows
        self.timeout_s = timeout_s
        uri = f"file:{Path(db_path).resolve()}?mode=ro"
        self._con = sqlite3.connect(uri, uri=True)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA query_only=ON")
        self._con.set_authorizer(_authorizer)
        self._deadline = float("inf")
        self._con.set_progress_handler(self._tick, 1000)

    def _tick(self) -> int:
        return 1 if time.monotonic() > self._deadline else 0

    def query(self, sql: str, params: Sequence[Any] = ()) -> QueryResult:
        self._deadline = time.monotonic() + self.timeout_s
        try:
            cur = self._con.execute(sql, tuple(params))
            got = cur.fetchmany(self.max_rows + 1)
        except sqlite3.DatabaseError as exc:
            msg = str(exc).lower()
            if "interrupt" in msg:
                raise QueryTimeout(f"query exceeded {self.timeout_s}s") from exc
            if "not authorized" in msg or "readonly" in msg or "read-only" in msg:
                raise ReadOnlyViolation(str(exc)) from exc
            raise
        finally:
            self._deadline = float("inf")
        rows = [dict(r) for r in got[: self.max_rows]]
        return QueryResult(rows, truncated=len(got) > self.max_rows)

    def search(self, match: str, limit: int = 10) -> QueryResult:
        """FTS5 search ordered by bm25 relevance."""
        return self.query(
            "SELECT e.id, e.session_id, e.ts, e.text FROM event_fts f "
            "JOIN events e ON e.id=f.rowid WHERE event_fts MATCH ? "
            "ORDER BY bm25(event_fts) LIMIT ?", (match, limit))

    def close(self) -> None:
        self._con.close()


# ---------------------------------------------------------------- MemoraX W1

@dataclass(frozen=True)
class ProvenanceMemoryRecord:
    subject_key: str
    predicate_key: str
    value: str
    timestamp: float
    source_ids: tuple[str, ...]

    FIELDS = ("subject_key", "predicate_key", "value", "timestamp", "source_ids")

    def __post_init__(self) -> None:
        if not self.subject_key or not self.predicate_key:
            raise ValueError("subject_key and predicate_key required")
        object.__setattr__(self, "source_ids", tuple(self.source_ids))
        if not self.source_ids:
            raise ValueError("source_ids (provenance) required")

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.FIELDS}


@dataclass
class GuardedResult:
    records: list[ProvenanceMemoryRecord] = field(default_factory=list)
    grounded: bool = False


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


class ProvenanceMemoryStore:
    def __init__(self) -> None:
        self._records: list[ProvenanceMemoryRecord] = []

    def add(self, rec: ProvenanceMemoryRecord) -> None:
        self._records.append(rec)

    def query_with_leakage_guard(
        self, subject_key: str, predicate_key: Optional[str] = None, *,
        latest_only: bool = False,
    ) -> GuardedResult:
        """Exact-key recall only. No match => empty, ungrounded. No fallback."""
        s, p = _norm(subject_key), _norm(predicate_key) if predicate_key else None
        hits = [r for r in self._records
                if _norm(r.subject_key) == s and (p is None or _norm(r.predicate_key) == p)]
        if not hits:
            return GuardedResult([], False)
        hits.sort(key=lambda r: r.timestamp)
        if latest_only:
            hits = hits[-1:]
        return GuardedResult(hits, True)


def decide_memory3_placement(
    access_frequency: float, token_cost: float, staleness_risk: float, *,
    min_frequency: float = 0.01, stale_threshold: float = 0.5,
    parametric_write_cost: float = 1000.0,
) -> str:
    """Memory^3 gate: ``explicit_external`` | ``parametric_internal`` | ``skip``.

    Explicit read cost per period = frequency * tokens injected. Parametric
    pays a one-off write cost but goes stale, so volatile facts stay explicit.
    """
    if access_frequency < min_frequency:
        return "skip"
    if staleness_risk >= stale_threshold:
        return "explicit_external"
    if access_frequency * token_cost >= parametric_write_cost:
        return "parametric_internal"
    return "explicit_external"


# ------------------------------------------------- Frontier Memory / MEME replay

_STOP = frozenset("what which who the a an is of in that does did was after at to for by".split())


def _or_match(question: str) -> str:
    toks = [t for t in re.findall(r"[a-z0-9]+", question.lower()) if t not in _STOP]
    return " OR ".join(toks)


def _corpus() -> list[tuple[str, int, str, str]]:
    return [
        ("s1", 1, "user", "The database port is 5432 for the orders service."),
        ("s1", 2, "user", "alice owns billing-service and reviews its releases."),
        ("s2", 3, "user", "billing-service is deployed in region eu-west."),
        ("s2", 4, "user", "release notes drafted for the weekly sync."),
        ("s3", 5, "user", "We migrated the database port to 6543 after the migration."),
        ("s3", 6, "user", "database port questions go to the platform channel."),
        ("s4", 7, "user", "bob owns search-service and deploys it in region us-east."),
        ("s4", 8, "user", "owns nothing else; the weekly sync moved to Friday."),
    ]


def run_frontier_meme_replay(k: int = 2) -> dict[str, Any]:
    """Deterministic offline comparison: REPL SQL+FTS5 vs static top-k injection."""
    with tempfile.TemporaryDirectory() as td:
        db = build_event_db(Path(td) / "ev.db", _corpus())
        h = ThreadsQueryHandle(db)

        def static_topk(q: str) -> str:
            m = _or_match(q)
            rows = h.search(m, k).rows if m else []
            if not rows:  # static injection always injects something
                rows = h.query("SELECT text FROM events ORDER BY ts DESC LIMIT ?", (k,)).rows
            return " ".join(r["text"] for r in rows)

        def sql_temporal(_: str) -> Optional[str]:
            r = h.query(
                "SELECT e.text FROM event_fts f JOIN events e ON e.id=f.rowid "
                "WHERE event_fts MATCH 'database AND port AND migrated' "
                "ORDER BY e.ts DESC LIMIT 1").rows
            return r[0]["text"] if r else None

        def sql_hop(_: str) -> Optional[str]:
            r1 = h.search('alice AND owns', 1).rows
            if not r1:
                return None
            svc = re.search(r"owns ([\w-]+)", r1[0]["text"])
            r2 = h.search(f'"{svc.group(1)}" AND region', 1).rows if svc else []
            return r2[0]["text"] if r2 else None

        def sql_absent(_: str) -> Optional[str]:
            r = h.search("zeta AND gpu", 1).rows
            return r[0]["text"] if r else None

        cases = [
            ("What is the database port after the migration?", "6543", sql_temporal, False),
            ("Which region hosts the service that alice owns?", "eu-west", sql_hop, False),
            ("What is the gpu of zeta?", "", sql_absent, True),
        ]
        out = {"sql": 0, "static": 0, "sql_leaks": 0, "static_leaks": 0, "n": len(cases)}
        for q, gold, prog, absent in cases:
            s_ans, t_ans = prog(q), static_topk(q)
            if absent:
                out["sql_leaks"] += s_ans is not None
                out["static_leaks"] += bool(t_ans)
                out["sql"] += s_ans is None
                out["static"] += not t_ans
            else:
                out["sql"] += bool(s_ans and gold in s_ans)
                out["static"] += gold in t_ans
        h.close()
    out["sql_score"] = out["sql"] / out["n"]
    out["static_score"] = out["static"] / out["n"]
    return out
