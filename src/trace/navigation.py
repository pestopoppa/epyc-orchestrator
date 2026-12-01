"""Read-only navigation tools over the unified trace store.

The functions here are a small NapMem-style tool surface layered on top of the
existing SQLite/FTS trace DB. They do not ingest, mutate schema, write memory,
or call embedding services. Vector candidates can be fused later by passing
precomputed rows into the pure RRF helper.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.trace.query import count_query, query, trial_context
from src.trace.store import DEFAULT_DB_PATH

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_READ_ROOTS = (
    _REPO_ROOT,
    Path("/mnt/raid0/llm/epyc-root/logs"),
    Path("/mnt/raid0/llm/epyc-root/progress"),
    Path("/workspace/logs"),
    Path("/workspace/progress"),
)
_BASE_COLUMNS = (
    "id, ts_utc, source, source_path, source_line, session_id, "
    "trial_id, role, category, status, summary, detail_json, redacted"
)


class TraceNavigationError(ValueError):
    """Raised for invalid read-only navigation requests."""


def search_records(
    text: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    limit: int | None = 20,
    offset: int = 0,
    vector_rows: Sequence[dict[str, Any]] | None = None,
    rrf_k: int = 60,
    order: str | None = None,
    **filters: Any,
) -> list[dict[str, Any]]:
    """Search trace records by FTS text and optional structured filters.

    Lexical rows are bm25-ranked (most relevant first) by default; pass
    ``order="recency"`` for the latest matches instead. RRF fusion consumes
    this rank order.

    ``vector_rows`` is optional and caller-supplied. Passing it enables RRF
    fusion without this module owning an embedding model or vector index.
    """

    normalized = _require_text(text, "text")
    norm_offset = _require_nonnegative_int(offset, "offset")
    norm_limit = None if limit is None else _require_nonnegative_int(limit, "limit")
    if vector_rows is None:
        lexical_rows = query(
            db_path=db_path,
            text=normalized,
            limit=norm_limit,
            offset=norm_offset,
            order=order,
            **filters,
        )
        return _with_rank_source(lexical_rows, "fts")
    fetch_limit = None if norm_limit is None else norm_limit + norm_offset
    lexical_rows = query(
        db_path=db_path,
        text=normalized,
        limit=fetch_limit,
        offset=0,
        order=order,
        **filters,
    )
    fuse_limit = fetch_limit if fetch_limit is not None else len(lexical_rows) + len(vector_rows)
    fused = rrf_fuse(
        [_with_rank_source(lexical_rows, "fts"), _with_rank_source(vector_rows, "vector")],
        k=rrf_k,
        limit=fuse_limit,
    )
    if norm_offset > 0:
        return fused[norm_offset:]
    return fused


def count_records(
    text: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    distinct_sessions: bool = False,
    **filters: Any,
) -> int:
    """Count trace records (or distinct sessions) matching FTS text and filters."""
    normalized = _require_text(text, "text")
    return count_query(
        db_path=db_path,
        text=normalized,
        distinct_sessions=distinct_sessions,
        **filters,
    )


def search_conversation(
    text: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    session_id: str | None = None,
    trial_id: int | None = None,
    limit: int = 20,
    vector_rows: Sequence[dict[str, Any]] | None = None,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Search within a session or trial-scoped conversation."""

    if session_id is None and trial_id is None:
        raise TraceNavigationError("session_id or trial_id is required")
    return search_records(
        text,
        db_path=db_path,
        limit=limit,
        vector_rows=vector_rows,
        rrf_k=rrf_k,
        session_id=session_id,
        trial_id=trial_id,
    )


def get_records(
    event_ids: Iterable[int],
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    window: int = 0,
    session_id: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch exact trace records by event ``id`` in caller-supplied order.

    When ``window > 0``, each resolved event is expanded to include up to
    ``window`` neighbouring events before and after it within the **same
    session** in chronological ``(ts_utc, id)`` order, strictly clipped at
    session boundaries (never crossing into another session). Overlapping
    windows are deduplicated in first-seen order. When ``session_id`` is given,
    seed rows from any other session are discarded before window expansion.
    """

    win = _require_nonnegative_int(window, "window")
    ids = _normalize_event_ids(event_ids)
    if not ids:
        return []
    path = Path(db_path)
    if not path.exists():
        return []
    conn = _connect_readonly(path)
    conn.row_factory = sqlite3.Row
    try:
        placeholders = ",".join("?" for _ in ids)
        rows = conn.execute(
            f"SELECT {_BASE_COLUMNS} FROM event WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
        by_id = {int(row["id"]): dict(row) for row in rows}
        seeds = [by_id[event_id] for event_id in ids if event_id in by_id]
        if session_id is not None:
            seeds = [row for row in seeds if row.get("session_id") == session_id]
        if win == 0:
            return seeds

        expanded: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for seed in seeds:
            row_sid = seed.get("session_id")
            if isinstance(row_sid, str) and row_sid:
                ts = str(seed.get("ts_utc") or "")
                eid = int(seed["id"])
                before_rows = conn.execute(
                    f"SELECT {_BASE_COLUMNS} FROM event "
                    "WHERE session_id = ? "
                    "AND (ts_utc < ? OR (ts_utc = ? AND id < ?)) "
                    "ORDER BY ts_utc DESC, id DESC LIMIT ?",
                    (row_sid, ts, ts, eid, win),
                ).fetchall()
                after_rows = conn.execute(
                    f"SELECT {_BASE_COLUMNS} FROM event "
                    "WHERE session_id = ? "
                    "AND (ts_utc > ? OR (ts_utc = ? AND id > ?)) "
                    "ORDER BY ts_utc ASC, id ASC LIMIT ?",
                    (row_sid, ts, ts, eid, win),
                ).fetchall()
                segment = [dict(r) for r in reversed(before_rows)] + [seed] + [dict(r) for r in after_rows]
            else:
                # Fail closed: unattributed rows never pull neighbours across sessions.
                segment = [seed]
            for item in segment:
                item_id = int(item["id"])
                if item_id in seen_ids:
                    continue
                seen_ids.add(item_id)
                expanded.append(item)
        return expanded
    finally:
        conn.close()


def get_conversation(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    session_id: str | None = None,
    trial_id: int | None = None,
    window_minutes: int = 60,
    limit: int = 200,
) -> dict[str, Any]:
    """Return a session timeline or trial-centered timeline."""

    if trial_id is not None:
        return trial_context(
            db_path=db_path,
            trial_id=trial_id,
            window_minutes=window_minutes,
            limit=limit,
        )
    if session_id is None:
        raise TraceNavigationError("session_id or trial_id is required")
    # Latest ``limit`` events of the session, then replayed oldest-first.
    rows = query(db_path=db_path, session_id=session_id, limit=limit, order="recency")
    timeline = sorted(rows, key=lambda row: (str(row.get("ts_utc") or ""), row.get("id") or 0))
    return {
        "session_id": session_id,
        "trial_id": None,
        "timeline": timeline,
        "counts": {"timeline": len(timeline)},
    }


def get_escalation_approvals(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    request_id: str | None = None,
    task_signature: str | None = None,
    behavior_signature: str | None = None,
    actor: str | None = None,
    selected_role: str | None = None,
    trigger_reason: str | None = None,
    downstream_outcome: str | None = None,
    escalation_id: str | None = None,
    limit: int | None = 50,
    offset: int = 0,
    order: str = "desc",
) -> list[dict[str, Any]]:
    """Read-only navigation query over persisted URE-2 escalation/approval records."""

    norm_offset = _require_nonnegative_int(offset, "offset")
    norm_limit = None if limit is None else _require_nonnegative_int(limit, "limit")
    if order not in ("asc", "desc"):
        raise TraceNavigationError(f"order must be 'asc' or 'desc', got {order!r}")
    path = Path(db_path)
    if not path.exists():
        return []
    from src.trace.escalation_state import query_escalation_approvals

    conn = _connect_readonly(path)
    try:
        rows = query_escalation_approvals(
            conn,
            request_id=request_id,
            task_signature=task_signature,
            behavior_signature=behavior_signature,
            actor=actor,
            selected_role=selected_role,
            trigger_reason=trigger_reason,
            downstream_outcome=downstream_outcome,
            escalation_id=escalation_id,
            limit=norm_limit,
            offset=norm_offset,
            order=order,
        )
        return [rec.to_dict() for rec in rows]
    finally:
        conn.close()


def read_file(
    path: Path | str,
    *,
    allowed_roots: Sequence[Path | str] | None = None,
    max_bytes: int = 64_000,
) -> dict[str, Any]:
    """Read a source/progress file through an allowlisted, size-bounded API."""

    resolved = Path(path).expanduser().resolve()
    roots = tuple(
        Path(root).expanduser().resolve() for root in (allowed_roots or _DEFAULT_READ_ROOTS)
    )
    if not any(_is_relative_to(resolved, root) for root in roots):
        raise TraceNavigationError(f"path is outside allowed read roots: {resolved}")
    if not resolved.is_file():
        raise TraceNavigationError(f"path is not a file: {resolved}")
    if max_bytes <= 0:
        raise TraceNavigationError("max_bytes must be positive")
    with open(resolved, "rb") as handle:
        data = handle.read(max_bytes + 1)
    truncated = len(data) > max_bytes
    if truncated:
        data = data[:max_bytes]
    return {
        "path": str(resolved),
        "content": data.decode("utf-8", errors="replace"),
        "truncated": truncated,
        "bytes_read": len(data),
    }


def rrf_fuse(
    ranked_lists: Sequence[Sequence[dict[str, Any]]],
    *,
    key: str = "id",
    k: int = 60,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Fuse ranked result lists with Reciprocal Rank Fusion."""

    if k <= 0:
        raise TraceNavigationError("k must be positive")
    scores: dict[Any, float] = {}
    rows: dict[Any, dict[str, Any]] = {}
    sources: dict[Any, set[str]] = {}
    for list_index, ranked in enumerate(ranked_lists):
        list_source = next(
            (str(row["_rank_source"]) for row in ranked if row.get("_rank_source")),
            f"list_{list_index}",
        )
        for rank, row in enumerate(ranked, start=1):
            row_key = row.get(key)
            if row_key is None:
                continue
            scores[row_key] = scores.get(row_key, 0.0) + 1.0 / (k + rank)
            rows.setdefault(row_key, dict(row))
            source = str(row.get("_rank_source") or list_source)
            sources.setdefault(row_key, set()).add(source)
    ordered = sorted(scores, key=lambda row_key: (-scores[row_key], str(row_key)))
    fused: list[dict[str, Any]] = []
    for row_key in ordered[: max(0, int(limit))]:
        row = dict(rows[row_key])
        row["_rrf_score"] = round(scores[row_key], 8)
        row["_rrf_sources"] = sorted(sources.get(row_key, set()))
        fused.append(row)
    return fused


def select_budgeted_records(
    rows: Sequence[dict[str, Any]],
    *,
    history_is_truncated: bool = False,
    history_tokens: int | None = None,
    window_tokens: int | None = None,
    pressure_threshold: float | None = None,
    remaining_budget_fraction: float | None = None,
) -> list[dict[str, Any]]:
    """Select retrieved rows under a window-pressure-conditional token budget.

    Pure and default-off (UTM-M7/M8). It never searches, counts tokens,
    calls embeddings, or injects prompts; callers pass already-ranked rows.

    * If ``history_is_truncated`` is false (the default: the untruncated
      history fits), nothing is returned.
    * Otherwise the caller must declare ``history_tokens``, ``window_tokens``,
      ``pressure_threshold`` and ``remaining_budget_fraction``. Retrieval is
      admitted only while ``history_tokens / window_tokens`` exceeds
      ``pressure_threshold``.
    * Only rows carrying an explicit positive integer ``estimated_tokens`` are
      eligible (unknown cost fails closed). Rows are admitted in caller rank
      order until the next row would exceed
      ``remaining_budget_fraction * (window_tokens - history_tokens)``; the
      selection stops there so a lower-ranked row never displaces a
      higher-ranked one.
    """

    if not history_is_truncated:
        return []
    missing = [
        name
        for name, value in (
            ("history_tokens", history_tokens),
            ("window_tokens", window_tokens),
            ("pressure_threshold", pressure_threshold),
            ("remaining_budget_fraction", remaining_budget_fraction),
        )
        if value is None
    ]
    if missing:
        raise TraceNavigationError("budgeted selection requires explicit " + ", ".join(missing))
    history = _require_nonnegative_int(history_tokens, "history_tokens")
    window = _require_nonnegative_int(window_tokens, "window_tokens")
    if window <= 0:
        raise TraceNavigationError("window_tokens must be positive")
    threshold = _require_unit_fraction(pressure_threshold, "pressure_threshold", allow_zero=True)
    fraction = _require_unit_fraction(
        remaining_budget_fraction, "remaining_budget_fraction", allow_zero=False
    )
    if history / window <= threshold:
        return []
    remaining = window - history
    if remaining <= 0:
        return []
    budget = int(fraction * remaining)
    selected: list[dict[str, Any]] = []
    spent = 0
    for row in rows:
        cost = row.get("estimated_tokens")
        if isinstance(cost, bool) or not isinstance(cost, int) or cost <= 0:
            continue
        if spent + cost > budget:
            break
        spent += cost
        selected.append(dict(row))
    return selected


def _require_nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TraceNavigationError(f"{field} must be a non-negative integer")
    return value


def _require_unit_fraction(value: Any, field: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceNavigationError(f"{field} must be a number")
    number = float(value)
    low_ok = number >= 0.0 if allow_zero else number > 0.0
    if not (low_ok and number <= 1.0):
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise TraceNavigationError(f"{field} must be in {bound}")
    return number


def _require_text(value: str, field: str) -> str:
    normalized = " ".join(str(value or "").strip().split())
    if not normalized:
        raise TraceNavigationError(f"{field} must be non-empty")
    return normalized


def _connect_readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _normalize_event_ids(event_ids: Iterable[int]) -> list[int]:
    normalized: list[int] = []
    seen: set[int] = set()
    for raw in event_ids:
        try:
            event_id = int(raw)
        except (TypeError, ValueError):
            raise TraceNavigationError(f"invalid event id: {raw!r}") from None
        if event_id <= 0:
            raise TraceNavigationError(f"invalid event id: {raw!r}")
        if event_id in seen:
            continue
        seen.add(event_id)
        normalized.append(event_id)
    return normalized


def _with_rank_source(
    rows: Sequence[dict[str, Any]],
    source: str,
) -> list[dict[str, Any]]:
    return [{**dict(row), "_rank_source": source} for row in rows]


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
