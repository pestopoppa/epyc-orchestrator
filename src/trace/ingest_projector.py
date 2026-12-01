"""Ingest dev-harness projector JSONL events into a PRIVATE trace DB (UTM-LB2.2).

Each non-blank JSONL line becomes one ``EventSource.DEV_HARNESS`` event keyed on
``(source_path, source_line)`` (1-based physical line number), so re-ingesting a
file or an overlapping tail is idempotent.  ``detail_json`` is the original line
verbatim (stripped of surrounding whitespace), so the payload round-trips exactly.

Private DB only: ``db_path`` is mandatory and the shared default trace DB
(``DEFAULT_DB_PATH``, or anything under its directory) is refused.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from src.trace import store
from src.trace.store import (
    DEFAULT_DB_PATH,
    Event,
    EventSource,
    ensure_schema,
    upsert_events,
)

logger = logging.getLogger(__name__)

_LIVE_DB_PATH = Path(DEFAULT_DB_PATH).resolve()
_EPOCH = "1970-01-01T00:00:00+00:00"


class PrivateDbRequired(ValueError):
    """Raised when the target DB is missing or is the shared/live trace DB."""


@dataclass
class IngestResult:
    ingested: int = 0
    deduped: int = 0
    skipped: int = 0  # malformed / non-object / blank-but-counted lines


def validate_private_db_path(db_path: Path | str | None) -> Path:
    if db_path is None or not str(db_path).strip():
        raise PrivateDbRequired("projector ingest requires an explicit private db_path")
    path = Path(db_path).expanduser().resolve()
    # Check both the import-time live path and the current DEFAULT_DB_PATH, so a
    # patched default (e.g. test isolation) can never unlock the real live DB.
    for live in (_LIVE_DB_PATH, Path(store.DEFAULT_DB_PATH).resolve()):
        if path == live or live.parent in path.parents:
            raise PrivateDbRequired(f"refusing shared/live trace DB location: {path}")
    return path


def _opt_str(v: object) -> str | None:
    return None if v is None else str(v)


def _opt_int(v: object) -> int | None:
    try:
        return None if v is None or isinstance(v, bool) else int(v)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None


def _event_from(d: dict, raw: str, path: str, line_no: int) -> Event:
    ts = d.get("ts_utc") or d.get("ts") or d.get("timestamp")
    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
        try:
            ts = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            ts = None
    category = d.get("event") or d.get("category") or d.get("type") or "projector_event"
    return Event(
        ts_utc=str(ts) if ts else _EPOCH,
        source=EventSource.DEV_HARNESS,
        source_path=path,
        source_line=line_no,
        session_id=_opt_str(d.get("session_id") or d.get("session")),
        trial_id=_opt_int(d.get("trial_id")),
        role=_opt_str(d.get("role")),
        category=str(category).lower(),
        status=_opt_str(d.get("status") or d.get("outcome")),
        summary=_opt_str(d.get("summary") or d.get("msg") or d.get("message")),
        detail_json=raw,
    )


def parse_projector_file(path: Path | str, counters: IngestResult | None = None) -> Iterator[Event]:
    """Yield events for each valid JSON-object line; count malformed ones in ``counters``."""
    path = Path(path)
    spath = str(path.resolve())
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for i, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except ValueError:
                d = None
            if not isinstance(d, dict):
                if counters is not None:
                    counters.skipped += 1
                continue
            yield _event_from(d, raw, spath, i)


def ingest_projector_file(path: Path | str, db_path: Path | str | None) -> IngestResult:
    """Ingest ``path`` into the private DB at ``db_path``. Idempotent."""
    private = validate_private_db_path(db_path)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"projector log not found: {path}")
    result = IngestResult()
    events = list(parse_projector_file(path, result))
    conn = ensure_schema(private)
    try:
        result.ingested, result.deduped = upsert_events(conn, events)
    finally:
        conn.close()
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ingest projector JSONL into a private trace DB")
    p.add_argument("--db-path", required=True, help="PRIVATE sqlite path (never the live DB)")
    p.add_argument("files", nargs="+")
    args = p.parse_args(argv)
    try:
        total = IngestResult()
        for f in args.files:
            r = ingest_projector_file(f, args.db_path)
            total.ingested += r.ingested
            total.deduped += r.deduped
            total.skipped += r.skipped
    except (PrivateDbRequired, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"ingested={total.ingested} deduped={total.deduped} skipped={total.skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
