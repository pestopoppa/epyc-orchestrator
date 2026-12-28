"""Read-time validity for append-only records linked by supersedes IDs."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from graphlib import CycleError, TopologicalSorter
from typing import Any, TypeVar

Timestamp = datetime | str | int | float
Record = TypeVar("Record", bound=Mapping[str, Any])


def validity_filter_enabled(enabled: bool | None = None) -> bool:
    """An explicit override takes precedence over the default-off environment flag."""
    if enabled is not None:
        return enabled
    return os.environ.get("ORCHESTRATOR_MEM_VALIDITY_FILTER", "0").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _utc(value: Timestamp) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if not isinstance(value, datetime):
        raise ValueError("Expected an ISO timestamp, datetime or Unix seconds")
    return value.replace(tzinfo=value.tzinfo or timezone.utc).astimezone(timezone.utc)


@dataclass(frozen=True)
class ValidityInterval:
    valid_from: datetime
    valid_to: datetime | None


def derive_validity_intervals(
    records: Sequence[Mapping[str, Any]],
) -> list[ValidityInterval | None]:
    """Return one half-open interval per input row, in input order.

    The first successor closes a predecessor, including across branches.
    Missing ancestors are allowed. Cycles, malformed timestamps and backwards
    supersession invalidate their connected lineage. Rows sharing a logical
    decision ID have individual start times and share its supersession end.
    """
    starts = []
    ids = []
    graph = TopologicalSorter()
    ends = {}
    neighbors = defaultdict(set)
    invalid = set()

    for index, row in enumerate(records):
        key = row.get("decision_event_id", row.get("id"))
        if key is None:
            key = (index,)
        ids.append(key)
        graph.add(key)
        start = None
        for field in ("valid_from", "timestamp", "created_at", "created_ts_utc"):
            if row.get(field) is not None:
                try:
                    start = _utc(row[field])
                except (ValueError, OverflowError, OSError):
                    pass
                break
        starts.append(start)
        if start is None:
            invalid.add(key)

        parent = row.get("supersedes")
        if parent is not None:
            graph.add(key, parent)
            neighbors[parent].add(key)
            neighbors[key].add(parent)
            if start is not None and (parent not in ends or start < ends[parent]):
                ends[parent] = start

    try:
        graph.prepare()
    except CycleError:
        pass
    resolved = set()
    while graph.is_active():
        batch = graph.get_ready()
        resolved.update(batch)
        graph.done(*batch)
    invalid.update(key for key in ids if key not in resolved)
    for key, start in zip(ids, starts):
        if start is not None and key in ends and ends[key] < start:
            invalid.add(key)

    pending = list(invalid)
    while pending:
        for neighbor in neighbors[pending.pop()] - invalid:
            invalid.add(neighbor)
            pending.append(neighbor)

    return [
        ValidityInterval(start, ends.get(key)) if key not in invalid else None
        for key, start in zip(ids, starts)
    ]


def filter_records_as_of(
    records: Iterable[Record], as_of_ts: Timestamp | None, *, enabled: bool | None = None
) -> list[Record]:
    """Select active rows before ranking or limiting, preserving identity and order."""
    rows = list(records)
    if as_of_ts is None or not validity_filter_enabled(enabled):
        return rows
    cutoff = _utc(as_of_ts)
    return [
        row
        for row, interval in zip(rows, derive_validity_intervals(rows))
        if interval is not None
        and interval.valid_from <= cutoff
        and (interval.valid_to is None or cutoff < interval.valid_to)
    ]
