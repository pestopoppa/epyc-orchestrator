"""Session-scoped read-only trace navigation shared by the MCP and REPL exposures (UTM-B1).

The trace store holds rows from every session. A model-facing tool must never read another
session's rows by default, so both operations take the CALLER's session id and refuse to run
without one. ``scope="all"`` (every session) is explicit and is honoured only while the
``trace_navigation_cross_session`` setting is on (default off). Expansion is filtered by the row's
own ``session_id`` as well, so exact event ids from another session do not resolve.

No database path, write, or embedding source is exposed; ``navigation`` is injected only by tests.
"""

from __future__ import annotations

import inspect
from typing import Any, Iterable, Sequence

SCOPES = ("session", "all")
_DEFAULT_LIMIT = 20


def default_navigation() -> Any:
    from src.trace import navigation

    return navigation


def cross_session_allowed() -> bool:
    """The separate privacy setting; any failure to read it means off."""
    try:
        from src.features import features

        return bool(features().trace_navigation_cross_session)
    except Exception:  # noqa: BLE001 - unreadable == off
        return False


def _refuse(message: str) -> dict[str, Any]:
    return {"error": message, "records": []}


def _resolve(session_id: Any, scope: Any) -> tuple[str | None, dict[str, Any] | None]:
    """Return (session filter or None for all-scope, refusal or None)."""
    if scope not in SCOPES:
        return None, _refuse(f"scope must be one of {list(SCOPES)}")
    if scope == "all":
        if not cross_session_allowed():
            return None, _refuse("cross-session scope is disabled (trace_navigation_cross_session is off)")
        return None, None
    sid = session_id.strip() if isinstance(session_id, str) else ""
    if not sid:
        return None, _refuse("no caller session id; session-scoped trace navigation needs one")
    return sid, None


def _validate_optional_ts(value: Any, name: str) -> tuple[str | None, dict[str, Any] | None]:
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, _refuse(f"{name} must be an ISO-8601 timestamp string or None")
    cleaned = value.strip()
    return (cleaned or None), None


def _validate_bool(value: Any, name: str) -> tuple[bool, dict[str, Any] | None]:
    if not isinstance(value, bool):
        return False, _refuse(f"{name} must be a boolean")
    return value, None


def _validate_positive_int_or_none(value: Any, name: str) -> tuple[int | None, dict[str, Any] | None]:
    if value is None:
        return None, None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None, _refuse(f"{name} must be a positive integer")
    return value, None


def _validate_nonnegative_int(value: Any, name: str) -> tuple[int, dict[str, Any] | None]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0, _refuse(f"{name} must be a non-negative integer")
    return value, None


def _clip_text(value: Any, max_chars: int) -> Any:
    if not isinstance(value, str) or len(value) <= max_chars:
        return value
    if max_chars <= 3:
        return value[:max_chars]
    return value[: max_chars - 3] + "..."


def _clip_record(row: dict[str, Any], max_chars: int) -> dict[str, Any]:
    out = dict(row)
    if "summary" in out:
        out["summary"] = _clip_text(out["summary"], max_chars)
    if "detail_json" in out:
        out["detail_json"] = _clip_text(out["detail_json"], max_chars)
    return out


def _group_rows_by_session(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group ranked rows by ``session_id`` preserving first-appearance rank order."""
    grouped: dict[Any, list[dict[str, Any]]] = {}
    order: list[Any] = []
    for row in rows:
        key = row.get("session_id")
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)
    return [
        {"session_id": key, "count": len(grouped[key]), "records": grouped[key]}
        for key in order
    ]


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _record_seen_sessions(seen: set[str] | None, session_ids: Iterable[Any]) -> None:
    if seen is None:
        return
    for sid in session_ids:
        if isinstance(sid, str) and sid:
            seen.add(sid)


def search(
    text: str,
    session_id: Any,
    scope: Any = "session",
    *,
    navigation: Any | None = None,
    from_ts: str | None = None,
    to_ts: str | None = None,
    exclude_seen_sessions: bool = False,
    seen_sessions: set[str] | None = None,
    count_only: bool = False,
    group_by_session: bool = False,
    limit: int | None = None,
    offset: int = 0,
    snippet_max_chars: int | None = None,
) -> dict[str, Any] | int:
    sid, refusal = _resolve(session_id, scope)
    if refusal is not None:
        return refusal

    norm_from, err = _validate_optional_ts(from_ts, "from_ts")
    if err is not None:
        return err
    norm_to, err = _validate_optional_ts(to_ts, "to_ts")
    if err is not None:
        return err
    norm_exclude_seen, err = _validate_bool(exclude_seen_sessions, "exclude_seen_sessions")
    if err is not None:
        return err
    norm_count_only, err = _validate_bool(count_only, "count_only")
    if err is not None:
        return err
    norm_group, err = _validate_bool(group_by_session, "group_by_session")
    if err is not None:
        return err
    norm_limit, err = _validate_positive_int_or_none(limit, "limit")
    if err is not None:
        return err
    norm_offset, err = _validate_nonnegative_int(offset, "offset")
    if err is not None:
        return err
    norm_clip, err = _validate_positive_int_or_none(snippet_max_chars, "snippet_max_chars")
    if err is not None:
        return err

    nav = navigation if navigation is not None else default_navigation()

    # Exact default fast-path: zero extra kwargs, zero state mutation, byte-identical output.
    if (
        norm_from is None
        and norm_to is None
        and not norm_exclude_seen
        and not norm_count_only
        and not norm_group
        and norm_limit is None
        and norm_offset == 0
        and norm_clip is None
    ):
        if sid is None:
            rows = nav.search_records(text)
        else:
            rows = [r for r in nav.search_records(text, session_id=sid) if r.get("session_id") == sid]
        return {"scope": scope, "records": rows}

    excluded: tuple[str, ...] = ()
    if norm_exclude_seen and seen_sessions:
        excluded = tuple(sorted(s for s in seen_sessions if isinstance(s, str) and s))

    filters: dict[str, Any] = {}
    if sid is not None:
        filters["session_id"] = sid
    if norm_from is not None:
        filters["from_ts"] = norm_from
    if norm_to is not None:
        filters["to_ts"] = norm_to
    if excluded:
        filters["exclude_session_ids"] = excluded

    if norm_count_only:
        if sid is not None and sid in excluded:
            return 0
        if hasattr(nav, "count_records"):
            return int(nav.count_records(text, distinct_sessions=norm_group, **filters))
        db_path = getattr(nav, "db_path", None)
        if db_path is not None:
            return int(
                default_navigation().count_records(
                    text, db_path=db_path, distinct_sessions=norm_group, **filters
                )
            )
        count_kwargs = dict(filters)
        if _callable_accepts_kwarg(nav.search_records, "limit"):
            count_kwargs["limit"] = None
        rows = list(nav.search_records(text, **count_kwargs))
        if sid is not None:
            rows = [r for r in rows if r.get("session_id") == sid]
        if excluded:
            rows = [r for r in rows if r.get("session_id") not in excluded]
        if norm_group:
            return len({r.get("session_id") for r in rows})
        return len(rows)

    if norm_group:
        if sid is not None and sid in excluded:
            return {"scope": scope, "groups": []}
        group_kwargs = dict(filters)
        if _callable_accepts_kwarg(nav.search_records, "limit"):
            group_kwargs["limit"] = None
        if _callable_accepts_kwarg(nav.search_records, "offset"):
            group_kwargs["offset"] = 0
        rows = list(nav.search_records(text, **group_kwargs))
        if sid is not None:
            rows = [r for r in rows if r.get("session_id") == sid]
        if excluded:
            rows = [r for r in rows if r.get("session_id") not in excluded]
        groups = _group_rows_by_session(rows)
        page_limit = _DEFAULT_LIMIT if norm_limit is None else norm_limit
        groups = groups[norm_offset : norm_offset + page_limit]
        if norm_clip is not None:
            groups = [
                {
                    "session_id": g["session_id"],
                    "count": g["count"],
                    "records": [_clip_record(r, norm_clip) for r in g["records"]],
                }
                for g in groups
            ]
        if norm_exclude_seen:
            _record_seen_sessions(seen_sessions, (g["session_id"] for g in groups))
        return {"scope": scope, "groups": groups}

    if sid is not None and sid in excluded:
        return {"scope": scope, "records": []}

    call_kwargs = dict(filters)
    if norm_limit is not None:
        call_kwargs["limit"] = norm_limit
    if norm_offset > 0:
        call_kwargs["offset"] = norm_offset

    rows = list(nav.search_records(text, **call_kwargs))
    if sid is not None:
        rows = [r for r in rows if r.get("session_id") == sid]
    if excluded:
        rows = [r for r in rows if r.get("session_id") not in excluded]
    if norm_clip is not None:
        rows = [_clip_record(r, norm_clip) for r in rows]
    if norm_exclude_seen:
        _record_seen_sessions(seen_sessions, (r.get("session_id") for r in rows))
    return {"scope": scope, "records": rows}


def expand(
    event_ids: Iterable[int],
    session_id: Any,
    scope: Any = "session",
    *,
    navigation: Any | None = None,
    window: int = 0,
) -> dict[str, Any]:
    sid, refusal = _resolve(session_id, scope)
    if refusal is not None:
        return refusal
    win, err = _validate_nonnegative_int(window, "window")
    if err is not None:
        return err

    nav = navigation if navigation is not None else default_navigation()
    # Exact default fast-path: zero extra kwargs, byte-identical output and mock compatibility.
    if win == 0:
        rows = nav.get_records(event_ids)
        if sid is not None:
            rows = [r for r in rows if r.get("session_id") == sid]
        return {"scope": scope, "records": rows}

    if _callable_accepts_kwarg(nav.get_records, "window"):
        if _callable_accepts_kwarg(nav.get_records, "session_id"):
            rows = nav.get_records(event_ids, window=win, session_id=sid)
        else:
            rows = nav.get_records(event_ids, window=win)
    else:
        db_path = getattr(nav, "db_path", None)
        if db_path is None:
            return _refuse("window expansion requires a navigation backend supporting window or db_path")
        rows = default_navigation().get_records(event_ids, db_path=db_path, window=win, session_id=sid)

    if sid is not None:
        rows = [r for r in rows if r.get("session_id") == sid]
    return {"scope": scope, "records": rows}
