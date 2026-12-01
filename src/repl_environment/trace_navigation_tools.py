"""UTM-B1: session-scoped read-only trace navigation as REPL tools (``ms_search`` / ``ms_expand``).

Gated by the ``trace_navigation_tools`` feature flag (default off). With it off nothing here is
installed and the REPL globals and tool registry are byte-identical to before.

Two surfaces, one implementation (``src.trace.scoped``):

* REPL globals ``ms_search(text, scope="session")`` / ``ms_expand(event_ids, scope="session")``,
  bound to bound methods of the environment (``_ms_search`` / ``_ms_expand``) so the per-snippet
  tool budget charges them and ``tool_broker.bridged_tools`` bridges them to the contained child
  lane automatically (the child never touches the trace store).
* Two ``Tool`` entries in a per-session clone of the tool registry, so ``list_tools()``,
  ``TOOL("ms_search", ...)``, the tool picker (``tool_selector``) and the typed codemode stubs
  (``codemode_stubs``) see them like any registry tool.

The caller's session is this REPL's own ``_session_id``; it is never a model argument.
"""

from __future__ import annotations

import copy
import json
import weakref
from typing import Any

from src.trace import scoped

NAMES = ("ms_search", "ms_expand")
_ENV_SEEN_SESSIONS: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()


def _seen_sessions_for(env: Any) -> set[str]:
    try:
        seen = _ENV_SEEN_SESSIONS.get(env)
        if seen is None:
            seen = set()
            _ENV_SEEN_SESSIONS[env] = seen
        return seen
    except TypeError:
        seen = getattr(env, "_ms_seen_sessions", None)
        if seen is None:
            seen = set()
            setattr(env, "_ms_seen_sessions", seen)
        return seen


def get_seen_sessions(env: Any) -> frozenset[str]:
    """Return a snapshot of sessions recorded as seen for ``env``."""
    try:
        seen = _ENV_SEEN_SESSIONS.get(env)
    except TypeError:
        seen = getattr(env, "_ms_seen_sessions", None)
    return frozenset(seen) if seen is not None else frozenset()


def reset_seen_sessions(env: Any) -> None:
    """Clear the stateful exclude-seen-sessions set for ``env``."""
    try:
        seen = _ENV_SEEN_SESSIONS.get(env)
    except TypeError:
        seen = getattr(env, "_ms_seen_sessions", None)
    if seen is not None:
        seen.clear()


def enabled() -> bool:
    try:
        from src.features import features

        return bool(features().trace_navigation_tools)
    except Exception:  # noqa: BLE001 - unreadable == off
        return False


def ms_search(
    env: Any,
    text: str,
    scope: str = "session",
    *,
    from_ts: str | None = None,
    to_ts: str | None = None,
    exclude_seen_sessions: bool = False,
    count_only: bool = False,
    group_by_session: bool = False,
    limit: int | None = None,
    offset: int = 0,
    snippet_max_chars: int | None = None,
) -> dict[str, Any] | int:
    """Search this session's trace store (FTS, ranked). ``scope="all"`` needs the cross-session setting."""
    return scoped.search(
        text,
        getattr(env, "_session_id", ""),
        scope,
        navigation=_navigation(),
        from_ts=from_ts,
        to_ts=to_ts,
        exclude_seen_sessions=exclude_seen_sessions,
        seen_sessions=_seen_sessions_for(env) if exclude_seen_sessions else None,
        count_only=count_only,
        group_by_session=group_by_session,
        limit=limit,
        offset=offset,
        snippet_max_chars=snippet_max_chars,
    )


def ms_expand(
    env: Any,
    event_ids: list[int],
    scope: str = "session",
    *,
    window: int = 0,
) -> dict[str, Any]:
    """Expand exact trace event ids of this session, in the order given."""
    return scoped.expand(
        event_ids,
        getattr(env, "_session_id", ""),
        scope,
        navigation=_navigation(),
        window=window,
    )


def _navigation() -> Any:
    return scoped.default_navigation()


def registry_with_trace_navigation(registry: Any, env: Any) -> Any:
    """Clone the tool map for this session and add the two tools (the shared registry is not mutated)."""
    from src.registry.tool_registry import Tool, ToolCategory, ToolRegistry

    if not isinstance(registry, ToolRegistry):
        return registry
    local = copy.copy(registry)
    local._tools = registry._tools.copy()
    local.register_tool(Tool(
        name="ms_search",
        description="Search THIS session's trace store (ranked event rows with ids); expand a row with ms_expand.",
        category=ToolCategory.DATA,
        parameters={
            "text": {"type": "string", "required": True},
            "scope": {"type": "string"},
            "from_ts": {"type": "string"},
            "to_ts": {"type": "string"},
            "exclude_seen_sessions": {"type": "boolean"},
            "count_only": {"type": "boolean"},
            "group_by_session": {"type": "boolean"},
            "limit": {"type": "integer"},
            "offset": {"type": "integer"},
            "snippet_max_chars": {"type": "integer"},
        },
        handler=lambda text, scope="session", from_ts=None, to_ts=None, exclude_seen_sessions=False, count_only=False, group_by_session=False, limit=None, offset=0, snippet_max_chars=None: json.dumps(
            ms_search(
                env,
                text,
                scope,
                from_ts=from_ts,
                to_ts=to_ts,
                exclude_seen_sessions=exclude_seen_sessions,
                count_only=count_only,
                group_by_session=group_by_session,
                limit=limit,
                offset=offset,
                snippet_max_chars=snippet_max_chars,
            ),
            ensure_ascii=False,
            sort_keys=True,
        ),
        side_effects=["read_only"],
        allowed_callers=["direct", "chain"],
    ), update=True)
    local.register_tool(Tool(
        name="ms_expand",
        description="Expand exact trace event ids (from ms_search) of THIS session, in the order given.",
        category=ToolCategory.DATA,
        parameters={
            "event_ids": {"type": "array", "required": True},
            "scope": {"type": "string"},
            "window": {"type": "integer"},
        },
        handler=lambda event_ids, scope="session", window=0: json.dumps(
            ms_expand(env, event_ids, scope, window=window),
            ensure_ascii=False,
            sort_keys=True,
        ),
        side_effects=["read_only"],
        allowed_callers=["direct", "chain"],
    ), update=True)
    return local
