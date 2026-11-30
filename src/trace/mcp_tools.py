"""Thin model-facing registration for the existing read-only trace navigation API."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from src.features import features as _get_features
from src.trace import scoped


def trace_navigation_tools_enabled() -> bool:
    """The ``trace_navigation_tools`` flag (default off); unreadable == off."""
    try:
        return bool(_get_features().trace_navigation_tools)
    except Exception:  # noqa: BLE001
        return False


def sag_citation_and_fts_expand_enabled() -> bool:
    """The ``sag_citation_and_fts_expand`` flag (default off); unreadable == off."""
    try:
        return bool(_get_features().sag_citation_and_fts_expand)
    except Exception:  # noqa: BLE001
        return False


def _apply_sag2_search_expansion(
    text: str,
    out: dict[str, Any],
    bound: str,
    scope: str,
    *,
    navigation: Any | None = None,
) -> dict[str, Any]:
    """Run SAG2 1-hop rare-term interleaved FTS5 expansion within caller scope."""
    from src.trace.sag_citator import fts5_df_lookup_from_sqlite, sag2_one_hop_expand

    nav = navigation if navigation is not None else scoped.default_navigation()
    sid = None if scope == "all" else bound

    def _search_term(quoted_term: str) -> list[dict[str, Any]]:
        if sid is None:
            return list(nav.search_records(quoted_term))
        return [
            r
            for r in nav.search_records(quoted_term, session_id=sid)
            if r.get("session_id") == sid
        ]

    df_lookup = None
    total_docs = None
    db_path = getattr(nav, "db_path", None)
    if db_path is not None:
        def _df_fn(vocab: Sequence[str]) -> dict[str, int]:
            freqs, _ = fts5_df_lookup_from_sqlite(db_path, vocab, session_id=sid)
            return freqs

        _, total_docs = fts5_df_lookup_from_sqlite(db_path, (), session_id=sid)
        df_lookup = _df_fn

    records, meta = sag2_one_hop_expand(
        text,
        out["records"],
        _search_term,
        df_lookup=df_lookup,
        total_docs=total_docs,
    )
    return {**out, "records": records, "expansion": meta}


def _apply_sag_citation_verification(
    out: dict[str, Any],
    *,
    allowed_roots: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """Run zero-LLM SAG-Wiki SHA-256 + byte-range + word-LCS verification on anchored rows."""
    from src.trace import navigation as nav_module
    from src.trace.sag_citator import extract_anchor_from_record, verify_anchor_file

    roots = allowed_roots if allowed_roots is not None else nav_module._DEFAULT_READ_ROOTS
    verified_records: list[dict[str, Any]] = []
    for row in out["records"]:
        anchor = extract_anchor_from_record(row)
        if anchor is None:
            verified_records.append(row)
            continue
        result = verify_anchor_file(anchor, allowed_roots=roots)
        verified_records.append({**row, "citation_verification": result.as_dict()})
    return {**out, "records": verified_records}


def register_trace_navigation_tools_if_enabled(server: Any, *, navigation: Any | None = None) -> bool:
    """Register the tools only while ``trace_navigation_tools`` is on. Returns whether it did.

    The stdio MCP server reads the flag once at startup; a runtime toggle reaches new servers and
    the REPL (which reads it per request), not an already-running MCP process.
    """
    if not trace_navigation_tools_enabled():
        return False
    register_trace_navigation_tools(server, navigation=navigation)
    return True


BOUND_SESSION_ENV = "ORCHESTRATOR_MCP_SESSION_ID"


def bound_session_from_env() -> str:
    """The server-side bound session: set by whoever LAUNCHES the server, never by a client call."""
    return os.environ.get(BOUND_SESSION_ENV, "").strip()


def _check_session(bound: str, supplied: Any) -> dict[str, Any] | None:
    """Fail closed: refusal when nothing is bound or the client names a different session."""
    if not bound:
        return {
            "error": f"no server-bound session ({BOUND_SESSION_ENV} is unset); trace navigation is unavailable",
            "records": [],
        }
    if isinstance(supplied, str) and supplied.strip() and supplied.strip() != bound:
        return {
            "error": "session_id does not match the session bound to this server; "
            "a client cannot choose its session",
            "records": [],
        }
    return None


def register_trace_navigation_tools(
    server: Any,
    *,
    navigation: Any | None = None,
    bound_session_id: str | None = None,
    citation_allowed_roots: Sequence[Path | str] | None = None,
) -> None:
    """Register the two UTM-B1 lookup tools over the existing navigation API.

    The session is bound SERVER-side (``bound_session_id``, default the launcher-set
    ``ORCHESTRATOR_MCP_SESSION_ID``, read once at registration). The client-supplied
    ``session_id`` argument is only a consistency check: a mismatch is refused, and with no bound
    session both tools return an error and no rows. ``scope="all"`` is additionally refused
    unless the ``trace_navigation_cross_session`` setting is on. No database path, write
    operation, embedding source, or retrieval policy is a model-controlled argument.

    When ``features().sag_citation_and_fts_expand`` is enabled (default off),
    ``ms.search`` runs SAG2 1-hop rare-term interleaved FTS5 expansion within the
    same session scope and ``ms.expand`` verifies/relocates citation anchors with
    SAG-Wiki's zero-LLM SHA-256 + byte-range + word-LCS relocator. When off,
    both tools execute with zero overhead and byte-identical output.
    """
    bound = (bound_session_id if bound_session_id is not None else bound_session_from_env()).strip()

    @server.tool(name="ms.search")
    def ms_search(text: str, session_id: str = "", scope: str = "session") -> str:
        """Search this server-bound session's trace FTS store and return ranked event rows (scope="all" needs the cross-session setting)."""
        out = _check_session(bound, session_id) or scoped.search(text, bound, scope, navigation=navigation)
        if sag_citation_and_fts_expand_enabled() and "error" not in out and out.get("records"):
            out = _apply_sag2_search_expansion(text, out, bound, scope, navigation=navigation)
        return json.dumps(out, ensure_ascii=False, sort_keys=True)

    @server.tool(name="ms.expand")
    def ms_expand(event_ids: list[int], session_id: str = "", scope: str = "session") -> str:
        """Expand exact trace event IDs of this server-bound session in caller-supplied order (scope="all" needs the cross-session setting)."""
        out = _check_session(bound, session_id) or scoped.expand(event_ids, bound, scope, navigation=navigation)
        if sag_citation_and_fts_expand_enabled() and "error" not in out and out.get("records"):
            out = _apply_sag_citation_verification(out, allowed_roots=citation_allowed_roots)
        return json.dumps(out, ensure_ascii=False, sort_keys=True)
