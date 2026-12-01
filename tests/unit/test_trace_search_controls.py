"""Unit tests for UTM-B2-SEARCH-CONTROLS (`ms.search` & `ms.expand` controls).

Covers:
1. Pre-change golden output byte-for-byte parity when defaults/flags are off.
2. Time range (`from_ts` / `to_ts`) applied in SQL WHERE BEFORE BM25 scoring & LIMIT.
3. Stateful `exclude_seen_sessions` set (opt-in, per-handle isolation, reset helper, stateless default).
4. `count_only` returning ONLY an integer (never a dict/records wrapper, not capped by default limit).
5. `group_by_session` preserving deterministic BM25 ranking order through canonical JSON serialization.
6. `limit` / `offset` stable continuation under BM25 & timestamp ties, plus `snippet_max_chars` clip.
7. `ms.expand` neighbour `window` strictly clipped at session boundaries with zero cross-session leakage.
8. Both MCP (`ms.search` / `ms.expand`) and REPL (`ms_search` / `ms_expand`) surfaces plus fail-closed validation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastmcp import Client, FastMCP

from src.features import reset_features
from src.registry.tool_registry import ToolCategory, ToolPermissions, ToolRegistry
from src.repl_environment import trace_navigation_tools as repl_trace_tools
from src.repl_environment.environment import REPLEnvironment
from src.repl_environment.types import REPLConfig
from src.trace import navigation, scoped
from src.trace.mcp_tools import (
    get_seen_sessions,
    register_trace_navigation_tools,
    reset_seen_sessions,
)
from src.trace.query import count_query, query
from src.trace.store import Event, ensure_schema, upsert_events

FLAG = "ORCHESTRATOR_TRACE_NAVIGATION_TOOLS"
CROSS = "ORCHESTRATOR_TRACE_NAVIGATION_CROSS_SESSION"
SAG = "ORCHESTRATOR_SAG_CITATION_AND_FTS_EXPAND"

# Exact pre-change golden outputs captured from unmodified UTM-B1 ms.search / ms.expand.
_PRECHANGE_GOLDEN_SEARCH_JSON = (
    '{"records": ['
    '{"_rank_source": "fts", "category": "observe", "detail_json": "{\\"body\\": \\"second detail payload\\"}", '
    '"harness": null, "id": 2, "redacted": 0, "role": null, "schema_version": 2, "seed": null, '
    '"session_id": "sess-a", "source": "synthetic", "source_line": 2, "source_path": "g.jsonl", '
    '"status": null, "summary": "needle beta", "task_key": null, "trial_id": null, '
    '"ts_utc": "2026-10-07T00:00:02+00:00", "turn_ordinal": null}, '
    '{"_rank_source": "fts", "category": "observe", "detail_json": "{\\"body\\": \\"first detail payload\\"}", '
    '"harness": null, "id": 1, "redacted": 0, "role": null, "schema_version": 2, "seed": null, '
    '"session_id": "sess-a", "source": "synthetic", "source_line": 1, "source_path": "g.jsonl", '
    '"status": null, "summary": "needle alpha alpha", "task_key": null, "trial_id": null, '
    '"ts_utc": "2026-10-07T00:00:01+00:00", "turn_ordinal": null}], "scope": "session"}'
)
_PRECHANGE_GOLDEN_SEARCH_SHA256 = "1489ae4f692e04e383a23d7c79e073069ad5d9bf0e8e4ec27f65f259c0d1b128"

_PRECHANGE_GOLDEN_EXPAND_JSON = (
    '{"records": ['
    '{"category": "observe", "detail_json": "{\\"body\\": \\"second detail payload\\"}", '
    '"id": 2, "redacted": 0, "role": null, "session_id": "sess-a", "source": "synthetic", '
    '"source_line": 2, "source_path": "g.jsonl", "status": null, "summary": "needle beta", '
    '"trial_id": null, "ts_utc": "2026-10-07T00:00:02+00:00"}, '
    '{"category": "observe", "detail_json": "{\\"body\\": \\"first detail payload\\"}", '
    '"id": 1, "redacted": 0, "role": null, "session_id": "sess-a", "source": "synthetic", '
    '"source_line": 1, "source_path": "g.jsonl", "status": null, "summary": "needle alpha alpha", '
    '"trial_id": null, "ts_utc": "2026-10-07T00:00:01+00:00"}], "scope": "session"}'
)
_PRECHANGE_GOLDEN_EXPAND_SHA256 = "eff253b8067340512d6e98d810e37664f9bf5e5db89345671cf06866a1e97d00"


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "no_runtime_flags.json"))
    for k in (FLAG, CROSS, SAG, "ORCHESTRATOR_FEATURE_SAG_CITATION_AND_FTS_EXPAND"):
        monkeypatch.delenv(k, raising=False)
    reset_features()
    yield
    reset_features()


def _on(monkeypatch, *names: str) -> None:
    for n in names:
        monkeypatch.setenv(n, "1")
    reset_features()


def _run(coro):
    return asyncio.run(coro)


def _call_raw(server: FastMCP, tool: str, args: dict) -> str:
    async def _go() -> str:
        async with Client(server) as client:
            res = await client.call_tool(tool, args)
            return res.content[0].text

    return _run(_go())


def _call_json(server: FastMCP, tool: str, args: dict):
    return json.loads(_call_raw(server, tool, args))


def _make_event(
    line: int,
    session_id: str | None,
    ts_utc: str,
    summary: str,
    detail: dict | str | None = None,
    source_path: str = "controls.jsonl",
) -> Event:
    detail_json = (
        detail
        if isinstance(detail, str)
        else json.dumps(detail if detail is not None else {"line": line})
    )
    return Event(
        ts_utc=ts_utc,
        source="synthetic",
        source_path=source_path,
        source_line=line,
        session_id=session_id,
        category="observe",
        summary=summary,
        detail_json=detail_json,
    )


def _build_nav(tmp_path: Path, events: list[Event], *, name: str = "trace.sqlite", full: bool = True):
    db_path = tmp_path / name
    conn = ensure_schema(db_path)
    try:
        upsert_events(conn, events)
    finally:
        conn.close()
    if full:
        return db_path, SimpleNamespace(
            db_path=db_path,
            search_records=lambda text, **f: navigation.search_records(text, db_path=db_path, **f),
            count_records=lambda text, **f: navigation.count_records(text, db_path=db_path, **f),
            get_records=lambda ids, **f: navigation.get_records(ids, db_path=db_path, **f),
        )
    return db_path, SimpleNamespace(
        search_records=lambda text, **f: navigation.search_records(text, db_path=db_path, **f),
        get_records=lambda ids: navigation.get_records(ids, db_path=db_path),
    )


def _make_server(nav, bound: str = "sess-a", name: str = "controls") -> FastMCP:
    server = FastMCP(name)
    register_trace_navigation_tools(server, navigation=nav, bound_session_id=bound)
    return server


# =============================================================================
# 1. Pre-change golden byte-parity & schema contract
# =============================================================================


class TestPreChangeGoldenParity:
    def _golden_nav(self, tmp_path: Path):
        events = [
            _make_event(1, "sess-a", "2026-10-07T00:00:01+00:00", "needle alpha alpha", {"body": "first detail payload"}, source_path="g.jsonl"),
            _make_event(2, "sess-a", "2026-10-07T00:00:02+00:00", "needle beta", {"body": "second detail payload"}, source_path="g.jsonl"),
            _make_event(3, "sess-b", "2026-10-07T00:00:03+00:00", "needle gamma secret", {"body": "third detail payload"}, source_path="g.jsonl"),
        ]
        return _build_nav(tmp_path, events, name="golden.sqlite", full=False)

    def test_default_calls_match_prechange_golden_bytes_and_sha256(self, tmp_path: Path):
        _, nav = self._golden_nav(tmp_path)
        server = _make_server(nav, bound="sess-a", name="golden-check")

        raw_search = _call_raw(server, "ms.search", {"text": "needle"})
        assert raw_search == _PRECHANGE_GOLDEN_SEARCH_JSON
        assert hashlib.sha256(raw_search.encode("utf-8")).hexdigest() == _PRECHANGE_GOLDEN_SEARCH_SHA256

        raw_expand = _call_raw(server, "ms.expand", {"event_ids": [2, 1]})
        assert raw_expand == _PRECHANGE_GOLDEN_EXPAND_JSON
        assert hashlib.sha256(raw_expand.encode("utf-8")).hexdigest() == _PRECHANGE_GOLDEN_EXPAND_SHA256

        # Explicitly passing all new parameters at their off/default values is ALSO byte-identical.
        raw_search_explicit = _call_raw(
            server,
            "ms.search",
            {
                "text": "needle",
                "from_ts": None,
                "to_ts": None,
                "exclude_seen_sessions": False,
                "count_only": False,
                "group_by_session": False,
                "limit": None,
                "offset": 0,
                "snippet_max_chars": None,
            },
        )
        assert raw_search_explicit == _PRECHANGE_GOLDEN_SEARCH_JSON

        raw_expand_explicit = _call_raw(server, "ms.expand", {"event_ids": [2, 1], "window": 0})
        assert raw_expand_explicit == _PRECHANGE_GOLDEN_EXPAND_JSON

        # Default calls never populate seen_sessions.
        assert get_seen_sessions(server) == frozenset()

    def test_mcp_tool_schemas_preserve_required_fields_and_advertise_controls(self, tmp_path: Path):
        _, nav = self._golden_nav(tmp_path)
        server = _make_server(nav, bound="sess-a", name="schema-check")

        async def _schemas():
            async with Client(server) as client:
                return {tool.name: tool.inputSchema for tool in await client.list_tools()}

        schemas = _run(_schemas())
        search = schemas["ms.search"]
        assert search["required"] == ["text"]
        assert search["additionalProperties"] is False
        for param in (
            "from_ts",
            "to_ts",
            "exclude_seen_sessions",
            "count_only",
            "group_by_session",
            "limit",
            "offset",
            "snippet_max_chars",
        ):
            assert param in search["properties"]
        assert search["properties"]["exclude_seen_sessions"]["default"] is False
        assert search["properties"]["count_only"]["default"] is False
        assert search["properties"]["group_by_session"]["default"] is False
        assert search["properties"]["offset"]["default"] == 0

        expand = schemas["ms.expand"]
        assert expand["required"] == ["event_ids"]
        assert expand["additionalProperties"] is False
        assert expand["properties"]["window"]["default"] == 0


# =============================================================================
# 2. Time range applied BEFORE BM25 scoring & LIMIT
# =============================================================================


class TestTimeRangeBeforeRanking:
    def _fixture(self, tmp_path: Path):
        # Row 1 (earliest) and Row 4 (latest) have the highest BM25 density for "kraken".
        # Row 2 (in-window) has medium density; Row 3 (in-window, newer) has low density.
        events = [
            _make_event(1, "sess-a", "2026-01-01T00:00:00+00:00", "kraken kraken kraken kraken", {"d": "kraken kraken"}),
            _make_event(2, "sess-a", "2026-02-01T00:00:00+00:00", "kraken kraken report", {"d": "in window high rank"}),
            _make_event(
                3,
                "sess-a",
                "2026-03-01T00:00:00+00:00",
                "harbour log",
                {"d": "one kraken mention buried inside lots of filler words cargo dock pilot tide moorings"},
            ),
            _make_event(4, "sess-a", "2026-04-01T00:00:00+00:00", "kraken kraken kraken kraken", {"d": "kraken kraken"}),
        ]
        return _build_nav(tmp_path, events)

    def test_range_filters_before_bm25_ranking_and_limit(self, tmp_path: Path):
        _, nav = self._fixture(tmp_path)
        server = _make_server(nav, bound="sess-a")

        # Without time range, limit=1 returns one of the out-of-window high-BM25 rows (id 4 or id 1).
        unfiltered = _call_json(server, "ms.search", {"text": "kraken", "limit": 1})["records"]
        assert len(unfiltered) == 1
        assert unfiltered[0]["id"] in {1, 4}

        # With [2026-02-01, 2026-03-01] and limit=1:
        # If range filtering happened AFTER ranking/limit, result would be EMPTY.
        # Because it happens BEFORE scoring, id=2 (best BM25 inside range, despite being older than id=3) wins!
        bounded = _call_json(
            server,
            "ms.search",
            {
                "text": "kraken",
                "from_ts": "2026-02-01T00:00:00+00:00",
                "to_ts": "2026-03-01T00:00:00+00:00",
                "limit": 1,
            },
        )["records"]
        assert [r["id"] for r in bounded] == [2]

        # Inclusive boundary check + Z / offset normalization.
        exact_z = _call_json(
            server,
            "ms.search",
            {
                "text": "kraken",
                "from_ts": "2026-02-01T00:00:00Z",
                "to_ts": "2026-02-01T02:00:00+02:00",
            },
        )["records"]
        assert [r["id"] for r in exact_z] == [2]

        # Inverted range yields empty results and zero count.
        inverted = _call_json(
            server,
            "ms.search",
            {
                "text": "kraken",
                "from_ts": "2026-05-01T00:00:00+00:00",
                "to_ts": "2026-01-01T00:00:00+00:00",
            },
        )
        assert inverted["records"] == []
        assert (
            _call_json(
                server,
                "ms.search",
                {
                    "text": "kraken",
                    "from_ts": "2026-05-01T00:00:00+00:00",
                    "to_ts": "2026-01-01T00:00:00+00:00",
                    "count_only": True,
                },
            )
            == 0
        )


# =============================================================================
# 3. Stateful exclude-seen-sessions set
# =============================================================================


class TestExcludeSeenSessions:
    def _multi_session_nav(self, tmp_path: Path):
        events = [
            # sess-a has 2 high-BM25 hits
            _make_event(1, "sess-a", "2026-10-07T00:00:01+00:00", "beacon beacon beacon", {"k": 1}),
            _make_event(2, "sess-a", "2026-10-07T00:00:02+00:00", "beacon beacon", {"k": 2}),
            # sess-b has 2 medium-BM25 hits
            _make_event(3, "sess-b", "2026-10-07T00:00:03+00:00", "beacon alert", {"k": 3}),
            _make_event(4, "sess-b", "2026-10-07T00:00:04+00:00", "beacon notice", {"k": 4}),
            # sess-c has 1 lower-BM25 hit
            _make_event(
                5,
                "sess-c",
                "2026-10-07T00:00:05+00:00",
                "journal entry",
                {"k": "one beacon mention plus extra filler words alpha beta gamma delta"},
            ),
        ]
        return _build_nav(tmp_path, events)

    def test_stateful_seen_set_excludes_prior_sessions_and_resets(self, monkeypatch, tmp_path: Path):
        _on(monkeypatch, FLAG, CROSS)
        _, nav = self._multi_session_nav(tmp_path)
        server = _make_server(nav, bound="sess-a", name="seen-a")
        other_server = _make_server(nav, bound="sess-a", name="seen-other")

        # Default stateless calls never populate seen_sessions.
        r0 = _call_json(server, "ms.search", {"text": "beacon", "scope": "all", "limit": 1})
        assert r0["records"][0]["session_id"] == "sess-a"
        assert get_seen_sessions(server) == frozenset()

        # Opt-in round 1: gets sess-a (top BM25) and records sess-a.
        r1 = _call_json(
            server,
            "ms.search",
            {"text": "beacon", "scope": "all", "limit": 1, "exclude_seen_sessions": True},
        )
        assert [r["session_id"] for r in r1["records"]] == ["sess-a"]
        assert get_seen_sessions(server) == frozenset({"sess-a"})

        # count_only with exclude_seen_sessions=True excludes sess-a (3 hits left across b & c)
        # and MUST NOT mark sess-b or sess-c as seen!
        remaining = _call_json(
            server,
            "ms.search",
            {"text": "beacon", "scope": "all", "exclude_seen_sessions": True, "count_only": True},
        )
        assert type(remaining) is int and remaining == 3
        assert get_seen_sessions(server) == frozenset({"sess-a"})

        # Opt-in round 2: excludes BOTH hits of sess-a before ranking -> lands on sess-b!
        r2 = _call_json(
            server,
            "ms.search",
            {"text": "beacon", "scope": "all", "limit": 1, "exclude_seen_sessions": True},
        )
        assert [r["session_id"] for r in r2["records"]] == ["sess-b"]
        assert get_seen_sessions(server) == frozenset({"sess-a", "sess-b"})

        # Opt-in round 3: lands on sess-c.
        r3 = _call_json(
            server,
            "ms.search",
            {"text": "beacon", "scope": "all", "limit": 1, "exclude_seen_sessions": True},
        )
        assert [r["session_id"] for r in r3["records"]] == ["sess-c"]

        # Opt-in round 4: all matching sessions exhausted -> empty.
        r4 = _call_json(
            server,
            "ms.search",
            {"text": "beacon", "scope": "all", "limit": 1, "exclude_seen_sessions": True},
        )
        assert r4["records"] == []

        # Default flag off ignores seen_sessions completely!
        stateless = _call_json(server, "ms.search", {"text": "beacon", "scope": "all", "limit": 1})
        assert stateless["records"][0]["session_id"] == "sess-a"

        # Another server handle has its own independent empty seen set.
        assert get_seen_sessions(other_server) == frozenset()
        other_r1 = _call_json(
            other_server,
            "ms.search",
            {"text": "beacon", "scope": "all", "limit": 1, "exclude_seen_sessions": True},
        )
        assert other_r1["records"][0]["session_id"] == "sess-a"

        # Reset helper clears server's seen set so round 1 repeats cleanly.
        reset_seen_sessions(server)
        assert get_seen_sessions(server) == frozenset()
        after_reset = _call_json(
            server,
            "ms.search",
            {"text": "beacon", "scope": "all", "limit": 1, "exclude_seen_sessions": True},
        )
        assert [r["session_id"] for r in after_reset["records"]] == ["sess-a"]

    def test_single_session_scope_seen_exclusion(self, tmp_path: Path):
        _, nav = self._multi_session_nav(tmp_path)
        server = _make_server(nav, bound="sess-a")

        first = _call_json(server, "ms.search", {"text": "beacon", "exclude_seen_sessions": True})
        assert len(first["records"]) == 2
        second = _call_json(server, "ms.search", {"text": "beacon", "exclude_seen_sessions": True})
        assert second["records"] == []
        reset_seen_sessions(server)
        third = _call_json(server, "ms.search", {"text": "beacon", "exclude_seen_sessions": True})
        assert len(third["records"]) == 2


# =============================================================================
# 4. count_only returns ONLY an integer
# =============================================================================


class TestCountOnlyMode:
    def test_count_only_returns_bare_integer_and_is_not_capped_by_limit(self, monkeypatch, tmp_path: Path):
        events = [
            _make_event(i, "sess-a", f"2026-10-07T00:00:{i:02d}+00:00", f"token match {i}")
            for i in range(1, 26)
        ] + [
            _make_event(30, "sess-b", "2026-10-07T00:00:30+00:00", "token secret in b"),
            _make_event(31, "sess-b", "2026-10-07T00:00:31+00:00", "token secret two in b"),
        ]
        _, nav = _build_nav(tmp_path, events)
        server = _make_server(nav, bound="sess-a")

        # Exceeds default limit=20 -> returns exact 25 (NOT 20), bare JSON integer "25".
        raw = _call_raw(server, "ms.search", {"text": "token", "count_only": True})
        assert raw == "25"
        parsed = json.loads(raw)
        assert type(parsed) is int and parsed == 25

        # Explicit limit/offset does not truncate count_only total.
        raw_with_limit = _call_raw(
            server, "ms.search", {"text": "token", "count_only": True, "limit": 3, "offset": 5}
        )
        assert raw_with_limit == "25"

        # Zero matches returns bare JSON "0" (integer 0, NOT a refusal dict).
        raw_zero = _call_raw(server, "ms.search", {"text": "nonexistentword", "count_only": True})
        assert raw_zero == "0"
        assert type(json.loads(raw_zero)) is int

        # Time range restricts count_only.
        raw_ranged = _call_raw(
            server,
            "ms.search",
            {
                "text": "token",
                "from_ts": "2026-10-07T00:00:10+00:00",
                "to_ts": "2026-10-07T00:00:15+00:00",
                "count_only": True,
            },
        )
        assert raw_ranged == "6"

        # Cross-session count_only refused when setting off (never leaks foreign counts).
        refused = _call_json(
            server, "ms.search", {"text": "token", "scope": "all", "count_only": True}
        )
        assert isinstance(refused, dict) and "error" in refused and refused["records"] == []

        # Cross-session count_only with setting on: total rows (27) vs distinct sessions (2).
        _on(monkeypatch, FLAG, CROSS)
        assert _call_raw(server, "ms.search", {"text": "token", "scope": "all", "count_only": True}) == "27"
        assert (
            _call_raw(
                server,
                "ms.search",
                {"text": "token", "scope": "all", "count_only": True, "group_by_session": True},
            )
            == "2"
        )

        # Even with sag_citation_and_fts_expand ON, count_only stays a pure integer!
        _on(monkeypatch, FLAG, CROSS, SAG)
        raw_sag = _call_raw(server, "ms.search", {"text": "token", "count_only": True})
        assert raw_sag == "25" and type(json.loads(raw_sag)) is int

    def test_count_only_fallback_on_minimal_nav_without_count_records(self, tmp_path: Path):
        events = [
            _make_event(i, "sess-a", f"2026-10-07T00:00:{i:02d}+00:00", f"quasar hit {i}")
            for i in range(1, 24)
        ]
        _, minimal_nav = _build_nav(tmp_path, events, full=False)
        server = _make_server(minimal_nav, bound="sess-a")
        assert _call_raw(server, "ms.search", {"text": "quasar", "count_only": True}) == "23"


# =============================================================================
# 5. group_by_session preserves deterministic ranking order
# =============================================================================


class TestGroupBySessionMode:
    def test_group_by_session_rank_order_pagination_and_seen_integration(self, monkeypatch, tmp_path: Path):
        _on(monkeypatch, FLAG, CROSS)
        # Deliberately give alphabetically-LATER session ("sess-z") the BEST BM25 score
        # so sort_keys=True would corrupt order if groups were a dict instead of a ranked list!
        events = [
            _make_event(1, "sess-z", "2026-10-07T00:00:01+00:00", "cobalt cobalt cobalt cobalt"),
            _make_event(2, "sess-m", "2026-10-07T00:00:02+00:00", "cobalt cobalt"),
            _make_event(3, "sess-z", "2026-10-07T00:00:03+00:00", "cobalt follow up"),
            _make_event(
                4,
                "sess-a",
                "2026-10-07T00:00:04+00:00",
                "misc log",
                {"note": "cobalt once among many filler words one two three four five six"},
            ),
            _make_event(5, "sess-m", "2026-10-07T00:00:05+00:00", "cobalt check"),
        ]
        _, nav = _build_nav(tmp_path, events)
        server = _make_server(nav, bound="sess-a")

        res = _call_json(
            server, "ms.search", {"text": "cobalt", "scope": "all", "group_by_session": True}
        )
        assert res["scope"] == "all"
        assert "records" not in res
        groups = res["groups"]
        assert [g["session_id"] for g in groups] == ["sess-z", "sess-m", "sess-a"]
        assert [g["count"] for g in groups] == [2, 2, 1]
        assert [r["id"] for r in groups[0]["records"]] == [1, 3]
        assert [r["id"] for r in groups[1]["records"]] == [2, 5]
        assert [r["id"] for r in groups[2]["records"]] == [4]

        # Group-level limit/offset pagination never splits a session across pages.
        page0 = _call_json(
            server,
            "ms.search",
            {"text": "cobalt", "scope": "all", "group_by_session": True, "limit": 2, "offset": 0},
        )["groups"]
        page1 = _call_json(
            server,
            "ms.search",
            {"text": "cobalt", "scope": "all", "group_by_session": True, "limit": 2, "offset": 2},
        )["groups"]
        assert [g["session_id"] for g in page0] == ["sess-z", "sess-m"]
        assert [g["session_id"] for g in page1] == ["sess-a"]
        assert len(page0[0]["records"]) == 2 and len(page0[1]["records"]) == 2

        # Combined with exclude_seen_sessions + snippet_max_chars:
        g1 = _call_json(
            server,
            "ms.search",
            {
                "text": "cobalt",
                "scope": "all",
                "group_by_session": True,
                "limit": 1,
                "exclude_seen_sessions": True,
                "snippet_max_chars": 12,
            },
        )["groups"]
        assert [g["session_id"] for g in g1] == ["sess-z"]
        for rec in g1[0]["records"]:
            assert len(rec["summary"]) <= 12
            assert len(rec["detail_json"]) <= 12
        g2 = _call_json(
            server,
            "ms.search",
            {
                "text": "cobalt",
                "scope": "all",
                "group_by_session": True,
                "limit": 2,
                "exclude_seen_sessions": True,
            },
        )["groups"]
        assert [g["session_id"] for g in g2] == ["sess-m", "sess-a"]


# =============================================================================
# 6. Stable offset continuation & snippet clipping
# =============================================================================


class TestLimitOffsetAndSnippetClip:
    def test_stable_offset_continuation_under_bm25_and_timestamp_ties(self, tmp_path: Path):
        # All 7 events share IDENTICAL text (exact BM25 tie) AND IDENTICAL timestamp!
        # Deterministic total order must break ties by id DESC: [7, 6, 5, 4, 3, 2, 1].
        ts = "2026-10-07T12:00:00+00:00"
        events = [
            _make_event(i, "sess-a", ts, "identical tie token", {"same": "body"})
            for i in range(1, 8)
        ]
        db_path, nav = _build_nav(tmp_path, events)
        server = _make_server(nav, bound="sess-a")

        full = _call_json(server, "ms.search", {"text": "identical", "limit": 20})["records"]
        full_ids = [r["id"] for r in full]
        assert full_ids == [7, 6, 5, 4, 3, 2, 1]

        paged_ids: list[int] = []
        for offset in (0, 2, 4, 6, 8):
            page = _call_json(
                server, "ms.search", {"text": "identical", "limit": 2, "offset": offset}
            )["records"]
            paged_ids.extend(r["id"] for r in page)
            if offset == 8:
                assert page == []
        assert paged_ids == full_ids
        assert len(paged_ids) == len(set(paged_ids))

        # Recency order in query() also breaks identical-ts ties deterministically by id DESC.
        rec_p0 = query(db_path=db_path, session_id="sess-a", order="recency", limit=3, offset=0)
        rec_p1 = query(db_path=db_path, session_id="sess-a", order="recency", limit=3, offset=3)
        rec_p2 = query(db_path=db_path, session_id="sess-a", order="recency", limit=3, offset=6)
        assert [r["id"] for r in rec_p0 + rec_p1 + rec_p2] == [7, 6, 5, 4, 3, 2, 1]
        assert count_query(db_path=db_path, session_id="sess-a", text="identical") == 7

    def test_snippet_clip_bounds_summary_and_detail_after_matching(self, tmp_path: Path):
        long_summary = "A" * 60 + " uniquekeyword"
        long_detail = json.dumps({"prefix": "B" * 120, "tail": "farawaymatch"})
        short_summary = "short uniquekeyword"
        events = [
            _make_event(1, "sess-a", "2026-10-07T00:00:01+00:00", long_summary, long_detail),
            _make_event(2, "sess-a", "2026-10-07T00:00:02+00:00", short_summary, '{"ok":1}'),
        ]
        _, nav = _build_nav(tmp_path, events)
        server = _make_server(nav, bound="sess-a")

        # Query matches token past the 20-char clip boundary!
        clipped = _call_json(
            server, "ms.search", {"text": "farawaymatch", "snippet_max_chars": 20}
        )["records"]
        assert len(clipped) == 1
        assert clipped[0]["id"] == 1
        assert len(clipped[0]["summary"]) == 20 and clipped[0]["summary"].endswith("...")
        assert len(clipped[0]["detail_json"]) == 20 and clipped[0]["detail_json"].endswith("...")

        # Short fields <= snippet_max_chars stay completely intact.
        mixed = _call_json(
            server, "ms.search", {"text": "uniquekeyword", "snippet_max_chars": 25}
        )["records"]
        by_id = {r["id"]: r for r in mixed}
        assert by_id[2]["summary"] == short_summary
        assert by_id[2]["detail_json"] == '{"ok":1}'
        assert len(by_id[1]["summary"]) == 25 and by_id[1]["summary"].endswith("...")
        assert len(by_id[1]["detail_json"]) == 25 and by_id[1]["detail_json"].endswith("...")

        # Very small clip (1..3 chars): exact prefix without exceeding max_chars.
        tiny = _call_json(server, "ms.search", {"text": "farawaymatch", "snippet_max_chars": 3})[
            "records"
        ]
        assert tiny[0]["summary"] == "AAA" and len(tiny[0]["detail_json"]) == 3


# =============================================================================
# 7. ms.expand neighbour window clipped strictly at session boundaries
# =============================================================================


class TestExpandNeighbourWindow:
    def _interleaved_nav(self, tmp_path: Path):
        # Deliberately interleave sess-a and sess-b timestamps & event IDs:
        # id=1: sess-b t=01 (before sess-a starts!)
        # id=2: sess-a t=02 (a[0])
        # id=3: sess-b t=03 (interleaved between a[0] and a[1]!)
        # id=4: sess-a t=04 (a[1])
        # id=5: sess-a t=04 (a[2] — SAME timestamp as id=4 to verify (ts_utc, id) tie handling!)
        # id=6: sess-b t=05 (interleaved between a[2] and a[3]!)
        # id=7: sess-a t=06 (a[3])
        # id=8: sess-a t=07 (a[4])
        # id=9: sess-b t=08 (after sess-a ends!)
        # id=10: None  t=09 (unattributed row)
        # id=11: None  t=10 (another unattributed row)
        events = [
            _make_event(1, "sess-b", "2026-10-07T00:00:01+00:00", "b-0 secret"),
            _make_event(2, "sess-a", "2026-10-07T00:00:02+00:00", "a-0"),
            _make_event(3, "sess-b", "2026-10-07T00:00:03+00:00", "b-1 secret"),
            _make_event(4, "sess-a", "2026-10-07T00:00:04+00:00", "a-1"),
            _make_event(5, "sess-a", "2026-10-07T00:00:04+00:00", "a-2"),
            _make_event(6, "sess-b", "2026-10-07T00:00:05+00:00", "b-2 secret"),
            _make_event(7, "sess-a", "2026-10-07T00:00:06+00:00", "a-3"),
            _make_event(8, "sess-a", "2026-10-07T00:00:07+00:00", "a-4"),
            _make_event(9, "sess-b", "2026-10-07T00:00:08+00:00", "b-3 secret"),
            _make_event(10, None, "2026-10-07T00:00:09+00:00", "null-0"),
            _make_event(11, None, "2026-10-07T00:00:10+00:00", "null-1"),
        ]
        return _build_nav(tmp_path, events)

    def test_window_middle_boundaries_interleaving_and_dedup(self, tmp_path: Path):
        _, nav = self._interleaved_nav(tmp_path)
        server = _make_server(nav, bound="sess-a")

        # Middle target a[2] (id=5), window=1 -> [a[1]=4, a[2]=5, a[3]=7] (skips interleaved b-2 id=6!).
        mid1 = _call_json(server, "ms.expand", {"event_ids": [5], "window": 1})["records"]
        assert [r["id"] for r in mid1] == [4, 5, 7]
        assert {r["session_id"] for r in mid1} == {"sess-a"}

        # Middle target a[2] (id=5), window=2 -> all 5 events of sess-a [2, 4, 5, 7, 8], zero sess-b!
        mid2 = _call_json(server, "ms.expand", {"event_ids": [5], "window": 2})["records"]
        assert [r["id"] for r in mid2] == [2, 4, 5, 7, 8]
        assert "secret" not in json.dumps(mid2)

        # Clipped at START boundary: a[0] (id=2), window=3 -> [2, 4, 5, 7] (NEVER pulls id=1 from sess-b!).
        start_clip = _call_json(server, "ms.expand", {"event_ids": [2], "window": 3})["records"]
        assert [r["id"] for r in start_clip] == [2, 4, 5, 7]
        assert {r["session_id"] for r in start_clip} == {"sess-a"}

        # Clipped at END boundary: a[4] (id=8), window=3 -> [4, 5, 7, 8] (NEVER pulls id=9 from sess-b!).
        end_clip = _call_json(server, "ms.expand", {"event_ids": [8], "window": 3})["records"]
        assert [r["id"] for r in end_clip] == [4, 5, 7, 8]
        assert {r["session_id"] for r in end_clip} == {"sess-a"}

        # Window larger than session length -> whole sess-a, clipped on both ends.
        huge = _call_json(server, "ms.expand", {"event_ids": [4], "window": 50})["records"]
        assert [r["id"] for r in huge] == [2, 4, 5, 7, 8]

        # Overlapping targets [4, 7] with window=1 -> deduplicated [2, 4, 5, 7, 8].
        overlap = _call_json(server, "ms.expand", {"event_ids": [4, 7], "window": 1})["records"]
        assert [r["id"] for r in overlap] == [2, 4, 5, 7, 8]

        # Disjoint targets in reverse caller order [8, 2] with window=1 -> [7, 8, 2, 4].
        disjoint = _call_json(server, "ms.expand", {"event_ids": [8, 2], "window": 1})["records"]
        assert [r["id"] for r in disjoint] == [7, 8, 2, 4]

        # Foreign target id=3 (sess-b) in session scope with window=2 -> empty, zero leakage!
        foreign = _call_json(server, "ms.expand", {"event_ids": [3], "window": 2})["records"]
        assert foreign == []

    def test_cross_session_scope_still_clips_each_window_to_its_own_session(self, monkeypatch, tmp_path: Path):
        _on(monkeypatch, FLAG, CROSS)
        _, nav = self._interleaved_nav(tmp_path)
        server = _make_server(nav, bound="sess-a")

        # Expand one event in sess-a (id=2) and one in sess-b (id=6) with window=1 under scope="all":
        # id=2 -> [2, 4] (sess-a only, clipped at start); id=6 -> [3, 6, 9] (sess-b only, skips a-1/a-2/a-3/a-4!).
        res = _call_json(
            server, "ms.expand", {"event_ids": [2, 6], "scope": "all", "window": 1}
        )["records"]
        assert [r["id"] for r in res] == [2, 4, 3, 6, 9]

        # Unattributed (session_id=None) event id=10 with window=2 returns ONLY [10] (no NULL cross-pull).
        null_res = _call_json(
            server, "ms.expand", {"event_ids": [10], "scope": "all", "window": 2}
        )["records"]
        assert [r["id"] for r in null_res] == [10]

    def test_window_fallback_via_db_path_on_legacy_get_records_stub(self, tmp_path: Path):
        db_path, _ = self._interleaved_nav(tmp_path)
        legacy_with_db = SimpleNamespace(
            db_path=db_path,
            search_records=lambda text, **f: navigation.search_records(text, db_path=db_path, **f),
            get_records=lambda ids: navigation.get_records(ids, db_path=db_path),
        )
        server = _make_server(legacy_with_db, bound="sess-a")
        res = _call_json(server, "ms.expand", {"event_ids": [5], "window": 1})["records"]
        assert [r["id"] for r in res] == [4, 5, 7]


# =============================================================================
# 8. REPL surface parity & fail-closed validation
# =============================================================================


class TestReplControlsAndValidation:
    def test_repl_ms_search_and_ms_expand_support_all_controls(self, monkeypatch, tmp_path: Path):
        _on(monkeypatch, FLAG, CROSS)
        events = [
            _make_event(1, "sess-a", "2026-10-07T00:00:01+00:00", "alpha step zero"),
            _make_event(2, "sess-a", "2026-10-07T00:00:02+00:00", "alpha needle target " + "X" * 40),
            _make_event(3, "sess-a", "2026-10-07T00:00:03+00:00", "alpha step two"),
            _make_event(4, "sess-b", "2026-10-07T00:00:04+00:00", "beta needle other"),
        ]
        _, nav = _build_nav(tmp_path, events)
        monkeypatch.setattr(scoped, "default_navigation", lambda: nav)

        reg = ToolRegistry()
        reg._permissions["worker_general"] = ToolPermissions(allowed_categories=[ToolCategory.DATA])
        env = REPLEnvironment(
            context="ctx", config=REPLConfig(timeout_seconds=20), task_id="sess-a", tool_registry=reg
        )
        try:
            # count_only returns pure int
            cnt = env._ms_search("needle", count_only=True)
            assert type(cnt) is int and cnt == 1

            # group_by_session + snippet_max_chars + exclude_seen_sessions across scope="all"
            g1 = env._ms_search(
                "needle",
                "all",
                group_by_session=True,
                limit=1,
                exclude_seen_sessions=True,
                snippet_max_chars=18,
            )
            assert len(g1["groups"]) == 1
            first_sid = g1["groups"][0]["session_id"]
            assert len(g1["groups"][0]["records"][0]["summary"]) <= 18
            g2 = env._ms_search("needle", "all", group_by_session=True, exclude_seen_sessions=True)
            assert len(g2["groups"]) == 1 and g2["groups"][0]["session_id"] != first_sid
            repl_trace_tools.reset_seen_sessions(env)
            assert repl_trace_tools.get_seen_sessions(env) == frozenset()

            # ms_expand with window=1 returns [1, 2, 3] clipped to sess-a
            exp = env._ms_expand([2], window=1)["records"]
            assert [r["id"] for r in exp] == [1, 2, 3]

            # REPL execute() global bindings work end-to-end with controls
            exec_res = env.execute(
                "c = ms_search('needle', count_only=True)\n"
                "e = ms_expand([2], window=1)\n"
                "print(type(c).__name__, c, [r['id'] for r in e['records']])"
            )
            assert exec_res.error is None, exec_res.error
            assert "int 1 [1, 2, 3]" in exec_res.output

            # Registry TOOL route supports new parameters too
            raw_cnt = env._invoke_tool("ms_search", text="needle", count_only=True)
            assert raw_cnt == "1"
            raw_exp = json.loads(env._invoke_tool("ms_expand", event_ids=[2], window=1))
            assert [r["id"] for r in raw_exp["records"]] == [1, 2, 3]
        finally:
            env.close_child_lane()

    @pytest.mark.parametrize(
        "kwargs,expected_msg",
        [
            ({"limit": 0}, "limit"),
            ({"limit": -2}, "limit"),
            ({"limit": True}, "limit"),
            ({"offset": -1}, "offset"),
            ({"offset": True}, "offset"),
            ({"snippet_max_chars": 0}, "snippet_max_chars"),
            ({"snippet_max_chars": False}, "snippet_max_chars"),
            ({"count_only": "yes"}, "count_only"),
            ({"group_by_session": 1}, "group_by_session"),
            ({"exclude_seen_sessions": 1}, "exclude_seen_sessions"),
            ({"from_ts": 123}, "from_ts"),
            ({"to_ts": 456}, "to_ts"),
        ],
    )
    def test_scoped_search_rejects_invalid_control_args_fail_closed(self, tmp_path: Path, kwargs, expected_msg):
        _, nav = _build_nav(tmp_path, [_make_event(1, "sess-a", "2026-10-07T00:00:01+00:00", "hello")])
        out = scoped.search("hello", "sess-a", navigation=nav, **kwargs)
        assert isinstance(out, dict) and out["records"] == [] and expected_msg in out["error"]

    @pytest.mark.parametrize("bad_window", [-1, True, "2"])
    def test_scoped_expand_rejects_invalid_window_fail_closed(self, tmp_path: Path, bad_window):
        _, nav = _build_nav(tmp_path, [_make_event(1, "sess-a", "2026-10-07T00:00:01+00:00", "hello")])
        out = scoped.expand([1], "sess-a", navigation=nav, window=bad_window)
        assert isinstance(out, dict) and out["records"] == [] and "window" in out["error"]
