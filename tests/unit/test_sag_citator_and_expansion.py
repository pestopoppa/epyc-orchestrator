"""Unit tests for UTM-SAG-CITATOR-AND-EXPANSION-1.

Verifies:
1. Default-False feature flag ``sag_citation_and_fts_expand`` in ``src/features.py``.
2. SAG-Wiki zero-LLM SHA-256 + byte-range + word-LCS (``CHANGED_THRESHOLD = 0.6``)
   anchor relocator: intact fast-path, byte-range check, exact moved relocation,
   changed (``>= 0.6``) vs missing (``< 0.6``) boundary, multibyte/CRLF safety, and
   fail-closed read-root enforcement.
3. SAG2 1-hop rare-term interleaved FTS5 expansion in ``ms.search``: multi-hop
   recall gain on trace fixtures, round-robin interleaving, rare-term IDF ranking,
   and strict session isolation with zero ``step_events.py`` storage duplication.
4. Byte-identical output and zero latency/query overhead when flag is ``False``.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest
from fastmcp import Client, FastMCP

from src.features import (
    _FEATURE_REGISTRY,
    Features,
    get_features,
    reset_features,
)
from src.trace import navigation, sag_citator
from src.trace.mcp_tools import (
    register_trace_navigation_tools,
    sag_citation_and_fts_expand_enabled,
)
from src.trace.sag_citator import (
    CHANGED_THRESHOLD,
    CitationAnchor,
    extract_expansion_terms,
    interleave_candidates,
    make_anchor,
    relocate_anchor,
    verify_anchor_bytes,
    verify_anchor_file,
    word_lcs_similarity,
)
from src.trace.store import Event, ensure_schema, upsert_events

FLAG_ENV = "ORCHESTRATOR_SAG_CITATION_AND_FTS_EXPAND"
FEATURE_FLAG_ENV = "ORCHESTRATOR_FEATURE_SAG_CITATION_AND_FTS_EXPAND"


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    monkeypatch.delenv(FLAG_ENV, raising=False)
    monkeypatch.delenv(FEATURE_FLAG_ENV, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_TRACE_NAVIGATION_TOOLS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_TRACE_NAVIGATION_CROSS_SESSION", raising=False)
    reset_features()
    yield
    reset_features()


def _enable_sag(monkeypatch) -> None:
    monkeypatch.setenv(FLAG_ENV, "1")
    reset_features()


def _run(coro):
    return asyncio.run(coro)


def _call_raw(server: FastMCP, tool: str, args: dict) -> str:
    async def _go() -> str:
        async with Client(server) as client:
            res = await client.call_tool(tool, args)
            return res.content[0].text

    return _run(_go())


def _call_json(server: FastMCP, tool: str, args: dict) -> dict:
    return json.loads(_call_raw(server, tool, args))


# =============================================================================
# 1. Feature Flag Defaults
# =============================================================================


class TestSagFeatureFlag:
    def test_flag_defaults_false_in_test_and_prod(self):
        spec = next(s for s in _FEATURE_REGISTRY if s.name == "sag_citation_and_fts_expand")
        assert spec.default_test is False
        assert spec.default_prod is False
        assert spec.env_var == "SAG_CITATION_AND_FTS_EXPAND"
        assert Features().sag_citation_and_fts_expand is False
        assert get_features(production=False).sag_citation_and_fts_expand is False
        assert get_features(production=True).sag_citation_and_fts_expand is False
        assert sag_citation_and_fts_expand_enabled() is False

    @pytest.mark.parametrize("env_key", [FLAG_ENV, FEATURE_FLAG_ENV])
    def test_flag_enables_via_env(self, monkeypatch, env_key):
        monkeypatch.setenv(env_key, "1")
        reset_features()
        assert get_features(production=False).sag_citation_and_fts_expand is True
        assert get_features(production=True).sag_citation_and_fts_expand is True
        assert sag_citation_and_fts_expand_enabled() is True


# =============================================================================
# 2. SAG-Wiki Zero-LLM SHA-256 + Byte-Range + Word-LCS Anchor Relocator
# =============================================================================


class TestSagWikiAnchorRelocator:
    def test_changed_threshold_constant_matches_sag_wiki(self):
        assert CHANGED_THRESHOLD == pytest.approx(0.6)

    def test_exact_sha256_fast_path_skips_lcs_and_verifies_byte_range(self, monkeypatch):
        body = b"header line\nfn check_permission(user: &User) -> bool {\n    user.is_admin()\n}\nfooter\n"
        passage = b"fn check_permission(user: &User) -> bool {\n    user.is_admin()\n}"
        start = body.index(passage)
        end = start + len(passage)
        anchor = make_anchor("/repo/guard.rs", body, start, end)

        # Ensure LCS is NEVER executed on SHA-256 fast-path.
        def _boom(*_args, **_kwargs):
            raise AssertionError("word_lcs_similarity must not run on SHA-256 fast-path")

        monkeypatch.setattr(sag_citator, "word_lcs_similarity", _boom)

        res = verify_anchor_bytes(anchor, body)
        assert res.state == "intact"
        assert res.fast_path is True
        assert res.relocated is True
        assert res.stale is False
        assert res.similarity == 1.0
        assert res.change_ratio == 0.0
        assert (res.start_byte, res.end_byte) == (start, end)
        assert (res.start_line, res.end_line) == (2, 4)
        assert body[res.start_byte : res.end_byte] == passage

    def test_byte_range_mismatch_with_matching_sha256_triggers_relocation(self):
        body = b"header line\nalpha beta gamma delta\nfooter\n"
        passage = b"alpha beta gamma delta"
        real_start = body.index(passage)
        # Deliberately corrupted byte range (points at "header line") despite valid file hash.
        bad_anchor = CitationAnchor(
            path="/repo/doc.txt",
            sha256=sag_citator.sha256_bytes(body),
            start_byte=0,
            end_byte=11,
            text=passage.decode("utf-8"),
        )
        res = verify_anchor_bytes(bad_anchor, body)
        assert res.fast_path is False
        assert res.state == "moved"
        assert res.relocated is True
        assert res.stale is False
        assert body[res.start_byte : res.end_byte] == passage
        assert res.start_byte == real_start

    def test_exact_moved_relocation_prefers_nearest_hit_handles_crlf_and_multibyte(self):
        passage = "fn check_permission(user: &User) -> bool {\n    user.roles.contains(&Role::Admin)\n}"
        moved = "// twenty new lines\n" + "x\n" * 20 + f"\n{passage}\n"
        orig = CitationAnchor("/f.rs", "oldhash", 0, len(passage), passage)
        r = relocate_anchor(orig, moved)
        assert r.state == "moved"
        assert r.relocated is True
        assert r.stale is False
        assert r.similarity == 1.0
        assert moved.encode("utf-8")[r.start_byte : r.end_byte].decode("utf-8") == passage

        # Duplicate occurrences: picks hit nearest original start_byte & ignores trailing spaces / CRLF.
        dup = "same boilerplate line\nsecond"
        current = f"{dup}\n\nfiller\n\n{dup}   \n"
        second_pos = current.rfind("same")
        near_second = CitationAnchor("/f.txt", "old", second_pos - 3, second_pos - 3 + len(dup), dup)
        r2 = relocate_anchor(near_second, current)
        assert r2.state == "moved"
        assert r2.start_byte == second_pos
        assert current.encode("utf-8")[r2.start_byte : r2.end_byte].decode("utf-8") == dup

        crlf = current.replace("\n", "\r\n")
        r3 = relocate_anchor(CitationAnchor("/f.txt", "old", 0, len(dup), dup), crlf)
        assert r3.state == "moved"
        assert r3.start_byte == 0

        # Multibyte UTF-8 (CJK): byte offsets must slice exact UTF-8 boundaries.
        cjk_passage = "发布流程需要审批"
        cjk_doc = "新增说明\n发布流程需要审批\n后续步骤\n"
        r_cjk = relocate_anchor(CitationAnchor("/cn.md", "old", 0, len(cjk_passage.encode("utf-8")), cjk_passage), cjk_doc)
        assert r_cjk.state == "moved"
        assert cjk_doc.encode("utf-8")[r_cjk.start_byte : r_cjk.end_byte].decode("utf-8") == cjk_passage

    def test_word_lcs_threshold_boundary_ge_06_changed_vs_lt_06_missing(self):
        # 10 distinct words:
        # - 6/10 preserved => exact word-LCS similarity = 2*6 / (10+10) = 0.60 (>= CHANGED_THRESHOLD -> "changed")
        # - 5/10 preserved => exact word-LCS similarity = 2*5 / (10+10) = 0.50 (<  CHANGED_THRESHOLD -> "missing")
        original = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
        at_threshold = "alpha bravo charlie delta echo foxtrot xray yankee zulu victor"
        below_threshold = "alpha bravo charlie delta echo xray yankee zulu victor tango"

        assert word_lcs_similarity(original, at_threshold) == pytest.approx(0.6)
        assert word_lcs_similarity(original, below_threshold) == pytest.approx(0.5)

        anchor = CitationAnchor("/spec.md", "old", 0, len(original), original)

        r_ge = relocate_anchor(anchor, f"intro line\n{at_threshold}\noutro line\n")
        assert r_ge.state == "changed"
        assert r_ge.relocated is True
        assert r_ge.stale is True
        assert r_ge.similarity == pytest.approx(0.6)
        assert r_ge.change_ratio == pytest.approx(0.4)
        assert f"intro line\n{at_threshold}\noutro line\n".encode("utf-8")[r_ge.start_byte : r_ge.end_byte].decode("utf-8") == at_threshold

        r_lt = relocate_anchor(anchor, f"intro line\n{below_threshold}\noutro line\n")
        assert r_lt.state == "missing"
        assert r_lt.relocated is False
        assert r_lt.stale is True
        assert r_lt.start_byte == 0 and r_lt.end_byte == 0
        assert r_lt.similarity is None or r_lt.similarity < CHANGED_THRESHOLD

    def test_multiline_every_line_edited_relocates_via_token_overlap_fallback(self):
        passage = (
            "Release requires owner approval before deployment.\n"
            "The owner signs the manifest file.\n"
            "Deployment happens after the owner confirms."
        )
        edited = (
            "intro\n"
            "Release requires security approval before deployment.\n"
            "The lead signs the manifest file.\n"
            "Deployment happens after the lead confirms.\n"
            "outro\n"
        )
        anchor = CitationAnchor("/policy.md", "old", 0, len(passage), passage)
        r = relocate_anchor(anchor, edited)
        assert r.state == "changed"
        assert r.relocated is True
        assert r.stale is True
        assert r.similarity is not None and r.similarity >= 0.7
        sliced = edited.encode("utf-8")[r.start_byte : r.end_byte].decode("utf-8")
        assert sliced.startswith("Release requires security")

    def test_verify_anchor_file_respects_allowed_roots_and_missing_file(self, tmp_path):
        allowed = tmp_path / "allowed"
        outside = tmp_path / "outside"
        allowed.mkdir()
        outside.mkdir()
        src_file = allowed / "doc.md"
        secret_file = outside / "secret.md"
        src_file.write_text("alpha beta gamma\n", encoding="utf-8")
        secret_file.write_text("alpha beta gamma\n", encoding="utf-8")

        secret_anchor = make_anchor(secret_file, secret_file.read_bytes(), 0, 16)
        blocked = verify_anchor_file(secret_anchor, allowed_roots=[allowed])
        assert blocked.state == "unverified"
        assert blocked.stale is True
        assert "outside allowed read roots" in (blocked.reason or "")

        missing_anchor = CitationAnchor(str(allowed / "gone.md"), "abc", 0, 5, "alpha")
        gone = verify_anchor_file(missing_anchor, allowed_roots=[allowed])
        assert gone.state == "missing"
        assert gone.stale is True


# =============================================================================
# 3. SAG2 1-Hop Rare-Term Interleaved FTS5 Expansion & Trace Fixtures
# =============================================================================


def _make_event(session: str, line: int, summary: str, detail: dict) -> Event:
    return Event(
        ts_utc=f"2026-11-30T10:00:{line:02d}+00:00",
        source="synthetic",
        source_path="trace-fixture.jsonl",
        source_line=line,
        session_id=session,
        category="observe",
        summary=summary,
        detail_json=json.dumps(detail),
    )


def _build_multihop_trace_fixture(tmp_path):
    """Build a realistic multi-hop trace DB (zero duplicate step_events tables).

    Query: ``"latency spike"``
    - Hop-0 seed (line 1, sess-a): mentions "latency spike" + rare bridge entities
      ``ZirconGate`` and ``CobaltRelay`` plus common noise word ``worker``.
    - Hop-1 target A (line 2, sess-a): ONLY mentions ``ZirconGate`` -> root cause
      "dma_ring descriptor exhaustion" (NO "latency" or "spike"!).
    - Hop-1 target B (line 3, sess-a): ONLY mentions ``CobaltRelay`` -> fix
      "raised slot_budget to 64" (NO "latency" or "spike"!).
    - Distractors (lines 4..15, sess-a): flood common word ``worker`` so a naive
      unweighted expansion would bury rare bridge targets.
    - Foreign session trap (line 16, sess-b): mentions ``ZirconGate`` with a
      secret payload — MUST NEVER leak into sess-a's hop-1 results!
    """
    db_path = tmp_path / "multihop-trace.sqlite"
    conn = ensure_schema(db_path)
    events = [
        _make_event(
            "sess-a",
            1,
            "Observed latency spike after ZirconGate routed request via CobaltRelay on worker",
            {"note": "latency spike correlated with ZirconGate and CobaltRelay worker dispatch"},
        ),
        _make_event(
            "sess-a",
            2,
            "ZirconGate root cause diagnosed: dma_ring descriptor exhaustion",
            {"diagnosis": "ZirconGate dropped frames when dma_ring filled"},
        ),
        _make_event(
            "sess-a",
            3,
            "CobaltRelay remediation verified: raised slot_budget to 64",
            {"action": "CobaltRelay config updated to prevent stall"},
        ),
    ]
    for i in range(4, 16):
        events.append(
            _make_event(
                "sess-a",
                i,
                f"Routine worker heartbeat cycle {i} nominal",
                {"status": f"worker pool healthy tick {i}"},
            )
        )
    events.append(
        _make_event(
            "sess-b",
            16,
            "ZirconGate secret foreign session entry",
            {"secret": "CONFIDENTIAL_OTHER_SESSION"},
        )
    )
    try:
        upsert_events(conn, events)
    finally:
        conn.close()
    nav = SimpleNamespace(
        db_path=db_path,
        search_records=lambda text, **filters: navigation.search_records(text, db_path=db_path, **filters),
        get_records=lambda ids: navigation.get_records(ids, db_path=db_path),
    )
    return db_path, nav


class TestSag2OneHopInterleavedExpansion:
    def test_interleave_candidates_round_robin_and_deduplicates(self):
        out = interleave_candidates(
            [
                [{"id": 1}, {"id": 3}, {"id": 4}],
                [{"id": 2}, {"id": 3}, {"id": 5}],
            ],
            limit=5,
        )
        assert [r["id"] for r in out] == [1, 2, 3, 4, 5]

    def test_extract_expansion_terms_prefers_rare_in_sentence_terms(self):
        seeds = [
            {
                "id": 1,
                "summary": "Latency spike traced to ZirconGate module. Routine worker pool nominal.",
                "detail_json": "{}",
            }
        ]
        # ZirconGate is rare (df=2) and shares sentence with query "latency spike";
        # worker is frequent (df=40) and in a different sentence.
        dfs = {
            "latency": 5,
            "spike": 5,
            "traced": 25,
            "zircongate": 2,
            "module": 15,
            "worker": 40,
            "routine": 30,
            "pool": 25,
            "nominal": 25,
        }
        terms = extract_expansion_terms(
            "latency spike",
            seeds,
            df_lookup=lambda vocab: {t: dfs.get(t, 1) for t in vocab},
            total_docs=100,
            limit=5,
        )
        names = [t.term for t in terms]
        assert "latency" not in names and "spike" not in names
        assert names[0] == "zircongate"
        assert names.index("zircongate") < names.index("worker") if "worker" in names else True

    def test_mcp_ms_search_1hop_recall_gain_and_session_isolation(self, monkeypatch, tmp_path):
        db_path, nav = _build_multihop_trace_fixture(tmp_path)
        server = FastMCP("sag-multihop")
        register_trace_navigation_tools(server, navigation=nav, bound_session_id="sess-a")

        # Baseline (flag OFF): FTS5 only recalls hop-0 seed (1/3 of answer chain).
        off_raw = _call_raw(server, "ms.search", {"text": "latency spike"})
        off_data = json.loads(off_raw)
        off_ids = {r["source_line"] for r in off_data["records"]}
        assert off_ids == {1}
        assert "expansion" not in off_data

        # Flag ON: SAG2 1-hop rare-term interleaved FTS5 recalls BOTH hop-1 bridge events (3/3)!
        _enable_sag(monkeypatch)
        on_data = _call_json(server, "ms.search", {"text": "latency spike"})
        on_lines = [r["source_line"] for r in on_data["records"]]

        assert 1 in on_lines  # Hop-0 protected seed retained at top
        assert on_lines[0] == 1
        assert 2 in on_lines  # Hop-1 ZirconGate target recalled!
        assert 3 in on_lines  # Hop-1 CobaltRelay target recalled via interleaved expansion!
        # Foreign session MUST NOT leak during hop-1 expansion!
        assert 16 not in on_lines
        assert all(r["session_id"] == "sess-a" for r in on_data["records"])
        assert "CONFIDENTIAL_OTHER_SESSION" not in json.dumps(on_data)

        hop1_rows = [r for r in on_data["records"] if r.get("_rank_source") == "fts_sag2_hop1"]
        assert {r["source_line"] for r in hop1_rows} >= {2, 3}
        assert on_data["expansion"]["enabled"] is True
        assert on_data["expansion"]["hop0_count"] == 1
        assert on_data["expansion"]["hop1_count"] >= 2

        # Recall metric check: 1/3 (33.3%) -> 3/3 (100.0%).
        gold = {1, 2, 3}
        recall_off = len(gold & off_ids) / len(gold)
        recall_on = len(gold & set(on_lines)) / len(gold)
        assert recall_off == pytest.approx(1 / 3)
        assert recall_on == pytest.approx(1.0)

        # Verify zero duplicate tables were added to the trace DB.
        conn = sqlite3.connect(str(db_path))
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            conn.close()
        assert "step_events" not in tables and "sag_anchors" not in tables

    def test_mcp_ms_search_works_without_db_path_attr_on_navigation(self, monkeypatch, tmp_path):
        """Even a minimal SimpleNamespace(search_records, get_records) gets 1-hop recall."""
        db_path, _ = _build_multihop_trace_fixture(tmp_path)
        minimal_nav = SimpleNamespace(
            search_records=lambda text, **filters: navigation.search_records(text, db_path=db_path, **filters),
            get_records=lambda ids: navigation.get_records(ids, db_path=db_path),
        )
        _enable_sag(monkeypatch)
        server = FastMCP("sag-minimal-nav")
        register_trace_navigation_tools(server, navigation=minimal_nav, bound_session_id="sess-a")
        out = _call_json(server, "ms.search", {"text": "latency spike"})
        lines = {r["source_line"] for r in out["records"]}
        assert {1, 2, 3} <= lines
        assert 16 not in lines


# =============================================================================
# 4. End-to-End ms.expand Citation Verification & Zero-Overhead Flag-Off Parity
# =============================================================================


class TestMcpExpandCitationsAndZeroOverheadFlagOff:
    def _build_anchored_fixture(self, tmp_path):
        src = tmp_path / "source_doc.md"
        passage_intact = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
        passage_move = "kilo lima mike november oscar papa quebec romeo sierra tango"
        passage_edit = "one two three four five six seven eight nine ten"
        passage_gone = "mercury venus earth mars jupiter saturn uranus neptune pluto ceres"
        initial_text = (
            f"# Doc\n{passage_intact}\n\n{passage_move}\n\n{passage_edit}\n\n{passage_gone}\n"
        )
        initial_bytes = initial_text.encode("utf-8")
        src.write_bytes(initial_bytes)

        def _anchor_dict(snippet: str) -> dict:
            b = snippet.encode("utf-8")
            s = initial_bytes.index(b)
            a = make_anchor(src, initial_bytes, s, s + len(b))
            return {
                "path": a.path,
                "sha256": a.sha256,
                "start_byte": a.start_byte,
                "end_byte": a.end_byte,
                "start_line": a.start_line,
                "end_line": a.end_line,
                "text": a.text,
            }

        db_path = tmp_path / "anchored.sqlite"
        conn = ensure_schema(db_path)
        try:
            upsert_events(
                conn,
                [
                    _make_event("sess-a", 1, "anchor intact", {"citation_anchor": _anchor_dict(passage_intact)}),
                    _make_event("sess-a", 2, "anchor moved", {"citation_anchor": _anchor_dict(passage_move)}),
                    _make_event("sess-a", 3, "anchor changed", {"citation_anchor": _anchor_dict(passage_edit)}),
                    _make_event("sess-a", 4, "anchor missing", {"citation_anchor": _anchor_dict(passage_gone)}),
                    _make_event("sess-a", 5, "plain unanchored row", {"body": "no anchor here"}),
                ],
            )
        finally:
            conn.close()

        nav = SimpleNamespace(
            search_records=lambda text, **filters: navigation.search_records(text, db_path=db_path, **filters),
            get_records=lambda ids: navigation.get_records(ids, db_path=db_path),
        )
        return src, initial_bytes, nav, (passage_intact, passage_move, passage_edit, passage_gone)

    def test_ms_expand_verifies_intact_moved_changed_missing_behind_flag(self, monkeypatch, tmp_path):
        src, initial_bytes, nav, (p_intact, p_move, p_edit, p_gone) = self._build_anchored_fixture(tmp_path)
        server = FastMCP("sag-expand")
        register_trace_navigation_tools(
            server,
            navigation=nav,
            bound_session_id="sess-a",
            citation_allowed_roots=[tmp_path],
        )

        # 1. Flag OFF: byte-identical to plain scoped.expand, NO citation_verification field.
        raw_off = _call_raw(server, "ms.expand", {"event_ids": [1, 2, 3, 4, 5]})
        expected_off = json.dumps(
            {"records": nav.get_records([1, 2, 3, 4, 5]), "scope": "session"},
            ensure_ascii=False,
            sort_keys=True,
        )
        assert raw_off == expected_off
        assert "citation_verification" not in raw_off

        # 2. Flag ON while file unchanged: SHA-256 fast-path -> all 4 anchored rows "intact".
        _enable_sag(monkeypatch)
        res_intact = _call_json(server, "ms.expand", {"event_ids": [1, 5]})
        r1, r5 = res_intact["records"]
        assert r1["citation_verification"]["state"] == "intact"
        assert r1["citation_verification"]["fast_path"] is True
        assert r1["citation_verification"]["stale"] is False
        assert "citation_verification" not in r5  # Unanchored record untouched

        # 3. Mutate file: prepend lines (moves p_move), light edit p_edit (7/10 = 0.7 >= 0.6 -> changed),
        #    and completely replace p_gone (< 0.6 -> missing).
        edited_p_edit = "one two three four five six seven eleven twelve thirteen"
        mutated_text = (
            "# Doc\n// inserted preamble line 1\n// inserted preamble line 2\n"
            f"{p_intact}\n\n{p_move}\n\n{edited_p_edit}\n\n"
            "completely unrelated replacement paragraph about astronomy\n"
        )
        src.write_text(mutated_text, encoding="utf-8")

        res_mut = _call_json(server, "ms.expand", {"event_ids": [2, 3, 4]})
        v_move, v_change, v_miss = [r["citation_verification"] for r in res_mut["records"]]

        assert v_move["state"] == "moved"
        assert v_move["relocated"] is True and v_move["stale"] is False
        assert mutated_text.encode("utf-8")[v_move["start_byte"] : v_move["end_byte"]].decode("utf-8") == p_move

        assert v_change["state"] == "changed"
        assert v_change["relocated"] is True and v_change["stale"] is True
        assert v_change["similarity"] == pytest.approx(0.7)
        assert mutated_text.encode("utf-8")[v_change["start_byte"] : v_change["end_byte"]].decode("utf-8") == edited_p_edit

        assert v_miss["state"] == "missing"
        assert v_miss["relocated"] is False and v_miss["stale"] is True
        assert (v_miss["start_byte"], v_miss["end_byte"]) == (0, 0)

    def test_flag_off_has_zero_extra_queries_zero_file_reads_and_byte_identical_output(self, monkeypatch, tmp_path):
        db_path, nav = _build_multihop_trace_fixture(tmp_path)
        calls = {"search": 0, "expand": 0}

        def _counting_search(text, **filters):
            calls["search"] += 1
            return nav.search_records(text, **filters)

        def _counting_expand(ids):
            calls["expand"] += 1
            return nav.get_records(ids)

        counting_nav = SimpleNamespace(search_records=_counting_search, get_records=_counting_expand)

        # Ensure sag_citator functions are NEVER invoked while flag is off.
        monkeypatch.setattr(
            sag_citator,
            "sag2_one_hop_expand",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("expansion ran while flag off")),
        )
        monkeypatch.setattr(
            sag_citator,
            "verify_anchor_file",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("citator ran while flag off")),
        )

        server = FastMCP("zero-overhead-off")
        register_trace_navigation_tools(server, navigation=counting_nav, bound_session_id="sess-a")

        # Byte-identical ms.search output & exactly 1 FTS query (zero hop-1 probes).
        raw_search = _call_raw(server, "ms.search", {"text": "latency spike"})
        expected_search = json.dumps(
            {
                "records": [
                    r
                    for r in nav.search_records("latency spike", session_id="sess-a")
                    if r.get("session_id") == "sess-a"
                ],
                "scope": "session",
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        assert raw_search == expected_search
        assert calls["search"] == 1

        # Byte-identical ms.expand output & exactly 1 DB fetch (zero anchor I/O).
        raw_expand = _call_raw(server, "ms.expand", {"event_ids": [1, 2]})
        expected_expand = json.dumps(
            {
                "records": [r for r in nav.get_records([1, 2]) if r.get("session_id") == "sess-a"],
                "scope": "session",
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        assert raw_expand == expected_expand
        assert calls["expand"] == 1

        # Measure flag-check micro-overhead when off (must stay sub-5 us).
        # Warm singleton cache first.
        assert sag_citation_and_fts_expand_enabled() is False
        n = 5000
        t0 = time.perf_counter_ns()
        for _ in range(n):
            assert sag_citation_and_fts_expand_enabled() is False
        mean_check_us = (time.perf_counter_ns() - t0) / 1000.0 / n
        print(f"\n[UTM-SAG flag-off guard check overhead] mean={mean_check_us:.3f} us")
        assert mean_check_us < 5.0
