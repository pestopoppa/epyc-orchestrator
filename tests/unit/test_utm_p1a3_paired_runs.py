"""UTM-P1a.3: trace-DB non-destructive merge/attach, corpus/live bridge, and turn alignment.

Zero inference -- all model calls use deterministic stubs. Exercises:
  (a) Separate stores: read-only SQLite ATTACH multi-DB ``paired_runs(db_paths=...)``,
      ``merge_trace_dbs(...)``, ``run_shadow(..., preserve_trace_db=True)``,
      ``run_shadow(..., attach_trace_db=...)``, and legacy TM-8 fresh-run default.
  (b) Shared corpus/live pairing key bridge: deterministic ``task_fingerprint`` +
      ``corpus_item_id`` bridging live TaskIR UUID rows with ``rr50-NNN`` replay rows
      while keeping exact ``task_key`` matching invariant when ``bridge=False``.
  (c) Turn alignment: looped replay mode (``turn_ordinal = 0..n``) aligning 1:1 with
      ``ProactiveDelegator`` iterations, plus opt-in ``align_null_turns=True`` for
      one-shot ``NULL``-ordinal replay rows alongside default one-shot invariance.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import Mock, patch

from src.proactive_delegation.delegator import ProactiveDelegator
from src.proactive_delegation.review_service import ArchitectReviewService
from src.task_ir import canonicalize_task_ir
from src.trace import (
    Event,
    EventSource,
    cli as trace_cli,
    ensure_schema,
    load_corpus_bridge,
    merge_trace_dbs,
    paired_runs,
    query,
    task_fingerprint,
    upsert_events,
)
from src.trace.store import _SCHEMA as _store_schema
from src.trace.store import EVENT_PAIRING_COLUMNS

_REPO = Path(__file__).resolve().parents[2]
_REPLAY_PATH = _REPO / "scripts" / "review" / "review_replay_50.py"
_CORPUS_PATH = _REPO / "data" / "trace" / "review_replay_50.json"

APPROVE = '{"d":"approve","s":0.9,"f":"ok"}'
REQUEST_CHANGES = '{"d":"request_changes","s":0.3,"f":"tighten"}'
RD6_APPROVE = (
    '{"decision":"approve","confidence":0.85,"blocking":{"tripwire":false},'
    '"advisory":{"score":0.9,"feedback":"ok"}}'
)
RD6_CHANGES = (
    '{"decision":"request_changes","confidence":0.7,"blocking":{"tripwire":false},'
    '"advisory":{"score":0.4,"feedback":"add details"}}'
)


def _load_replay_module():
    spec = importlib.util.spec_from_file_location("review_replay_50_utm_p1a3", _REPLAY_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class StubPrimitives:
    def __init__(self, responses: list[str] | None = None, default: str = APPROVE):
        self.responses = list(responses or [])
        self.default = default
        self.usage_log: list[dict] = []
        self.calls: list[str] = []

    def llm_call(self, prompt, role=None, n_tokens=None, **kwargs):
        self.calls.append(prompt)
        return self.responses.pop(0) if self.responses else self.default


QUESTIONS = [
    {
        "task_id": "rr50-001",
        "objective": "Which planet is closest to the sun?",
        "outputs": [{"type": "answer", "ref": "out-001", "summary": "Mercury."}],
        "acceptance_checks": [{"id": "A1", "statement": "Names Mercury."}],
        "executor_model_id": "frontdoor-35b-iq2",
    },
    {
        "task_id": "rr50-002",
        "objective": "What is the boiling point of water at sea level?",
        "outputs": [{"type": "answer", "ref": "out-002", "summary": "100 C."}],
        "acceptance_checks": [{"id": "A1", "statement": "States 100 C."}],
        "executor_model_id": "frontdoor-35b-iq2",
    },
]


def _make_v1_store(path: Path) -> None:
    v2_lines = (
        "  harness TEXT,\n",
        "  seed INTEGER,\n",
        "  turn_ordinal INTEGER,\n",
        "  task_key TEXT,\n",
        "  schema_version INTEGER,\n",
    )
    ddl = _store_schema
    for line in v2_lines:
        ddl = ddl.replace(line, "")
    conn = sqlite3.connect(str(path))
    conn.executescript(ddl)
    conn.execute(
        "INSERT INTO event (ts_utc, source, source_path, source_line, summary) "
        "VALUES ('2026-01-01T00:00:00+00:00', 'agent_audit', '/legacy/audit.log', 1, 'v1 legacy')"
    )
    conn.commit()
    conn.close()


# ── Clause (a): Separate stores, read-only ATTACH & non-destructive replay ─────


def test_paired_runs_multi_db_attach_reads_separate_stores_without_mutation(tmp_path: Path) -> None:
    live_db = tmp_path / "events.sqlite"
    replay_db = tmp_path / "review_replay_rd12.sqlite"

    live = ArchitectReviewService(StubPrimitives(), trace_db_path=str(live_db), harness="orchestrator")
    live.review(
        spec={"task_id": "rr50-001", "objective": "Which planet is closest to the sun?"},
        subtask={"id": "S1", "action": "answer"},
        output="Mercury",
    )

    mod = _load_replay_module()
    mod.run_shadow(
        QUESTIONS,
        StubPrimitives(default=RD6_APPROVE),
        trace_db=replay_db,
        artifacts_dir=None,
        report_out=tmp_path / "report.json",
    )

    live_before = live_db.read_bytes()
    replay_before = replay_db.read_bytes()

    # Single-DB calls only see one side.
    assert set(paired_runs("rr50-001", db_path=live_db)[None]) == {"orchestrator"}
    assert set(paired_runs("rr50-001", db_path=replay_db)[None]) == {"review_replay"}

    # Multi-DB read-only ATTACH joins both sides without modifying either file.
    pairs = paired_runs("rr50-001", db_paths=[live_db, replay_db])
    assert set(pairs) == {None}
    assert set(pairs[None]) == {"orchestrator", "review_replay"}
    assert live_db.read_bytes() == live_before
    assert replay_db.read_bytes() == replay_before


def test_multi_db_query_handles_batches_v1_stores_and_dedup(tmp_path: Path) -> None:
    v1_db = tmp_path / "v1.sqlite"
    _make_v1_store(v1_db)

    dbs: list[Path] = [v1_db]
    shared_ev = Event(
        ts_utc="2026-12-01T00:00:00+00:00",
        source=EventSource.REVIEW_PLANE,
        source_path="/shared/dup.log",
        source_line=42,
        summary="shared row",
        harness="orchestrator",
        task_key="task-batch",
    )
    # Create 10 DBs (> SQLite attach batch size 8) + duplicate row across two DBs.
    for i in range(10):
        db = tmp_path / f"shard_{i}.sqlite"
        conn = ensure_schema(db)
        ev = Event(
            ts_utc=f"2026-12-01T00:01:{i:02d}+00:00",
            source=EventSource.AUTOPILOT_LIVE,
            source_path=f"/shard/{i}",
            source_line=1,
            summary=f"shard {i}",
            harness=f"h{i % 2}",
            turn_ordinal=0,
            task_key="task-batch",
        )
        rows_to_insert = [ev] if i not in (0, 5) else [ev, shared_ev]
        upsert_events(conn, rows_to_insert)
        conn.close()
        dbs.append(db)

    all_rows = query(db_paths=dbs, limit=100)
    # 1 v1 row + 10 shard rows + 1 deduplicated shared row = 12
    assert len(all_rows) == 12
    v1_rows = [r for r in all_rows if r["summary"] == "v1 legacy"]
    assert len(v1_rows) == 1 and v1_rows[0]["schema_version"] is None

    pairs = paired_runs("task-batch", db_paths=dbs)
    assert set(pairs[0]) == {"h0", "h1"}
    # Deduplicated shared_ev (harness='orchestrator', turn_ordinal=None) appears once, not twice.
    shared_hits = [r for r in pairs[None]["orchestrator"] if r["summary"] == "shared row"]
    assert len(shared_hits) == 1


def test_merge_trace_dbs_preserves_v1_null_schema_and_deduplicates(tmp_path: Path) -> None:
    v1_db = tmp_path / "v1.sqlite"
    _make_v1_store(v1_db)

    replay_db = tmp_path / "replay.sqlite"
    conn = ensure_schema(replay_db)
    upsert_events(
        conn,
        [
            Event(
                ts_utc="2026-12-01T00:05:00+00:00",
                source=EventSource.REVIEW_PLANE,
                source_path="emit://review_plane/r1",
                source_line=0,
                summary="replay row",
                harness="review_replay",
                task_key="rr50-001",
            )
        ],
    )
    conn.close()

    target_db = tmp_path / "merged.sqlite"
    res1 = merge_trace_dbs([v1_db, replay_db, tmp_path / "missing.sqlite"], target_db)
    assert res1["inserted"] == 2
    assert res1["skipped_duplicates"] == 0
    assert len(res1["missing_sources"]) == 1

    # Re-merging is idempotent.
    res2 = merge_trace_dbs([v1_db, replay_db], target_db)
    assert res2["inserted"] == 0
    assert res2["skipped_duplicates"] == 2

    rows = query(db_path=target_db, limit=100)
    assert len(rows) == 2
    v1_row = next(r for r in rows if r["summary"] == "v1 legacy")
    assert v1_row["schema_version"] is None
    assert all(v1_row[col] is None for col, _ in EVENT_PAIRING_COLUMNS)


def test_run_shadow_preserve_and_attach_vs_default_unlink(tmp_path: Path) -> None:
    mod = _load_replay_module()

    # 1) Default TM-8 fresh-run rule: unlinks pre-existing DB.
    fresh_db = tmp_path / "fresh.sqlite"
    live_svc = ArchitectReviewService(StubPrimitives(), trace_db_path=str(fresh_db), harness="orchestrator")
    live_svc.review(spec={"task_id": "live-only", "objective": "old"}, subtask={"id": "S1"}, output="x")
    assert query(db_path=fresh_db, task_key="live-only")

    mod.run_shadow(
        QUESTIONS,
        StubPrimitives(default=RD6_APPROVE),
        trace_db=fresh_db,
        artifacts_dir=None,
        report_out=tmp_path / "fresh_report.json",
    )
    assert query(db_path=fresh_db, task_key="live-only") == []

    # 2) preserve_trace_db=True: preserves pre-existing rows & scopes TM-8 coverage.
    preserved_db = tmp_path / "preserved.sqlite"
    live_svc2 = ArchitectReviewService(StubPrimitives(), trace_db_path=str(preserved_db), harness="orchestrator")
    live_svc2.review(
        spec={"task_id": "rr50-001", "objective": "Which planet is closest to the sun?"},
        subtask={"id": "S1"},
        output="Mercury",
    )
    rep_preserve = mod.run_shadow(
        QUESTIONS,
        StubPrimitives(default=RD6_APPROVE),
        trace_db=preserved_db,
        artifacts_dir=None,
        report_out=tmp_path / "preserve_report.json",
        preserve_trace_db=True,
    )
    assert rep_preserve["preserve_trace_db"] is True
    assert rep_preserve["trace_coverage"]["coverage_pct"] == 100.0
    assert set(paired_runs("rr50-001", db_path=preserved_db)[None]) == {"orchestrator", "review_replay"}

    # 3) attach_trace_db=...: keeps replay DB TM-8 fresh AND merges into target live DB.
    target_live_db = tmp_path / "live_target.sqlite"
    live_svc3 = ArchitectReviewService(StubPrimitives(), trace_db_path=str(target_live_db), harness="orchestrator")
    live_svc3.review(
        spec={"task_id": "rr50-001", "objective": "Which planet is closest to the sun?"},
        subtask={"id": "S1"},
        output="Mercury",
    )
    isolated_replay_db = tmp_path / "isolated_replay.sqlite"
    rep_attach = mod.run_shadow(
        QUESTIONS,
        StubPrimitives(default=RD6_APPROVE),
        trace_db=isolated_replay_db,
        artifacts_dir=None,
        report_out=tmp_path / "attach_report.json",
        attach_trace_db=target_live_db,
    )
    assert rep_attach["attach_merge"]["inserted"] > 0
    assert set(paired_runs("rr50-001", db_path=target_live_db)[None]) == {"orchestrator", "review_replay"}


# ── Clause (b): Shared corpus/live pairing key bridge ─────────────────────────


def test_corpus_bridge_links_live_uuid_to_rr50_replay_and_preserves_exact_default(tmp_path: Path) -> None:
    live_db = tmp_path / "live.sqlite"
    replay_db = tmp_path / "replay.sqlite"

    # Live TaskIR carries a UUID task_id (NOT rr50-001) and normalized objective text.
    live_uuid = "550e8400-e29b-41d4-a716-44665544abcd"
    live_svc = ArchitectReviewService(StubPrimitives(), trace_db_path=str(live_db), harness="orchestrator")
    live_svc.review(
        spec={"task_id": live_uuid, "objective": "  which planet is   closest to the sun?  "},
        subtask={"id": "S1", "action": "answer"},
        output="Mercury",
    )

    mod = _load_replay_module()
    mod.run_shadow(
        QUESTIONS,
        StubPrimitives(default=RD6_APPROVE),
        trace_db=replay_db,
        artifacts_dir=None,
        report_out=tmp_path / "replay_report.json",
    )

    # Default bridge=False preserves strict exact task_key semantics.
    assert set(paired_runs("rr50-001", db_paths=[live_db, replay_db])[None]) == {"review_replay"}
    assert set(paired_runs(live_uuid, db_paths=[live_db, replay_db])[None]) == {"orchestrator"}

    # With bridge=True, both rr50-001 lookup and live UUID lookup find BOTH harnesses.
    by_corpus = paired_runs("rr50-001", db_paths=[live_db, replay_db], bridge=True)
    assert set(by_corpus[None]) == {"orchestrator", "review_replay"}

    by_live_uuid = paired_runs(live_uuid, db_paths=[live_db, replay_db], bridge=True)
    assert set(by_live_uuid[None]) == {"orchestrator", "review_replay"}

    # Distinct corpus item rr50-002 stays one-sided (never cross-contaminates).
    only_002 = paired_runs("rr50-002", db_paths=[live_db, replay_db], bridge=True)
    assert set(only_002[None]) == {"review_replay"}
    assert paired_runs("rr50-999", db_paths=[live_db, replay_db], bridge=True) == {}


def test_explicit_corpus_item_id_survives_task_ir_and_delegator_bridge(tmp_path: Path) -> None:
    live_db = tmp_path / "live.sqlite"
    replay_db = tmp_path / "replay.sqlite"

    task_ir = canonicalize_task_ir(
        {
            "task_id": "live-req-abc123",
            "corpus_item_id": "rr50-002",
            "objective": "Custom paraphrased prompt for boiling point",
            "plan": {"steps": [{"id": "S1", "actor": "worker", "action": "answer"}]},
        }
    )
    assert task_ir["task_id"] == "live-req-abc123"
    assert task_ir["corpus_item_id"] == "rr50-002"

    registry = Mock()
    registry.roles = {}
    delegator = ProactiveDelegator(registry, StubPrimitives(default="100 C"), max_iterations=2)
    delegator.review_service = ArchitectReviewService(
        StubPrimitives([APPROVE]), trace_db_path=str(live_db), harness="orchestrator"
    )
    with patch("src.features.features") as mock_features:
        mock_features.return_value.parallel_execution = False
        result = asyncio.run(delegator.delegate(task_ir))
    assert result.all_approved is True

    mod = _load_replay_module()
    mod.run_shadow(
        QUESTIONS,
        StubPrimitives(default=RD6_APPROVE),
        trace_db=replay_db,
        artifacts_dir=None,
        report_out=tmp_path / "replay_report.json",
    )

    # Event.task_key remains the live TaskIR task_id; bridge matches via corpus_item_id.
    live_rows = query(db_path=live_db, task_key="live-req-abc123")
    assert len(live_rows) == 1
    assert live_rows[0]["turn_ordinal"] == 0

    pairs = paired_runs(
        "rr50-002",
        db_paths=[live_db, replay_db],
        bridge=True,
        align_null_turns=True,
    )
    assert set(pairs) == {0}
    assert set(pairs[0]) == {"orchestrator", "review_replay"}
    # Non-mutating alignment: stored turn_ordinal on the one-shot replay row stays None.
    assert pairs[0]["review_replay"][0]["turn_ordinal"] is None


def test_legacy_exact_task_key_invariance_with_identical_objective(tmp_path: Path) -> None:
    db = tmp_path / "events.sqlite"
    svc_a = ArchitectReviewService(StubPrimitives(), trace_db_path=str(db), harness="orchestrator")
    svc_b = ArchitectReviewService(StubPrimitives(), trace_db_path=str(db), harness="hermes")
    svc_a.review(spec={"task_id": "task-X", "objective": "o"}, subtask={"id": "S1"}, output="1")
    svc_b.review(spec={"task_id": "task-Y", "objective": "o"}, subtask={"id": "S1"}, output="2")

    assert set(paired_runs("task-X", db_path=db)[None]) == {"orchestrator"}
    assert set(paired_runs("task-Y", db_path=db)[None]) == {"hermes"}
    assert load_corpus_bridge(_CORPUS_PATH).fingerprint_for_item("rr50-001") == task_fingerprint(
        "Which planet is closest to the sun?"
    )


# ── Clause (c): Turn alignment via looped replay & null-turn alignment ─────────


def test_looped_replay_emits_turn_ordinals_aligned_with_delegator(tmp_path: Path) -> None:
    live_db = tmp_path / "live.sqlite"
    replay_db = tmp_path / "replay_looped.sqlite"

    # Live delegator drives 3 review turns (0, 1, 2) for rr50-001 objective under a UUID.
    task_ir = canonicalize_task_ir(
        {
            "task_id": "live-uuid-loop-1",
            "objective": "Which planet is closest to the sun?",
            "plan": {"steps": [{"id": "S1", "actor": "worker", "action": "answer"}]},
        }
    )
    registry = Mock()
    registry.roles = {}
    delegator = ProactiveDelegator(registry, StubPrimitives(default="Mercury"), max_iterations=3)
    delegator.review_service = ArchitectReviewService(
        StubPrimitives([REQUEST_CHANGES, REQUEST_CHANGES, APPROVE]),
        trace_db_path=str(live_db),
        harness="orchestrator",
    )
    with patch("src.features.features") as mock_features:
        mock_features.return_value.parallel_execution = False
        result = asyncio.run(delegator.delegate(task_ir))
    assert result.all_approved is True

    # Replay drives looped review (turn_ordinal 0, 1, 2) on rr50-001.
    mod = _load_replay_module()
    report = mod.run_shadow(
        [QUESTIONS[0]],
        StubPrimitives([RD6_CHANGES, RD6_CHANGES, RD6_APPROVE]),
        trace_db=replay_db,
        artifacts_dir=None,
        report_out=tmp_path / "looped_report.json",
        looped_review=True,
        max_review_turns=3,
    )
    assert report["looped_review"] is True
    assert report["per_question"][0]["turns"] == 3
    assert report["trace_coverage"]["coverage_pct"] == 100.0

    # Turn-by-turn aligned pairing across live UUID and rr50-001 without align_null_turns!
    pairs = paired_runs("rr50-001", db_paths=[live_db, replay_db], bridge=True)
    assert set(pairs) == {0, 1, 2}
    for turn in (0, 1, 2):
        assert set(pairs[turn]) == {"orchestrator", "review_replay"}
        assert all(r["turn_ordinal"] == turn for r in pairs[turn]["orchestrator"])
        replay_decisions = [
            r
            for r in pairs[turn]["review_replay"]
            if r["summary"].startswith("review_candidate ")
        ]
        assert len(replay_decisions) == 1
        assert replay_decisions[0]["turn_ordinal"] == turn


def test_trace_cli_merge_and_paired_runs(tmp_path: Path, capsys) -> None:
    live_db = tmp_path / "live.sqlite"
    replay_db = tmp_path / "replay.sqlite"
    merged_db = tmp_path / "merged.sqlite"

    live = ArchitectReviewService(StubPrimitives(), trace_db_path=str(live_db), harness="orchestrator")
    live.review(
        spec={"task_id": "uuid-cli-1", "objective": "Which planet is closest to the sun?"},
        subtask={"id": "S1"},
        output="Mercury",
    )
    mod = _load_replay_module()
    mod.run_shadow(
        QUESTIONS,
        StubPrimitives(default=RD6_APPROVE),
        trace_db=replay_db,
        artifacts_dir=None,
        report_out=tmp_path / "cli_report.json",
    )
    capsys.readouterr()  # discard run_shadow gate output before capturing CLI stdout

    rc = trace_cli.main(
        [
            "--db",
            str(live_db),
            "paired-runs",
            "rr50-001",
            "--attach-db",
            str(replay_db),
            "--bridge",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload["null"]) == {"orchestrator", "review_replay"}

    rc_merge = trace_cli.main(
        [
            "merge",
            "--source",
            str(live_db),
            "--source",
            str(replay_db),
            "--target",
            str(merged_db),
        ]
    )
    assert rc_merge == 0
    merge_out = json.loads(capsys.readouterr().out)
    assert merge_out["inserted"] >= 2
    assert set(paired_runs("rr50-001", db_path=merged_db, bridge=True)[None]) == {
        "orchestrator",
        "review_replay",
    }
