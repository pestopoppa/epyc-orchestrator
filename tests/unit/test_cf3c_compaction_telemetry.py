"""Unit tests for CF-3c durable CompactionQualityMonitor JSONL telemetry & TOC-CMP-14 guards."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.features import Features, reset_features, set_features
from src.graph.compaction_telemetry import (
    SCHEMA,
    SUMMARY_SCHEMA,
    TELEMETRY_LOG_ENV,
    CompactionTelemetrySink,
    DegradationThresholds,
    compute_retention_metrics,
    emit_compaction_quality_record,
    summarize_compaction_telemetry,
)
from src.graph.decision_gates import _make_end_result
from src.graph.session_log import CompactionQualityMonitor, ConsolidatedSegment, TurnRecord
from src.graph.session_summary import _maybe_refresh_session_summary, _refresh_two_level_summary
from src.graph.state import GraphConfig, TaskDeps, TaskState


def _record(turn: int, role: str, output: str = "done") -> TurnRecord:
    return TurnRecord(turn=turn, role=role, output_preview=output, outcome="ok")


def _make_shadow_state(tmp_path: Path, *, task_id: str = "task-cf3c-1") -> TaskState:
    return TaskState(
        task_id=task_id,
        turns=9,
        current_role="architect",
        session_log_path=str(tmp_path / "session-cf3c.md"),
        session_log_records=[_record(1, "worker"), _record(2, "architect")],
        consolidated_segments=[
            ConsolidatedSegment(
                (1, 1),
                ["loaded /src/helper.py and called ParseWidget() with id 4242"],
                "Loaded /src/helper.py and called ParseWidget() with token 4242. Extra trailing prose.",
                "boundary",
            ),
            ConsolidatedSegment(
                (2, 2),
                ["checked config.yaml"],
                "Checked config.yaml settings. Extra details omitted.",
                "boundary",
            ),
            ConsolidatedSegment((3, 3), ["c"], "Keep three. extra", "boundary"),
            ConsolidatedSegment((4, 4), ["d"], "Keep four. extra", "boundary"),
            ConsolidatedSegment((5, 5), ["e"], "Free zone. extra", "boundary"),
        ],
        pending_granular_blocks=["recent one", "recent two"],
        pending_granular_start_turn=1,
    )


# ---------------------------------------------------------------------------
# 1. Flag-OFF zero-write invariance
# ---------------------------------------------------------------------------


def test_flag_off_zero_write_invariance_direct(tmp_path):
    target = tmp_path / "nested" / "compaction_quality.jsonl"
    mon = CompactionQualityMonitor()
    mon.record_compaction(2)

    set_features(Features())  # compaction_shadow=False, two_level_condensation=False
    try:
        res = emit_compaction_quality_record(
            mon,
            task_id="t-off",
            pre_text="Loaded /src/app.py and WidgetRunner()",
            post_text="[Compacted] Loaded.",
            path=target,
        )
        assert res is None
        assert not target.exists()
        assert not target.parent.exists()

        sink = CompactionTelemetrySink(path=target)
        assert sink.emit(mon, task_id="t-off") is None
        assert not target.exists()
    finally:
        reset_features()


def test_flag_off_zero_write_invariance_graph_paths(tmp_path, monkeypatch):
    target = tmp_path / "compaction_quality.jsonl"
    monkeypatch.setenv(TELEMETRY_LOG_ENV, str(target))

    set_features(Features(session_log=True))
    try:
        state = TaskState(
            task_id="t-legacy",
            turns=4,
            session_log_path=str(tmp_path / "session-legacy.md"),
            session_log_records=[_record(1, "worker")],
        )
        deps = TaskDeps(primitives=None, config=GraphConfig())
        asyncio.run(_maybe_refresh_session_summary(state, deps))
        assert not target.exists()

        # Even if a monitor were somehow attached, flag-OFF _make_end_result performs zero writes.
        state.compaction_quality_monitor = CompactionQualityMonitor()
        ctx = SimpleNamespace(state=state, deps=deps)
        _make_end_result(ctx, "done", True)
        assert not target.exists()
    finally:
        reset_features()


# ---------------------------------------------------------------------------
# 2. Shadow-mode emission, schema stability, retention & fail-open I/O
# ---------------------------------------------------------------------------


def test_shadow_mode_emits_durable_jsonl_and_reference_miss(tmp_path, monkeypatch):
    target = tmp_path / "compaction_quality.jsonl"
    monkeypatch.setenv(TELEMETRY_LOG_ENV, str(target))

    set_features(Features(two_level_condensation=True, compaction_shadow=True, session_log=True))
    try:
        state = _make_shadow_state(tmp_path, task_id="task-shadow-durable")
        deps = TaskDeps(primitives=None, config=GraphConfig())
        fake_profile = SimpleNamespace(free_zone_ratio=0.2, preserve_threshold=0.5)

        with (
            patch("src.graph.session_log.build_granular_summary", return_value="newest granular"),
            patch("src.graph.session_log.should_consolidate", return_value="boundary"),
            patch("src.graph.session_log.get_compaction_profile", return_value=fake_profile),
            patch(
                "src.graph.session_log.segment_helpfulness",
                side_effect=lambda seg, turns, text: (
                    0.1 if seg.turn_range[0] <= 2 else 0.9
                ),
            ),
        ):
            asyncio.run(_refresh_two_level_summary(state, deps))

        # Shadow mode must never mutate seg.consolidated.
        assert state.consolidated_segments[0].consolidated.endswith("Extra trailing prose.")
        assert target.exists()
        lines = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 1

        rec = lines[0]
        assert rec["schema"] == SCHEMA
        assert rec["event"] == "compaction"
        assert rec["mode"] == "shadow"
        assert rec["task_id"] == "task-shadow-durable"
        assert rec["session_id"] == "task-shadow-durable"
        assert rec["turn"] == 9
        assert rec["role"] == "architect"
        assert rec["compactions_performed"] == 1
        assert rec["segments_compacted"] == 2
        assert isinstance(rec["monotonic_ts"], float) and rec["monotonic_ts"] > 0.0
        assert isinstance(rec["ts_utc"], str) and "T" in rec["ts_utc"]
        assert 0.0 < rec["compression_ratio"] <= 1.0
        assert 0.0 <= rec["entity_retention"] <= 1.0
        assert 0.0 <= rec["factual_token_retention"] <= 1.0
        assert isinstance(rec["degradation_flags"], list)

        # Turn 10: reference an identifier from segment 1 that stub dropped -> reference_miss event.
        state.turns = 10
        state.pending_granular_blocks = ["now debugging ParseWidget() failure"]
        state.consolidated_segments[0] = ConsolidatedSegment(
            (1, 1),
            ["called ParseWidget() in /src/helper.py"],
            "Called ParseWidget() in /src/helper.py. Extra text.",
            "boundary",
        )
        state.compaction_shadow_stubs["1-1"] = "[Compacted] summary without identifiers."
        with (
            patch("src.graph.session_log.build_granular_summary", return_value="now debugging ParseWidget()"),
            patch("src.graph.session_log.should_consolidate", return_value=None),
        ):
            asyncio.run(_refresh_two_level_summary(state, deps))

        # Turn 11: task_outcome emitted via _make_end_result.
        ctx = SimpleNamespace(state=state, deps=deps)
        _make_end_result(ctx, "[Max turns reached without FINAL()]", False)

        lines = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
        assert [r["event"] for r in lines] == ["compaction", "reference_miss", "task_outcome"]
        assert lines[1]["post_compaction_references"] == 1
        assert lines[1]["miss_rate"] == 0.5
        assert "high_miss_rate" in lines[1]["degradation_flags"]
        assert lines[1]["degraded"] is True
        assert lines[0]["monotonic_ts"] <= lines[1]["monotonic_ts"] <= lines[2]["monotonic_ts"]
        assert lines[2]["task_outcomes"] == 1
    finally:
        reset_features()


def test_live_mode_emits_mode_live(tmp_path, monkeypatch):
    target = tmp_path / "live_compaction.jsonl"
    monkeypatch.setenv(TELEMETRY_LOG_ENV, str(target))

    set_features(
        Features(
            two_level_condensation=True,
            role_aware_compaction=True,
            helpfulness_scoring=True,
            session_log=True,
        )
    )
    try:
        state = _make_shadow_state(tmp_path, task_id="task-live")
        deps = TaskDeps(primitives=None, config=GraphConfig())
        fake_profile = SimpleNamespace(free_zone_ratio=0.2, preserve_threshold=0.5)
        with (
            patch("src.graph.session_log.build_granular_summary", return_value="newest granular"),
            patch("src.graph.session_log.should_consolidate", return_value="boundary"),
            patch("src.graph.session_log.get_compaction_profile", return_value=fake_profile),
            patch(
                "src.graph.session_log.segment_helpfulness",
                side_effect=lambda seg, turns, text: 0.1 if seg.turn_range[0] <= 2 else 0.9,
            ),
        ):
            asyncio.run(_refresh_two_level_summary(state, deps))

        rec = json.loads(target.read_text(encoding="utf-8").splitlines()[0])
        assert rec["mode"] == "live"
        assert state.consolidated_segments[0].consolidated.startswith("[Compacted] ")
    finally:
        reset_features()


def test_retention_metrics_and_degradation_flags(tmp_path):
    pre = (
        "Edited /workspace/src/graph/session_summary.py via ParseWidget() "
        "with commit deadbeef and threshold 0.85 for TOC-CMP-14."
    )
    post = "[Compacted] Edited /workspace/src/graph/session_summary.py."
    metrics = compute_retention_metrics(pre, post)
    assert metrics["pre_compaction_chars"] == len(pre)
    assert metrics["compacted_chars"] == len(post)
    assert 0.0 < metrics["compression_ratio"] < 1.0
    assert 0.0 < metrics["entity_retention"] < 1.0
    assert 0.0 < metrics["factual_token_retention"] < 1.0

    target = tmp_path / "deg.jsonl"
    mon = CompactionQualityMonitor()
    mon.record_compaction(2)
    mon.record_reference_miss()
    set_features(Features(two_level_condensation=True, compaction_shadow=True))
    try:
        sink = CompactionTelemetrySink(
            path=target,
            thresholds=DegradationThresholds(
                max_miss_rate=0.25,
                min_entity_retention=0.80,
                min_factual_token_retention=0.80,
                min_compression_ratio=0.05,
                max_compression_ratio=0.95,
            ),
        )
        rec = sink.emit(
            mon,
            task_id="t-deg",
            session_id="s-deg",
            pre_text=pre,
            post_text="[Compacted] summary.",
        )
        assert rec is not None
        assert rec["degraded"] is True
        assert set(rec["degradation_flags"]) >= {
            "high_miss_rate",
            "low_entity_retention",
            "low_factual_token_retention",
        }
    finally:
        reset_features()


def test_sink_is_fail_open_on_io_errors(tmp_path):
    # Point at a path whose parent is a regular file (mkdir / open will raise OSError).
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    bad_target = blocker / "telemetry.jsonl"

    mon = CompactionQualityMonitor()
    mon.record_compaction(1)
    set_features(Features(two_level_condensation=True, compaction_shadow=True))
    try:
        sink = CompactionTelemetrySink(path=bad_target)
        assert sink.emit(mon, task_id="t-fail-open") is None

        # Also test explicit open() PermissionError failure via monkeypatch.
        good_target = tmp_path / "good.jsonl"
        with patch.object(Path, "open", side_effect=PermissionError("read-only fs")):
            assert emit_compaction_quality_record(mon, task_id="t-perm", path=good_target) is None
    finally:
        reset_features()


# ---------------------------------------------------------------------------
# 3. summarize_compaction_telemetry(jsonl_path) read-only calibration helper
# ---------------------------------------------------------------------------


def test_summarize_compaction_telemetry_missing_and_populated(tmp_path):
    missing = tmp_path / "does_not_exist.jsonl"
    empty_summary = summarize_compaction_telemetry(missing)
    assert empty_summary["schema"] == SUMMARY_SCHEMA
    assert empty_summary["exists"] is False
    assert empty_summary["record_count"] == 0
    assert empty_summary["calibration_recommendations"]["ready_for_calibration"] is False

    jsonl_path = tmp_path / "telemetry.jsonl"
    mon = CompactionQualityMonitor()
    set_features(Features(two_level_condensation=True, compaction_shadow=True))
    try:
        for i in range(10):
            task_mon = CompactionQualityMonitor()
            task_mon.record_compaction(2)
            if i % 5 == 0:
                task_mon.record_reference_miss()
            emit_compaction_quality_record(
                task_mon,
                event="compaction",
                task_id=f"task-{i}",
                session_id=f"sess-{i % 4}",
                turn=5 + i,
                role="architect",
                pre_text=f"Edited /src/mod_{i}.py and called HelperFn() v1.{i} with 1234",
                post_text=f"[Compacted] Edited /src/mod_{i}.py.",
                path=jsonl_path,
            )
            emit_compaction_quality_record(
                task_mon,
                event="task_outcome",
                task_id=f"task-{i}",
                session_id=f"sess-{i % 4}",
                turn=6 + i,
                role="architect",
                path=jsonl_path,
            )
        assert mon.compactions_performed == 0
    finally:
        reset_features()

    # Inject a blank line and a malformed JSON line to test resilience.
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write("\n{corrupt_json_line\n")

    raw_before = jsonl_path.read_text(encoding="utf-8")
    summary = summarize_compaction_telemetry(jsonl_path)
    assert jsonl_path.read_text(encoding="utf-8") == raw_before  # strictly read-only

    assert summary["schema"] == SUMMARY_SCHEMA
    assert summary["exists"] is True
    assert summary["record_count"] == 20
    assert summary["malformed_lines"] == 1
    assert summary["unique_tasks"] == 10
    assert summary["unique_sessions"] == 4
    assert summary["mode_counts"] == {"shadow": 20}
    assert summary["event_counts"] == {"compaction": 10, "task_outcome": 10}
    assert summary["totals"]["compactions_performed"] == 10
    assert summary["totals"]["segments_compacted"] == 20
    assert summary["totals"]["post_compaction_references"] == 2
    assert summary["totals"]["observed_miss_rate"] == 0.1
    assert summary["metrics"]["compression_ratio"]["count"] == 10
    assert summary["metrics"]["entity_retention"]["count"] == 10
    assert summary["metrics"]["factual_token_retention"]["count"] == 10
    assert summary["calibration_recommendations"]["ready_for_calibration"] is True
    quantiles = summary["calibration_recommendations"]["empirical_quantiles"]
    assert quantiles["p10_entity_retention"] is not None
    assert quantiles["p90_miss_rate"] is not None


# ---------------------------------------------------------------------------
# 4. Features.validate() compaction flag-set consistency guards
# ---------------------------------------------------------------------------


def test_features_validate_compaction_consistency_guards():
    # Defaults remain strictly False and valid.
    default_f = Features()
    assert default_f.two_level_condensation is False
    assert default_f.compaction_shadow is False
    assert default_f.context_arm_ab is False
    assert default_f.validate() == []

    # Guard 1: compaction_shadow=True without two_level_condensation=True.
    f1 = Features(compaction_shadow=True, two_level_condensation=False, session_log=True)
    e1 = f1.validate()
    assert any("compaction_shadow" in err and "two_level_condensation" in err for err in e1)

    # Guard 2: two_level_condensation=True with context_arm_ab=True.
    f2 = Features(two_level_condensation=True, context_arm_ab=True, session_log=True)
    e2 = f2.validate()
    assert any("two_level_condensation" in err and "context_arm_ab" in err for err in e2)

    # Guard 3: compaction_shadow=True or two_level_condensation=True while session_log=False.
    f3a = Features(two_level_condensation=True, compaction_shadow=True, session_log=False)
    e3a = f3a.validate()
    assert any("two_level_condensation" in err and "session_log" in err for err in e3a)
    assert any("compaction_shadow" in err and "session_log" in err for err in e3a)

    f3b = Features(two_level_condensation=True, compaction_shadow=False, session_log=False)
    e3b = f3b.validate()
    assert any("two_level_condensation" in err and "session_log" in err for err in e3b)

    # Valid Option C canary configuration passes compaction guards cleanly.
    f_ok = Features(
        two_level_condensation=True,
        compaction_shadow=True,
        session_log=True,
        context_arm_ab=False,
    )
    assert f_ok.validate() == []
