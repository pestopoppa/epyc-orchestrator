import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.calibration.aisim_matrix import (
    EPYC_MI210_PROBE_CELLS,
    AccuracyPoint,
    AccuracyStatus,
    CellEvidence,
    Phase,
    PhaseProbe,
    Provenance,
    ServingMetrics,
    ServingRole,
    SupportStatus,
    validate_matrix,
)
from src.graph import compaction
from src.graph.compaction import (
    CompactionPlanAck,
    RefetchPricing,
    ToolResultSpan,
    stage_compaction_plan,
)
from src.graph.compaction_telemetry import build_pending_compaction_record
from src.prompt_builders.untrusted_data import wrap_untrusted_data_field


def make_pricing():
    return RefetchPricing(
        frozenset({"fit-task"}),
        frozenset({"calibration-task"}),
        Mock(return_value=0.25),
        Mock(side_effect=lambda reuse, recovered: (1.0 if recovered else reuse * 0.4, 1)),
    )


def test_refetch_pricing_uses_both_stages_and_task_disjointness():
    pricing = make_pricing()
    span = ToolResultSpan(10, 20, (1, 2), "result:1")
    kwargs = {"remaining_requests": 4, "context_tokens": 30}
    assert pricing.net_savings(span, task_id="held-out", **kwargs) == pytest.approx(26)
    pricing.predict_reuse.assert_called_once_with(span)
    pricing.calibrate_masked.assert_called_once_with(0.25, False)
    assert pricing.net_savings(
        replace(span, previously_recovered=True), task_id="held-out", **kwargs
    ) == pytest.approx(-28)
    pricing.calibrate_masked.assert_called_with(0.25, True)
    for seen_task in ("fit-task", "calibration-task"):
        with pytest.raises(ValueError, match="held out"):
            pricing.net_savings(span, task_id=seen_task, **kwargs)
    with pytest.raises(ValueError, match="disjoint"):
        replace(pricing, masked_task_ids=pricing.reuse_task_ids)
    pricing.calibrate_masked.side_effect = None
    pricing.calibrate_masked.return_value = (float("nan"), 1)
    with pytest.raises(ValueError, match="Invalid masked-trace"):
        pricing.net_savings(span, task_id="held-out", **kwargs)


def test_staged_plan_preserves_other_tokens_and_requires_current_ack():
    source = tuple(range(30))
    edits = (
        ToolResultSpan(6, 12, (100,), "result:1"),
        ToolResultSpan(15, 22, (101, 102), "result:2"),
    )
    candidates = (
        edits[1],
        ToolResultSpan(22, 26, (103,), "result:3", previously_recovered=True),
        ToolResultSpan(26, 28, (105,), ""),
        edits[0],
    )
    pricing = make_pricing()
    kwargs = dict(
        source_revision="session:42",
        task_id="held-out",
        cache_unit_tokens=4,
        remaining_requests=4,
        pricing=pricing,
    )
    assert stage_compaction_plan(source, candidates, **kwargs) is None
    pricing.predict_reuse.assert_not_called()
    plan = stage_compaction_plan(source, candidates, **kwargs, enabled=True)
    assert plan is not None
    assert plan.edits == edits
    assert plan.first_edited_cache_unit == 1
    assert plan.can_apply(4)
    assert not plan.can_apply(5)
    assert plan.can_apply(0)  # Prefix eviction while queued can make the edit eligible.
    assert not plan.can_apply(-1)
    expected = (*source[:6], 100, *source[12:15], 101, 102, *source[22:])
    assert (
        plan.history_for_allocation(source, source_revision="session:42", reusable_prefix_tokens=4)
        == expected
    )
    assert (
        plan.history_for_allocation(source, source_revision="session:42", reusable_prefix_tokens=5)
        is None
    )
    assert plan.compacted_length == len(expected)
    ack = CompactionPlanAck("session:42", True, plan.compacted_length, plan.compacted_digest)
    assert plan.acknowledged_history(source, source_revision="session:42", ack=ack) == expected
    assert plan.acknowledged_history(source, source_revision="session:43", ack=ack) is None
    assert (
        plan.acknowledged_history((999, *source[1:]), source_revision="session:42", ack=ack) is None
    )
    for invalid_ack in (
        replace(ack, applied=False),
        replace(ack, source_revision="session:41"),
        replace(ack, compacted_length=0),
        replace(ack, compacted_digest="bad"),
    ):
        assert (
            plan.acknowledged_history(source, source_revision="session:42", ack=invalid_ack) is None
        )
    record = build_pending_compaction_record(plan)
    assert record["edited_token_ranges"] == [[6, 12], [15, 22]]
    assert record["compacted_digest"] == ack.compacted_digest
    assert record["compacted_length"] == ack.compacted_length
    assert record["source_revision"] == ack.source_revision
    assert "result:1" not in json.dumps(record)
    with pytest.raises(ValueError, match="disjoint"):
        stage_compaction_plan(source, (*edits, replace(edits[0], start=7)), **kwargs, enabled=True)


async def test_default_live_compaction_preserves_legacy_state_and_externalization(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "context.txt"
    monkeypatch.setattr(compaction, "_context_externalization_path", lambda *a, **k: source_path)
    monkeypatch.setattr(compaction, "_get_model_max_context", lambda ctx: 32768)
    planner = Mock(side_effect=AssertionError("The legacy path must skip CARTA"))
    monkeypatch.setattr(compaction, "stage_compaction_plan", planner)
    flags = SimpleNamespace(
        session_compaction=True, session_compaction_llm_index=False, context_arm_ab=False
    )
    monkeypatch.setattr("src.features.features", lambda: flags)
    monkeypatch.setattr("src.config.get_config", Mock(side_effect=ImportError))
    source = "old " * 4000 + "z" * 4000
    state = SimpleNamespace(
        context=source,
        prompt=f"Task\n{source}",
        context_file_paths=[],
        turns=10,
        compaction_count=0,
        last_compaction_turn=0,
        compaction_tokens_saved=0,
    )
    await compaction._maybe_compact_context(
        SimpleNamespace(state=state, deps=SimpleNamespace(primitives=object()))
    )
    expected = (
        "[Context Index (compaction #1)]\n- [Fallback Index]\n"
        "- Context externalized due pressure; use read_file() for full details.\n"
        "- Externalized chars: 16000\n\n\n[Recent Context]\n"
        + "z" * 4000
        + f'\n\nFull context available: read_file("{source_path}")'
    )
    assert source_path.read_text() == source
    assert state.context == expected
    assert state.prompt == "Task\n" + wrap_untrusted_data_field("compacted context", expected)
    assert state.context_file_paths == [str(source_path)]
    assert (state.compaction_count, state.last_compaction_turn) == (1, 10)
    assert state.compaction_tokens_saved == len(source) // 4 - len(expected) // 4
    planner.assert_not_called()


def test_matrix_requires_all_native_phases_at_the_exact_cell():
    cell = EPYC_MI210_PROBE_CELLS[0]
    different_topology = replace(cell, topology="different")
    sdk_limit = replace(cell, concurrency=2)
    decode_only = replace(cell, role=ServingRole.DECODE)
    provenance = Provenance("abc123", "probe --exact-cell")
    native = PhaseProbe(2.0, provenance, True)
    partial = CellEvidence({phase: native for phase in (Phase.DECODE_START, Phase.DECODE_END)})
    full = CellEvidence(dict.fromkeys(Phase, native))
    cells = [cell, different_topology, sdk_limit, decode_only]
    evidence = {
        cell: full,
        sdk_limit: CellEvidence(sdk_unrepresentable=provenance),
        decode_only: partial,
    }
    result = validate_matrix(cells, evidence, max_relative_error=0.1)
    assert result[cell].support is SupportStatus.PASS
    assert result[cell].accuracy is AccuracyStatus.DATA_MISSING
    assert not result[cell].usable_for_prediction
    assert result[different_topology].support is SupportStatus.DATA_MISSING
    assert result[different_topology].missing_phases == tuple(Phase)
    assert result[sdk_limit].support is SupportStatus.SDK_UNREPRESENTABLE
    assert result[decode_only].support is SupportStatus.PASS
    result = validate_matrix([cell], {cell: partial}, max_relative_error=0.1)
    assert result[cell].missing_phases == (Phase.PREFILL, Phase.MIXED)
    assert result[cell].support is SupportStatus.DATA_MISSING
    for invalid in (
        replace(native, strict_native_op_level=False),
        replace(native, elapsed_ms=float("nan")),
        replace(native, provenance=Provenance("", "")),
    ):
        incomplete = replace(full, probes={**full.probes, Phase.MIXED: invalid})
        result = validate_matrix([cell], {cell: incomplete}, max_relative_error=0.1)
        assert result[cell].support is SupportStatus.DATA_MISSING
        assert result[cell].missing_phases == (Phase.MIXED,)


def test_accuracy_requires_held_out_paired_evidence_and_pass_does_not_grant_support():
    cell = EPYC_MI210_PROBE_CELLS[1]
    provenance = Provenance("abc123", "probe --exact-cell")
    point = AccuracyPoint(
        "holdout-1", ServingMetrics(100, 25, 50), ServingMetrics(105, 26, 47), provenance
    )
    evidence = CellEvidence(accuracy_points=(point,), calibration_trace_ids=frozenset({"fit-1"}))
    result = validate_matrix([cell], {cell: evidence}, max_relative_error=0.1)[cell]
    assert result.accuracy is AccuracyStatus.PASS
    assert not result.usable_for_prediction
    full = replace(evidence, probes=dict.fromkeys(Phase, PhaseProbe(1, provenance, True)))
    result = validate_matrix([cell], {cell: full}, max_relative_error=0.1)[cell]
    assert result.usable_for_prediction
    assert result.max_relative_error.values() == pytest.approx((0.05, 0.04, 0.06))
    result = validate_matrix([cell], {cell: full}, max_relative_error=0.05)[cell]
    assert result.support is SupportStatus.PASS
    assert result.accuracy is AccuracyStatus.OUT_OF_TOLERANCE
    assert not result.usable_for_prediction
    contaminated = replace(full, accuracy_points=(replace(point, trace_id="fit-1"),))
    result = validate_matrix([cell], {cell: contaminated}, max_relative_error=0.1)[cell]
    assert result.accuracy is AccuracyStatus.DATA_MISSING


def test_epyc_mi210_probe_plan_fails_closed_without_local_measurements():
    result = validate_matrix(EPYC_MI210_PROBE_CELLS, {}, max_relative_error=0.1)
    assert {cell.hardware for cell in result} == {"EPYC 9655", "MI210 gfx90a"}
    assert all(row.support is SupportStatus.DATA_MISSING for row in result.values())
    assert all(row.missing_phases == tuple(Phase) for row in result.values())
