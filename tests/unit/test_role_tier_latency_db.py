import json
from dataclasses import replace

import pytest

from src.routing import (
    HardwareCostModel,
    RoleTierLatencyCell,
    RoleTierLatencyDB,
    evaluate_latency_db_mae,
)
from src.routing.cache_affinity import SlotPrefixSnapshot

ROLE = "frontdoor"


def database(*cells):
    return RoleTierLatencyDB(cells, reference_prompt_tokens=1000, reference_decode_tokens=100)


@pytest.fixture
def anchors():
    return (
        RoleTierLatencyCell(ROLE, "gpu0", 1, 400, 300, 500, 400),
        RoleTierLatencyCell(ROLE, "gpu0", 4, 700, 600, 800, 700),
        RoleTierLatencyCell(ROLE, "gpu0", 8, 1500, 1000, 1600, 1100),
    )


def busy_slots(count):
    return [
        SlotPrefixSnapshot("http://localhost:8070", idx, True, "", 0, 4096, (), 0, 0)
        for idx in range(count)
    ]


def test_json_round_trip(tmp_path, anchors):
    db = database(*anchors, RoleTierLatencyCell(ROLE, "cpu", 1, 1200, 900))
    path = tmp_path / "latencies.json"
    path.write_text(db.to_json(), encoding="utf-8")
    restored = RoleTierLatencyDB.from_json_file(path)
    assert json.loads(restored.to_json()) == json.loads(db.to_json())
    assert restored.interpolate(ROLE, "cpu", 1) == (1200, 900)
    assert restored.interpolate(ROLE, "gpu0", 8) == (1600, 1100)


def test_piecewise_monotonic_interpolation(anchors):
    db = database(*reversed(anchors))
    phases = [db.interpolate(ROLE, "gpu0", depth / 2) for depth in range(2, 17)]
    assert phases == sorted(phases)
    assert phases[1] == (550, 450)
    assert phases[8] == (1000, 800)
    assert db.interpolate(ROLE, "gpu0", 9) is None
    assert db.interpolate(ROLE, "gpu0", float("nan")) is None
    with pytest.raises(ValueError, match="monotonic"):
        database(anchors[0], replace(anchors[0], concurrency=2, prefill_p95_ms=450))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["prefill_p50_ms", "decode_p50_ms", "prefill_p95_ms", "decode_p95_ms"])
def test_non_finite_rejected(anchors, field, value):
    with pytest.raises(ValueError, match="finite"):
        replace(anchors[0], **{field: value})


@pytest.mark.parametrize("role,tier,depth,busy", [
    ("worker_fast", "gpu0", 5, 4),
    (ROLE, "gpu1", 5, 4),
    (ROLE, "gpu0", 1, 4),
    (ROLE, "gpu0", 8, 8),
])
def test_missing_cell_preserves_entire_breakdown(anchors, role, tier, depth, busy):
    db = database(replace(anchors[0], role=role, tier=tier, concurrency=depth))
    kwargs = {"slot_snapshots": busy_slots(busy), "prefix_hit_tokens": 200, "expected_tool_ms": 5}
    baseline = HardwareCostModel().expected_latency_ms(ROLE, 1000, 100, **kwargs)
    assert baseline.queue_wait_ms > 0
    assert HardwareCostModel(latency_db=db).expected_latency_ms(ROLE, 1000, 100, **kwargs) == baseline


def test_scaled_phases_replace_saturated_queue(anchors):
    db = database(*anchors)
    model = HardwareCostModel().with_role(ROLE, kvpcspl2_reload_speedup=2)
    result = model.expected_latency_ms(
        ROLE, 2000, 50, slot_snapshots=busy_slots(4), prefix_hit_tokens=1000,
        expected_tool_ms=15, latency_db=db,
    )
    assert result.prefill_ms == 1500
    assert result.decode_ms == 400
    assert result.queue_wait_ms == 0
    assert result.total_latency_ms == 1955
    assert HardwareCostModel(latency_db=db).with_role(ROLE, total_slots=6).latency_db is db


def test_lower_held_out_p95_mae(anchors):
    traces = [
        dict(
            role=ROLE, prompt_tokens=prompt, expected_output_tokens=output,
            slot_snapshots=busy_slots(busy), observed_p95_ms=observed,
        )
        for busy, prompt, output, observed in [(1, 1000, 100, 1070), (4, 2000, 50, 2460)]
    ]
    errors = evaluate_latency_db_mae(
        iter(traces), HardwareCostModel(latency_db=database(*anchors)), HardwareCostModel(),
    )
    assert errors["db_mae_ms"] == pytest.approx(45)
    assert errors["db_mae_ms"] < errors["linear_mae_ms"]


def test_committed_v1423_role_tier_latency_db_loads_and_interpolates():
    from pathlib import Path

    db_path = Path(__file__).resolve().parents[2] / "orchestration" / "v1423_role_tier_latency_db.json"
    db = RoleTierLatencyDB.from_json_file(db_path)
    assert db.interpolate("worker_fast", "gpu1", 3) is not None
    assert db.interpolate("worker_fast", "gpu0", 3) is not None
    assert db.interpolate("frontdoor", "gpu0", 6) is not None
    assert db.interpolate("coder_escalation", "gpu1", 3) is not None
    assert db.interpolate("architect_general", "cpu", 3) is not None
    assert db.interpolate("architect_general", "cpu", 8) is None
