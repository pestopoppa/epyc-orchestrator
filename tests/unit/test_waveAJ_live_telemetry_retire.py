"""Completed request retirement must not invalidate backend drain certificates."""

import pytest

from src.runtime.live_telemetry import LiveTelemetryReducer, _merge_worker_frames


@pytest.mark.parametrize("history_capacity", [512, 12000])
def test_completed_chat_stress(history_capacity: int) -> None:
    reducer = LiveTelemetryReducer(request_capacity=512, history_capacity=history_capacity)
    for index in range(2200):
        identity = {"request_id": f"chat-{index}", "batch_id": "batch"}
        reducer.emit("api_request_started", **identity)
        reducer.emit("backend_dispatched", **identity)
        reducer.emit("placement_lease_acquired", lease_token=f"lease-{index}", **identity)
        reducer.emit("placement_lease_released", lease_token=f"lease-{index}", **identity)
        reducer.emit("api_request_finished", **identity)
        reducer.publisher_frame()  # Acknowledge pending events as the publisher does.

    frame = reducer.publication_frame()
    summary = frame["batch_activity"]
    assert len(frame["requests"]) == 512
    assert summary["request_evictions"] == 0
    assert summary["request_retirements"] == 2200 - 512
    assert summary["active_unresolved"] == 0
    assert summary["batches"]["batch"]["active_unresolved"] == 0
    assert frame["active_leases"] == []
    assert frame["overflow"]["total"] == 0
    assert summary["certificate_valid"] is True
    assert summary["degraded"] is False
    assert summary["history_critical_evictions"] == 0
    assert summary["overflow_critical"] == 0
    if history_capacity == 512:
        assert frame["overflow"]["history_retirements"] > 0


def test_history_wrap_with_inflight_requests_is_critical() -> None:
    reducer = LiveTelemetryReducer(request_capacity=512, history_capacity=16)
    for index in range(40):
        identity = {"request_id": f"live-{index}", "batch_id": "batch"}
        reducer.emit("api_request_started", **identity)
        reducer.emit("placement_lease_acquired", lease_token=f"lease-{index}", **identity)
    summary = reducer.publication_frame()["batch_activity"]
    assert summary["history_critical_evictions"] > 0
    assert summary["degraded"] is True
    assert summary["certificate_valid"] is False


@pytest.mark.parametrize(
    ("transitions", "retirable"),
    [
        (["placement_lease_acquired", "placement_lease_released"], True),
        (["completed"], True),
        (["failed"], True),
        (["api_request_started", "api_request_finished"], True),
        (["api_request_started", "completed", "api_request_finished"], True),
        (["api_request_started", "completed"], False),
        (["api_request_started", "placement_lease_released"], False),
        (["api_request_started", "api_request_finished", "placement_lease_acquired"], False),
        (["placement_lease_acquired", "completed"], False),
        (["queued"], False),
        (["backend_dispatched"], False),
    ],
)
def test_retirement_safety_and_host_certificate(transitions: list[str], retirable: bool) -> None:
    reducer = LiveTelemetryReducer(request_capacity=1)
    for transition in transitions:
        reducer.emit(transition, request_id="old", batch_id="batch", lease_token="lease")
    reducer.emit("api_request_started", request_id="new", batch_id="batch")
    frame = reducer.publication_frame()
    pid = frame["process_id"]
    merged = _merge_worker_frames(
        {pid: frame}, expected_pids=[pid], now=frame["source_ts"], stale_after_s=3.0
    )
    for snapshot in (frame, merged):
        summary = snapshot["batch_activity"]
        assert summary["request_retirements"] == int(retirable)
        assert summary["request_evictions"] == int(not retirable)
        assert summary["certificate_valid"] is retirable
        assert snapshot["degraded"] is (not retirable)
        assert summary["active_unresolved"] == 1


def test_retirement_skips_older_active_request() -> None:
    reducer = LiveTelemetryReducer(request_capacity=2)
    reducer.emit("api_request_started", request_id="active", batch_id="batch")
    reducer.emit("api_request_started", request_id="finished", batch_id="batch")
    reducer.emit("api_request_finished", request_id="finished", batch_id="batch", source_ts=0)
    reducer.emit("queued", request_id="new", batch_id="batch")
    frame = reducer.publication_frame()
    assert {state["request_id"] for state in frame["requests"]} == {"active", "new"}
    assert frame["batch_activity"]["active_unresolved"] == 1
    assert frame["batch_activity"]["request_retirements"] == 1
    assert frame["batch_activity"]["certificate_valid"] is True
