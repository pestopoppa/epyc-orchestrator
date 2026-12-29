"""CPU checks for Kairos queue priority, burst receipts, and projected KV admission."""

import json

import pytest

from src.routing.gpu_concurrency_admission import (
    GpuConcurrencyAdmissionController,
    GpuServingSurface,
    KvGrowthProfile,
    SurfacePoint,
)
from src.scheduling.session_admission_gate import (
    KAIROS_POLICIES,
    POLICIES,
    SessionAdmissionGate,
    _remaining_scores,
    _wasserstein,
    kairos_verdict,
    load_trace_jsonl,
    replay_kairos_burst,
)


@pytest.mark.parametrize("policy", KAIROS_POLICIES)
def test_priority_and_application_start_tiebreak(policy):
    gate = SessionAdmissionGate(100, policy, role_durations_s={"fast": [1, 3], "slow": [9]})
    gate.submit("busy", 10, 100)
    gate.submit("slow", 11, 100, role="slow")
    gate.submit("new_app", 12, 100, role="fast", application_start_s=12)
    gate.submit("old_app", 13, 100, role="fast", application_start_s=5)
    gate.on_end("busy", 14)
    assert gate.release_waiting(14) == ["old_app"]
    gate.on_end("old_app", 15)
    assert gate.release_waiting(15) == ["new_app"]
    gate.on_end("new_app", 16)
    assert gate.release_waiting(100) == ["slow"]


def test_wasserstein_empirical_weights_and_mds_zero_anchor():
    assert _wasserstein([0, 6], [0, 3, 6]) == pytest.approx(1)
    scores = _remaining_scores("wasserstein_mds", {"zero": [0], "a": [2], "b": [8]})
    assert scores == pytest.approx({"zero": 0, "a": 2, "b": 8})
    assert _remaining_scores("srpt", {"a": [1, 7]}) == {"a": 4}


def test_frozen_wal_export_receipt(tmp_path):
    def load(name, rows):
        path = tmp_path / name
        records = [
            {
                "session_id": sid,
                "arrival_s": arrival,
                "role": role,
                "turns": [{"prompt_tokens": 100, "service_s": service}],
            }
            for sid, arrival, role, service in rows
        ]
        path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
        return load_trace_jsonl(str(path))

    historical = load("prior.jsonl", [("p0", 0, "fast", 1), ("p1", 1, "slow", 10)])
    burst = load(
        "burst.jsonl",
        [("b0", 0, "slow", 3), ("b1", 1, "slow", 8), ("b2", 2, "fast", 1)],
    )
    receipt = replay_kairos_burst(burst, historical, 100)
    assert receipt == replay_kairos_burst(burst, historical, 100)
    arms = receipt["policies"]
    assert set(arms) == set(POLICIES)
    assert arms["none"]["kv_evictions"] == 2
    assert arms["tandem"]["workflow_latency_p50_s"] == 10
    assert arms["tandem"]["workflow_latency_p95_s"] == 10
    for policy in KAIROS_POLICIES:
        assert arms[policy]["kv_evictions"] == 0
        assert arms[policy]["workflow_latency_p95_s"] == 11
        assert receipt["verdicts"][policy]["tandem"]["verdict"] == "stop"


def test_verdict_threshold_and_eviction_regression():
    baseline = {
        "workflow_latency_p95_s": 100,
        "kv_evictions": 2,
        "completed": 12,
        "sessions": 12,
        "livelock_free": True,
    }
    candidate = dict(baseline, workflow_latency_p95_s=90)
    assert kairos_verdict(candidate, baseline)["verdict"] == "adopt"
    for change in (
        {"workflow_latency_p95_s": 90.01},
        {"kv_evictions": 3},
        {"completed": 11},
    ):
        assert kairos_verdict(candidate | change, baseline)["verdict"] == "stop"


def test_timeslot_overlap_expiry_and_early_release():
    tokens_per_gib = 1024
    surface = GpuServingSurface(
        model_id="gpu",
        role="agent",
        port=8001,
        is_moe=False,
        kv_bytes_per_token=(1 << 30) // tokens_per_gib,
        vram_cap_gib=1,
        bw_collapse_budget_gib=600 / tokens_per_gib,
        np_ceiling_by_budget={1024: 4},
        surface_points=(SurfacePoint(1024, 4, 40, 10),),
    )
    now = 0.0
    catalog = {"gpu": surface}
    profiles = {"agent": KvGrowthProfile(decode_tps=400, modal_latency_s=0.75)}
    legacy = GpuConcurrencyAdmissionController(catalog, role_kv_profiles=profiles)
    assert legacy.evaluate_admission(
        "gpu", 128, enabled=True, prompt_tokens=50
    ).projected_kv_gib == (128 / tokens_per_gib)

    controller = GpuConcurrencyAdmissionController(
        catalog, timeslot_kv_enabled=True, role_kv_profiles=profiles, clock=lambda: now
    )
    assert controller.evaluate_admission("gpu", 128, enabled=False, prompt_tokens=50).admitted
    first = controller.acquire_slot("gpu", 128, enabled=True, prompt_tokens=50, slot_id="first")
    assert first.admitted
    assert first.projected_kv_gib == pytest.approx(350 / tokens_per_gib, abs=1e-6)
    overlap = controller.evaluate_admission("gpu", 128, enabled=True, prompt_tokens=50)
    assert not overlap.admitted
    assert overlap.binding_constraint == "bw_collapse"

    now = 0.5
    later = controller.evaluate_admission("gpu", 128, enabled=True, prompt_tokens=50)
    assert later.admitted
    assert later.projected_kv_gib == pytest.approx(600 / tokens_per_gib, abs=1e-6)
    now = 0.75
    expired = controller.evaluate_admission("gpu", 128, enabled=True, prompt_tokens=50)
    assert expired.projected_kv_gib == first.projected_kv_gib
    assert controller.active_slots("gpu")[0].slot_id == "first"
    second = controller.acquire_slot("gpu", 128, enabled=True, prompt_tokens=50, slot_id="second")
    assert second.admitted
    assert controller.release_slot("gpu", "second")
    assert (
        controller.evaluate_admission("gpu", 128, enabled=True, prompt_tokens=50).projected_kv_gib
        == first.projected_kv_gib
    )
