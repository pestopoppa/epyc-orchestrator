"""Wave BC-1: gpu_host_lane roles lock their MI210 (gpuN), not CPU q1/q2."""

from __future__ import annotations

import threading
from unittest.mock import Mock

import pytest

from src.runtime.cpu_region_lock import (
    CpuRegionLockTimeout,
    cpu_region_lock,
    cpu_region_lock_for_instance,
    gpu_host_lane_info,
)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_TMP_DIR", str(tmp_path))
    monkeypatch.setenv("ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT", "1")
    monkeypatch.delenv("ORCHESTRATOR_GPU_HOST_LANE_LOCK_EXEMPT", raising=False)
    monkeypatch.setattr(
        "src.runtime.instance_topology.get_instance_regions",
        lambda: {
            ("frontdoor", 0): frozenset({"q1"}),
            ("architect_critic", 0): frozenset({"q2"}),
            ("worker_vision", 0): frozenset({"q2"}),
            ("architect_general", 0): frozenset({"q2", "q3"}),
        },
    )


def test_gpu_info():
    assert gpu_host_lane_info("frontdoor") == (0, 4)
    assert gpu_host_lane_info("architect_critic") == (1, 4)
    assert gpu_host_lane_info("worker_vision")[0] == 1
    assert gpu_host_lane_info("architect_general") is None


@pytest.mark.parametrize("role", ["frontdoor", "architect_critic"])
def test_same_role_concurrent(role):
    inside = threading.Barrier(2, timeout=5)
    errs = []

    def run():
        try:
            with cpu_region_lock_for_instance(role, 0, timeout_s=2):
                inside.wait()
        except Exception as exc:  # pragma: no cover
            errs.append(exc)

    ts = [threading.Thread(target=run) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert not errs


def test_critic_and_general_do_not_block_each_other():
    with cpu_region_lock("architect_general", {"q2", "q3"}, timeout_s=1):
        with cpu_region_lock_for_instance("architect_critic", 0, timeout_s=0.1):
            pass
    with cpu_region_lock_for_instance("architect_critic", 0, timeout_s=1):
        with cpu_region_lock("architect_general", {"q2", "q3"}, timeout_s=0.1):
            pass


def test_vision_excludes_critic():
    with cpu_region_lock_for_instance("architect_critic", 0, timeout_s=1):
        with pytest.raises(CpuRegionLockTimeout):
            with cpu_region_lock_for_instance("worker_vision", 0, timeout_s=0.1):
                pass


def test_exempt_off_restores_cpu_locking(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_GPU_HOST_LANE_LOCK_EXEMPT", "0")
    with cpu_region_lock("architect_general", {"q2", "q3"}, timeout_s=1):
        with pytest.raises(CpuRegionLockTimeout):
            with cpu_region_lock_for_instance("architect_critic", 0, timeout_s=0.1):
                pass


def test_cpu_general_stays_exclusive():
    with cpu_region_lock_for_instance("architect_general", 0, timeout_s=1):
        with pytest.raises(CpuRegionLockTimeout):
            with cpu_region_lock_for_instance("architect_general", 0, timeout_s=0.1):
                pass


def test_native_width_gpu_host_lane_shape(monkeypatch):
    from src.llm_primitives.backend import _certified_native_batch_width

    owner = Mock()
    owner.registry._raw = {
        "server_mode": {
            "frontdoor": {"serving_shape": {"slots_by_shape": {"gpu_host_lane": 4}}}
        }
    }
    owner.admission_controller._limits = {}
    assert (
        _certified_native_batch_width(
            owner, topology_role="frontdoor", full_url="http://localhost:8070"
        )
        == 4
    )


def test_direct_spec_interactive(monkeypatch):
    from src.llm_primitives import inference

    monkeypatch.setattr(inference, "_per_region_locks_enabled", lambda: True)
    owner = Mock()
    owner.registry._raw = {}
    owner.admission_controller._limits = {}
    req = Mock(workload_class="interactive", batch_id="", batch_placement_mode="auto")
    got = inference._direct_native_batch_lock_spec(
        owner, "frontdoor", "http://localhost:8070", request=req
    )
    assert got is not None and got[0] == "frontdoor" and got[2] >= 4
    assert (
        inference._direct_native_batch_lock_spec(
            owner, "architect_general", "http://localhost:8074", request=req
        )
        is None
    )
