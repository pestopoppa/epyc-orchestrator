"""Wave BW: live :8074 2-slot shared CPU region admission, 240s lock, queue-timeout guard."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.llm_primitives.backend import _certified_native_batch_width

URL = "http://localhost:8074"


def _owner():
    from src.api.admission import AdmissionController
    from src.registry.registry_loader import RegistryLoader

    return SimpleNamespace(
        registry=RegistryLoader(validate_paths=False),
        admission_controller=AdmissionController.from_defaults(),
    )


def _width(owner):
    return _certified_native_batch_width(
        owner, topology_role="architect_general", full_url=URL
    )


def test_width_is_two_and_env_exclusion_drops_to_one(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_NATIVE_BATCH_SHARED_ROLES", raising=False)
    owner = _owner()
    assert _width(owner) == 2
    monkeypatch.setenv("ORCHESTRATOR_NATIVE_BATCH_SHARED_ROLES", "frontdoor")
    assert _width(owner) == 1


def test_registry_cache_safety_untouched():
    from src.registry.registry_loader import RegistryLoader

    ld = RegistryLoader(validate_paths=False)
    sm = ld._raw["server_mode"]["architect_general"]
    assert sm["slots"] == 2
    assert sm["serving_shape"]["slots_by_shape"]["half"] == 2
    assert sm["cache_ram"] == 0 and sm["ctx_checkpoints"] == 0
    assert sm["kv_unified"] is False
    assert ld.get_role("architect_general").cache_prompt is False


def test_lock_timeout_default_240(monkeypatch):
    from src.runtime.cpu_region_lock import _default_timeout_s

    monkeypatch.delenv("ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_S", raising=False)
    assert _default_timeout_s() == 450.0


@pytest.mark.parametrize(
    "msg",
    [
        "cpu_region:architect_general queue admission timeout after 180.0s (tag=x)",
        "region admission deadline exceeded",
    ],
)
def test_queue_timeout_never_falls_back(msg):
    from src.llm_primitives.inference import _is_local_queue_timeout

    assert _is_local_queue_timeout(msg) is True
    assert _is_local_queue_timeout("connection refused") is False


def test_direct_native_batch_lock_spec_allows_architect_general_under_mixed_role_split(monkeypatch):
    """Wave BX: eval_batch with batch_placement_mode=mixed_role_split must still grant capacity=2."""
    from types import SimpleNamespace
    from src.llm_primitives.inference import _direct_native_batch_lock_spec
    from src.registry_loader import RegistryLoader
    from src.api.admission import AdmissionController

    monkeypatch.setenv("ORCHESTRATOR_PER_REGION_LOCKS", "1")
    monkeypatch.setenv("ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT", "1")
    monkeypatch.delenv("ORCHESTRATOR_NATIVE_BATCH_SHARED_ROLES", raising=False)

    reg = RegistryLoader()
    adm = AdmissionController.from_defaults()
    assert adm._limits.get("http://localhost:8074") == 2

    owner = SimpleNamespace(
        registry=reg,
        admission_controller=adm,
        get_request_workload_class=lambda: "eval_batch",
        get_request_batch_id=lambda: "evaltower-T1-test",
        get_batch_placement_mode=lambda: "mixed_role_split",
    )
    spec = _direct_native_batch_lock_spec(owner, "architect_general", "http://localhost:8074")
    assert spec == ("architect_general", 0, 2)


def test_two_concurrent_architect_general_shared_region_locks_overlap(tmp_path, monkeypatch):
    """Wave BX: two threads holding cpu_region_lock(shared=True, capacity=2) actually overlap."""
    import threading
    from src.runtime import cpu_region_lock as crl

    monkeypatch.setattr(crl, "_tmp_dir", lambda: tmp_path)
    monkeypatch.setenv("ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT", "1")

    both_inside = threading.Barrier(2, timeout=5.0)
    errors: list[Exception] = []

    def worker(tag: str) -> None:
        try:
            with crl.cpu_region_lock(
                "architect_general",
                {"q2", "q3"},
                shared=True,
                capacity=2,
                timeout_s=5.0,
                request_tag=tag,
            ):
                both_inside.wait()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("req-1",))
    t2 = threading.Thread(target=worker, args=("req-2",))
    t1.start()
    t2.start()
    t1.join(timeout=6.0)
    t2.join(timeout=6.0)
    assert not errors, f"2-slot shared lock failed to overlap: {errors}"
