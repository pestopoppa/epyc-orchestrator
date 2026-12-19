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
    assert _default_timeout_s() == 240.0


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
