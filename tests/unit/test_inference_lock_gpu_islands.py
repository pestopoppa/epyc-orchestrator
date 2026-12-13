"""TD-1d.2b: pure-GPU islands must not serialize on the global CPU lock."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from src.runtime import inference_lock as lock_mod

ISLAND = {
    "frontdoor": "ROCm0",
    "coder_escalation": "ROCm1",
}


def _setup(monkeypatch, tmp_path):
    cfg = SimpleNamespace(paths=SimpleNamespace(tmp_dir=tmp_path))
    monkeypatch.setattr(lock_mod, "get_config", lambda: cfg)
    monkeypatch.setattr(lock_mod, "live_stack_gpu_islands", lambda _p=None: dict(ISLAND))
    monkeypatch.setattr(
        lock_mod,
        "live_stack_lock_role_sets",
        lambda _p=None: (
            frozenset({"frontdoor", "coder_escalation", "architect_general", "cpu_b"}),
            frozenset(),
        ),
    )
    monkeypatch.setenv("ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_S", "1")
    monkeypatch.setenv("ORCHESTRATOR_MAX_LOCK_HOLD_S", "0")
    monkeypatch.delenv("ORCHESTRATOR_INFERENCE_LOCK_FILE", raising=False)
    monkeypatch.delattr(lock_mod, "HEAVY_ROLES", raising=False)
    monkeypatch.delattr(lock_mod, "LIGHT_ROLES", raising=False)


def _hold_concurrently(roles: list[str]) -> None:
    inside = threading.Barrier(len(roles), timeout=5)
    errors: list[BaseException] = []

    def run(role: str) -> None:
        try:
            with lock_mod.inference_lock(role):
                inside.wait()  # all holders must be inside simultaneously
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(r,)) for r in roles]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors, errors


def test_four_frontdoor_and_four_coder_and_cpu_all_concurrent(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    _hold_concurrently(["frontdoor"] * 4 + ["coder_escalation"] * 4 + ["architect_general"])


def test_gpu_islands_not_blocked_by_held_cpu_exclusive(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    with lock_mod.inference_lock("architect_general"):
        _hold_concurrently(["frontdoor"] * 4 + ["coder_escalation"] * 4)


def test_cpu_exclusive_roles_still_serialize(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_S", "0.2")
    with lock_mod.inference_lock("architect_general"):
        with pytest.raises(TimeoutError):
            with lock_mod.inference_lock("cpu_b"):
                pass


def test_explicit_override_keeps_global_lock(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(lock_mod, "HEAVY_ROLES", frozenset({"frontdoor"}))
    monkeypatch.setattr(lock_mod, "LIGHT_ROLES", frozenset())
    monkeypatch.setenv("ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_S", "0.2")
    assert lock_mod._gpu_island_for_role("frontdoor") is None
    with lock_mod.inference_lock("frontdoor"):
        with pytest.raises(TimeoutError):
            with lock_mod.inference_lock("frontdoor"):
                pass
