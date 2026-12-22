"""Wave CQ: Phase-A / region-lock budgets must not undercut a 600s caller."""

import importlib

import src.api.routes.chat_delegation_config as dcfg
from src.runtime.cpu_region_lock import _default_timeout_s


def _clamp(request_deadline_s, now=0.0, tail=15.0):
    """Mirror chat_delegation deadline clamp (tail only if >60s of runway)."""
    budget = max(180.0, dcfg.PHASE_A_CPU_MIN_SECONDS + 120.0)
    deadline = now + budget
    t = tail if (request_deadline_s - now) > 60.0 else 0.0
    return min(deadline, request_deadline_s - t) - now


def test_defaults(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_S", raising=False)
    assert dcfg.PHASE_A_CPU_MIN_SECONDS == 480.0
    assert _default_timeout_s() == 450.0


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_S", "123")
    assert _default_timeout_s() == 123.0
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_PHASE_A_MIN_SECONDS", "200")
    try:
        assert importlib.reload(dcfg).PHASE_A_CPU_MIN_SECONDS == 200.0
    finally:
        monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_PHASE_A_MIN_SECONDS")
        importlib.reload(dcfg)


def test_600s_caller_allows_full_phase_a():
    assert _clamp(600.0) >= 480.0


def test_short_caller_still_clamps():
    assert _clamp(180.0) <= 165.0
def test_inference_lock_and_stack_defaults_aligned_to_450(monkeypatch):
    from pathlib import Path
    from src.runtime import inference_lock

    for k in (
        "ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_S",
        "ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_EXCLUSIVE_S",
        "ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_SHARED_S",
    ):
        monkeypatch.delenv(k, raising=False)
    assert inference_lock._lock_timeout_s(shared=False) == 450.0
    assert inference_lock._lock_timeout_s(shared=True) == 450.0
    stack_src = Path("scripts/server/orchestrator_stack.py").read_text()
    assert 'env.setdefault("ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_EXCLUSIVE_S", "450")' in stack_src
    assert 'env.setdefault("ORCHESTRATOR_INFERENCE_LOCK_TIMEOUT_SHARED_S", "450")' in stack_src
