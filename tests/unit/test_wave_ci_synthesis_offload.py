"""Wave CI-1: proactive congested synthesis offload + reactive timeout rescue."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_config import synthesis_queue_offload_depth

CLEAN = "Clean specialist answer: 42."
INVEST = '{"mode":"investigate","brief":"b","delegate_to":"coder_escalation","delegate_mode":"react"}'
ENV_OFFLOAD = "ORCHESTRATOR_DELEGATION_SYNTHESIS_QUEUE_OFFLOAD_DEPTH"
ENV_FAST = "ORCHESTRATOR_DELEGATION_FAST_SYNTHESIS_FALLBACK"


def _run(monkeypatch, *, depth=0, remaining=300.0, fail_primary=False):
    monkeypatch.setattr(
        "src.runtime.cpu_region_lock.get_role_queue_depth",
        lambda role: {"active": depth, "waiting": 0, "total": depth},
    )
    monkeypatch.setattr(
        "src.registry.stack_priors_reader.live_stack_role_records",
        lambda: {"architect_critic": {}},
    )
    roles = []

    def fake_decision(prompt, question, primitives, role, registry, **kw):
        if kw.get("synthesis"):
            roles.append(role)
            if fail_primary and role != "architect_critic":
                return (None, 0, 0, "deadline_exceeded", "InBandError; admission_queue_timeout")
            return ('{"mode":"direct","answer":"SYNTH"}', 1, 0, None)
        return (INVEST, 0, 0, None)

    monkeypatch.setattr(delegation, "_run_architect_decision", fake_decision)
    monkeypatch.setattr(delegation, "_min_synthesis_remaining_s", lambda role: 0.0)
    cached = SimpleNamespace(report=CLEAN, full_report=CLEAN, report_handle=None, age_seconds=0.0)
    cache = MagicMock()
    cache.make_key.return_value = "k"
    cache.get.return_value = cached
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    prims = MagicMock()
    prims.get_request_deadline_s.return_value = time.perf_counter() + remaining
    prims.total_tokens_generated = 0
    out, stats = delegation._architect_delegated_answer(
        "What is 6*7?",
        "",
        prims,
        SimpleNamespace(tool_registry=None),
        max_loops=2,
        force_response_on_cap=True,
    )
    return out, stats, roles


def test_offload_depth_helper(monkeypatch):
    monkeypatch.delenv(ENV_OFFLOAD, raising=False)
    assert synthesis_queue_offload_depth() == 2
    monkeypatch.setenv(ENV_OFFLOAD, "0")
    assert synthesis_queue_offload_depth() == 0
    monkeypatch.setenv(ENV_OFFLOAD, "-3")
    assert synthesis_queue_offload_depth() == 0
    monkeypatch.setenv(ENV_OFFLOAD, "4")
    assert synthesis_queue_offload_depth() == 4


def test_proactive_offload_when_congested(monkeypatch):
    monkeypatch.delenv(ENV_OFFLOAD, raising=False)
    out, stats, roles = _run(monkeypatch, depth=2)
    assert roles[0] == "architect_critic"
    assert stats["fast_synthesis_reason"] == "queue_congested"
    assert out == "SYNTH"


def test_uncongested_keeps_architect(monkeypatch):
    monkeypatch.delenv(ENV_OFFLOAD, raising=False)
    out, stats, roles = _run(monkeypatch, depth=1)
    assert roles[0] == "architect_general"
    assert "fast_synthesis_reason" not in stats


def test_offload_disabled_by_env(monkeypatch):
    monkeypatch.setenv(ENV_OFFLOAD, "0")
    _, stats, roles = _run(monkeypatch, depth=5)
    assert roles[0] == "architect_general"
    assert "fast_synthesis_reason" not in stats


def test_reactive_timeout_rescue(monkeypatch):
    monkeypatch.delenv(ENV_FAST, raising=False)
    out, stats, roles = _run(monkeypatch, depth=0, fail_primary=True)
    assert roles == ["architect_general", "architect_critic"]
    assert stats["fast_synthesis_reason"] == "timeout_rescue"
    assert stats["fast_synthesis_fallback"] is True
    assert out == "SYNTH"


def test_rescue_skipped_when_flag_off(monkeypatch):
    monkeypatch.setenv(ENV_FAST, "0")
    _, stats, roles = _run(monkeypatch, fail_primary=True)
    assert "architect_critic" not in roles
    assert stats.get("fast_synthesis_reason") != "timeout_rescue"


def test_rescue_skipped_when_under_15s(monkeypatch):
    monkeypatch.delenv(ENV_FAST, raising=False)
    _, stats, roles = _run(monkeypatch, remaining=8.0, fail_primary=True)
    assert "architect_critic" not in roles
    assert stats.get("fast_synthesis_reason") != "timeout_rescue"
