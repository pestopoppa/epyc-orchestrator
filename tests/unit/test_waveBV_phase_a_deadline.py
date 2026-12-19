"""Phase-A deadline floor for CPU architect roles."""

from src.api.routes import chat_delegation_config as dcfg


def test_phase_a_defaults():
    assert dcfg.PHASE_A_BUDGET_FRACTION == 0.85
    assert dcfg.PHASE_A_CPU_MIN_SECONDS == 300.0


def test_phase_a_env_parse(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_PHASE_A_BUDGET_FRACTION", "0.7")
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_PHASE_A_MIN_SECONDS", "bad")
    assert dcfg._env_float("ORCHESTRATOR_ARCHITECT_PHASE_A_BUDGET_FRACTION", 0.85) == 0.7
    assert dcfg._env_float("ORCHESTRATOR_ARCHITECT_PHASE_A_MIN_SECONDS", 300.0) == 300.0


def test_cpu_floor_exceeds_old_cutoff():
    budget = max(180.0 * dcfg.PHASE_A_BUDGET_FRACTION, dcfg.PHASE_A_CPU_MIN_SECONDS)
    assert budget >= 300.0 > 99.0
