import time

from scripts.autopilot import controller_io, planner_coordinator as pc


def test_draft_circuit_open_does_not_block_critic():
    state = {"codex": {"circuit_open_until": time.time() + 600, "failures": 2}}
    assert pc._circuit_is_open(state, "codex") is True
    assert pc._circuit_is_open(state, pc._critic_key("codex")) is False


def test_critic_failures_do_not_trip_draft():
    state: dict = {}
    s = pc.PlannerSettings(circuit_failures=2)
    for _ in range(2):
        pc._mark_failure(state, pc._critic_key("codex"), s)
    assert pc._circuit_is_open(state, pc._critic_key("codex"))
    assert not pc._circuit_is_open(state, "codex")


def test_scalar_wrapper_with_confidence_unwraps():
    a = {"type": "x", "turns": {"value": 10, "confidence": 0.9, "source": "llm"}}
    assert controller_io._unwrap_planner_scalar_params(a)["turns"] == 10
