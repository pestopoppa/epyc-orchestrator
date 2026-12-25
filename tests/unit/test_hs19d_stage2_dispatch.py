from src.graph.stage2_scheduled_dispatch import ENV_FLAG, dispatch, is_stage2_dispatch_enabled


def test_default_off(monkeypatch):
    monkeypatch.delenv(ENV_FLAG, raising=False)
    assert is_stage2_dispatch_enabled() is False
    r = dispatch("x")
    assert r.decision == "direct" and r.fallback_reason == "flag_off" and r.stages == []


def test_front_door_a(monkeypatch):
    monkeypatch.setenv(ENV_FLAG, "1")
    r = dispatch("x", planner=lambda q: ["a", "b"], free_slots=4)
    assert r.stages == ["gate", "plan", "size", "select", "aggregate"]
    assert r.decision == "dispatch" and r.wave_size == 2


def test_front_door_b(monkeypatch):
    monkeypatch.setenv(ENV_FLAG, "1")
    r = dispatch(subtasks=["a"], front_door="B", free_slots=3)
    assert r.stages == ["size", "select", "aggregate"]


def test_gate_decline(monkeypatch):
    monkeypatch.setenv(ENV_FLAG, "1")
    r = dispatch("x", gate=lambda q: False, free_slots=4)
    assert r.stages == ["gate"] and r.fallback_reason == "gate_declined"


def test_wave_cap_and_aggregate(monkeypatch):
    monkeypatch.setenv(ENV_FLAG, "1")
    r = dispatch(subtasks=list("abcdef"), front_door="B", free_slots=10, max_wave=3,
                 worker=lambda s, role: s.upper(), aggregator=lambda rs: "".join(rs))
    assert r.wave_size == 3 and r.deferred == 3 and r.result == "ABC"
