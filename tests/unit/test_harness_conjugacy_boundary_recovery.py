import pytest

from src.repl_environment.conjugacy_boundary import (
    BranchPointReplayExecutor, ConjugacyCheckpointEnvelope, HostConsumption,
    ImmutableHostControls, audit_sandbox_boundary)


def _controls():
    return ImmutableHostControls({"max_calls": 3, "allow": ["a", "b"], "nested": {"rate": {"rps": 5}}})


def test_controls_reject_mutation():
    c = _controls()
    with pytest.raises(TypeError):
        c["nested"]["rate"]["rps"] = 99
    with pytest.raises(TypeError):
        c.view()["max_calls"] = 0
    with pytest.raises(AttributeError):
        c._data = {}
    with pytest.raises(AttributeError):
        c["allow"].append("evil")
    assert c["allow"] == ("a", "b")


def test_audit_clean_and_aliasing():
    c = _controls()
    g = {"scratch": [1, {"x": 2}], "n": 1}
    a = audit_sandbox_boundary(g, {}, c)
    assert a.ok and "globals['scratch']" in a.mutable_paths
    leaked = audit_sandbox_boundary({"h": c, "v": c.view()}, None, c)
    assert not leaked.ok and len(leaked.violations) >= 2
    mut = {"limits": {"max": 1}}
    assert not audit_sandbox_boundary({"lim": mut}, None, c, protected=(mut,)).ok
    holder = type("H", (), {})()
    holder.inner = [c]
    assert not audit_sandbox_boundary({"h": holder}, None, c).ok


def test_agent_cannot_replenish_consumption():
    c = _controls()
    h = HostConsumption(c)
    for _ in range(3):
        assert h.consume("max_calls")
    assert not h.consume("max_calls")
    state = {"remaining_observed": 3}  # agent-side observation; restoring it grants nothing
    assert state["remaining_observed"] == 3 and h.remaining("max_calls") == 0
    assert not h.consume("max_calls")


def test_envelope_roundtrip_and_tamper():
    ex = BranchPointReplayExecutor("bp1", "enc-v1")
    ex.call("k", lambda: {"ok": 1})
    env = ex.checkpoint({"vars": {"x": [1, 2]}}, {"type": "t"})
    back = ConjugacyCheckpointEnvelope.restore(env.save())
    assert back == env and back.encoder_identity == "enc-v1" and back.digest() == env.digest()
    assert back.save() == env.save()
    tampered = env.save().replace("enc-v1", "enc-v2")
    with pytest.raises(ValueError):
        ConjugacyCheckpointEnvelope.restore(tampered)


def test_replay_reuses_committed_side_effects():
    calls = []

    def send(x):
        calls.append(x)
        return {"sent": x}

    ex = BranchPointReplayExecutor("bp", "enc")
    assert ex.call("m1", send, "a") == {"sent": "a"}
    env = ConjugacyCheckpointEnvelope.restore(ex.checkpoint({"pc": 1}).save())
    r = BranchPointReplayExecutor.from_checkpoint(env)
    assert r.call("m1", send, "a") == {"sent": "a"}
    assert r.call("m2", send, "b") == {"sent": "b"}
    assert calls == ["a", "b"] and r.encoder_identity == "enc"
    r2 = BranchPointReplayExecutor.from_checkpoint(r.checkpoint({"pc": 2}))
    r2.call("m2", send, "b")
    assert calls == ["a", "b"] and r2.invocations == 0
