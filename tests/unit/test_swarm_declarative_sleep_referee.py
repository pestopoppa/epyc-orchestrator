import pytest

from src.swarm_bench import (
    BlindedReviewer,
    HiddenStateReferee,
    LatencyForensics,
    Runtime,
    SandboxRefused,
    SpawnDenied,
    load_declarative,
    probe_sandbox,
)

YAML = """
acp_allowlist: [local, gpt2]
agents:
  boss: {budget: 100, permissions: [read, write, spawn]}
  w1: {parent: boss, budget: 40, permissions: [read]}
  w2: {parent: boss, budget: 60, permissions: [read, write], model: gpt2}
"""


def test_load_ok_and_children():
    t = load_declarative(YAML)
    assert t.children("boss") == ["w1", "w2"]


@pytest.mark.parametrize(
    "bad",
    [
        YAML.replace("budget: 60", "budget: 61"),
        YAML.replace("[read, write], model", "[read, exec], model"),
        YAML.replace("model: gpt2", "model: evil"),
    ],
)
def test_fail_closed(bad):
    with pytest.raises(SpawnDenied):
        load_declarative(bad)


def test_terminal_outcomes_and_respawn():
    t = load_declarative(YAML)
    calls = []
    rt = Runtime(t, respawn_hook=lambda a, r: calls.append(a) or True)
    r1 = rt.request("boss", "w1")
    assert rt.close_turn("w1", r1, "hi") == "reply"
    r2 = rt.request("boss", "w1")
    assert rt.close_turn("w1", r2, None) == "no_answer_receipt"
    r3 = rt.request("boss", "w2")
    assert rt.agent_died("w2", "oom") == ["failure_notice"]
    assert calls == ["w2"] and not rt.open_requests
    assert rt.resolve(r3, "reply") == "failure_notice"


def test_sleep_releases_slot_and_wakes():
    rt = Runtime(load_declarative(YAML), slots=1)
    assert rt.acquire_slot("w1")
    assert not rt.acquire_slot("w2")
    rt.sleep_until_mail("w1")
    assert rt.acquire_slot("w2")
    rt.held.discard("w2")
    assert rt.deliver("w1", "ping")
    kinds = [e["kind"] for e in rt.log.replay("w1")]
    assert kinds == ["sleep", "mail", "wake"]
    with pytest.raises(SpawnDenied):
        rt.charge("w1", 41)
    rt.log.steer("w1", "stop")
    assert rt.log.pending_steers("w1") == ["stop"]


def test_referee_rejects_spoof():
    ref = HiddenStateReferee("tok")
    assert ref.guess(ref.stamp("a"), 42) == {"ok": True, "caller": "a", "correct": True}
    assert not ref.guess(("a", "bad"), 42)["ok"]
    assert not ref.guess(ref.stamp("a"), 42, claimed_identity="b")["ok"]


def test_sandbox_fail_closed():
    with pytest.raises(SandboxRefused):
        probe_sandbox({"NEURAL_SWARMS_SANDBOX": "required"}, which=lambda _: None)
    assert probe_sandbox({}, which=lambda _: None)["sandboxed"] is False


def test_blinded_review_and_latency():
    r = BlindedReviewer(seed=1)
    alias = r.blind(["a", "b"])
    assert sorted(alias.values()) == ["team-0", "team-1"]
    out = r.review("a", ["bad rule 3 line 9 broken", "vague"])
    assert len(out["accepted"]) == 1 and out["rejected"] == ["vague"]
    assert r.unblind(alias["a"]) == "a"
    f = LatencyForensics()
    f.sent_at(1, 1.0)
    f.sent_at(2, 2.0)
    f.received_at(1, 1.5)
    assert f.report()["undelivered"] == [2] and f.report()["max"] == 0.5
