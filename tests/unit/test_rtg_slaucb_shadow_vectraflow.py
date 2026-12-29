import json

import numpy as np
import pytest

from src.routing.sla_ucb_replay import p99_select_ms, replay_pooled, replay_sweep
from src.routing.sla_ucb_shadow import (
    HEADS, Candidate, Descriptor, RequestGuards, SlaUcbShadow, shadow_enabled,
)
from src.routing.vectraflow_contract import JevAdapter, Rejection, StandingFilterMonitor

D0 = Descriptor(quality_floor=-9, on_time_floor=-9, reliability_floor=-9)


def test_default_off(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_SLA_UCB_SHADOW", raising=False)
    assert shadow_enabled() is False
    s = SlaUcbShadow(4)
    assert s.select([Candidate("a", np.ones(4))], Descriptor()).status == "disabled"
    monkeypatch.setenv("ORCHESTRATOR_SLA_UCB_SHADOW", "1")
    assert shadow_enabled() is True


def test_sherman_morrison_parity():
    rng = np.random.default_rng(1)
    p, lam = 12, 2.0
    s = SlaUcbShadow(p, lam=lam, enabled=True)
    V = lam * np.eye(p)
    B = np.zeros((p, 4))
    for _ in range(200):
        x = rng.normal(size=p)
        y = rng.uniform(size=4)
        s.update(x, dict(zip(HEADS, y)))
        V += np.outer(x, x)
        B += np.outer(x, y)
    assert np.allclose(s.vinv, np.linalg.inv(V), atol=1e-9)
    assert np.allclose(s.theta, np.linalg.solve(V, B), atol=1e-9)


def test_partial_update_rejected():
    with pytest.raises(ValueError):
        SlaUcbShadow(3, enabled=True).update(np.ones(3), {"quality": 1.0})


def _trained(p=4):
    s = SlaUcbShadow(p, lam=0.01, beta=1.0, enabled=True)
    good, risky = np.eye(p)[0], np.eye(p)[1]
    for _ in range(300):
        s.update(good, {"quality": .8, "on_time": .95, "token_cost": .2, "reliability": .95})
    s.update(risky, {"quality": .95, "on_time": .9, "token_cost": .2, "reliability": .95})
    return s, good, risky


def test_lcb_certifies_and_rejects_uncertain():
    s, good, risky = _trained()
    d = s.select([Candidate("good", good), Candidate("risky", risky)], Descriptor(on_time_floor=.85))
    assert d.status == "certified" and d.role == "good" and d.certified == ["good"]
    s.beta = 0.0  # mean-gate would certify risky (higher mean quality)
    assert s.select([Candidate("good", good), Candidate("risky", risky)], Descriptor(on_time_floor=.85)).role == "risky"


def test_ucb_ceiling_and_safe_fallback_and_abstain():
    s, good, risky = _trained()
    c = [Candidate("good", good), Candidate("risky", risky)]
    d = s.select(c, Descriptor(token_cost_ceiling=0.05), safe_baseline="good")
    assert d.status == "safe_baseline" and d.role == "good"
    assert s.select(c, Descriptor(token_cost_ceiling=0.05)).status == "abstain"
    # baseline outside guard-admissible pool is not used
    assert s.select(c, Descriptor(token_cost_ceiling=0.05), safe_baseline="zzz").status == "abstain"


def test_hard_guards_never_bypassed():
    s, good, risky = _trained()
    c = [Candidate("good", good), Candidate("vis", risky, vision=True), Candidate("lc", risky, long_context=True)]
    d = s.select(c, D0, RequestGuards(explicit_role="forced"))
    assert (d.role, d.status) == ("forced", "guard_explicit")
    d = s.select(c, D0, RequestGuards(needs_vision=True), safe_baseline="good")
    assert d.role == "vis"
    d = s.select(c, D0, RequestGuards(needs_long_context=True))
    assert d.role == "lc"
    d = s.select([Candidate("good", good)], D0, RequestGuards(needs_vision=True), safe_baseline="good")
    assert d.status == "guard_empty" and d.role is None


def test_p99_under_1ms_single_core():
    assert p99_select_ms(k=12, dim=36, iters=2000) <= 1.0


def test_paired_ci_reduces_on_time_misses():
    r = replay_pooled(range(10))
    assert r.rounds > 1000
    assert r.mean_diff > 0 and r.ci_low > 0, r
    assert r.mean_gate_misses > r.sla_misses
    assert all(x.mean_diff >= 0 for x in replay_sweep(range(3)))


def _stream(n=6, **over):
    out = []
    for i in range(n):
        r = {"seq": i, "frame_id": f"f{i}", "model_id": "m", "checkpoint": "c",
             "polarity": "higher_is_alert", "scores": {"a": i / 10, "b": 0.0}}
        r.update(over)
        out.append(json.dumps(r))
    return out


def _mon():
    return StandingFilterMonitor(JevAdapter("m", "c", ("a", "b"), "higher_is_alert"), "a", 0.3)


def test_vectraflow_happy_and_advisory():
    m = _mon().replay(_stream())
    assert m.alerts == [3, 4, 5] and m.cursor == 5 and not m.halted and m.advisory
    assert not hasattr(m, "route")


def test_crash_replay_idempotent():
    full = _mon().replay(_stream())
    m = _mon().replay(_stream()[:4])  # crash after 4
    m.replay(_stream())  # replay from start
    assert (m.alerts, m.cursor) == (full.alerts, full.cursor)


@pytest.mark.parametrize("raw,reason", [
    ("{not json", "malformed_json"), ("[1]", "not_object"),
    (json.dumps({"seq": "x"}), "bad_seq"),
    (_stream(model_id="other")[0], "identity_mismatch"),
    (_stream(polarity="lower_is_alert")[0], "polarity_mismatch"),
    (_stream(part={"idx": 0, "total": 2})[0], "partial_frame"),
    (_stream(scores={"a": 1.0})[0], "candidate_mismatch"),
    (_stream(scores={"a": "x", "b": 0})[0], "bad_score"),
    (_stream(scores={"a": float("nan"), "b": 0})[0].replace("NaN", "NaN"), "bad_score"),
    (_stream(frame_id="")[0], "missing_fields"),
])
def test_fail_closed_rejections(raw, reason):
    m = _mon()
    m.feed(raw)
    assert m.halted and m.rejections[0].reason == reason and m.cursor == -1
    m.feed(_stream()[0])  # stays halted
    assert m.cursor == -1


def test_seq_gap_halts_and_truncated_tail():
    m = _mon()
    s = _stream()
    m.replay([s[0], s[2]])
    assert m.halted and m.rejections[0].reason == "seq_gap" and m.cursor == 0
    m2 = _mon().replay(s[:2] + [s[2][:-7]])  # torn final record
    assert m2.halted and m2.cursor == 1
    assert isinstance(JevAdapter("m", "c", ("a", "b"), "higher_is_alert").parse(b"\xff\xfe"), Rejection)
