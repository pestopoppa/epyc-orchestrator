"""AP-EVIMAP-RERUN-GATE-AND-CREDIT-1: pure fixtures, shadow flag off by default."""

from __future__ import annotations

import copy

import bsv2_accept_rigor as rig  # noqa: E402
from src.autopilot_core import evimap_gate as eg  # noqa: E402


def test_upstream_pin_not_fabricated():
    assert eg.EVIMAP_UPSTREAM_REPO == "EviMap/EviMap"
    assert eg.EVIMAP_UPSTREAM_REF_COMMIT == "7ce12395a216fe863c8a87e07a9f91167bd4b960"  # w1 doc records no hash; 3ba9f866 is intake-5182
    assert eg.EVIMAP_PROVENANCE["commit_status"] == "pinned_upstream_head"


def test_buckets_and_edges():
    h = eg.EviMapHistoryMap()
    for _ in range(2):
        h.record("a", True)
        h.record("f", False)
    h.record("one", True)  # 1 trial: not unanimous-stable
    for ok in (True, False):
        h.record("m", ok)  # p=0.5 flaky
    for ok in (True, True, True, False):
        h.record("lean", ok)  # p=0.7 -> frontier
    assert eg.smoothed_pass_rate(1, 2) == 0.5
    assert [h.classify(i) for i in ("a", "f", "one", "m", "lean")] == [
        "always_pass", "always_fail", "frontier", "flaky", "frontier"]
    assert h.classify("never_seen") == "frontier"
    h2 = eg.EviMapHistoryMap(flaky_high=0.7)
    for ok in (True, True, True, False):
        h2.record("lean", ok)
    assert h2.classify("lean") == "flaky"  # inclusive edge


def test_deterministic_tie_break():
    h = eg.EviMapHistoryMap()
    for i in ("z", "b", "a"):
        h.record(i, True)
        h.record(i, False)
    assert h.ranked() == ["a", "b", "z"] == eg.EviMapHistoryMap.ranked(h)
    assert h.summary()["buckets"]["flaky"] == 3


def test_top_candidate_only_frozen_parent():
    parent = {f"q{i}": i < 2 for i in range(6)}
    calls = []

    def rerun(c, qids):
        calls.append((c["id"], qids))
        return {q: True for q in qids}

    cands = [
        {"id": "lo", "score": 1, "outcomes": {q: True for q in parent}},
        {"id": "hi", "score": 5, "outcomes": {q: True for q in parent}},
        {"id": "hi", "score": 5, "outcomes": {}},
    ]
    before = copy.deepcopy(parent)
    v = eg.select_and_rerun_top_candidate(cands, parent, rerun, accept_qids=["q1", "q2", "q3", "q9"])
    assert len(calls) == 1 and calls[0] == ("hi", ["q1", "q2", "q3"])  # matched only, no q9
    assert parent == before and v["reruns"] == 1 and v["keep"] and v["g2"] == 2
    bad = eg.select_and_rerun_top_candidate(cands[:1], parent, lambda c, q: {x: False for x in q})
    assert not bad["keep"]
    assert eg.select_and_rerun_top_candidate([], parent, rerun)["decision"] == "no_candidate"


def test_credit_requires_repeated_reversals():
    prior = {"x": [False, False], "y": [False, True], "z": [False]}
    one = eg.evaluate_bugfix_credit(prior, [{"x": True, "y": True, "z": True}, {"x": False}])
    assert one["credited"] == [] and "reversals_1_lt_2" in one["denied"]["x"]
    two = eg.evaluate_bugfix_credit(prior, [{"x": True, "y": True, "z": True}] * 2)
    assert two["credited"] == ["x"]  # y mixed history, z too little history
    assert set(two["denied"]) == {"y", "z"}


def _args():
    h = eg.EviMapHistoryMap()
    h.record("q", True)
    return dict(history=h, candidates=[{"id": "c", "score": 1, "outcomes": {"q": True}}],
                parent_baseline={"q": False}, rerun_fn=lambda c, q: {"q": True},
                prior_parent_outcomes={}, candidate_runs=[])


def test_flag_off_isolation(monkeypatch):
    monkeypatch.delenv(rig.ENV_EVIMAP_SHADOW, raising=False)
    assert rig.ENV_EVIMAP_SHADOW == "AUTOPILOT_EVIMAP_SHADOW" and not rig.evimap_shadow_enabled()
    monkeypatch.setenv(rig.ENV_EVIMAP_SHADOW, "0")
    assert not rig.evimap_shadow_enabled()
    rec = {"accept": False, "blockers": ["x"]}
    snap = copy.deepcopy(rec)
    assert rig.attach_evimap_shadow(rec, **_args()) == snap
    monkeypatch.setenv(rig.ENV_EVIMAP_SHADOW, "1")
    out = rig.attach_evimap_shadow(rec, **_args())
    assert out["accept"] is False and out["blockers"] == ["x"] and out["evimap_shadow"]["rerun"]["reruns"] == 1
    st = rig.new_state()
    stc = copy.deepcopy(st)
    rig.attach_evimap_shadow({}, **_args())
    assert st == stc
