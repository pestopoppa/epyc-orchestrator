"""Offline tests: RAS 1-SE keep rule + GEPA omni protocol."""

import threading

import pytest

from scripts.autopilot.lexicographic_selection import (
    LexicographicCandidate,
    check_shuffled_target_memorization,
    compare_lexicographic,
    ras_1se_keep_decision,
    ras_capped_composite,
    run_ras_preflight_checklist,
)
from scripts.autopilot.species.gepa_optimizer import (
    AtomicEvalSlotReservation,
    BestOfNEngine,
    GepaOmniEngine,
    OmniResult,
    OmniTask,
)


def _c(q):
    return LexicographicCandidate(1, q, 1.0, 1.0, 1.0)


def test_backward_compat_no_se():
    assert compare_lexicographic(_c(0.52), _c(0.5)).accepted


def test_1se_blocks_noisy_promotion():
    d = compare_lexicographic(_c(0.52), _c(0.5), se_candidate=0.03, se_incumbent=0.03)
    assert not d.accepted and d.tier_decided == "quality_1se"
    assert compare_lexicographic(_c(0.6), _c(0.5), se_candidate=0.02, se_incumbent=0.02).accepted
    assert not ras_1se_keep_decision(0.01, se_paired=0.02)["keep"]


def test_capped_composite():
    assert ras_capped_composite(5.0, 0.4, 3.0) == 0.4
    assert ras_capped_composite(5.0, 4.0, 3.0) == 1.2


def test_shuffled_guard():
    assert check_shuffled_target_memorization(0.9, [0.85, 0.8, 0.9, 0.88])["flagged"]
    assert not check_shuffled_target_memorization(0.9, [0.1, 0.05, 0.12, 0.08])["flagged"]
    assert check_shuffled_target_memorization(0.9, [0.0])["flagged"]


def test_preflight():
    ok = dict(seed=1, train_ids=[1], heldout_ids=[2], se=0.1, gates={"D": 1.0}, n_runs=2)
    assert run_ras_preflight_checklist(ok)["ok"]
    bad = run_ras_preflight_checklist({"train_ids": [1], "heldout_ids": [1]})
    assert {"missing_seed", "split_leakage", "missing_se", "missing_gates"} <= set(bad["problems"])


def _eval(text):
    return min(1.0, len(text) / 10)


def test_gepa_engine_ceiling():
    r = GepaOmniEngine(lambda t, task: t + "xx").run(
        OmniTask("ab", "len"), _eval, AtomicEvalSlotReservation(50)
    )
    assert isinstance(r, OmniResult) and r.saturation_status == "saturated_ceiling"


def test_best_of_n_and_budget_exhaustion():
    r = BestOfNEngine(lambda t, i: "a" * i, n=5).run(
        OmniTask("", "len"), _eval, AtomicEvalSlotReservation(3)
    )
    assert r.n_evals == 3 and r.saturation_status == "budget_exhausted"


def test_floor_status():
    r = BestOfNEngine(lambda t, i: "", n=2).run(
        OmniTask("", "len"), _eval, AtomicEvalSlotReservation(5)
    )
    assert r.saturation_status == "saturated_floor"


def test_invalid_status():
    with pytest.raises(ValueError):
        OmniResult("x", 0.0, saturation_status="bogus")


def test_slot_rollback_and_no_oversubscription():
    s = AtomicEvalSlotReservation(2)
    with pytest.raises(ValueError), s.reserve(1):
        raise ValueError
    assert s.available == 2 and s.committed == 0
    granted = []

    def worker():
        try:
            with s.reserve(1) as commit:
                commit(1)
                granted.append(1)
        except RuntimeError:
            pass

    ts = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(granted) == 2 and s.committed == 2
