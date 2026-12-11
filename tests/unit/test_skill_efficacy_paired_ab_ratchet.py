"""EVL14 live null control, persistent high-water scores and rejection-only racing."""

import copy
import math
import random

import pytest

from scripts.autopilot.skill_efficacy_paired_ab import (
    calibrate_null_futility,
    evaluate_partitioned_regression_gate,
    futility_from_prefix,
)


def replay(n=40, historical=40):
    return {
        name: [
            {
                "item_id": f"{name}-{i}",
                "original": i < (0 if name == "target" else historical),
                "candidate": i < (n if name == "target" else historical),
                "fired": i % 2 == 0,
            }
            for i in range(n)
        ]
        for name in ("target", "historical", "cluster_adjacent")
    }


def live(rows, **kwargs):
    defaults = {
        "tau": 0.1,
        "tau_grid": [0, 0.1, 1],
        "aa_noise_floor": 0.01,
        "confirmation": copy.deepcopy(rows),
    }
    return evaluate_partitioned_regression_gate(rows, **(defaults | kwargs))


def test_live_default_and_required_evidence():
    rows = replay()
    assert live(rows)["admitted"]
    for options, reason in [
        ({"aa_noise_floor": None}, "missing_noise_floor"),
        ({"confirmation": None}, "unconfirmed"),
        ({"confirmation": rows}, "unconfirmed"),
        ({"aa_noise_floor": 1}, "within_aa_noise_floor"),
        ({"aa_noise_floor": 1, "require_confirmation": False}, "within_aa_noise_floor"),
    ]:
        result = live(rows, **options)
        assert not result["admitted"]
        assert reason in result["rejection_classes"]
        assert not any(t["admitted"] for t in result["tau_sensitivity"])
    del rows["target"][0]["fired"]
    assert "integration_failure" in live(rows)["rejection_classes"]


def test_confirmation_must_clear_noise_and_exact_test():
    rows = replay()
    rerun = copy.deepcopy(rows)
    for r in rerun["target"][1:]:
        r["candidate"] = False
    result = live(rows, confirmation=rerun, aa_noise_floor=0.025)
    assert not result["admitted"]
    assert {"within_aa_noise_floor", "insignificant_target_gain"} <= set(
        result["rejection_classes"]
    )
    assert result["confirmation"]["status"] == "failed"
    # Positive gain above noise is still insufficient without paired significance.
    assert "insignificant_target_gain" in live(rerun, aa_noise_floor=0)["rejection_classes"]
    shallow_rerun = {name: list(items) for name, items in rows.items()}
    assert "unconfirmed" in live(rows, confirmation=shallow_rerun)["rejection_classes"]


def test_ratchet_rejects_cumulative_tolerated_drift_and_preserves_state():
    rows = replay()
    result = live(rows, target_key="model/profile")
    state = result["ratchet_state"]
    saved = copy.deepcopy(state)
    for r in rows["historical"][:3]:
        r["candidate"] = False
    first = live(rows, ratchet_state=state, target_key="model/profile")
    assert first["admitted"]  # -0.075 within tau
    assert first["ratchet_state"]["model/profile"]["historical"]["best_ever"] == 1
    for r in rows["historical"]:
        r["original"] = r["candidate"]
    for r in rows["historical"][3:6]:
        r["candidate"] = False
    second = live(rows, ratchet_state=first["ratchet_state"], target_key="model/profile")
    assert second["partitions"]["historical"]["delta"] == -0.075
    assert "ratchet_regression" in second["rejection_classes"]
    assert second["ratchet_state"] == state == saved
    assert not any(t["admitted"] for t in second["tau_sensitivity"])
    # A different target has its own initial anchor.
    assert live(rows, ratchet_state=state, target_key="other")["admitted"]


def test_ratchet_tracks_new_best_and_checks_confirmation():
    rows = replay(historical=30)
    for r in rows["historical"][:35]:
        r["candidate"] = True
    first = live(rows)
    state = first["ratchet_state"]
    assert state["default"]["historical"]["best_ever"] == 0.875
    rerun = copy.deepcopy(rows)
    for r in rerun["historical"][30:]:
        r["candidate"] = False
    result = live(rows, confirmation=rerun, ratchet_state=state)
    assert "ratchet_regression" in result["rejection_classes"]
    rows["historical"][0]["item_id"] = "different"
    assert "integration_failure" in live(rows, ratchet_state=state)["rejection_classes"]


def test_fired_delta_is_paired_and_empty_is_unavailable():
    rows = replay(8)
    for i, r in enumerate(rows["target"]):
        r["original"] = i >= 4
        r["candidate"] = i < 6
        r["fired"] = i < 4
    result = live(rows, admission_mode="offline")
    target = result["partitions"]["target"]
    assert target["delta"] == 0.25
    assert target["fired"]["delta"] == 1
    assert target["fired"]["n"] == 4
    assert target["activation"][4] == {"item_id": "target-4", "fired": False}
    for r in rows["target"]:
        r["fired"] = False
    assert live(rows)["partitions"]["target"]["fired"]["delta"] is None
    rows["target"][0]["fired"] = 1
    assert "integration_failure" in live(rows)["rejection_classes"]


def test_null_calibrated_futility_stops_prefix_without_confirmation():
    plan = calibrate_null_futility(40, (10, 20), seed=14)
    assert plan == calibrate_null_futility(40, (10, 20), seed=14)
    rows = replay()
    for r in rows["target"][:10]:
        r.update(original=True, candidate=False)
    prefix = rows["target"][:10]
    assert futility_from_prefix(prefix, plan)["stopped_at"] == 10
    calls = []
    result = live(rows, futility_plan=plan, confirmation=lambda: calls.append(True))
    assert not result["admitted"] and not calls
    assert "futility" in result["rejection_classes"]
    assert result["futility"]["decision_authority"] == "reject_only"
    fresh = replay()
    fresh["target"] = fresh["target"][:5]
    assert "incomplete_replay" in live(fresh, futility_plan=plan)["rejection_classes"]
    assert live(replay(), futility_plan=plan)["admitted"]


@pytest.mark.parametrize("checkpoints", [(), (0,), (40,), (20, 10), (10, 10)])
def test_invalid_futility_plan(checkpoints):
    with pytest.raises(ValueError):
        calibrate_null_futility(40, checkpoints)


def test_seeded_aa_null_false_admission_at_predeclared_alpha():
    # Fixed before simulation: 1000 independent candidates, n=40, alpha=.05.
    # Confirmation is independent; A/A floor=0 deliberately stresses the exact gate.
    alpha, trials, seed = 0.05, 1000, 20261211
    rng = random.Random(seed)
    plan = calibrate_null_futility(40, (10, 20), seed=14)
    admitted = stopped_admitted = naive_admissions = significant_gains = 0
    for _ in range(trials):
        arms = []
        for _replicate in range(2):
            rows = replay()
            for r in rows["target"]:
                r.update(original=bool(rng.getrandbits(1)), candidate=bool(rng.getrandbits(1)))
            arms.append(rows)
        opts = {"confirmation": arms[1], "aa_noise_floor": 0, "alpha": alpha}
        result = live(arms[0], **opts)
        admitted += result["admitted"]
        target = result["partitions"]["target"]
        significant_gains += target["delta"] > 0 and target["p_value_two_sided"] < alpha
        naive_admissions += all(
            sum(r["candidate"] - r["original"] for r in arm["target"]) > 0 for arm in arms
        )
        stopped_admitted += live(arms[0], futility_plan=plan, **opts)["admitted"]
    assert 0 <= admitted / trials <= alpha
    # Predeclared one-sided 95% Hoeffding upper bound, not just the point estimate.
    assert admitted / trials + math.sqrt(math.log(20) / (2 * trials)) <= alpha
    assert 0 < significant_gains / trials <= alpha
    assert naive_admissions / trials > alpha  # reproduces the former warning-only gap
    assert stopped_admitted <= admitted
