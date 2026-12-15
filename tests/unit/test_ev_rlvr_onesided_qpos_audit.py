import json
from types import SimpleNamespace

import pytest

from src.autopilot_core.rlvr_onesided_audit import (
    TRUSTED_NEGATIVE,
    UNKNOWN,
    UNLABELED_PASS,
    audit_log,
    audit_q_pos,
    classify,
)
from src.autopilot_core.rlvr_tiers import rlvr_reward_from_result


@pytest.mark.parametrize("quality,expected", [(3.0, UNLABELED_PASS), (1.0, TRUSTED_NEGATIVE)])
def test_t0_rewards(quality, expected):
    reward = rlvr_reward_from_result(SimpleNamespace(tier=0, quality=quality, reliability=1.0))
    assert classify(reward) == expected


def test_missing_or_continuous_is_unknown():
    assert (
        classify(rlvr_reward_from_result(SimpleNamespace(tier=0, quality=None, reliability=1)))
        == UNKNOWN
    )
    assert classify({"tier": 1, "reward_signal": "calibrated_continuous", "reward": 0.9}) == UNKNOWN
    assert classify({}) == UNKNOWN


@pytest.mark.parametrize(
    "row",
    [
        {"verifier_pass": False},
        {"search_evo_verdict": "INVALIDATE", "verifier_pass": True},
        {"eval_details": {"invalidated": True, "rlvr_reward": {"verifier_pass": True}}},
        {"failure_analysis": "VIOLATIONS: INVALIDATE: repair infrastructure"},
    ],
)
def test_negative_overrides_pass(row):
    assert classify(row) == TRUSTED_NEGATIVE


def test_qpos_wilson_and_exclusion():
    rows = [{"verifier_pass": True, "true_fail": i < 10} for i in range(100)]
    rows.append({"verifier_pass": False, "true_fail": True})
    result = audit_q_pos(rows)
    assert result["gold_n"] == 100
    assert result["q_pos"] == pytest.approx(0.1)
    assert result["q_pos_ub95"] == pytest.approx(0.174367, abs=1e-6)
    assert result["verdict"] == "RL_USE_BLOCKED"


def test_insufficient_gold_and_empty_fail_closed():
    assert audit_q_pos([])["q_pos_ub95"] is None
    result = audit_q_pos([{"verifier_pass": True, "true_fail": False}] * 29)
    assert result["verdict"] == "RL_USE_BLOCKED"
    assert "insufficient_gold" in result["reasons"]
    assert result["qwen4_rl"] == "BLOCKED"


def test_clean_control_and_missing_gold():
    assert (
        audit_q_pos([{"verifier_pass": True, "true_fail": False}] * 100)["verdict"]
        == "AUDIT_THRESHOLD_MET"
    )
    with pytest.raises(ValueError):
        audit_q_pos([{"verifier_pass": True}])


def test_persisted_log(tmp_path):
    path = tmp_path / "journal.jsonl"
    rows = [
        {
            "tier": 0,
            "eval_details": {
                "rlvr_reward": {"tier": 0, "reward_signal": "binary_outcome", "reward": 1}
            },
        },
        {"tier": 0, "failure_analysis": "INVALIDATE: infrastructure"},
        {
            "tier": 1,
            "eval_details": {
                "rlvr_reward": {"tier": 1, "reward_signal": "calibrated_continuous", "reward": 0.9}
            },
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\ninvalid\n")
    result = audit_log(path)
    assert result["rows"] == 3
    assert result["tiers"] == {"0": 2, "1": 1}
    assert result["labels"] == {TRUSTED_NEGATIVE: 1, UNLABELED_PASS: 1, UNKNOWN: 1}
    assert result["malformed_lines"] == 1
    assert not audit_log(tmp_path / "missing")["present"]
