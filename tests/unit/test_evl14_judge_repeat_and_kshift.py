"""Stage-4 AA, cyclic-position and output-budget controls."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "eval"))
import judge_validity_gate as gate  # noqa: E402


@pytest.mark.parametrize(
    "labels,verdict,rate",
    [
        (["tie", "tie"], gate.PASS, 0),
        (["a", "b"], gate.FAIL, 1),
        (["a", "a", "b"], gate.FAIL, 0.5),
    ],
)
def test_aa(labels, verdict, rate):
    result = gate.audit_identical_repeats([{"verdicts": labels}])
    assert result.verdict == verdict
    assert result.detail["jitter_rate"] == rate


def test_aa_threshold_and_missing():
    rows = [{"verdicts": ["a", "a"]}] * 19 + [{"verdicts": ["a", "b"]}]
    assert gate.audit_identical_repeats(rows).verdict == gate.PASS
    assert gate.audit_identical_repeats(rows, max_aa_jitter=0.049).verdict == gate.FAIL
    assert gate.audit_identical_repeats([]).verdict == gate.INCONCLUSIVE
    with pytest.raises(gate.ReceiptError):
        gate.audit_identical_repeats([{"verdicts": ["a"]}])


@pytest.mark.parametrize("k", [3, 4, 5])
def test_cyclic_identity_and_first_slot(k):
    cs = [str(i) for i in range(k)]
    good = gate.audit_cyclic_shifts([{"candidates": cs, "winners": [(-s) % k for s in range(k)]}])
    assert good.verdict == gate.PASS
    assert good.detail["cyclic_agreement_rate"] == 1
    assert good.detail["order_invariant_verdict_rate"] == 1
    assert good.detail["position_preference_skew"] == 0
    bad = gate.audit_cyclic_shifts([{"candidates": cs, "winners": [0] * k}])
    assert bad.verdict == gate.FAIL
    assert bad.detail["cyclic_agreement_rate"] == 0
    assert bad.detail["position_preference_skew"] == pytest.approx(1 - 1 / k)


def test_cyclic_balanced_bias_and_ties():
    rows = [{"candidates": ["a", "b", "c"], "winners": [i] * 3} for i in range(3)]
    assert gate.audit_cyclic_shifts(rows).verdict == gate.FAIL
    assert gate.audit_cyclic_shifts([]).verdict == gate.INCONCLUSIVE
    assert (
        gate.audit_cyclic_shifts([{"candidates": ["a", "b", "c"], "winners": ["tie"] * 3}]).verdict
        == gate.INCONCLUSIVE
    )


@pytest.mark.parametrize(
    "cs,ws",
    [
        (["a", "b"], [0, 1]),
        (["a", "a", "b"], [0, 1, 2]),
        (["a", "b", "c"], [0, 1]),
        (["a", "b", "c"], [0, True, 2]),
    ],
)
def test_bad_cyclic(cs, ws):
    with pytest.raises(gate.ReceiptError):
        gate.audit_cyclic_shifts([{"candidates": cs, "winners": ws}])


def trials():
    return [
        {
            "arm": arm,
            "item_id": str(i),
            "max_tokens": 40000,
            "hit_cap": False,
            "truncated": False,
            "stopped": True,
            "retry_count": 0,
            "score": 1 if arm == "new" else 0,
        }
        for arm in ("base", "new")
        for i in range(2)
    ]


def test_matched_caps_and_accounting():
    rows = trials()
    rows[2]["retry_count"] = 2
    rows[0].update(hit_cap=True, truncated=True, stopped=False)
    snap = deepcopy(rows)
    result = gate.audit_output_caps(rows)
    assert result.verdict == gate.PASS
    assert result.detail["n_both_stopped"] == 1
    assert result.detail["arms"]["base"]["truncation_rate"] == 0.5
    assert result.detail["arms"]["base"]["hit_cap_rate"] == 0.5
    assert result.detail["arms"]["new"]["retry_count"] == 2
    assert result.detail["arms"]["new"]["both_stopped_accuracy_or_win_rate"] == 1
    assert rows == snap


def test_mismatch_and_vanishing_gain():
    rows = trials()
    rows[0]["max_tokens"] = 12000
    assert gate.audit_output_caps(rows).verdict == gate.FAIL
    rows = trials()
    rows[0].update(hit_cap=True, stopped=False)
    rows[1]["score"] = 1
    result = gate.audit_output_caps(rows)
    assert result.verdict == gate.FAIL
    assert "gain vanishes" in result.reason


def test_empty_unpaired_duplicate_and_missing_accounting():
    assert gate.audit_output_caps([]).verdict == gate.INCONCLUSIVE
    assert gate.audit_output_caps(trials()[:-1]).verdict == gate.INCONCLUSIVE
    rows = trials()
    for r in rows:
        r.update(stopped=False, hit_cap=True)
    assert gate.audit_output_caps(rows).verdict == gate.INCONCLUSIVE
    rows[0]["max_tokens"] = 12000
    assert gate.audit_output_caps(rows).verdict == gate.FAIL
    with pytest.raises(gate.ReceiptError):
        gate.audit_output_caps(trials() + trials()[:1])
    rows = trials()
    del rows[0]["retry_count"]
    with pytest.raises(gate.ReceiptError):
        gate.audit_output_caps(rows)


@pytest.mark.parametrize("threshold", [-1, 2, float("nan"), True])
def test_invalid_thresholds(threshold):
    with pytest.raises(gate.ReceiptError):
        gate.audit_identical_repeats([], max_aa_jitter=threshold)
    with pytest.raises(gate.ReceiptError):
        gate.audit_cyclic_shifts([], max_position_skew=threshold)


def test_stage4_mandatory_evidence_and_receipt_integration():
    assert all(c.verdict == gate.INCONCLUSIVE for c in gate.check_stage4({}))
    receipt = {
        "judge_role": "judge",
        "stage4": {
            "aa_repeats": [{"verdicts": ["a", "b"]}],
            "cyclic_items": [{"candidates": ["a", "b", "c"], "winners": [0, 2, 1]}],
            "arm_trials": trials(),
        },
    }
    assert gate.evaluate_receipt(receipt).verdict == gate.FAIL
    receipt["stage4"]["aa_repeats"] = "invalid"
    assert gate.evaluate_receipt(receipt).verdict == gate.INCONCLUSIVE


def test_stage4_complete_and_missing_controls():
    extension = {
        "aa_repeats": [{"verdicts": ["a", "a"]}],
        "cyclic_items": [{"candidates": ["a", "b", "c"], "winners": [0, 2, 1]}],
        "arm_trials": trials(),
    }
    assert all(c.verdict == gate.PASS for c in gate.check_stage4(extension))
    for key in extension:
        partial = deepcopy(extension)
        del partial[key]
        assert gate.INCONCLUSIVE in {c.verdict for c in gate.check_stage4(partial)}


def test_output_cap_alias_and_invalid_flags():
    rows = trials()
    for row in rows:
        row["output_cap"] = row.pop("max_tokens")
    assert gate.audit_output_caps(rows).verdict == gate.PASS
    rows[0]["max_tokens"] = 12000
    with pytest.raises(gate.ReceiptError):
        gate.audit_output_caps(rows)
    del rows[0]["max_tokens"]
    rows[0]["truncated"] = "false"
    with pytest.raises(gate.ReceiptError):
        gate.audit_output_caps(rows)
