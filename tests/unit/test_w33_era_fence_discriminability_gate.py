import json

import pytest

from scripts.autopilot.era_fence_discriminability_gate import (
    OperatorEraBridgeWaiver,
    TrialRecord,
    evaluate_era_fence_discriminability,
)


def trial(era, scores):
    return TrialRecord(era, sum(scores) / len(scores), 100.0, scores)


@pytest.mark.parametrize("axis", ["goodput_qph", "task_rate", "tok_per_s"])
def test_cross_era_rate_refused(axis):
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.0] * 8),
        trial("E5-autopilot-speed", [1.0] * 8),
        axis=axis,
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "ERA_FENCE_MISMATCH"
    assert result.ci95 is None


def test_same_era_clear_win_passes_and_serializes_receipt():
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.25] * 8),
        trial("E2", [0.5] * 8),
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    payload = json.loads(result.to_json())
    assert payload["verdict"] == "PASS"
    assert payload["incumbent_era"] == payload["candidate_era"] == "E2"
    assert payload["ci95"] == [0.25, 0.25]
    assert payload["n"] == 8


def test_ci_straddling_zero_blocks_even_positive_mean():
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.5] * 8),
        trial("E2", [0.75] * 5 + [0.25] * 3),
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "INDISTINGUISHABLE"
    assert result.mean_delta > 0
    assert result.ci95[0] < 0 < result.ci95[1]


def test_small_n_fails_closed_on_clear_observed_win():
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.0] * 3),
        trial("E2", [1.0] * 3),
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "INDISTINGUISHABLE"
    assert result.reason == "insufficient_paired_items"
    assert result.n == 3


def test_variance_ceiling_blocks_clear_observed_win():
    result = evaluate_era_fence_discriminability(
        trial("E2", [0.0] * 8),
        trial("E2", [0.25, 0.75] * 4),
        min_discriminable_n=8,
        variance_ceiling=0.01,
    )
    assert result.verdict == "INDISTINGUISHABLE"
    assert result.reason == "variance_above_ceiling"


def test_operator_waiver_is_scoped_to_the_era_pair_and_axis():
    incumbent = trial("E2", [0.0] * 8)
    candidate = trial("E5-autopilot-speed", [1.0] * 8)
    waiver = OperatorEraBridgeWaiver("E2", "E5-autopilot-speed", "task_rate", "operator-42")
    result = evaluate_era_fence_discriminability(
        incumbent,
        candidate,
        axis="task_rate",
        operator_era_bridge_waiver=waiver,
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "PASS"
    assert result.waiver_ref == "operator-42"
    result = evaluate_era_fence_discriminability(
        incumbent,
        candidate,
        axis="tok_per_s",
        operator_era_bridge_waiver=waiver,
        min_discriminable_n=8,
        variance_ceiling=0.25,
    )
    assert result.verdict == "ERA_FENCE_MISMATCH"
