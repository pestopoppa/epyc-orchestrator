import pytest

from scripts.benchmark.utm_m9_no_memory_control import (
    MissingNoMemoryControlError,
    evaluate_memory_ab,
)


@pytest.mark.parametrize("control", [None, {}, {"128k": []}, {"32k": [0.5]}])
def test_missing_no_memory_fails_closed(control):
    arms = {"method": {"32k": [0.6], "128k": [0.6]}}
    if control is not None:
        arms["no_memory"] = control
    with pytest.raises(MissingNoMemoryControlError):
        evaluate_memory_ab(arms, "method")


def test_128k_regression_blocks_promotion():
    verdict = evaluate_memory_ab(
        {
            "no_memory": {"32k": [0.5] * 8, "128k": [0.5] * 8},
            "method": {"32k": [0.75] * 8, "128k": [0.25] * 8},
        },
        "method",
    )
    assert verdict.verdict == "REJECT_LOSES_TO_NO_MEMORY"
    assert verdict.buckets["32k"].wins == 8
    assert verdict.buckets["128k"].losses == 8


def test_promotion_with_non_inferiority_at_128k():
    verdict = evaluate_memory_ab(
        {
            "no_memory": {"32k": [0.5] * 8, "64k": [0.5] * 8, "128k": [0.5] * 8},
            "method": {"32k": [0.75] * 8, "64k": [0.5] * 8, "128k": [0.4375] * 8},
        },
        "method",
        non_inferiority_margin=0.0625,
    )
    assert verdict.verdict == "PROMOTE"
    assert verdict.buckets["64k"].ties == 8
    assert verdict.buckets["128k"].ci95 == (-0.0625, -0.0625)


def test_bootstrap_ci_is_deterministic():
    arms = {
        "no_memory": {"128k": [0.5] * 4},
        "method": {"128k": [0.75, 0.25, 0.5, 1.0]},
    }
    first = evaluate_memory_ab(arms, "method", seed=17, resamples=997)
    second = evaluate_memory_ab(arms, "method", seed=17, resamples=997)
    bucket = first.buckets["128k"]
    assert bucket.ci95 == second.buckets["128k"].ci95
    assert bucket.ci95[0] < bucket.mean_delta < bucket.ci95[1]
    assert (bucket.wins, bucket.losses, bucket.ties) == (2, 1, 1)
