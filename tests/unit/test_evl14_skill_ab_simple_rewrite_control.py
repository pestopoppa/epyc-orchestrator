"""Four-arm held-out skill-bank benchmark contract."""

import copy

import pytest

from scripts.autopilot.skill_efficacy_paired_ab import evaluate_skill_bank_benchmark


@pytest.fixture
def benchmark():
    arms = {}
    for arm in ("no_skill", "original_skill", "simple_rewrite", "optimizer"):
        arms[arm] = [
            {
                "item_id": item,
                "correct": arm == "optimizer" or item == "a",
                "prompt_tokens": 10,
                "completion_tokens": 5 if arm == "optimizer" else 2,
                "total_tokens": 15 if arm == "optimizer" else 12,
            }
            for item in ("a", "b")
        ]
    return arms, {"train": ["training"], "tuning": [], "held_out": ["a", "b"]}


def test_valid_benchmark(benchmark):
    result = evaluate_skill_bank_benchmark(*benchmark)
    assert result["verdict"] == "GO"
    assert result["arms"]["optimizer"] == {
        "accuracy": 1.0,
        "solved": 2,
        "mean_tokens": 15,
        "total_tokens": 30,
        "tokens_per_solved_task": 15,
    }
    for comparison in result["optimizer_vs"].values():
        assert comparison == {"delta_accuracy": 0.5, "token_overhead": 6, "mean_token_overhead": 3}


@pytest.mark.parametrize("arm", ["simple_rewrite", "no_skill", "original_skill", "optimizer"])
def test_missing_arm_rejected(benchmark, arm):
    arms, splits = benchmark
    del arms[arm]
    with pytest.raises(ValueError, match="missing required arms"):
        evaluate_skill_bank_benchmark(arms, splits)


def test_unpaired_and_duplicate_items_rejected(benchmark):
    arms, splits = benchmark
    arms["simple_rewrite"][1]["item_id"] = "other"
    with pytest.raises(ValueError, match="item IDs"):
        evaluate_skill_bank_benchmark(arms, splits)
    arms["simple_rewrite"][1]["item_id"] = "a"
    with pytest.raises(ValueError, match="unique"):
        evaluate_skill_bank_benchmark(arms, splits)


@pytest.mark.parametrize("split", ["train", "tuning"])
def test_contamination_rejected(benchmark, split):
    arms, splits = benchmark
    splits[split].append("a")
    with pytest.raises(ValueError, match="overlaps held_out"):
        evaluate_skill_bank_benchmark(arms, splits)


def test_missing_provenance_rejected(benchmark):
    arms, splits = benchmark
    del splits["held_out"]
    with pytest.raises(ValueError, match="provenance"):
        evaluate_skill_bank_benchmark(arms, splits)
    with pytest.raises(ValueError, match="provenance"):
        evaluate_skill_bank_benchmark(arms, {"held_out": ["a", "b"]})


@pytest.mark.parametrize("field", ["prompt_tokens", "completion_tokens", "total_tokens"])
def test_missing_and_invalid_tokens_rejected(benchmark, field):
    arms, splits = benchmark
    missing = copy.deepcopy(arms)
    del missing["optimizer"][0][field]
    with pytest.raises(ValueError, match="token accounting"):
        evaluate_skill_bank_benchmark(missing, splits)
    arms["optimizer"][0][field] = -1
    with pytest.raises(ValueError, match="token accounting"):
        evaluate_skill_bank_benchmark(arms, splits)


def test_inconsistent_tokens_rejected(benchmark):
    arms, splits = benchmark
    arms["optimizer"][0]["total_tokens"] = 100
    with pytest.raises(ValueError, match="must equal"):
        evaluate_skill_bank_benchmark(arms, splits)


def test_no_gain_over_rewrite(benchmark):
    arms, splits = benchmark
    arms["simple_rewrite"][1]["correct"] = True
    result = evaluate_skill_bank_benchmark(arms, splits)
    assert result["verdict"] == "NO_GAIN_OVER_REWRITE"
    assert result["optimizer_vs"]["simple_rewrite"]["delta_accuracy"] == 0
    assert result["optimizer_vs"]["no_skill"]["delta_accuracy"] > 0


def test_zero_solved_has_undefined_cost_per_solved(benchmark):
    arms, splits = benchmark
    for row in arms["no_skill"]:
        row["correct"] = False
    assert (
        evaluate_skill_bank_benchmark(arms, splits)["arms"]["no_skill"]["tokens_per_solved_task"]
        is None
    )
