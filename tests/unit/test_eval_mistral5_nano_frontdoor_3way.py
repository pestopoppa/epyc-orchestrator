import json

import pytest

from scripts.benchmark import eval_mistral5_nano_frontdoor_3way as scorecard
from src.backends.repl_thinking_budget import apply_thinking_controls


@pytest.fixture
def records():
    rows = []
    outcomes_by_item = {
        "a": ("passed", "failed", "refusal", "invalid"),
        "b": ("failed", "refusal", "invalid", "failed"),
        "c": ("refusal", "passed", "passed", "failed"),
        "d": ("invalid", "failed", "refusal"),
    }
    for model in scorecard.MODELS:
        for cache in scorecard.CACHE_MODES:
            for item, outcomes in outcomes_by_item.items():
                for attempt, outcome in enumerate(outcomes, 1):
                    rows.append(
                        {
                            "model": model,
                            "item_id": item,
                            "attempt": attempt,
                            "outcome": outcome,
                            "controls": {
                                "temperature": 0.6,
                                "top_p": 0.9,
                                "min_p": 0.05,
                                "reasoning_effort": "low",
                                "cold_vs_prefix": cache,
                                "enable_thinking": model != scorecard.QWEN,
                                "max_tokens": 512,
                                "tool_budget": 1,
                            },
                            "latency_ms": attempt * (10 if cache == "cold" else 5),
                            "peak_vram_mib": None if item == "d" else 99 + attempt,
                        }
                    )
    return rows


def test_strict_item_and_attempt_denominators(records):
    receipt = scorecard.score_three_way_receipt(reversed(records))
    assert receipt["item_outcome_basis"] == "first_attempt"
    assert set(receipt["arms"]) == set(scorecard.MODELS)
    for splits in receipt["arms"].values():
        assert set(splits) == set(scorecard.CACHE_MODES)
        for arm in splits.values():
            assert arm["total_items"] == sum(arm[key] for key in scorecard.OUTCOMES) == 4
            assert [arm[key] for key in scorecard.OUTCOMES] == [1, 1, 1, 1]
            assert arm["total_attempts"] == sum(arm["attempt_outcomes"].values()) == 15
            assert arm["attempt_outcomes"] == {"passed": 3, "failed": 5, "refusal": 4, "invalid": 3}
            assert arm["pass@1"] == pytest.approx((0.25 + 0.5) / 4)
            assert arm["pass@3"] == pytest.approx((0.75 + 1.0) / 4)
    cold = receipt["arms"][scorecard.MISTRAL]["cold"]
    prefix = receipt["arms"][scorecard.MISTRAL]["prefix"]
    assert (cold["latency_p50_ms"], cold["latency_p95_ms"], cold["latency_samples"]) == (20, 40, 15)
    assert (prefix["latency_p50_ms"], prefix["latency_p95_ms"]) == (10, 20)
    assert (cold["peak_vram_mib"], cold["vram_samples"]) == (103, 12)


@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_mistral_preserves_exact_effort(effort):
    assert scorecard.normalize_mistral_effort(effort) == effort


@pytest.mark.parametrize("effort", ["xhigh", "medium", "LOW", " low ", None, 1, True])
def test_mistral_rejects_noncanonical_effort(effort):
    with pytest.raises(ValueError, match="low, high, or max"):
        scorecard.normalize_mistral_effort(effort)


def test_current_frontdoor_mapping_and_offline_confound(records):
    payload = {"chat_template_kwargs": {"reasoning_effort": "max", "enable_thinking": False}}
    apply_thinking_controls(payload, "frontdoor")
    assert payload["chat_template_kwargs"] == {
        "reasoning_effort": "xhigh",
        "enable_thinking": False,
    }
    assert scorecard.normalize_mistral_effort("max") == "max"
    receipt = scorecard.score_three_way_receipt(records)
    assert receipt["confounds"][0]["models"] == [scorecard.MISTRAL, scorecard.QWEN]
    assert "non-thinking default" in receipt["confounds"][0]["description"]
    assert receipt["arms"][scorecard.MISTRAL]["cold"]["controls"]["enable_thinking"] is True
    assert receipt["arms"][scorecard.QWEN]["cold"]["controls"]["enable_thinking"] is False
    record = next(row for row in records if row["model"] == scorecard.QWEN)
    record["controls"]["enable_thinking"] = True
    with pytest.raises(ValueError, match="Qwen non-thinking"):
        scorecard.score_three_way_receipt(records)


@pytest.mark.parametrize("field", scorecard.CONTROL_FIELDS)
def test_missing_controls_fail_closed(records, field):
    del records[0]["controls"][field]
    with pytest.raises(ValueError, match=f"missing fields: {field}"):
        scorecard.score_three_way_receipt(records)


def test_mismatched_sampler_fails_closed(records):
    records[-1]["controls"]["min_p"] = 0.1
    with pytest.raises(ValueError, match="mismatched sampler"):
        scorecard.score_three_way_receipt(records)


def test_missing_and_duplicate_attempts_fail_closed(records):
    with pytest.raises(ValueError, match="mismatched item/attempt denominators"):
        scorecard.score_three_way_receipt(records[:-1])
    with pytest.raises(ValueError, match="duplicate attempt"):
        scorecard.score_three_way_receipt([*records, records[0]])


def test_matching_counts_with_different_item_ids_fail_closed(records):
    for row in records:
        if row["model"] == scorecard.MUSE and row["item_id"] == "a":
            row["item_id"] = "unmatched"
    with pytest.raises(ValueError, match="mismatched item/attempt denominators"):
        scorecard.score_three_way_receipt(records)


def test_too_few_attempts_fail_closed_even_when_matched(records):
    with pytest.raises(ValueError, match="at least three contiguous attempts"):
        scorecard.score_three_way_receipt(row for row in records if row["attempt"] <= 2)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("outcome", "skipped"),
        ("model", "unknown"),
        ("attempt", True),
        ("latency_ms", float("inf")),
        ("peak_vram_mib", -1),
    ],
)
def test_invalid_attempt_rows_are_rejected(records, field, value):
    records[0][field] = value
    with pytest.raises(ValueError, match=field):
        scorecard.score_three_way_receipt(records)


def test_jsonl_cli_and_fixture_mode(records, tmp_path, monkeypatch, capsys):
    path = tmp_path / "attempts.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["scorecard", str(path)])
    scorecard.main()
    assert json.loads(capsys.readouterr().out) == scorecard.score_three_way_receipt(records)

    monkeypatch.setattr("sys.argv", ["scorecard", "--verify-fixtures"])
    scorecard.main()
    assert "fixtures verified" in capsys.readouterr().out
