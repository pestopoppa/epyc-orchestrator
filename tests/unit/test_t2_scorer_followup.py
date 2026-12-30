"""Regression cases from the live T2 #1983 scorer sidecar."""

import pytest

from scripts.benchmark.debug_scorer import score_answer


@pytest.mark.parametrize(
    "config",
    [
        {"unwrap_call_wrapper": True},
        {"suite": "cruxeval"},
        {"question_id": "cruxeval_input_0786"},
    ],
)
def test_cruxeval_quote_style_matches(config):
    answer = '<answer>f("kefp719", "9")</answer>'
    assert score_answer(answer, "'kefp719', '9'", "exact_match", config)
    assert not score_answer(answer, "'kefp719', '9'", "exact_match")


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("True", "1"),
        ('"1"', "1"),
        ("1.0", "1"),
        ('{"nested": [True]}', "{'nested': [1]}"),
        ("{True: 'item'}", "{1: 'item'}"),
        ("{True}", "{1}"),
        ('"KEFP719"', "'kefp719'"),
        ('"9"', "'9', '9'"),
        ("{[]}", "{1}"),
    ],
)
def test_cruxeval_preserves_literal_types_and_values(answer, expected):
    assert not score_answer(
        f"<answer>f({answer})</answer>", expected, "exact_match", {"suite": "cruxeval"}
    )


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("The answer is 20", "20"),
        ("<answer>36 seconds</answer>", "36"),
        ("The final answer is -2.5 seconds.", "-2.50"),
        ("Answer: 1,200 meters", "1200"),
    ],
)
def test_numeric_exact_match_accepts_direct_phrases(answer, expected):
    assert score_answer(answer, expected, "exact_match")


@pytest.mark.parametrize(
    "answer",
    [
        "36 or 40 seconds",
        "between 36 and 40",
        "between 36 and forty",
        "not 36 seconds",
        "at least 36 seconds",
        "x36",
        "36/2",
        "36, 40",
        "The answer is 36 " + " " * 70 + "seconds",
        "<answer>36 seconds</answer><answer>40 seconds</answer>",
    ],
)
def test_numeric_exact_match_rejects_ambiguous_phrases(answer):
    assert not score_answer(answer, "36", "exact_match")


def test_numeric_phrase_requires_numeric_gold():
    assert not score_answer("The answer is 36 seconds", "36 seconds", "exact_match")
