"""Coverage for short closed-book factual routing."""

import pytest

from src.classifiers.factual_risk import is_closed_book_niche_factual


@pytest.mark.parametrize(
    "prompt",
    [
        "In what year was the Treaty of Tordesillas ratified?",
        "What was the full name of the architect who designed the original Crystal Palace?",
        "Who was the first recipient of the Fields Medal from Brazil?",
        "Which university is the alma mater of the 1994 Nobel Prize in Literature laureate?",
        "Give the exact U.S. GAAP ASC Topic citation for the criteria.",
        "What is the exact effective date?",
        "Who won the award in 1994?",
        "What year was it",
        "Where was the obscure historical figure buried in northern Italy?",
    ],
)
def test_factual_recall_matches(prompt):
    assert is_closed_book_niche_factual(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "What is the capital of France?",
        "Explain how photosynthesis works.",
        "Compare TCP and UDP.",
        "Solve x^2 - 5x + 6 = 0",
        "Write a Python function to reverse a string",
        "In what year was it founded?\nA. 1900\nB. 1901\nC. 1902\nD. 1903",
        "Use web search: in what year was the treaty ratified?",
        "In what year was the Python language created?",
        "Explain what happened in 1994?",
        "Solve the equation from 1994?",
        "Where was it born in?",
        "In what year was it founded? " + "x" * 400,
        "In what year was it founded? ```code```",
        "In what year was it founded? " + "x" * 1000,
    ],
)
def test_non_factual_or_guarded_requests_do_not_match(prompt):
    assert not is_closed_book_niche_factual(prompt)


def test_long_context_is_excluded():
    assert not is_closed_book_niche_factual("In what year was it founded?", "x" * 200)
