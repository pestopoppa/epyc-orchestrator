"""Verbatim identifiers in direct concise lookups."""

import pytest

from src.api.routes.chat_pipeline import direct_stage as ds


@pytest.mark.parametrize(
    ("answer", "identifier"),
    [
        ("146050", "value_146050"),
        ("9821", "INC-9821"),
        ("4091", "ERR_4091"),
        ("7741", "usr_prod_7741"),
        (" A1B\n", "Store-A1B"),
    ],
)
def test_restore_unique_identifier(answer, identifier):
    prompt = f"The identifier is {identifier}. The record repeats {identifier}."
    assert ds._restore_dropped_identifier_prefix(answer, prompt) == identifier


def test_restore_identifier_from_context():
    assert (
        ds._restore_dropped_identifier_prefix("4091", "What is the code?", "Code: ERR_4091.")
        == "ERR_4091"
    )


@pytest.mark.parametrize(
    ("answer", "prompt", "context"),
    [
        (" 146050\n", "value_146050 is listed.", "Standalone value: 146050."),
        ("146050", "foo_146050 is listed.", "bar_146050 is also listed."),
        ("146050", "foo_146050_extra is listed.", ""),
        ("146050", "foo_246050 is listed.", ""),
        ("value_146050", "value_146050 is listed.", ""),
        ("The value is 146050.", "value_146050 is listed.", ""),
        ("A", "choice_A is listed.", ""),
        ("42", "ID-42 is listed.", ""),
    ],
)
def test_leave_answer_unchanged(answer, prompt, context):
    assert ds._restore_dropped_identifier_prefix(answer, prompt, context) == answer


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Question: What is the value of key_7525?", ds._CONCISE_HINT),
        ("Question: What is the value of key_7525? Explain how you found it.", ""),
        ("Summarize the document and discuss the main findings.", ""),
        ("Write a Python function that extracts identifiers.", ""),
    ],
)
def test_concise_hint_selection(monkeypatch, prompt, expected):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_CONCISE_LOOKUP", "1")
    assert ds._concise_lookup_hint(prompt) == expected
