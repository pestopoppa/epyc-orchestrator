"""TD-14 candidate descriptions at the judge and REPL entry points."""

from types import SimpleNamespace

import pytest

from src.repl_environment import codemode_tools
from src.typed_decisions import coherence_judge, judge_redundancy
from src.typed_decisions.native import build_native_prompt
from src.typed_decisions.runner import _build_catalog


def assert_descriptions_render(question, expected):
    assert question.options == tuple(expected)
    assert question.option_descriptions == tuple(expected.values())
    lines = [
        f"candidate description [{label}]: {description}"
        for label, description in expected.items()
        if description is not None
    ]
    for rendered in (_build_catalog([question]), build_native_prompt("state", [question])):
        assert [
            line.strip()
            for line in rendered.splitlines()
            if line.lstrip().startswith("candidate description")
        ] == lines


def test_coherence_verdict_descriptions():
    assert_descriptions_render(
        coherence_judge.build_question(),
        {
            "COHERENT_EQUIVALENT": "Coherent, on-task, and at least as good as the reference.",
            "DEGRADED": "Coherent and on-task, but worse than the reference.",
            "INCOHERENT": "Broken or garbled text, such as repetition loops or word salad.",
            "OFF_TASK": "Readable text that does not answer the prompt, including refusals.",
        },
    )


def test_redundancy_overall_descriptions():
    *criteria, overall = judge_redundancy.build_typed_questions(judge_redundancy.build_cases()[0])
    assert all(question.option_descriptions == () for question in criteria)
    assert_descriptions_render(
        overall,
        {
            "pass": "The answer satisfies every criterion.",
            "fail": "The answer misses at least one criterion.",
        },
    )


@pytest.mark.parametrize(
    ("kwargs", "expected_descriptions"),
    [
        (
            {"descriptions": {"ham": "Personal mail.", "spam": "Unsolicited mail."}},
            ("Unsolicited mail.", "Personal mail."),
        ),
        ({"descriptions": ["Unsolicited mail.", None]}, ("Unsolicited mail.", None)),
        ({}, ()),
    ],
)
def test_repl_classify_descriptions(monkeypatch, kwargs, expected_descriptions):
    questions = []

    def run_typed_decisions(*args, **kwargs):
        questions.extend(kwargs["questions"])
        return SimpleNamespace(decisions=[SimpleNamespace(question_id="label", value="spam")])

    monkeypatch.setattr("src.typed_decisions.run_typed_decisions", run_typed_decisions)
    namespace = {}
    codemode_tools.install(
        SimpleNamespace(llm_primitives=object()), namespace, {codemode_tools.ENV_CLASSIFY: "1"}
    )

    assert namespace["classify"](["buy now"], ["spam", "ham"], **kwargs) == ["spam"]
    (question,) = questions
    if expected_descriptions:
        assert_descriptions_render(question, dict(zip(("spam", "ham"), expected_descriptions)))
    else:
        assert question.option_descriptions == ()
        assert "candidate description" not in _build_catalog([question])
        assert "candidate description" not in build_native_prompt("state", [question])
