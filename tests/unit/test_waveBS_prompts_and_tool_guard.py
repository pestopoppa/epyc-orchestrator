"""Regression coverage for raw tool output and prompt hygiene."""

import json
from pathlib import Path

import pytest

from src.graph.decision_gates import _is_unrendered_tool_final


@pytest.mark.parametrize(
    "answer",
    [
        '[{"title":"A","url":"https://a.test"}]',
        '```json\n[\n  {"url": "https://a.test", "title": "A"}\n]\n```',
        json.dumps([{"title": "A", "url": "https://a.test", "snippet": "x" * 200}]),
        '[{"title":"A","snippet":"text"}]',
        '[{"title":"A","link":"https://a.test"}]',
        '[{"url":"https://a.test","snippet":"text"}]',
        '{"status":"ok","tool":"search","results":[]}',
    ],
)
def test_raw_search_results_are_rejected(answer):
    assert _is_unrendered_tool_final(answer, [], []) == "raw tool output"


@pytest.mark.parametrize(
    "answer", ["A normal answer.", '{"name":"Ada","age":37}', '[{"name":"Ada"}]', "[]"]
)
def test_normal_answers_and_json_data_are_accepted(answer):
    assert _is_unrendered_tool_final(answer, [], []) is None


def test_prompt_files_have_no_suite_names():
    root = Path(__file__).resolve().parents[2] / "orchestration" / "prompts"
    paths = [
        "roles/coder_escalation.md",
        "roles/architect_general.md",
        "roles/frontdoor.md",
        "architect_investigate.md",
        "architect_synthesis.md",
        "rules.md",
        "root_lm_system.md",
    ]
    banned = [
        "usa" + "co",
        "code" + "forces",
        "leet" + "code",
        "debug" + "bench",
        "mm" + "lu",
        "gp" + "qa",
        "hotpot" + "qa",
        "ai" + "me",
    ]
    for path in paths:
        content = (root / path).read_text().lower()
        assert not any(name in content for name in banned), path
