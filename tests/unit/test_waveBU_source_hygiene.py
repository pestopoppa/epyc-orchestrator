"""Keep benchmark identifiers out of runtime routing and prompts."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLEANED_FILES = (
    "src/classifiers/xmas_routing.py",
    "src/api/routes/chat_delegation.py",
    "src/api/routes/chat_delegation_decision.py",
    "src/api/routes/chat_delegation_config.py",
    "src/prompt_builders/constants.py",
    "orchestration/prompts/planning_agent.md",
)
BANNED_NAMES = ("aime", "gsm8k", "gpqa", "usaco", "mmlu", "humaneval")


@pytest.mark.parametrize("path", CLEANED_FILES)
def test_cleaned_files_do_not_name_benchmarks(path: str) -> None:
    content = (ROOT / path).read_text(encoding="utf-8").casefold()
    assert not [name for name in BANNED_NAMES if name in content]
