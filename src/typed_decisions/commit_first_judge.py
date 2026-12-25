"""EV-29 clean-rubric judge with a separate blind solve call."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256

from src.features import features


@dataclass(frozen=True)
class CommitFirstJudgeConfig:
    judge_commit_first: bool = False
    rubric_mode: str = "clean"


@dataclass(frozen=True)
class CommitFirstJudgeReceipt:
    committed_answer: str | None
    candidate_answer: str
    verdict: str
    rubric_mode: str
    stage1_hash: str | None
    judge_commit_first: bool
    schema_version: str = field(default="ev29_commit_first.v1", init=False)

    @property
    def agreement(self) -> bool | None:
        """Whether the comparison accepted the candidate."""
        if self.judge_commit_first:
            return self.verdict == "accept"
        return None


def evaluate_commit_first(
    task: str,
    candidate_answer: str,
    *,
    judge: Callable[[str], str],
    show_candidate_and_ask: Callable[[], str],
    config: CommitFirstJudgeConfig | None = None,
) -> CommitFirstJudgeReceipt:
    """Evaluate using fresh, stateless judge calls.

    Supply the original task without any appended candidate content. The
    legacy callback owns its prompt and its returned text is preserved in
    the receipt's verdict field. The enabled path expects JSON from the judge.
    """
    if config is None:
        config = CommitFirstJudgeConfig(judge_commit_first=features().judge_commit_first)

    if not config.judge_commit_first:
        return CommitFirstJudgeReceipt(
            committed_answer=None,
            candidate_answer=candidate_answer,
            verdict=show_candidate_and_ask(),
            rubric_mode=config.rubric_mode,
            stage1_hash=None,
            judge_commit_first=False,
        )

    if config.rubric_mode != "clean":
        raise ValueError(f"EV-29 requires rubric_mode='clean', got {config.rubric_mode!r}")

    solve_prompt = (
        'Solve the task independently. Reply with JSON {"own_answer": "<your final answer>"}.\n\n'
        f"Task:\n{task}"
    )
    committed_answer = _read_field(judge(solve_prompt), "own_answer")
    if not committed_answer.strip():
        raise ValueError("EV-29 requires a non-empty committed answer")
    stage1_hash = sha256(committed_answer.encode("utf-8")).hexdigest()

    comparison = json.dumps(
        {"task": task, "committed_answer": committed_answer, "candidate_answer": candidate_answer},
        ensure_ascii=False,
    )
    compare_prompt = (
        "Rubric (clean): judge whether the candidate final answer is correct. "
        "Compare it with the committed answer and check that it satisfies the task. "
        'Reply with JSON {"decision":"accept"} or {"decision":"reject"}.\n\n'
        f"{comparison}"
    )
    verdict = _read_field(judge(compare_prompt), "decision")
    if verdict not in {"accept", "reject"}:
        raise ValueError(f"EV-29 invalid decision: {verdict!r}")

    return CommitFirstJudgeReceipt(
        committed_answer=committed_answer,
        candidate_answer=candidate_answer,
        verdict=verdict,
        rubric_mode=config.rubric_mode,
        stage1_hash=stage1_hash,
        judge_commit_first=True,
    )


def _read_field(response: str, field_name: str) -> str:
    payload = json.loads(response)
    if not isinstance(payload, dict) or not isinstance(payload.get(field_name), str):
        raise ValueError(f"EV-29 expected a JSON object with a string {field_name!r}")
    return payload[field_name]
