"""Typed schema for the explicit give_up / structured-abstention tool."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

from src.typed_decisions.types import Question, QuestionKind

GIVEUP_REASONS: tuple[str, ...] = (
    "insufficient_evidence",
    "tool_failure",
    "capability_limit",
    "ambiguous_spec",
    "loop_stall",
)
GiveUpReason = GIVEUP_REASONS
GIVEUP_ENV = "ORCHESTRATOR_EXPLICIT_GIVEUP_TOOL"


@dataclass(frozen=True)
class GiveUpArtifact:
    reason: str
    partial_evidence: str
    attempted_steps: tuple[str, ...]
    confidence: float
    target_role: str = "architect_critic"
    schema_version: str = "give_up.v1"

    def __post_init__(self) -> None:
        if self.reason not in GIVEUP_REASONS:
            raise ValueError(f"reason must be one of {GIVEUP_REASONS}, got {self.reason!r}")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError("confidence must be a number")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence!r}")
        if isinstance(self.attempted_steps, str):
            raise ValueError("attempted_steps must be a sequence of strings")
        object.__setattr__(self, "attempted_steps", tuple(str(s) for s in self.attempted_steps))
        object.__setattr__(self, "confidence", float(self.confidence))
        if not isinstance(self.partial_evidence, str):
            raise ValueError("partial_evidence must be a string")
        if not self.target_role:
            raise ValueError("target_role must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["attempted_steps"] = list(self.attempted_steps)
        return d


GIVEUP_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "give_up",
        "description": "Explicitly abstain and hand partial progress to a stronger reviewer.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "enum": list(GIVEUP_REASONS)},
                "partial_evidence": {"type": "string"},
                "attempted_steps": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["reason"],
        },
    },
}


def build_give_up_questions() -> tuple[Question, ...]:
    return (
        Question(
            id="give_up_reason",
            kind=QuestionKind.CHOICE,
            text="Why can this task not be completed here?",
            options=GIVEUP_REASONS,
        ),
        Question(
            id="should_escalate",
            kind=QuestionKind.CHOICE,
            text="Escalate to a stronger reviewer or return the partial result?",
            options=("escalate", "return_partial"),
        ),
    )


def explicit_giveup_enabled() -> bool:
    raw = os.environ.get(GIVEUP_ENV)
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    from src.features import features

    return bool(getattr(features(), "explicit_giveup_tool", False))
