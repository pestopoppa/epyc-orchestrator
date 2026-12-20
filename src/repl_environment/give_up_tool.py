"""Explicit give_up tool: build a typed artifact and route into escalation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.typed_decisions.give_up_schema import GiveUpArtifact


def execute_give_up(
    reason: str,
    partial_evidence: str = "",
    *,
    attempted_steps: list[str] | tuple[str, ...] = (),
    confidence: float = 0.0,
    target_role: str = "architect_critic",
    artifacts: dict | None = None,
    escalate_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    artifact = GiveUpArtifact(
        reason=reason,
        partial_evidence=partial_evidence,
        attempted_steps=tuple(attempted_steps),
        confidence=confidence,
        target_role=target_role,
    )
    payload = artifact.to_dict()
    if artifacts is not None:
        artifacts["_give_up"] = payload
    if escalate_fn is not None:
        escalate_fn(reason=reason, target_role=target_role, evidence=partial_evidence)
    return {"status": "escalated", "target_role": target_role, "artifact": payload}
