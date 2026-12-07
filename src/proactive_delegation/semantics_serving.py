"""EV-23: serving-path adapter for the reviewer-plane semantics layer.

Runs only when the ``review_semantics_serving`` feature flag is ON (default OFF).
It feeds the live review through ``policy_reducer.reduce_decision`` (which applies
``authority`` to any verification report on the subtask) and records ESCALATE
outcomes in the durable ``EscalationSink``.

Narrow-not-widen: a reviewer non-approval is never turned into an approval. TaskIR
content is caller-supplied, so it can only restrict: no profile, calibration or
human approval is read from it.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import replace
from typing import Any

from src.features import features
from src.proactive_delegation.escalation_sink import ESCALATION_REASONS, EscalationSink
from src.proactive_delegation.policy_reducer import PolicyAction, reduce_decision
from src.proactive_delegation.types import ArchitectReview, ReviewDecision

logger = logging.getLogger(__name__)

# How the reducer may narrow a reviewer APPROVE.
_NARROWED = {
    PolicyAction.CONTINUE: ReviewDecision.APPROVE,
    PolicyAction.ADVISORY: ReviewDecision.APPROVE,
    PolicyAction.REPLAN: ReviewDecision.REQUEST_CHANGES,
    PolicyAction.REWORK: ReviewDecision.REQUEST_CHANGES,
    PolicyAction.DEFER: ReviewDecision.REQUEST_EVIDENCE,
    PolicyAction.COLLECT_EVIDENCE: ReviewDecision.REQUEST_EVIDENCE,
    PolicyAction.ABORT: ReviewDecision.REJECT,
    PolicyAction.ESCALATE: ReviewDecision.ESCALATE,
}


def serving_enabled() -> bool:
    return bool(features().review_semantics_serving)


def apply_semantics(
    review: ArchitectReview,
    spec: dict[str, Any],
    subtask: dict[str, Any],
    output: str,
    *,
    sink: EscalationSink | None = None,
) -> ArchitectReview:
    """Return the enforced review. Any reducer error fails closed to ESCALATE."""
    try:
        report = subtask.get("verification_report")
        if report is not None and not isinstance(report, dict):
            raise TypeError("verification_report must be a mapping")
        result = reduce_decision(
            None,
            report,
            review,
            None,
            None,
            action_context=subtask.get("action_context"),
            enforce_verifier_disagreement=True,
        )
        action, codes = result.action.value, list(result.reason_codes)
        if result.action is PolicyAction.ESCALATE:
            decision = ReviewDecision.ESCALATE
        elif review.decision == ReviewDecision.APPROVE:
            decision = _NARROWED[result.action]
        else:
            decision = review.decision
    except Exception as exc:
        logger.warning("Review semantics failed, escalating: %s", exc, exc_info=True)
        action, codes = "escalate", ["SEMANTICS_ERROR"]
        decision = ReviewDecision.ESCALATE

    meta: dict[str, Any] = {"action": action, "reason_codes": codes}
    if decision == ReviewDecision.ESCALATE:
        meta["escalation_id"] = _record(sink, spec, subtask, output, codes)

    feedback = review.feedback
    if decision != review.decision:
        feedback = f"{feedback} [policy: {', '.join(codes)}]".strip()
    return replace(
        review,
        decision=decision,
        feedback=feedback,
        approved_output=review.approved_output if decision == ReviewDecision.APPROVE else None,
        metadata={**review.metadata, "semantics": meta},
    )


def _record(
    sink: EscalationSink | None,
    spec: dict[str, Any],
    subtask: dict[str, Any],
    output: str,
    codes: list[str],
) -> str | None:
    """Durably record an escalation. On failure the decision stays ESCALATE."""
    try:
        reason = next((c for c in codes if c in ESCALATION_REASONS), "HUMAN_REVIEW_REQUESTED")
        subject = {
            "task_id": str(spec.get("task_id", "")),
            "subtask_id": str(subtask.get("id", "unknown")),
            "output_sha256": hashlib.sha256(output.encode("utf-8", "replace")).hexdigest(),
        }
        key = "|".join([*subject.values(), reason])
        owned = sink is None
        target = EscalationSink() if owned else sink
        try:
            return target.escalate(
                subject, reason, {"reason_codes": codes}, idempotency_key=key
            )
        finally:
            if owned:
                target.close()
    except Exception as exc:
        logger.error("Escalation could not be recorded: %s", exc, exc_info=True)
        return None
