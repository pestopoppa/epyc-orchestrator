"""HG-5 — Harness-agnostic escalation override and H3 surfacing contract.

Provides a deterministic, fail-closed policy evaluator shared between the
``/v1`` OpenAI-compatible route (``src/api/routes/v1_escalation.py``) and the
proactive delegation reviewer plane (``src/proactive_delegation/review_service.py``).

Invariants:
* Conflicting override requests (e.g., ``force=True`` + ``suppress=True``) are
  rejected fail-closed with ``ValueError`` (mapped to HTTP 422 on ``/v1``).
* ``suppress`` may suppress ordinary, non-protected, non-conclusive escalations,
  but MUST fail closed against:
  - ``HG-3`` canonical protected actions (``deploy``, ``baseline_change``,
    ``measurement_adjacent_edits``, ``protected_branch_merges``, ``db_migrations``)
    unless explicitly human-approved by the server control plane;
  - ``HG-2`` conclusive verifier disagreements (``VERIFIER_DISAGREEMENT_CONCLUSIVE``).
* Outputs a structured 10-field H3 surface dictionary aligned with URE-2 / HG-2 / HG-3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from src.autopilot_core.protected_actions import (
    PROTECTED_ACTION_ESCALATION_REASON,
    ProtectedActionAssessment,
    ProtectedActionClass,
    classify_protected_action,
)
from src.proactive_delegation.policy_reducer import (
    VERIFIER_DISAGREEMENT_ESCALATION_REASON,
    VerifierDisagreementResult,
    evaluate_verifier_disagreement,
)

ESCALATION_OVERRIDE_MODES = frozenset({"auto", "force", "suppress"})

SUPPRESS_REFUSED_HG3_PREFIX = "hg3_protected_action_cannot_be_suppressed"
SUPPRESS_REFUSED_HG2 = "hg2_conclusive_verifier_disagreement_cannot_be_suppressed"

TRIGGER_CALLER_FORCED = "caller_forced"
TRIGGER_CALLER_SUPPRESSED = "caller_suppressed"
TRIGGER_QUALITY_ESCALATION = "quality_escalation"

APPROVAL_BOUNDARY_FORCED = "caller_forced_direct_reanswer_only"
APPROVAL_BOUNDARY_QUALITY = "single_turn_quality_escalation_reanswer"
APPROVAL_BOUNDARY_HG2 = (
    "adjudicate single reviewer-vs-conclusive-verifier disagreement; "
    "blocks silent auto-approve until resolved"
)


def hg3_approval_boundary(protected_action_class: str | None) -> str:
    """Return URE-2-aligned approval boundary for an HG-3 protected action."""
    label = protected_action_class or "protected_action"
    return (
        f"permit single protected action ({label}) only with explicit human approval; "
        "silent auto-approve prohibited"
    )


def normalize_escalation_override(
    override: str | None = None,
    *,
    force_escalation: bool | None = None,
    suppress_escalation: bool | None = None,
    legacy_x_escalation: str | None = None,
) -> str | None:
    """Validate and normalize harness-agnostic escalation override controls.

    Raises ``ValueError`` (fail-closed -> HTTP 422) on invalid mode strings or
    mutually conflicting combinations of ``override``, ``force_escalation``,
    ``suppress_escalation``, and ``legacy_x_escalation``.
    """
    if override is not None and override not in ESCALATION_OVERRIDE_MODES:
        raise ValueError(
            f"x_escalation_override must be one of {sorted(ESCALATION_OVERRIDE_MODES)}, "
            f"got {override!r}"
        )
    if force_escalation is True and suppress_escalation is True:
        raise ValueError(
            "conflicting escalation overrides: x_force_escalation=True and "
            "x_suppress_escalation=True cannot both be set"
        )
    if override == "force" and suppress_escalation is True:
        raise ValueError(
            "conflicting escalation overrides: x_escalation_override='force' and "
            "x_suppress_escalation=True cannot both be set"
        )
    if override == "suppress" and force_escalation is True:
        raise ValueError(
            "conflicting escalation overrides: x_escalation_override='suppress' and "
            "x_force_escalation=True cannot both be set"
        )
    if override == "auto" and (force_escalation is True or suppress_escalation is True):
        raise ValueError(
            "conflicting escalation overrides: x_escalation_override='auto' cannot be "
            "combined with x_force_escalation=True or x_suppress_escalation=True"
        )
    if legacy_x_escalation == "force_architect_general" and (
        override == "suppress" or suppress_escalation is True
    ):
        raise ValueError(
            "conflicting escalation overrides: x_escalation='force_architect_general' "
            "cannot be combined with suppression"
        )
    if legacy_x_escalation == "off" and (
        override == "force" or force_escalation is True
    ):
        raise ValueError(
            "conflicting escalation overrides: x_escalation='off' cannot be combined "
            "with forced escalation"
        )

    if override == "force" or force_escalation is True:
        return "force"
    if override == "suppress" or suppress_escalation is True:
        return "suppress"
    if override == "auto":
        return "auto"
    if force_escalation is False or suppress_escalation is False:
        return "auto"
    if legacy_x_escalation == "force_architect_general":
        return "force"
    if legacy_x_escalation in ("auto", "architect_general"):
        return "auto"
    return None


def _evaluate_verifier_disagreement_input(
    verifier_input: Mapping[str, Any] | VerifierDisagreementResult | None,
) -> VerifierDisagreementResult | None:
    """Evaluate structured HG-2 verifier-disagreement context if supplied."""
    if verifier_input is None:
        return None
    if isinstance(verifier_input, VerifierDisagreementResult):
        return verifier_input
    if not isinstance(verifier_input, Mapping):
        raise ValueError("x_verifier_disagreement must be a mapping when provided")

    if "review" in verifier_input or "verification_report" in verifier_input:
        review = verifier_input.get("review") or {"decision": "approve"}
        report = verifier_input.get("verification_report")
        if isinstance(report, Mapping) and isinstance(report.get("checks"), list):
            norm_checks = []
            for chk in report["checks"]:
                if (
                    isinstance(chk, Mapping)
                    and "outcome" not in chk
                    and "logical_status" not in chk
                    and "status" in chk
                ):
                    norm_checks.append({**chk, "outcome": chk["status"]})
                else:
                    norm_checks.append(chk)
            report = {**report, "checks": norm_checks}
        return evaluate_verifier_disagreement(review, report)

    conclusive_raw = verifier_input.get("conclusive")
    reviewer_decision = str(verifier_input.get("reviewer_decision") or "approve")
    gate_type = verifier_input.get("gate_type")
    if gate_type is None:
        gate_type = "pytest" if conclusive_raw else "soft_confidence"
    verifier_status = (
        verifier_input.get("outcome")
        or verifier_input.get("verifier_status")
        or verifier_input.get("status")
    )
    if verifier_status is None:
        verifier_status = "fail" if conclusive_raw else "inconclusive"
    check_id = str(verifier_input.get("check_id") or "verifier_gate")
    check: dict[str, Any] = {
        "check_id": check_id,
        "gate_type": str(gate_type),
        "outcome": str(verifier_status),
    }
    if conclusive_raw is not None:
        check["conclusive"] = bool(conclusive_raw)
    if verifier_input.get("confidence") is not None:
        check["confidence"] = verifier_input["confidence"]
    return evaluate_verifier_disagreement(
        {"decision": reviewer_decision},
        {"checks": [check]},
    )


@dataclass(frozen=True)
class EscalationOverrideResolution:
    """Resolved H3 escalation override decision and surfacing payload."""

    escalated: bool
    override_requested: str | None
    override_applied: bool
    override_refused_reason: str | None
    trigger_reason: str | None
    from_role: str
    to_role: str | None
    approval_boundary: str | None
    protected_action_class: str | None
    request_id: str
    protected_assessment: ProtectedActionAssessment | None = None
    verifier_disagreement: VerifierDisagreementResult | None = None

    def to_surface_dict(self) -> dict[str, Any]:
        """Return the 10-field URE-2/HG-2/HG-3 aligned surfacing payload."""
        return {
            "escalated": self.escalated,
            "override_requested": self.override_requested,
            "override_applied": self.override_applied,
            "override_refused_reason": self.override_refused_reason,
            "trigger_reason": self.trigger_reason,
            "from_role": self.from_role,
            "to_role": self.to_role,
            "approval_boundary": self.approval_boundary,
            "protected_action_class": self.protected_action_class,
            "request_id": self.request_id,
        }


def resolve_escalation_override(
    *,
    request_id: str,
    from_role: str,
    to_role: str | None = None,
    consultant_role: str = "architect_general",
    override: str | None = None,
    force_escalation: bool | None = None,
    suppress_escalation: bool | None = None,
    legacy_x_escalation: str | None = None,
    base_escalated: bool = False,
    base_trigger_reason: str | None = None,
    action_context: Mapping[str, Any] | str | ProtectedActionClass | None = None,
    human_approved: bool = False,
    verifier_disagreement_input: Mapping[str, Any] | VerifierDisagreementResult | None = None,
    eligible: bool = True,
    ineligible_reason: str | None = None,
    approval_boundary: str | None = None,
) -> EscalationOverrideResolution:
    """Evaluate override rules with fail-closed HG-3 and HG-2 safety guards."""
    override_requested = normalize_escalation_override(
        override,
        force_escalation=force_escalation,
        suppress_escalation=suppress_escalation,
        legacy_x_escalation=legacy_x_escalation,
    )

    protected_assessment: ProtectedActionAssessment | None = None
    protected_action_class: str | None = None
    if action_context is not None:
        protected_assessment = classify_protected_action(action_context)
        if protected_assessment.is_protected:
            protected_action_class = ",".join(protected_assessment.matched_class_names)

    disagreement = _evaluate_verifier_disagreement_input(verifier_disagreement_input)
    hg3_mandatory = bool(
        protected_assessment is not None
        and protected_assessment.is_protected
        and not human_approved
    )
    hg2_mandatory = bool(disagreement is not None and disagreement.should_escalate)
    resolved_target = to_role or consultant_role

    if override_requested == "suppress":
        if hg3_mandatory:
            return EscalationOverrideResolution(
                escalated=True,
                override_requested=override_requested,
                override_applied=False,
                override_refused_reason=(
                    f"{SUPPRESS_REFUSED_HG3_PREFIX}:{protected_action_class}"
                ),
                trigger_reason=PROTECTED_ACTION_ESCALATION_REASON,
                from_role=from_role,
                to_role=resolved_target,
                approval_boundary=approval_boundary
                or hg3_approval_boundary(protected_action_class),
                protected_action_class=protected_action_class,
                request_id=request_id,
                protected_assessment=protected_assessment,
                verifier_disagreement=disagreement,
            )
        if hg2_mandatory:
            return EscalationOverrideResolution(
                escalated=True,
                override_requested=override_requested,
                override_applied=False,
                override_refused_reason=SUPPRESS_REFUSED_HG2,
                trigger_reason=VERIFIER_DISAGREEMENT_ESCALATION_REASON,
                from_role=from_role,
                to_role=resolved_target,
                approval_boundary=approval_boundary or APPROVAL_BOUNDARY_HG2,
                protected_action_class=protected_action_class,
                request_id=request_id,
                protected_assessment=protected_assessment,
                verifier_disagreement=disagreement,
            )
        if not eligible:
            return EscalationOverrideResolution(
                escalated=False,
                override_requested=override_requested,
                override_applied=False,
                override_refused_reason=ineligible_reason or "suppress_ineligible",
                trigger_reason=None,
                from_role=from_role,
                to_role=None,
                approval_boundary=None,
                protected_action_class=protected_action_class,
                request_id=request_id,
                protected_assessment=protected_assessment,
                verifier_disagreement=disagreement,
            )
        return EscalationOverrideResolution(
            escalated=False,
            override_requested=override_requested,
            override_applied=True,
            override_refused_reason=None,
            trigger_reason=TRIGGER_CALLER_SUPPRESSED,
            from_role=from_role,
            to_role=None,
            approval_boundary=None,
            protected_action_class=protected_action_class,
            request_id=request_id,
            protected_assessment=protected_assessment,
            verifier_disagreement=disagreement,
        )

    if override_requested == "force":
        if not eligible:
            if hg3_mandatory:
                return EscalationOverrideResolution(
                    escalated=True,
                    override_requested=override_requested,
                    override_applied=False,
                    override_refused_reason=ineligible_reason,
                    trigger_reason=PROTECTED_ACTION_ESCALATION_REASON,
                    from_role=from_role,
                    to_role=resolved_target,
                    approval_boundary=approval_boundary
                    or hg3_approval_boundary(protected_action_class),
                    protected_action_class=protected_action_class,
                    request_id=request_id,
                    protected_assessment=protected_assessment,
                    verifier_disagreement=disagreement,
                )
            if hg2_mandatory:
                return EscalationOverrideResolution(
                    escalated=True,
                    override_requested=override_requested,
                    override_applied=False,
                    override_refused_reason=ineligible_reason,
                    trigger_reason=VERIFIER_DISAGREEMENT_ESCALATION_REASON,
                    from_role=from_role,
                    to_role=resolved_target,
                    approval_boundary=approval_boundary or APPROVAL_BOUNDARY_HG2,
                    protected_action_class=protected_action_class,
                    request_id=request_id,
                    protected_assessment=protected_assessment,
                    verifier_disagreement=disagreement,
                )
            return EscalationOverrideResolution(
                escalated=False,
                override_requested=override_requested,
                override_applied=False,
                override_refused_reason=ineligible_reason or "force_ineligible",
                trigger_reason=base_trigger_reason,
                from_role=from_role,
                to_role=None,
                approval_boundary=None,
                protected_action_class=protected_action_class,
                request_id=request_id,
                protected_assessment=protected_assessment,
                verifier_disagreement=disagreement,
            )

        if hg3_mandatory:
            eff_trigger = PROTECTED_ACTION_ESCALATION_REASON
            eff_boundary = approval_boundary or hg3_approval_boundary(protected_action_class)
        elif hg2_mandatory:
            eff_trigger = VERIFIER_DISAGREEMENT_ESCALATION_REASON
            eff_boundary = approval_boundary or APPROVAL_BOUNDARY_HG2
        else:
            eff_trigger = base_trigger_reason or TRIGGER_CALLER_FORCED
            eff_boundary = approval_boundary or APPROVAL_BOUNDARY_FORCED

        return EscalationOverrideResolution(
            escalated=True,
            override_requested=override_requested,
            override_applied=True,
            override_refused_reason=None,
            trigger_reason=eff_trigger,
            from_role=from_role,
            to_role=resolved_target,
            approval_boundary=eff_boundary,
            protected_action_class=protected_action_class,
            request_id=request_id,
            protected_assessment=protected_assessment,
            verifier_disagreement=disagreement,
        )

    # "auto" or None
    if hg3_mandatory:
        return EscalationOverrideResolution(
            escalated=True,
            override_requested=override_requested,
            override_applied=False,
            override_refused_reason=None,
            trigger_reason=PROTECTED_ACTION_ESCALATION_REASON,
            from_role=from_role,
            to_role=resolved_target,
            approval_boundary=approval_boundary
            or hg3_approval_boundary(protected_action_class),
            protected_action_class=protected_action_class,
            request_id=request_id,
            protected_assessment=protected_assessment,
            verifier_disagreement=disagreement,
        )
    if hg2_mandatory:
        return EscalationOverrideResolution(
            escalated=True,
            override_requested=override_requested,
            override_applied=False,
            override_refused_reason=None,
            trigger_reason=VERIFIER_DISAGREEMENT_ESCALATION_REASON,
            from_role=from_role,
            to_role=resolved_target,
            approval_boundary=approval_boundary or APPROVAL_BOUNDARY_HG2,
            protected_action_class=protected_action_class,
            request_id=request_id,
            protected_assessment=protected_assessment,
            verifier_disagreement=disagreement,
        )
    if base_escalated:
        return EscalationOverrideResolution(
            escalated=True,
            override_requested=override_requested,
            override_applied=False,
            override_refused_reason=None,
            trigger_reason=base_trigger_reason or TRIGGER_QUALITY_ESCALATION,
            from_role=from_role,
            to_role=resolved_target,
            approval_boundary=approval_boundary or APPROVAL_BOUNDARY_QUALITY,
            protected_action_class=protected_action_class,
            request_id=request_id,
            protected_assessment=protected_assessment,
            verifier_disagreement=disagreement,
        )
    return EscalationOverrideResolution(
        escalated=False,
        override_requested=override_requested,
        override_applied=False,
        override_refused_reason=None,
        trigger_reason=base_trigger_reason,
        from_role=from_role,
        to_role=None,
        approval_boundary=None,
        protected_action_class=protected_action_class,
        request_id=request_id,
        protected_assessment=protected_assessment,
        verifier_disagreement=disagreement,
    )


__all__ = [
    "APPROVAL_BOUNDARY_FORCED",
    "APPROVAL_BOUNDARY_HG2",
    "APPROVAL_BOUNDARY_QUALITY",
    "ESCALATION_OVERRIDE_MODES",
    "EscalationOverrideResolution",
    "SUPPRESS_REFUSED_HG2",
    "SUPPRESS_REFUSED_HG3_PREFIX",
    "TRIGGER_CALLER_FORCED",
    "TRIGGER_CALLER_SUPPRESSED",
    "TRIGGER_QUALITY_ESCALATION",
    "hg3_approval_boundary",
    "normalize_escalation_override",
    "resolve_escalation_override",
]
