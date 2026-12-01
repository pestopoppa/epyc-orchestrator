"""TOC-CMP-9: Expected-value conditional depth escalation gate.

Implements the prospective, default-off orchestrator policy specified in
``docs/design/conditional-depth-gate-contract.md``:

* Requires ``P(fail) * rescue_value - (1 - P(fail)) * harm_if_correct > cost_multiplier``
  in consistent base-attempt cost units (strictly greater; equality denies).
* Rejects malformed, missing, nonfinite, boolean, or out-of-range inputs and
  unknown or mismatched role/model/depth/revision bindings (fail-closed).
* Restricts transitions to a single next-depth step (`d -> d + 1`) up to
  depth 2 (`target_depth > 2` and skipped depths stay unavailable).
* Holds target depth 2 behind an explicitly bound retained measured threshold
  (`Depth2MeasuredEvidence`); a boolean ``measured`` flag is insufficient.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

log = logging.getLogger(__name__)

_UNKNOWN_SENTINELS = frozenset({"", "unknown", "none", "null", "n/a", "na"})
_VALID_THRESHOLD_METRICS = frozenset(
    {"net_expected_value", "expected_rescue", "p_base_fail", "observed_value"}
)


@dataclass(frozen=True)
class DepthPolicyBinding:
    """Authoritative policy binding for a single depth transition."""

    target_role: str
    model_id: str
    current_depth: int
    target_depth: int
    calibration_revision: str
    valuation_revision: str
    cost_revision: str


@dataclass(frozen=True)
class DepthRequestBinding:
    """Per-request binding matched against ``DepthPolicyBinding``."""

    target_role: str
    model_id: str
    current_depth: int
    target_depth: int
    calibration_revision: str
    valuation_revision: str | None = None
    cost_revision: str | None = None


@dataclass(frozen=True)
class Depth2MeasuredEvidence:
    """Retained measured threshold evidence required for target depth 2."""

    evidence_id: str
    target_role: str
    model_id: str
    current_depth: int
    target_depth: int
    measured_threshold: float
    threshold_metric: str = "net_expected_value"
    observed_value: float | None = None


@dataclass(frozen=True)
class DepthGateDecision:
    """Structured outcome of evaluating the EV depth escalation gate."""

    admitted: bool
    status: str
    reason: str
    preserve_legacy: bool = False
    denied_by: str | None = None
    current_depth: int | None = None
    target_depth: int | None = None
    p_base_fail: float | None = None
    rescue_value: float | None = None
    cost_multiplier: float | None = None
    harm_if_correct: float | None = None
    expected_rescue: float | None = None
    expected_harm: float | None = None
    net_expected_value: float | None = None
    ev_passed: bool | None = None
    depth2_threshold_passed: bool | None = None
    policy_binding: dict[str, Any] | None = None
    request_binding: dict[str, Any] | None = None
    evidence_id: str | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        """Serialize gate inputs, bindings, EV terms, and denial reason for traces."""
        return asdict(self)


def calibrated_p_fail_from_success(p_success: Any, *, is_calibrated: bool = False) -> float:
    """Convert an explicitly calibrated ``COMP_r(x)`` success probability to ``p_base_fail``.

    Rejects raw competence scores, rankings, margins, or AUCs (``is_calibrated``
    must be ``True``), as well as booleans, nonfinite values, and values outside
    ``[0, 1]``.
    """
    if is_calibrated is not True:
        raise ValueError("uncalibrated competence/ranking/margin score cannot be used as probability")
    val, err = _validate_unit_float(p_success, name="p_success", min_val=0.0, max_val=1.0)
    if err is not None or val is None:
        raise ValueError(err or "invalid p_success")
    return 1.0 - val


def _validate_unit_float(
    value: Any,
    *,
    name: str,
    min_val: float = 0.0,
    max_val: float | None = None,
) -> tuple[float | None, str | None]:
    if value is None:
        return None, f"missing_{name}"
    if isinstance(value, bool):
        return None, f"boolean_{name}"
    if not isinstance(value, (int, float)):
        return None, f"non_numeric_{name}"
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError):
        return None, f"non_numeric_{name}"
    if not math.isfinite(fval):
        return None, f"nonfinite_{name}"
    if fval < min_val:
        return None, f"negative_or_below_min_{name}"
    if max_val is not None and fval > max_val:
        return None, f"above_max_{name}"
    return fval, None


def _validate_nonbool_int(value: Any, *, name: str) -> tuple[int | None, str | None]:
    if value is None:
        return None, f"missing_{name}"
    if isinstance(value, bool) or not isinstance(value, int):
        return None, f"invalid_int_{name}"
    return int(value), None


def _validate_token(value: Any, *, name: str) -> tuple[str | None, str | None]:
    if not isinstance(value, str):
        return None, f"missing_or_non_str_{name}"
    cleaned = value.strip()
    if cleaned.lower() in _UNKNOWN_SENTINELS:
        return None, f"unknown_{name}"
    return cleaned, None


def _coerce_policy_binding(raw: DepthPolicyBinding | Mapping[str, Any] | None) -> tuple[DepthPolicyBinding | None, str | None]:
    if raw is None:
        return None, "missing_policy_binding"
    if isinstance(raw, DepthPolicyBinding):
        data: Mapping[str, Any] = asdict(raw)
    elif isinstance(raw, Mapping):
        data = raw
    else:
        return None, "malformed_policy_binding"

    target_role, err = _validate_token(data.get("target_role"), name="policy.target_role")
    if err:
        return None, err
    model_id, err = _validate_token(data.get("model_id"), name="policy.model_id")
    if err:
        return None, err
    current_depth, err = _validate_nonbool_int(data.get("current_depth"), name="policy.current_depth")
    if err:
        return None, err
    target_depth, err = _validate_nonbool_int(data.get("target_depth"), name="policy.target_depth")
    if err:
        return None, err
    calibration_revision, err = _validate_token(
        data.get("calibration_revision"), name="policy.calibration_revision"
    )
    if err:
        return None, err
    valuation_revision, err = _validate_token(
        data.get("valuation_revision"), name="policy.valuation_revision"
    )
    if err:
        return None, err
    cost_revision, err = _validate_token(
        data.get("cost_revision"), name="policy.cost_revision"
    )
    if err:
        return None, err
    assert target_role and model_id and calibration_revision and valuation_revision and cost_revision
    assert current_depth is not None and target_depth is not None
    if current_depth < 0 or target_depth < 0:
        return None, "negative_policy_depth"
    return (
        DepthPolicyBinding(
            target_role=target_role,
            model_id=model_id,
            current_depth=current_depth,
            target_depth=target_depth,
            calibration_revision=calibration_revision,
            valuation_revision=valuation_revision,
            cost_revision=cost_revision,
        ),
        None,
    )


def _coerce_request_binding(
    raw: DepthRequestBinding | DepthPolicyBinding | Mapping[str, Any] | None,
) -> tuple[DepthRequestBinding | None, str | None]:
    if raw is None:
        return None, "missing_request_binding"
    if isinstance(raw, (DepthRequestBinding, DepthPolicyBinding)):
        data: Mapping[str, Any] = asdict(raw)
    elif isinstance(raw, Mapping):
        data = raw
    else:
        return None, "malformed_request_binding"

    target_role, err = _validate_token(data.get("target_role"), name="request.target_role")
    if err:
        return None, err
    model_id, err = _validate_token(data.get("model_id"), name="request.model_id")
    if err:
        return None, err
    current_depth, err = _validate_nonbool_int(data.get("current_depth"), name="request.current_depth")
    if err:
        return None, err
    target_depth, err = _validate_nonbool_int(data.get("target_depth"), name="request.target_depth")
    if err:
        return None, err
    calibration_revision, err = _validate_token(
        data.get("calibration_revision"), name="request.calibration_revision"
    )
    if err:
        return None, err

    val_rev_raw = data.get("valuation_revision")
    val_rev: str | None = None
    if val_rev_raw is not None:
        val_rev, err = _validate_token(val_rev_raw, name="request.valuation_revision")
        if err:
            return None, err

    cost_rev_raw = data.get("cost_revision")
    cost_rev: str | None = None
    if cost_rev_raw is not None:
        cost_rev, err = _validate_token(cost_rev_raw, name="request.cost_revision")
        if err:
            return None, err

    assert target_role and model_id and calibration_revision
    assert current_depth is not None and target_depth is not None
    if current_depth < 0 or target_depth < 0:
        return None, "negative_request_depth"
    return (
        DepthRequestBinding(
            target_role=target_role,
            model_id=model_id,
            current_depth=current_depth,
            target_depth=target_depth,
            calibration_revision=calibration_revision,
            valuation_revision=val_rev,
            cost_revision=cost_rev,
        ),
        None,
    )


def _coerce_depth2_evidence(
    raw: Depth2MeasuredEvidence | Mapping[str, Any] | None,
) -> tuple[Depth2MeasuredEvidence | None, str | None, str | None]:
    """Return ``(evidence, status, reason)`` for depth-2 evidence validation."""
    if raw is None:
        return None, "unavailable", "depth2_evidence_missing"

    if isinstance(raw, Depth2MeasuredEvidence):
        data: Mapping[str, Any] = asdict(raw)
    elif isinstance(raw, Mapping):
        data = raw
    else:
        return None, "unavailable", "depth2_evidence_malformed"

    if "measured" in data and "evidence_id" not in data and "measured_threshold" not in data:
        return None, "unavailable", "depth2_evidence_insufficient_measured_bool_only"

    evidence_id, err = _validate_token(data.get("evidence_id"), name="evidence_id")
    if err:
        return None, "unavailable", f"depth2_{err}"

    target_role, err = _validate_token(data.get("target_role"), name="evidence.target_role")
    if err:
        return None, "binding_mismatch", f"depth2_{err}"
    model_id, err = _validate_token(data.get("model_id"), name="evidence.model_id")
    if err:
        return None, "binding_mismatch", f"depth2_{err}"
    cur_depth, err = _validate_nonbool_int(data.get("current_depth"), name="evidence.current_depth")
    if err:
        return None, "invalid_input", f"depth2_{err}"
    tgt_depth, err = _validate_nonbool_int(data.get("target_depth"), name="evidence.target_depth")
    if err:
        return None, "invalid_input", f"depth2_{err}"

    metric = data.get("threshold_metric", "net_expected_value")
    if not isinstance(metric, str) or metric not in _VALID_THRESHOLD_METRICS:
        return None, "invalid_input", "depth2_invalid_threshold_metric"

    max_thresh = 1.0 if metric == "p_base_fail" else None
    threshold, err = _validate_unit_float(
        data.get("measured_threshold"),
        name="depth2_measured_threshold",
        min_val=0.0,
        max_val=max_thresh,
    )
    if err:
        return None, "invalid_input", err

    obs_raw = data.get("observed_value")
    obs_val: float | None = None
    if obs_raw is not None:
        obs_val, err = _validate_unit_float(obs_raw, name="depth2_observed_value", min_val=0.0)
        if err:
            return None, "invalid_input", err
    elif metric == "observed_value":
        return None, "invalid_input", "missing_depth2_observed_value"

    assert evidence_id and target_role and model_id
    assert cur_depth is not None and tgt_depth is not None and threshold is not None
    return (
        Depth2MeasuredEvidence(
            evidence_id=evidence_id,
            target_role=target_role,
            model_id=model_id,
            current_depth=cur_depth,
            target_depth=tgt_depth,
            measured_threshold=threshold,
            threshold_metric=metric,
            observed_value=obs_val,
        ),
        None,
        None,
    )


def evaluate_depth_escalation_gate(
    *,
    enabled: bool,
    p_base_fail: Any = None,
    rescue_value: Any = None,
    cost_multiplier: Any = None,
    harm_if_correct: Any = 0.0,
    policy_binding: DepthPolicyBinding | Mapping[str, Any] | None = None,
    request_binding: DepthRequestBinding | DepthPolicyBinding | Mapping[str, Any] | None = None,
    depth_evidence: Depth2MeasuredEvidence | Mapping[str, Any] | None = None,
) -> DepthGateDecision:
    """Evaluate the conditional expected-value depth escalation gate.

    Fail-closed on every error path when ``enabled=True``. When ``enabled=False``,
    returns ``status="disabled"`` with ``preserve_legacy=True`` without altering
    existing depth behavior.
    """
    if not enabled:
        return DepthGateDecision(
            admitted=False,
            status="disabled",
            reason="ev_depth_escalation_gate_disabled",
            preserve_legacy=True,
        )

    # 1. Validate numeric inputs strictly (reject None, bool, NaN, inf, out-of-range).
    p_fail, err = _validate_unit_float(p_base_fail, name="p_base_fail", min_val=0.0, max_val=1.0)
    if err is not None or p_fail is None:
        return DepthGateDecision(
            admitted=False,
            status="invalid_input",
            reason=err or "invalid_p_base_fail",
            denied_by="invalid_input",
        )
    r_val, err = _validate_unit_float(rescue_value, name="rescue_value", min_val=0.0)
    if err is not None or r_val is None:
        return DepthGateDecision(
            admitted=False,
            status="invalid_input",
            reason=err or "invalid_rescue_value",
            denied_by="invalid_input",
            p_base_fail=p_fail,
        )
    c_mult, err = _validate_unit_float(cost_multiplier, name="cost_multiplier", min_val=0.0)
    if err is not None or c_mult is None:
        return DepthGateDecision(
            admitted=False,
            status="invalid_input",
            reason=err or "invalid_cost_multiplier",
            denied_by="invalid_input",
            p_base_fail=p_fail,
            rescue_value=r_val,
        )
    h_val, err = _validate_unit_float(harm_if_correct, name="harm_if_correct", min_val=0.0)
    if err is not None or h_val is None:
        return DepthGateDecision(
            admitted=False,
            status="invalid_input",
            reason=err or "invalid_harm_if_correct",
            denied_by="invalid_input",
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
        )

    # 2. Validate policy and request bindings.
    policy, p_err = _coerce_policy_binding(policy_binding)
    req, r_err = _coerce_request_binding(request_binding)
    policy_dict = asdict(policy) if policy is not None else None
    req_dict = asdict(req) if req is not None else None

    if p_err is not None or policy is None:
        status = "invalid_input" if p_err and ("invalid_int" in p_err or "negative_" in p_err) else "binding_mismatch"
        return DepthGateDecision(
            admitted=False,
            status=status,
            reason=p_err or "invalid_policy_binding",
            denied_by=status,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            policy_binding=policy_dict,
            request_binding=req_dict,
        )

    if r_err is not None or req is None:
        status = "invalid_input" if r_err and ("invalid_int" in r_err or "negative_" in r_err) else "binding_mismatch"
        return DepthGateDecision(
            admitted=False,
            status=status,
            reason=r_err or "invalid_request_binding",
            denied_by=status,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            policy_binding=policy_dict,
            request_binding=req_dict,
        )

    # Check depth transition availability before or alongside binding checks:
    # Target depth > 2 or skipped depth (target != current + 1) is unavailable.
    if req.target_depth != req.current_depth + 1:
        return DepthGateDecision(
            admitted=False,
            status="unavailable",
            reason="skipped_or_non_unit_depth_transition",
            denied_by="unavailable",
            current_depth=req.current_depth,
            target_depth=req.target_depth,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            policy_binding=policy_dict,
            request_binding=req_dict,
        )

    if req.target_depth > 2:
        return DepthGateDecision(
            admitted=False,
            status="unavailable",
            reason="target_depth_gt_2_unavailable",
            denied_by="unavailable",
            current_depth=req.current_depth,
            target_depth=req.target_depth,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            policy_binding=policy_dict,
            request_binding=req_dict,
        )

    if req.target_depth < 1:
        return DepthGateDecision(
            admitted=False,
            status="unavailable",
            reason="invalid_target_depth",
            denied_by="unavailable",
            current_depth=req.current_depth,
            target_depth=req.target_depth,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            policy_binding=policy_dict,
            request_binding=req_dict,
        )

    # Check request <-> policy binding equality.
    mismatches: list[str] = []
    if req.target_role != policy.target_role:
        mismatches.append("target_role")
    if req.model_id != policy.model_id:
        mismatches.append("model_id")
    if req.current_depth != policy.current_depth or req.target_depth != policy.target_depth:
        mismatches.append("depth_transition")
    if req.calibration_revision != policy.calibration_revision:
        mismatches.append("calibration_revision")
    if req.valuation_revision is not None and req.valuation_revision != policy.valuation_revision:
        mismatches.append("valuation_revision")
    if req.cost_revision is not None and req.cost_revision != policy.cost_revision:
        mismatches.append("cost_revision")

    if mismatches:
        return DepthGateDecision(
            admitted=False,
            status="binding_mismatch",
            reason=f"binding_mismatch:{','.join(mismatches)}",
            denied_by="binding_mismatch",
            current_depth=req.current_depth,
            target_depth=req.target_depth,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            policy_binding=policy_dict,
            request_binding=req_dict,
        )

    # 3. For depth 2, validate separately bound retained measured evidence.
    ev2: Depth2MeasuredEvidence | None = None
    if req.target_depth == 2:
        ev2, ev_status, ev_reason = _coerce_depth2_evidence(depth_evidence)
        if ev2 is None:
            return DepthGateDecision(
                admitted=False,
                status=ev_status or "unavailable",
                reason=ev_reason or "depth2_evidence_unavailable",
                denied_by=ev_status or "unavailable",
                current_depth=req.current_depth,
                target_depth=req.target_depth,
                p_base_fail=p_fail,
                rescue_value=r_val,
                cost_multiplier=c_mult,
                harm_if_correct=h_val,
                policy_binding=policy_dict,
                request_binding=req_dict,
            )
        if (
            ev2.target_role != req.target_role
            or ev2.model_id != req.model_id
            or ev2.current_depth != 1
            or ev2.target_depth != 2
        ):
            return DepthGateDecision(
                admitted=False,
                status="binding_mismatch",
                reason="depth2_evidence_binding_mismatch",
                denied_by="binding_mismatch",
                current_depth=req.current_depth,
                target_depth=req.target_depth,
                p_base_fail=p_fail,
                rescue_value=r_val,
                cost_multiplier=c_mult,
                harm_if_correct=h_val,
                policy_binding=policy_dict,
                request_binding=req_dict,
                evidence_id=ev2.evidence_id,
            )

    # 4. Expected-value comparison (strict >; equality denies).
    expected_rescue = p_fail * r_val
    expected_harm = (1.0 - p_fail) * h_val
    net_ev = expected_rescue - expected_harm
    ev_passed = net_ev > c_mult

    if req.target_depth == 1:
        if not ev_passed:
            reason = (
                "harm_adjusted_ev_not_strictly_greater_than_cost"
                if (expected_harm > 0.0 and expected_rescue > c_mult)
                else "ev_not_strictly_greater_than_cost"
            )
            return DepthGateDecision(
                admitted=False,
                status="denied",
                reason=reason,
                denied_by="ev_inequality",
                current_depth=req.current_depth,
                target_depth=req.target_depth,
                p_base_fail=p_fail,
                rescue_value=r_val,
                cost_multiplier=c_mult,
                harm_if_correct=h_val,
                expected_rescue=expected_rescue,
                expected_harm=expected_harm,
                net_expected_value=net_ev,
                ev_passed=False,
                depth2_threshold_passed=None,
                policy_binding=policy_dict,
                request_binding=req_dict,
            )
        return DepthGateDecision(
            admitted=True,
            status="admitted",
            reason="admitted_depth_1",
            denied_by=None,
            current_depth=req.current_depth,
            target_depth=req.target_depth,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            expected_rescue=expected_rescue,
            expected_harm=expected_harm,
            net_expected_value=net_ev,
            ev_passed=True,
            depth2_threshold_passed=None,
            policy_binding=policy_dict,
            request_binding=req_dict,
        )

    # 5. Depth 2: require BOTH EV comparison and separately bound measured threshold.
    assert ev2 is not None
    if ev2.threshold_metric == "p_base_fail":
        metric_val = p_fail
    elif ev2.threshold_metric == "expected_rescue":
        metric_val = expected_rescue
    elif ev2.threshold_metric == "observed_value":
        assert ev2.observed_value is not None
        metric_val = ev2.observed_value
    else:
        metric_val = net_ev

    threshold_passed = metric_val >= ev2.measured_threshold

    if (not ev_passed) and (not threshold_passed):
        return DepthGateDecision(
            admitted=False,
            status="denied",
            reason="ev_and_depth2_measured_threshold_failed",
            denied_by="ev_inequality_and_depth2_threshold",
            current_depth=req.current_depth,
            target_depth=req.target_depth,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            expected_rescue=expected_rescue,
            expected_harm=expected_harm,
            net_expected_value=net_ev,
            ev_passed=False,
            depth2_threshold_passed=False,
            policy_binding=policy_dict,
            request_binding=req_dict,
            evidence_id=ev2.evidence_id,
        )
    if not ev_passed:
        return DepthGateDecision(
            admitted=False,
            status="denied",
            reason="ev_not_strictly_greater_than_cost",
            denied_by="ev_inequality",
            current_depth=req.current_depth,
            target_depth=req.target_depth,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            expected_rescue=expected_rescue,
            expected_harm=expected_harm,
            net_expected_value=net_ev,
            ev_passed=False,
            depth2_threshold_passed=True,
            policy_binding=policy_dict,
            request_binding=req_dict,
            evidence_id=ev2.evidence_id,
        )
    if not threshold_passed:
        return DepthGateDecision(
            admitted=False,
            status="denied",
            reason="depth2_measured_threshold_not_met",
            denied_by="depth2_measured_threshold",
            current_depth=req.current_depth,
            target_depth=req.target_depth,
            p_base_fail=p_fail,
            rescue_value=r_val,
            cost_multiplier=c_mult,
            harm_if_correct=h_val,
            expected_rescue=expected_rescue,
            expected_harm=expected_harm,
            net_expected_value=net_ev,
            ev_passed=True,
            depth2_threshold_passed=False,
            policy_binding=policy_dict,
            request_binding=req_dict,
            evidence_id=ev2.evidence_id,
        )

    return DepthGateDecision(
        admitted=True,
        status="admitted",
        reason="admitted_depth_2",
        denied_by=None,
        current_depth=req.current_depth,
        target_depth=req.target_depth,
        p_base_fail=p_fail,
        rescue_value=r_val,
        cost_multiplier=c_mult,
        harm_if_correct=h_val,
        expected_rescue=expected_rescue,
        expected_harm=expected_harm,
        net_expected_value=net_ev,
        ev_passed=True,
        depth2_threshold_passed=True,
        policy_binding=policy_dict,
        request_binding=req_dict,
        evidence_id=ev2.evidence_id,
    )


def evaluate_ctx_depth_escalation_gate(
    ctx: Any,
    *,
    next_tier: Any = None,
) -> DepthGateDecision:
    """Graph-context adapter for ``evaluate_depth_escalation_gate``.

    When ``ev_depth_escalation_gate`` is OFF, callers must short-circuit before
    calling this helper so zero artifacts are touched. When ON, reads the gate
    payload from ``ctx.state.artifacts['depth_escalation_gate_input']`` (or
    ``'ev_depth_gate'``), records the structured decision into
    ``ctx.state.artifacts['depth_escalation_gate']`` and
    ``ctx.state.artifacts['depth_escalation_gate_history']``, and fails closed
    on missing/invalid/mismatched/unavailable inputs.
    """
    state = getattr(ctx, "state", None)
    artifacts = getattr(state, "artifacts", None)
    payload = None
    if isinstance(artifacts, dict):
        payload = artifacts.get("depth_escalation_gate_input")
        if payload is None:
            payload = artifacts.get("ev_depth_gate")

    if not isinstance(payload, Mapping):
        decision = evaluate_depth_escalation_gate(enabled=True)
    else:
        req_binding = payload.get("request_binding")
        if req_binding is None and next_tier is not None and state is not None:
            model_id = payload.get("model_id")
            cal_rev = payload.get("calibration_revision")
            if model_id is not None and cal_rev is not None:
                cur_d = getattr(state, "escalation_count", 0)
                req_binding = {
                    "target_role": str(next_tier),
                    "model_id": model_id,
                    "current_depth": cur_d,
                    "target_depth": cur_d + 1,
                    "calibration_revision": cal_rev,
                }
        decision = evaluate_depth_escalation_gate(
            enabled=True,
            p_base_fail=payload.get("p_base_fail"),
            rescue_value=payload.get("rescue_value"),
            cost_multiplier=payload.get("cost_multiplier"),
            harm_if_correct=payload.get("harm_if_correct", 0.0),
            policy_binding=payload.get("policy_binding"),
            request_binding=req_binding,
            depth_evidence=payload.get("depth_evidence"),
        )

    trace_record = decision.to_trace_dict()
    if isinstance(artifacts, dict):
        artifacts["depth_escalation_gate"] = trace_record
        history = artifacts.get("depth_escalation_gate_history")
        if not isinstance(history, list):
            history = []
            artifacts["depth_escalation_gate_history"] = history
        history.append(trace_record)

    if not decision.admitted:
        log.warning(
            "TOC-CMP-9 ev_depth_escalation_gate denied escalation: status=%s reason=%s denied_by=%s",
            decision.status,
            decision.reason,
            decision.denied_by,
        )
    else:
        log.info(
            "TOC-CMP-9 ev_depth_escalation_gate admitted escalation: depth=%s->%s net_ev=%.4f cost=%.4f",
            decision.current_depth,
            decision.target_depth,
            decision.net_expected_value or 0.0,
            decision.cost_multiplier or 0.0,
        )
    return decision
