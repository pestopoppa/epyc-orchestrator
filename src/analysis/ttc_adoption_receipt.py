"""TTC task-type evidence, supplementing the existing paired adoption gate.

Rates are proportions; deltas and confidence interval endpoints are percentage
points. The split gate is necessary but not sufficient for adoption.
"""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class TaskBucket(StrictModel):
    n_tasks: int = Field(gt=0)
    baseline_pass_rate: float = Field(ge=0, le=1)
    ttc_pass_rate: float = Field(ge=0, le=1)
    delta_pp: float = Field(ge=-100, le=100)
    ci_95: tuple[float, float]
    compute_budget_ratio: float = Field(gt=0)

    @model_validator(mode="after")
    def check_metrics(self):
        expected = 100 * (self.ttc_pass_rate - self.baseline_pass_rate)
        if abs(self.delta_pp - expected) > 1e-6:
            raise ValueError("delta_pp must equal the difference in rates in percentage points")
        low, high = self.ci_95
        if not -100 <= low <= self.delta_pp <= high <= 100:
            raise ValueError("ci_95 must be ordered, bounded, and contain delta_pp")
        return self


class TTCAdoptionReceipt(StrictModel):
    schema_version: Literal["ttc-adoption-receipt.v1"] = "ttc-adoption-receipt.v1"
    refinement: TaskBucket | None
    composition: TaskBucket | None
    delta_threshold_pp: float = Field(gt=0, le=100)
    claim: Literal["refinement_only", "composition_generalization", "no_gain"]
    # This is the outcome of the separate, pre-existing paired TTC gate.
    existing_ttc_gate_passed: bool
    adoption_gate_passed: bool

    @model_validator(mode="after")
    def check_claim_and_gate(self):
        if self.refinement is None and self.composition is None:
            raise ValueError("at least one task bucket is required")
        composition_passes = (
            self.composition is not None and self.composition.delta_pp >= self.delta_threshold_pp
        )
        refinement_passes = (
            self.refinement is not None and self.refinement.delta_pp >= self.delta_threshold_pp
        )
        if self.claim == "composition_generalization" and not composition_passes:
            raise ValueError("composition claim requires a passing composition bucket")
        if self.claim == "refinement_only" and not refinement_passes:
            raise ValueError("refinement claim requires a passing refinement bucket")
        if self.adoption_gate_passed and (
            not self.existing_ttc_gate_passed
            or self.claim == "no_gain"
            or (self.claim == "composition_generalization" and not composition_passes)
        ):
            raise ValueError("adoption requires the existing TTC gate and evidence for the claim")
        return self


def build_ttc_receipt(
    *,
    refinement: TaskBucket | None,
    composition: TaskBucket | None,
    delta_threshold_pp: float,
    existing_ttc_gate_passed: bool,
) -> TTCAdoptionReceipt:
    """Derive the strongest supported claim; preserve the separate TTC gate."""
    if composition is not None and composition.delta_pp >= delta_threshold_pp:
        claim = "composition_generalization"
    elif refinement is not None and refinement.delta_pp >= delta_threshold_pp:
        claim = "refinement_only"
    else:
        claim = "no_gain"
    return TTCAdoptionReceipt(
        refinement=refinement,
        composition=composition,
        delta_threshold_pp=delta_threshold_pp,
        claim=claim,
        existing_ttc_gate_passed=existing_ttc_gate_passed,
        adoption_gate_passed=existing_ttc_gate_passed and claim != "no_gain",
    )


def validate_ttc_receipt(receipt: dict) -> TTCAdoptionReceipt:
    """Validate decoded JSON, including the claim and adoption invariants."""
    # JSON arrays are the serialized form of confidence interval tuples.
    return TTCAdoptionReceipt.model_validate_json(json.dumps(receipt))
