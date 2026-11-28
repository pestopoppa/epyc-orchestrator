"""Offline routing recommendations and replay for taskflow canary evidence."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.registry.model_descriptors import load_yaml_mapping

Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]
SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
FRESH_VISION_TASK = "AP-FRESH-VISION-DIMENSIONS"
Scope = Literal["none", "diagnostic", "review_bundle", "full_context"]
Verdict = Literal["accepted", "rejected", "unresolved"]
Check = Literal["pass", "fail", "unknown"]
Device = Literal["cpu", "gpu"]
Brief = Literal["detailed", "accurate-light-v2"]
USAGE_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)
COST_OBJECTIVE_FIELDS = ("cached_input_tokens", "uncached_input_tokens", "output_tokens")
SCOPE_ORDER: tuple[Scope, ...] = ("none", "diagnostic", "review_bundle", "full_context")


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class PaidCall(Record):
    source: str
    role: str
    usage: dict[str, Count | None]
    cli_wall_s: Seconds | None
    export_scope: Scope | None = None
    advisory: Literal["ACCEPT", "REJECT"] | None = None
    qualification: str | None = None

    @model_validator(mode="after")
    def check_usage(self) -> PaidCall:
        if set(self.usage) != set(USAGE_FIELDS):
            raise ValueError("record each usage field explicitly, using null for unknown")
        total, cached, uncached, output, reasoning = (self.usage[key] for key in USAGE_FIELDS)
        if total is not None and cached is not None and uncached is not None:
            if total != cached + uncached:
                raise ValueError("cached and uncached input must sum to total input")
        if output is not None and reasoning is not None and reasoning > output:
            raise ValueError("reasoning is a subset of output")
        return self


class Phase(Record):
    source: str
    profile: str
    sampling: dict[str, float | int | None] | None
    thinking: bool
    thinking_effort: str | None = None
    fresh_session: bool | None = None
    prompt_sha256: str | None = None
    task_spec_sha256: str | None = None
    model_manifest_sha256: str | None = None
    wall_budget_s: PositiveSeconds | None
    primary_token_cap: Count | None
    chain_token_budget: Count | None
    worker_wall_s: Seconds | None
    generated_known: Count | None
    generation_unknown_receipts: Count | None
    worker_status: str
    censored: bool
    checks: list[Check]
    qualified_check: Check | None = None
    qualified_check_evidence: str | None = None
    guidance: list[str]
    warning_enabled: bool = False
    warnings_delivered: Count | None = None

    @model_validator(mode="after")
    def check_evidence(self) -> Phase:
        if self.qualified_check and not self.qualified_check_evidence:
            raise ValueError("a qualified check requires its evidence")
        if self.warnings_delivered and not self.warning_enabled:
            raise ValueError("a delivered warning requires an enabled warning path")
        return self

    @property
    def check(self) -> Check:
        return self.qualified_check or (self.checks[-1] if self.checks else "unknown")


class TrustedTaskChecks(Record):
    task_sha256: SHA256
    source_revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    validator_sha256: dict[str, SHA256] = Field(min_length=1)
    required_surfaces: list[str] = Field(min_length=1)


class Observation(Record):
    task: str
    brief: Brief
    source: str
    model_id: str
    device: Device
    build: str
    serving_context: str
    tool_profile: str
    branch: str
    phases: list[str] = Field(min_length=1)
    paid_calls: list[str]
    # Completeness within the source ledger's metered CLI scope, not whole-workflow cost.
    paid_calls_complete: bool
    owner: Verdict
    owner_evidence: str | None = None
    acceptance_scope: str = "original"
    task_deadline_s: PositiveSeconds | None = None
    task_elapsed_s: Seconds | None = None
    route_hint: bool = False
    generic_execution_guidance: bool = False
    trusted_task_checks: TrustedTaskChecks | None = None


class Baseline(Record):
    source: str
    task: str
    brief: Brief
    paid_calls: list[str] = Field(min_length=1)
    acceptance_scope: str = "original"


class CanaryEvidence(Record):
    schema_version: Literal[1]
    sources: dict[str, str]
    tool_profiles: dict[str, list[str]]
    serving_contexts: dict[str, dict[str, str | int]]
    tasks: dict[str, Literal["implementation", "source_analysis"]]
    phases: dict[str, Phase]
    observations: dict[str, Observation]
    paid_calls: dict[str, PaidCall]
    baselines: list[Baseline]
    campaign_overhead: dict[str, dict[str, str | int | dict[str, int]]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def check_references(self) -> CanaryEvidence:
        baseline_keys = {(row.task, row.brief, row.acceptance_scope) for row in self.baselines}
        if len(baseline_keys) != len(self.baselines):
            raise ValueError("duplicate main-only baseline scope")
        for row in self.baselines:
            if set(row.paid_calls) - self.paid_calls.keys():
                raise ValueError(f"{row.task}: unknown baseline paid call")
        for observation_id, row in self.observations.items():
            if row.task not in self.tasks or row.tool_profile not in self.tool_profiles:
                raise ValueError(f"{observation_id}: unknown task or tool profile")
            if row.serving_context not in self.serving_contexts:
                raise ValueError(f"{observation_id}: unknown serving context")
            if set(row.paid_calls) - self.paid_calls.keys() or set(row.phases) - self.phases.keys():
                raise ValueError(f"{observation_id}: unknown paid call or worker phase")
            if len(set(row.phases)) != len(row.phases):
                raise ValueError(f"{observation_id}: duplicate worker phase")
            if row.owner != "unresolved" and row.owner_evidence is None:
                raise ValueError(f"{observation_id}: missing owner disposition evidence")
        return self


class DiagnosticPacket(Record):
    """An export proposal records field presence and authorization, never private content."""

    scope: Scope
    privacy_approved: bool
    failure: bool
    expected_invariant: bool
    symbol_signatures: bool
    necessary_snippets_only: bool

    def can_send(self) -> bool:
        return (
            self.scope == "diagnostic"
            and self.privacy_approved
            and self.failure
            and self.expected_invariant
            and self.symbol_signatures
            and self.necessary_snippets_only
        )


class TaskAnalogy(Record):
    reference_task: str
    basis: str = Field(min_length=1)
    exploratory: bool


class ShadowScenario(Record):
    task: str
    brief: Brief
    acceptance_scope: str = "original"
    constrained: bool
    deterministic_acceptance: bool
    deadline_s: PositiveSeconds
    elapsed_s: Seconds = 0
    # Reserve covers handoff/acceptance and any planned fallback, outside local worker time.
    fallback_reserve_s: PositiveSeconds
    local_phase_budget_s: PositiveSeconds | None = None
    available_devices: list[Device]
    compatible_serving_contexts: list[str] | None = None
    local_execution_context: str | None = None
    task_analogy: TaskAnalogy | None = None
    allow_generic_execution_guidance: bool = False
    candidate_check: Check = "unknown"
    owner: Verdict = "unresolved"
    phase_censored: bool = False
    actionable_local_diagnostic: bool = False
    paid_help_budgeted: bool = False
    packet: DiagnosticPacket | None = None
    trusted_task_checks: TrustedTaskChecks | None = None
    vision_geometry_advisory: Literal["oversized-single-pixel-axes"] | None = None

    @model_validator(mode="after")
    def check_analogy(self) -> ShadowScenario:
        if self.task_analogy is not None and self.task_analogy.reference_task == self.task:
            raise ValueError("task analogy must use a distinct reference task")
        if self.vision_geometry_advisory and (
            self.task_analogy is not None or self.task == FRESH_VISION_TASK
        ):
            raise ValueError(
                "vision geometry advisories apply to distinct tasks without another analogy"
            )
        return self


def _total(values: list[int | float | None], complete: bool = True) -> dict:
    known = [value for value in values if value is not None]
    missing = len(values) - len(known)
    return {
        "total": sum(known) if not missing and complete else None,
        "known_sum": sum(known) if known or (not values and complete) else None,
        "unknown_count": missing,
    }


def paid_costs(evidence: CanaryEvidence, call_ids: list[str], *, complete: bool) -> dict:
    """One charge per terminal call, even when an advisory was consumed again."""
    calls = {call_id: evidence.paid_calls[call_id] for call_id in dict.fromkeys(call_ids)}
    return {
        "recorded_calls": {call_id: call.model_dump() for call_id, call in calls.items()},
        "ledger_complete": complete,
        "usage": {
            key: _total([call.usage[key] for call in calls.values()], complete)
            for key in USAGE_FIELDS
        },
        "summed_cli_wall_s": _total([call.cli_wall_s for call in calls.values()], complete),
        "widest_export_scope": max(
            (call.export_scope for call in calls.values()), key=SCOPE_ORDER.index, default="none"
        )
        if complete and all(call.export_scope is not None for call in calls.values())
        else None,
    }


def _next_action(scenario: ShadowScenario, has_local_route: bool) -> str:
    remaining_s = scenario.deadline_s - scenario.elapsed_s
    if (
        remaining_s >= 0
        and scenario.candidate_check == "pass"
        and scenario.owner == "accepted"
        and not scenario.phase_censored
    ):
        return "retain_accepted_artifact"
    if remaining_s <= 0:
        return "deadline_reached"
    if (
        scenario.candidate_check == "pass"
        and scenario.owner == "unresolved"
        and not scenario.phase_censored
    ):
        return "owner_acceptance"
    local_fits = (
        scenario.local_phase_budget_s is not None
        and scenario.local_phase_budget_s + scenario.fallback_reserve_s <= remaining_s
    )
    if (
        scenario.constrained
        and scenario.deterministic_acceptance
        and local_fits
        and scenario.available_devices
    ):
        if scenario.candidate_check == "fail" and scenario.actionable_local_diagnostic:
            return "local_deterministic_repair"
        if scenario.candidate_check == "unknown" and scenario.owner == "unresolved":
            if has_local_route and not scenario.phase_censored:
                return "local_first"
    if (
        scenario.paid_help_budgeted
        and remaining_s >= scenario.fallback_reserve_s
        and scenario.packet is not None
        and scenario.packet.can_send()
    ):
        return "targeted_paid_diagnosis_or_review"
    return "owner_fallback"


def _objective(costs: dict) -> tuple | None:
    dimensions = tuple(costs["usage"][field]["total"] for field in COST_OBJECTIVE_FIELDS)
    scope = costs["widest_export_scope"]
    return (*dimensions, SCOPE_ORDER.index(scope)) if scope and None not in dimensions else None


def _dominates(left: tuple, right: tuple) -> bool:
    return left != right and all(a <= b for a, b in zip(left, right, strict=True))


def shadow_plan(
    evidence: CanaryEvidence,
    scenario: ShadowScenario,
    descriptor_ids: set[str],
) -> dict:
    """Use comparable local hints inside the declared deadline and privacy boundary."""
    analogy = scenario.task_analogy
    advisory = scenario.vision_geometry_advisory
    reference_task = (
        FRESH_VISION_TASK if advisory else (analogy.reference_task if analogy else scenario.task)
    )
    if analogy is not None and reference_task not in evidence.tasks:
        raise ValueError(f"unknown historical analogy task: {reference_task}")
    hints = {}
    for row_id, row in evidence.observations.items():
        phase = evidence.phases[row.phases[0]]
        if (
            not row.route_hint
            or row.model_id not in descriptor_ids
            or row.device not in scenario.available_devices
            or (row.generic_execution_guidance and not scenario.allow_generic_execution_guidance)
            or (
                scenario.compatible_serving_contexts is not None
                and row.serving_context not in scenario.compatible_serving_contexts
            )
            or (row.task, row.brief, row.acceptance_scope)
            != (reference_task, scenario.brief, scenario.acceptance_scope)
            or phase.wall_budget_s is None
            or scenario.local_phase_budget_s is None
            or phase.wall_budget_s > scenario.local_phase_budget_s
            or any(evidence.phases[key].censored for key in row.phases)
            or not _candidate_accepted(evidence, row)
        ):
            continue
        trusted = row.trusted_task_checks
        requested = scenario.trusted_task_checks
        if trusted is not None or advisory:
            if (
                trusted is None
                or requested is None
                or analogy is not None
                or not scenario.constrained
                or not scenario.deterministic_acceptance
                or scenario.compatible_serving_contexts is None
                or phase.task_spec_sha256 != trusted.task_sha256
                or phase.qualified_check != "pass"
                or "fail" in phase.checks
                or row.task_deadline_s is None
                or scenario.deadline_s < row.task_deadline_s
                or _deadline_status(row, phase.worker_wall_s) != "met"
            ):
                continue
            if advisory:
                if requested.task_sha256 == trusted.task_sha256 or not (
                    set(trusted.required_surfaces) <= set(requested.required_surfaces)
                ):
                    continue
            elif requested != trusted:
                continue
        costs = paid_costs(evidence, row.paid_calls, complete=row.paid_calls_complete)
        hints[row_id] = {
            "model_id": row.model_id,
            "device": row.device,
            "served_profile": row.serving_context,
            "tool_profile": row.tool_profile,
            "thinking": phase.thinking,
            "sampling": phase.sampling,
            "observed_guidance": phase.guidance,
            "warnings_delivered": phase.warnings_delivered,
            "phase_budget_s": phase.wall_budget_s,
            "historical_cost_objective": _objective(costs),
            "trusted_task_checks": (
                row.trusted_task_checks.model_dump() if row.trusted_task_checks else None
            ),
        }
    objectives = {
        row_id: hint["historical_cost_objective"]
        for row_id, hint in hints.items()
        if hint["historical_cost_objective"] is not None
    }
    frontier = [
        row_id
        for row_id, objective in objectives.items()
        if not any(_dominates(other, objective) for other in objectives.values())
    ]
    unranked = [row_id for row_id in hints if row_id not in objectives]
    baseline = next(
        (
            row
            for row in evidence.baselines
            if (row.task, row.brief, row.acceptance_scope)
            == (reference_task, scenario.brief, scenario.acceptance_scope)
        ),
        None,
    )
    return {
        "mode": "shadow",
        "task": scenario.task,
        "local_execution_context": scenario.local_execution_context,
        "evidence_match": "vision_geometry_advisory"
        if advisory
        else ("analogy" if analogy else "exact_task"),
        "vision_geometry_advisory": advisory,
        "fresh_owner_checks_required": scenario.trusted_task_checks.model_dump()
        if advisory and hints and scenario.trusted_task_checks
        else None,
        "task_analogy": analogy.model_dump() if analogy else None,
        "action": _next_action(scenario, bool(hints)),
        "deadline": {
            "whole_task_s": scenario.deadline_s,
            "elapsed_s": scenario.elapsed_s,
            "local_phase_budget_s": scenario.local_phase_budget_s,
            "fallback_and_acceptance_reserve_s": scenario.fallback_reserve_s,
        },
        "historical_hints": hints,
        "metered_cost_dimensions": [*COST_OBJECTIVE_FIELDS, "export_scope_rank"],
        "metered_cost_frontier": frontier,
        "unknown_cost_or_export_scope": unranked,
        "preferred_hints": [*frontier, *unranked],
        "historical_main_only": (
            {
                **baseline.model_dump(),
                "paid": paid_costs(evidence, baseline.paid_calls, complete=True),
            }
            if baseline is not None
            else None
        ),
        "capability_and_cost_scope": (
            "Candidate recommendation only. Fresh capability, deadline compliance, and paid or export savings require fresh receipts."
        ),
        "paid_packet": {
            "allowed_fields": [
                "failure",
                "expected_invariant",
                "symbol_signatures",
                "necessary_snippets",
            ],
            "authorizes_export": False,
        },
    }


def _candidate_accepted(evidence: CanaryEvidence, row: Observation) -> bool:
    last = evidence.phases[row.phases[-1]]
    return last.check == "pass" and not last.censored and row.owner == "accepted"


def _deadline_status(row: Observation, worker_wall_s: float | None) -> str:
    if row.task_deadline_s is None:
        return "unknown"
    if worker_wall_s is not None and worker_wall_s > row.task_deadline_s:
        return "missed"
    if row.task_elapsed_s is None:
        return "unknown"
    return "met" if row.task_elapsed_s <= row.task_deadline_s else "missed"


def _replay_row(evidence: CanaryEvidence, row: Observation, baseline: Baseline | None) -> dict:
    phases = {key: evidence.phases[key] for key in row.phases}
    last = phases[row.phases[-1]]
    worker = _total([phase.worker_wall_s for phase in phases.values()])
    worker_wall_s = worker["total"]
    candidate_accepted = _candidate_accepted(evidence, row)
    deadline = _deadline_status(row, worker_wall_s)
    cost = paid_costs(evidence, row.paid_calls, complete=row.paid_calls_complete)
    direct = paid_costs(evidence, baseline.paid_calls, complete=True) if baseline else None
    differences = None
    if direct is not None:
        differences = {}
        for key in USAGE_FIELDS:
            local_value = cost["usage"][key]["total"]
            direct_value = direct["usage"][key]["total"]
            differences[key] = (
                local_value - direct_value
                if local_value is not None and direct_value is not None
                else None
            )
    return {
        **row.model_dump(),
        "phases": {key: phase.model_dump() for key, phase in phases.items()},
        "worker_wall_s": worker,
        "candidate_check": last.check,
        "owner_accepted_check_passed_candidate": candidate_accepted,
        "has_censored_ancestor": any(phase.censored for phase in phases.values()),
        "final_phase_censored": last.censored,
        "task_deadline_status": deadline,
        "accepted_per_worker_hour": (
            3600 * int(candidate_accepted) / worker_wall_s if worker_wall_s else None
        ),
        "accepted_by_deadline": None
        if candidate_accepted and deadline == "unknown"
        else (candidate_accepted and deadline == "met"),
        "paid": cost,
        "historical_main_only": {**baseline.model_dump(), "paid": direct} if baseline else None,
        "historical_metered_cli_token_delta": differences,
    }


def build_shadow_report(
    descriptors_path: Path,
    evidence: CanaryEvidence,
    scenario: ShadowScenario | None = None,
) -> dict:
    """Join the real physical model descriptors, without touching the active router."""
    descriptors = load_yaml_mapping(descriptors_path)
    descriptor_ids = {record["model_id"] for record in descriptors["models"]}
    missing = {row.model_id for row in evidence.observations.values()} - descriptor_ids
    if missing:
        raise ValueError(
            f"canary models absent from compiled descriptors: {', '.join(sorted(missing))}"
        )
    baselines = {(row.task, row.brief, row.acceptance_scope): row for row in evidence.baselines}
    rows = {
        row_id: _replay_row(
            evidence, row, baselines.get((row.task, row.brief, row.acceptance_scope))
        )
        for row_id, row in evidence.observations.items()
    }
    return {
        "mode": "shadow",
        "sources": evidence.sources,
        "campaign_overhead_excluded_from_per_arm_costs": evidence.campaign_overhead,
        "descriptor_version": descriptors["descriptor_version"],
        "tool_profiles": evidence.tool_profiles,
        "serving_contexts": evidence.serving_contexts,
        "observation_counts_by_model": dict(Counter(row["model_id"] for row in rows.values())),
        "observations": rows,
        "plan": shadow_plan(evidence, scenario, descriptor_ids) if scenario else None,
        "limits": [
            "Historical CLI vectors cover recorded calls only. They exclude unisolated management and setup.",
            "Private-context scope is unknown unless separately recorded. Cache counters do not measure export.",
            "Worker hours are route-specific work, including tools, with no summation across alternatives.",
            "A source-matched historical implementation is cost context. It does not establish a fresh matched comparison.",
        ],
    }
