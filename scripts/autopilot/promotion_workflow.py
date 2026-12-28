#!/usr/bin/env python3
"""W4 Capability Registry Promotion Workflow & First-Cohort Audit Tooling.

Implements the §C.3 promotion pass (`fable5-findings-04-impl-plan.md`):
evaluates capability rows against all four fail-closed promotion gates:
  1. descriptor_and_applicator_wired
  2. range_validated
  3. kill_condition_written
  4. shadowed_trial_attested (requires explicit passing attestation receipt)

By default, runs in read-only audit mode (no live server restart, no mutation
of ``orchestration/capability_registry.yaml`` or any production state).
In ``--apply --out <path>`` mode, promotes qualifying rows
(``actionable_by: operator -> autopilot``, ``promotion_state: promoted``) to a
target copy/fixture with schema validation and atomic rollback on failure.
Modifying the production registry path in-place is refused unless explicitly
requested with ``--yes-modify-production`` AND non-synthetic real attestations.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

ORCH_ROOT = Path(__file__).resolve().parents[2]
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

from src.registry.capability_registry import (  # noqa: E402
    DEFAULT_CAPABILITY_REGISTRY,
    CapabilityRegistryError,
    load_capability_registry,
)

try:  # noqa: E402
    from scripts.autopilot import config_applicator
except ImportError:  # pragma: no cover - path-dependent import
    import config_applicator  # type: ignore[no-redef]


REPORT_SCHEMA = "epyc.w4_promotion_pass.v1"
ATTESTATION_SCHEMA = "epyc.w4_shadowed_trial_attestation.v1"
AUDIT_LOG_SCHEMA = "epyc.w4_promotion_audit.v1"

FIRST_COHORT_IDS: tuple[str, ...] = (
    "moe_spec_budget",
    "per_role_enable_thinking",
    "ea_compaction_profiles",
    "draft_max_p_split",
    "edit_transaction_auto_routing",
)

GATE_NAMES: tuple[str, ...] = (
    "descriptor_and_applicator_wired",
    "range_validated",
    "kill_condition_written",
    "shadowed_trial_attested",
)

DEFAULT_MODEL_DESCRIPTORS_PATH = ORCH_ROOT / "orchestration" / "model_descriptors.yaml"
DEFAULT_MODEL_REGISTRY_PATH = ORCH_ROOT / "orchestration" / "model_registry.yaml"
DEFAULT_REVIEW_PLANE_KNOBS_PATH = ORCH_ROOT / "orchestration" / "review_plane_knobs.yaml"

_PLACEHOLDER_STRINGS = frozenset(
    {"", "none", "null", "tbd", "todo", "ungated", "unknown", "n/a", "na"}
)
_PASSING_ATTESTATION_STATUSES = frozenset({"pass", "passed"})
_RESTART_APPLICATORS = frozenset({"role_restart", "stack_restart"})
_ACTIVE_SPEC_EXCLUDED = frozenset({"", "none", "baseline"})
_ROLE_REGISTRY_SURFACE_RE = re.compile(
    r"^(?:[A-Za-z0-9_./-]+:)?server_mode\.<role>\.([A-Za-z0-9_.,-]+)$"
)


@dataclass(frozen=True)
class GateResult:
    """Outcome of one §C.3 promotion gate for a capability row."""

    passed: bool
    reasons: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "reasons": list(self.reasons),
            "evidence": copy.deepcopy(self.evidence),
        }


@dataclass
class WiringContext:
    """Loaded descriptor and applicator surfaces used by W4 gate evaluation."""

    descriptors_by_role: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    model_registry_server_mode: dict[str, Any] = field(default_factory=dict)
    model_registry_roles: dict[str, Any] = field(default_factory=dict)
    hot_swap_features: frozenset[str] = field(default_factory=frozenset)
    env_params: dict[str, dict[str, str]] = field(default_factory=dict)
    role_restart_knobs: dict[str, Any] = field(default_factory=dict)
    frontdoor_draft_spec: dict[str, Any] = field(default_factory=dict)
    kv_compact_params: dict[str, str] = field(default_factory=dict)
    review_plane_knobs: dict[str, Any] = field(default_factory=dict)
    numeric_surfaces: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    has_hot_swap_applicator: bool = False
    has_env_restart_applicator: bool = False
    has_role_restart_applicator: bool = False
    has_batched_restart_protocol: bool = False
    known_protocols: frozenset[str] | None = None


def _safe_load_yaml_mapping(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _index_descriptors_by_role(
    descriptors_doc: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    by_role: dict[str, list[dict[str, Any]]] = {}
    models = descriptors_doc.get("models")
    if not isinstance(models, list):
        return by_role
    for model in models:
        if not isinstance(model, dict):
            continue
        bindings = model.get("role_bindings")
        if not isinstance(bindings, dict):
            continue
        bound_roles: set[str] = set()
        for key in ("roles", "server_roles", "runtime_aliases"):
            vals = bindings.get(key)
            if isinstance(vals, list):
                bound_roles.update(str(v).strip() for v in vals if str(v).strip())
        for role in sorted(bound_roles):
            by_role.setdefault(role, []).append(model)
    return by_role


def _load_numeric_surfaces() -> dict[str, list[dict[str, Any]]]:
    try:
        from scripts.autopilot.species.numeric_swarm import SURFACES
    except Exception:  # noqa: BLE001 - optional import in isolated test fixtures
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for surface_name, specs in SURFACES.items():
        items: list[dict[str, Any]] = []
        for spec in specs:
            items.append(
                {
                    "name": getattr(spec, "name", ""),
                    "low": getattr(spec, "low", None),
                    "high": getattr(spec, "high", None),
                    "param_type": getattr(spec, "param_type", None),
                }
            )
        out[str(surface_name)] = items
    return out


def load_wiring_context(
    *,
    model_descriptors_path: Path | None = DEFAULT_MODEL_DESCRIPTORS_PATH,
    model_registry_path: Path | None = DEFAULT_MODEL_REGISTRY_PATH,
    review_plane_knobs_path: Path | None = DEFAULT_REVIEW_PLANE_KNOBS_PATH,
    stack_priors_path: Path = config_applicator.DEFAULT_STACK_PRIORS_PATH,
    known_protocols: Sequence[str] | None = None,
) -> WiringContext:
    """Inspect real repository descriptor and applicator wiring."""
    descriptors_doc = _safe_load_yaml_mapping(model_descriptors_path)
    registry_doc = _safe_load_yaml_mapping(model_registry_path)
    server_mode = registry_doc.get("server_mode")
    roles_section = registry_doc.get("roles")

    review_plane_knobs: dict[str, Any] = {}
    if review_plane_knobs_path is not None and review_plane_knobs_path.exists():
        review_plane_knobs = config_applicator.load_review_plane_knob_manifest(
            review_plane_knobs_path
        )
    else:
        review_plane_knobs = {
            name: spec.to_dict()
            for name, spec in config_applicator.REVIEW_PLANE_KNOB_SPECS.items()
        }

    role_restart_knobs: dict[str, Any] = {}
    if review_plane_knobs_path is not None and review_plane_knobs_path.exists():
        role_restart_knobs = config_applicator.load_ap3_role_restart_knob_manifest(
            review_plane_knobs_path
        )
    else:
        role_restart_knobs = {
            name: spec.to_dict()
            for name, spec in config_applicator.AP3_ROLE_RESTART_KNOB_SPECS.items()
        }

    return WiringContext(
        descriptors_by_role=_index_descriptors_by_role(descriptors_doc),
        model_registry_server_mode=(
            dict(server_mode) if isinstance(server_mode, dict) else {}
        ),
        model_registry_roles=(
            dict(roles_section) if isinstance(roles_section, dict) else {}
        ),
        hot_swap_features=frozenset(
            str(x) for x in getattr(config_applicator, "HOT_SWAP_FEATURES", ())
        ),
        env_params={
            str(sec): {str(k): str(v) for k, v in mapping.items()}
            for sec, mapping in getattr(config_applicator, "ENV_PARAMS", {}).items()
            if isinstance(mapping, dict)
        },
        role_restart_knobs=role_restart_knobs,
        frontdoor_draft_spec=config_applicator.w4_frontdoor_draft_spec(stack_priors_path),
        kv_compact_params={
            str(k): str(v)
            for k, v in getattr(config_applicator, "KV_COMPACT_PARAMS", {}).items()
        },
        review_plane_knobs=review_plane_knobs,
        numeric_surfaces=_load_numeric_surfaces(),
        has_hot_swap_applicator=callable(
            getattr(config_applicator, "apply_hot_swap", None)
        ),
        has_env_restart_applicator=callable(
            getattr(config_applicator, "apply_env_params", None)
        ),
        has_role_restart_applicator=callable(
            getattr(config_applicator, "restart_role", None)
        ),
        has_batched_restart_protocol=callable(
            getattr(config_applicator, "execute_batched_restart_protocol", None)
        ),
        known_protocols=(
            frozenset(str(p).strip() for p in known_protocols if str(p).strip())
            if known_protocols is not None
            else None
        ),
    )


def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, str):
        return False
    return value.strip().lower() in _PLACEHOLDER_STRINGS


def _knob_attr(knob: Any, attr: str, default: Any = None) -> Any:
    if isinstance(knob, Mapping):
        return knob.get(attr, default)
    return getattr(knob, attr, default)


def _parse_role_registry_surface(surface: str) -> list[str] | None:
    match = _ROLE_REGISTRY_SURFACE_RE.match(surface.strip())
    if not match:
        return None
    fields = [part.strip() for part in match.group(1).split(",") if part.strip()]
    return fields or None


def _all_env_targets(env_params: Mapping[str, Mapping[str, str]]) -> set[str]:
    targets: set[str] = set()
    for section_map in env_params.values():
        targets.update(str(v) for v in section_map.values())
    return targets


def _role_knob_matches_field(knob: Any, role: str, field_name: str) -> bool:
    if str(_knob_attr(knob, "role", "")).strip() != role:
        return False
    reg_path = str(_knob_attr(knob, "registry_path", "") or "").strip()
    if not reg_path:
        return False
    leaf = reg_path.rsplit(".", 1)[-1]
    return leaf == field_name


def _collect_matching_knob_specs(
    cap: Mapping[str, Any],
    wiring: WiringContext,
) -> list[Any]:
    surface = str(cap.get("surface") or "").strip()
    roles = [str(r).strip() for r in (cap.get("roles") or []) if str(r).strip()]
    fields = _parse_role_registry_surface(surface)
    if cap.get("id") == "moe_spec_budget" and surface == config_applicator.W4_MOE_BUDGET:
        return [config_applicator.W4_MOE_KNOB]
    matched: list[Any] = []
    if fields:
        field_matched: list[Any] = []
        for knob in wiring.role_restart_knobs.values():
            knob_role = str(_knob_attr(knob, "role", "")).strip()
            reg_path = str(_knob_attr(knob, "registry_path", "") or "").strip()
            leaf = reg_path.rsplit(".", 1)[-1] if reg_path else ""
            if leaf in fields or (leaf == "draft_p_split" and "p_split" in fields):
                field_matched.append(knob)
                if knob_role in roles:
                    matched.append(knob)
        if not matched:
            return field_matched
    return matched


def _evaluate_descriptor_and_applicator(
    cap: Mapping[str, Any],
    wiring: WiringContext,
) -> GateResult:
    cap_id = str(cap.get("id") or "")
    kind = str(cap.get("kind") or "")
    surface = str(cap.get("surface") or "").strip()
    applicator = str(cap.get("applicator") or "").strip()
    roles = [str(r).strip() for r in (cap.get("roles") or []) if str(r).strip()]

    reasons: list[str] = []
    evidence: dict[str, Any] = {
        "applicator": applicator,
        "surface": surface,
        "roles": roles,
        "applicator_wired": False,
        "descriptor_wired": False,
    }

    # 1. Applicator wiring check
    applicator_ok = False
    if applicator == "config_post":
        if not wiring.has_hot_swap_applicator:
            reasons.append("HotSwapApplicator / apply_hot_swap unavailable")
        elif surface in wiring.hot_swap_features or cap_id in wiring.hot_swap_features:
            applicator_ok = True
        else:
            reasons.append(
                f"config_post surface {surface!r} (id={cap_id!r}) is not wired in "
                "config_applicator.HOT_SWAP_FEATURES"
            )
    elif applicator == "env_hotswap":
        env_targets = _all_env_targets(wiring.env_params)
        if not wiring.has_env_restart_applicator and not wiring.has_hot_swap_applicator:
            reasons.append("EnvRestartApplicator / HotSwapApplicator unavailable")
        elif surface in env_targets or cap_id in wiring.hot_swap_features:
            applicator_ok = True
        else:
            reasons.append(
                f"env_hotswap surface {surface!r} is not wired in "
                "config_applicator.ENV_PARAMS or HOT_SWAP_FEATURES"
            )
    elif applicator in _RESTART_APPLICATORS:
        trial_protocol = cap.get("trial_protocol")
        proto_ok = (
            isinstance(trial_protocol, Mapping)
            and trial_protocol.get("class") == "batched_restart"
            and trial_protocol.get("restore_after_batch") is True
            and trial_protocol.get("require_explicit_affected_roles") is True
        )
        if not wiring.has_role_restart_applicator or not wiring.has_batched_restart_protocol:
            reasons.append("W3 safe role-restart applicator / batched protocol unavailable")
        elif not proto_ok:
            reasons.append("restart applicator lacks valid batched_restart trial_protocol")
        else:
            surface_fields = _parse_role_registry_surface(surface)
            if cap_id == "moe_spec_budget" and surface == config_applicator.W4_MOE_BUDGET:
                knob = config_applicator.W4_MOE_KNOB
                app_row = wiring.model_registry_server_mode.get(knob.role, {})
                recipe = app_row.get("recipe") if isinstance(app_row, Mapping) else None
                applicator_ok = (
                    roles == [knob.role]
                    and isinstance(recipe, Mapping)
                    and isinstance(recipe.get("env"), Mapping)
                )
                if not applicator_ok:
                    reasons.append("W4 MoE budget requires the frontdoor launch recipe.env mapping")
            elif kind == "env" and not surface_fields:
                env_targets = _all_env_targets(wiring.env_params)
                knob_env_match = any(
                    str(_knob_attr(k, "registry_path", "") or "") == surface
                    for k in wiring.role_restart_knobs.values()
                )
                if surface in env_targets or knob_env_match:
                    applicator_ok = True
                else:
                    reasons.append(
                        f"restart env surface {surface!r} is not wired in "
                        "config_applicator.ENV_PARAMS or RoleRestartKnob specs"
                    )
            elif surface_fields:
                missing_pairs: list[str] = []
                mismatched_pairs: list[str] = []
                for role in roles:
                    for field_name in surface_fields:
                        exact = any(
                            _role_knob_matches_field(k, role, field_name)
                            for k in wiring.role_restart_knobs.values()
                        )
                        if exact:
                            continue
                        if field_name == "p_split" and any(
                            _role_knob_matches_field(k, role, "draft_p_split")
                            for k in wiring.role_restart_knobs.values()
                        ):
                            mismatched_pairs.append(
                                f"{role}: surface declares 'p_split' but applicator "
                                "wires 'draft_p_split'"
                            )
                        else:
                            missing_pairs.append(f"{role}.{field_name}")
                if missing_pairs:
                    reasons.append(
                        "role_restart knob specs missing for "
                        + ", ".join(missing_pairs)
                    )
                if mismatched_pairs:
                    reasons.extend(mismatched_pairs)
                if not missing_pairs and not mismatched_pairs:
                    applicator_ok = True
                    if cap_id == "draft_max_p_split" and surface == config_applicator.W4_DRAFT_SURFACE:
                        applicator_ok = (
                            roles == ["frontdoor"]
                            and wiring.frontdoor_draft_spec.get("type") == "draft-tree"
                            and all(field in wiring.frontdoor_draft_spec for field in surface_fields)
                            and all(
                                any(
                                    _knob_attr(knob, "registry_path") == spec.registry_path
                                    and _knob_attr(knob, "role") == spec.role
                                    for knob in wiring.role_restart_knobs.values()
                                )
                                for spec in config_applicator.W4_DRAFT_KNOBS.values()
                            )
                        )
                        if not applicator_ok:
                            reasons.append(
                                "draft_p_split requires an active draft-tree launch on frontdoor"
                            )
            else:
                reasons.append(
                    f"restart surface {surface!r} has no recognized applicator binding"
                )
    else:
        reasons.append(f"unknown applicator {applicator!r}")

    evidence["applicator_wired"] = applicator_ok

    # 2. Descriptor wiring check
    descriptor_reasons: list[str] = []
    missing_descriptor_roles = [
        role for role in roles if not wiring.descriptors_by_role.get(role)
    ]
    if missing_descriptor_roles:
        descriptor_reasons.append(
            "roles missing from model_descriptors.yaml: "
            + ", ".join(missing_descriptor_roles)
        )

    if cap_id == "per_role_enable_thinking":
        if "ingest_long_context" in roles:
            descriptor_reasons.append(
                "safety violation: ingest_long_context must be excluded from "
                "per_role_enable_thinking"
            )
        ingest_sm = wiring.model_registry_server_mode.get("ingest_long_context")
        ingest_ctk = (
            ingest_sm.get("chat_template_kwargs")
            if isinstance(ingest_sm, Mapping)
            else None
        )
        if isinstance(ingest_sm, Mapping) and (
            not isinstance(ingest_ctk, Mapping)
            or ingest_ctk.get("enable_thinking") is not True
        ):
            descriptor_reasons.append(
                "ingest_long_context server_mode must retain "
                "chat_template_kwargs.enable_thinking=true"
            )
        else:
            evidence["ingest_long_context_protected"] = (
                "ingest_long_context" not in roles
            )
        for role in roles:
            descs = wiring.descriptors_by_role.get(role, [])
            if not descs:
                continue
            has_thinking = any(
                isinstance(d.get("acceleration"), Mapping)
                and d["acceleration"].get("enable_thinking") is not None
                and isinstance(d["acceleration"].get("thinking_control"), Mapping)
                for d in descs
            )
            if not has_thinking:
                descriptor_reasons.append(
                    f"role {role!r} descriptor missing enable_thinking / thinking_control"
                )

    elif cap_id == "draft_max_p_split":
        for role in roles:
            descs = wiring.descriptors_by_role.get(role, [])
            if not descs:
                continue
            spec_ready = any(
                isinstance(d.get("acceleration"), Mapping)
                and str(d["acceleration"].get("spec_type") or "").strip().lower()
                not in _ACTIVE_SPEC_EXCLUDED
                and bool(d["acceleration"].get("draft_compat"))
                and "draft_max" in d["acceleration"]
                and (
                    "p_split" in d["acceleration"]
                    or "draft_p_split" in d["acceleration"]
                    or (
                        surface == config_applicator.W4_DRAFT_SURFACE
                        and role == "frontdoor"
                        and "draft_p_split" in wiring.frontdoor_draft_spec
                        and d["acceleration"]["spec_type"] == wiring.frontdoor_draft_spec.get("type")
                        and d["acceleration"]["draft_max"] == wiring.frontdoor_draft_spec.get("draft_max")
                    )
                )
                for d in descs
            )
            if not spec_ready:
                descriptor_reasons.append(
                    f"role {role!r} descriptor lacks active spec-dec draft_max/p_split"
                )

    elif cap_id == "moe_spec_budget":
        for role in roles:
            descs = wiring.descriptors_by_role.get(role, [])
            if not descs:
                continue
            sm = wiring.model_registry_server_mode.get(role, {})
            has_moe_spec = (
                role == config_applicator.W4_MOE_KNOB.role
                and isinstance(sm, Mapping)
                and not sm.get("alias_of")
                and sm.get("model_role") == config_applicator.W4_MOE_MODEL_ROLE
                and any(
                    d.get("arch") == "qwen4exp"
                    and isinstance(d.get("role_bindings"), Mapping)
                    and config_applicator.W4_MOE_MODEL_ROLE in d["role_bindings"].get("roles", [])
                    for d in descs
                )
            )
            if not has_moe_spec:
                descriptor_reasons.append(
                    f"role {role!r} descriptor lacks moe_spec_budget capability metadata"
                )

    elif cap_id == "ea_compaction_profiles":
        for role in roles:
            descs = wiring.descriptors_by_role.get(role, [])
            sm = wiring.model_registry_server_mode.get(role)
            has_profile_desc = any(
                "compaction_profile" in d
                or (
                    isinstance(d.get("serving"), Mapping)
                    and "compaction_profile" in d["serving"]
                )
                or (
                    isinstance(d.get("acceleration"), Mapping)
                    and "compaction_profile" in d["acceleration"]
                )
                for d in descs
            )
            has_profile_sm = isinstance(sm, Mapping) and "compaction_profile" in sm
            if not (has_profile_desc or has_profile_sm):
                descriptor_reasons.append(
                    f"role {role!r} descriptor/server_mode lacks compaction_profile (S8/S9)"
                )

    elif cap_id == "edit_transaction_auto_routing":
        # Routing-layer env flag: descriptors cover target roles; confirm
        # descriptor roles resolved and applicator wiring checked above.
        pass

    else:
        # Generic descriptor check for any custom capability row: verify roles
        # resolve and (if registry-field) target leaf exists in descriptor/server_mode.
        surface_fields = _parse_role_registry_surface(surface)
        if surface_fields:
            for role in roles:
                sm = wiring.model_registry_server_mode.get(role)
                descs = wiring.descriptors_by_role.get(role, [])
                for field_name in surface_fields:
                    in_sm = isinstance(sm, Mapping) and (
                        field_name in sm
                        or (
                            isinstance(sm.get("acceleration"), Mapping)
                            and field_name in sm["acceleration"]
                        )
                    )
                    in_desc = any(
                        field_name in d
                        or (
                            isinstance(d.get("acceleration"), Mapping)
                            and field_name in d["acceleration"]
                        )
                        or (
                            isinstance(d.get("serving"), Mapping)
                            and field_name in d["serving"]
                        )
                        for d in descs
                    )
                    if not (in_sm or in_desc):
                        descriptor_reasons.append(
                            f"role {role!r} descriptor/server_mode lacks {field_name!r}"
                        )

    descriptor_ok = not descriptor_reasons
    evidence["descriptor_wired"] = descriptor_ok
    reasons.extend(descriptor_reasons)

    return GateResult(
        passed=applicator_ok and descriptor_ok,
        reasons=reasons,
        evidence=evidence,
    )


def _is_real_number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _validate_range_spec(
    spec: Any,
    *,
    prefix: str = "range",
) -> tuple[list[str], dict[str, tuple[float, float]]]:
    """Validate capability range schema; return (errors, numeric_bounds_by_key)."""
    errors: list[str] = []
    numeric_bounds: dict[str, tuple[float, float]] = {}

    if not isinstance(spec, Mapping):
        return [f"{prefix}: must be a mapping"], numeric_bounds

    rtype = str(spec.get("type") or "").strip()
    if rtype in {"int", "float"}:
        lo = spec.get("min")
        hi = spec.get("max")
        if not _is_real_number(lo) or not _is_real_number(hi):
            errors.append(f"{prefix}: numeric range requires numeric 'min' and 'max'")
        elif rtype == "int" and (isinstance(lo, float) or isinstance(hi, float)):
            errors.append(f"{prefix}: int range min/max must be integers")
        elif float(lo) > float(hi):
            errors.append(f"{prefix}: min ({lo}) exceeds max ({hi})")
        else:
            numeric_bounds[prefix] = (float(lo), float(hi))
    elif rtype == "bool":
        vals = spec.get("values")
        if (
            not isinstance(vals, list)
            or not vals
            or not all(isinstance(v, bool) for v in vals)
        ):
            errors.append(f"{prefix}: bool range requires non-empty bool 'values' list")
    elif rtype == "str":
        vals = spec.get("values")
        if (
            not isinstance(vals, list)
            or not vals
            or not all(isinstance(v, str) and bool(v.strip()) for v in vals)
        ):
            errors.append(f"{prefix}: str range requires non-empty string 'values' list")
    elif rtype == "composite":
        sub_keys = [k for k in spec if k != "type"]
        if not sub_keys:
            errors.append(f"{prefix}: composite range must define at least one sub-range")
        for sub_key in sub_keys:
            sub_errs, sub_bounds = _validate_range_spec(
                spec[sub_key],
                prefix=f"{sub_key}",
            )
            errors.extend(sub_errs)
            numeric_bounds.update(sub_bounds)
    else:
        errors.append(f"{prefix}: unsupported range type {rtype!r}")

    return errors, numeric_bounds


def _evaluate_range_validated(
    cap: Mapping[str, Any],
    wiring: WiringContext,
) -> GateResult:
    reasons: list[str] = []
    range_spec = cap.get("range")
    schema_errors, numeric_bounds = _validate_range_spec(range_spec)
    reasons.extend(schema_errors)

    evidence_map = cap.get("evidence")
    protocol = (
        str(evidence_map.get("protocol") or "").strip()
        if isinstance(evidence_map, Mapping)
        else ""
    )
    if _is_placeholder(protocol):
        reasons.append(
            f"evidence.protocol is ungated/placeholder ({protocol or 'none'!r})"
        )
    elif (
        wiring.known_protocols is not None
        and protocol not in wiring.known_protocols
    ):
        reasons.append(
            f"evidence.protocol {protocol!r} not in known MEASUREMENT.md protocols"
        )

    # Cross-check declared numeric bounds against applicator/manifest knob specs
    # when matching specs exist.
    matched_knobs = _collect_matching_knob_specs(cap, wiring)
    bounds_checked: list[dict[str, Any]] = []
    for knob in matched_knobs:
        reg_path = str(_knob_attr(knob, "registry_path", "") or "").strip()
        leaf = reg_path.rsplit(".", 1)[-1] if reg_path else ""
        bound_key = (
            "p_split"
            if leaf == "draft_p_split" and "p_split" in numeric_bounds
            else leaf
            if leaf in numeric_bounds
            else "range"
            if "range" in numeric_bounds
            else None
        )
        if bound_key is None:
            continue
        cap_lo, cap_hi = numeric_bounds[bound_key]
        spec_lo = _knob_attr(knob, "lo")
        spec_hi = _knob_attr(knob, "hi")
        bounds_checked.append(
            {
                "knob": _knob_attr(knob, "name"),
                "field": bound_key,
                "registry_range": [cap_lo, cap_hi],
                "applicator_range": [spec_lo, spec_hi],
            }
        )
        if _is_real_number(spec_lo) and cap_lo < float(spec_lo):
            reasons.append(
                f"range {bound_key}.min={cap_lo} is below applicator bound "
                f"{_knob_attr(knob, 'name')}.lo={spec_lo}"
            )
        if _is_real_number(spec_hi) and cap_hi > float(spec_hi):
            reasons.append(
                f"range {bound_key}.max={cap_hi} exceeds applicator bound "
                f"{_knob_attr(knob, 'name')}.hi={spec_hi}"
            )

    return GateResult(
        passed=not reasons,
        reasons=reasons,
        evidence={
            "protocol": protocol or None,
            "numeric_bounds": {k: list(v) for k, v in numeric_bounds.items()},
            "applicator_bounds_checked": bounds_checked,
        },
    )


def _evaluate_kill_condition_written(cap: Mapping[str, Any]) -> GateResult:
    raw = cap.get("kill_condition")
    if not isinstance(raw, str) or _is_placeholder(raw):
        return GateResult(
            passed=False,
            reasons=["kill_condition is missing or placeholder"],
            evidence={"present": False},
        )
    text = raw.strip()
    return GateResult(
        passed=True,
        reasons=[],
        evidence={"present": True, "length": len(text)},
    )


def load_attestations(
    source: Path | str | Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Load explicit shadowed trial attestation receipts keyed by capability_id.

    Never fabricates or infers receipts from unrelated logs.
    """
    if source is None:
        return {}

    raw: Any
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"attestation receipt file not found: {path}")
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".yaml", ".yml"}:
            raw = yaml.safe_load(text)
        else:
            raw = json.loads(text)
    else:
        raw = source

    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, Mapping):
        if isinstance(raw.get("receipts"), Mapping):
            for key, val in raw["receipts"].items():
                if isinstance(val, Mapping):
                    rec = dict(val)
                    rec.setdefault("capability_id", str(key))
                    out[str(rec["capability_id"])] = rec
        elif isinstance(raw.get("receipts"), list):
            for val in raw["receipts"]:
                if isinstance(val, Mapping) and val.get("capability_id"):
                    out[str(val["capability_id"])] = dict(val)
        elif raw.get("capability_id"):
            out[str(raw["capability_id"])] = dict(raw)
        else:
            for key, val in raw.items():
                if isinstance(val, Mapping):
                    rec = dict(val)
                    rec.setdefault("capability_id", str(key))
                    out[str(rec["capability_id"])] = rec
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for val in raw:
            if isinstance(val, Mapping) and val.get("capability_id"):
                out[str(val["capability_id"])] = dict(val)
    else:
        raise ValueError(f"unsupported attestation payload type: {type(raw).__name__}")

    return out


def _evaluate_shadowed_trial_attested(
    cap: Mapping[str, Any],
    attestations: Mapping[str, Mapping[str, Any]],
    *,
    reject_synthetic: bool = False,
) -> GateResult:
    cap_id = str(cap.get("id") or "")
    receipt = attestations.get(cap_id)
    if not isinstance(receipt, Mapping):
        return GateResult(
            passed=False,
            reasons=["no shadowed trial attestation receipt provided"],
            evidence={"receipt_present": False},
        )

    reasons: list[str] = []
    receipt_cap_id = str(receipt.get("capability_id") or "").strip()
    if receipt_cap_id != cap_id:
        reasons.append(
            f"attestation capability_id {receipt_cap_id!r} != {cap_id!r}"
        )

    status = str(receipt.get("status") or receipt.get("verdict") or "").strip().lower()
    if status not in _PASSING_ATTESTATION_STATUSES:
        reasons.append(f"attestation status is not passing ({status or 'missing'!r})")

    if receipt.get("shadowed") is not True:
        reasons.append("attestation must set shadowed=true")

    if receipt.get("health_gate_passed") is not True:
        reasons.append("attestation must set health_gate_passed=true")

    if receipt.get("rollback_verified") is not True:
        reasons.append("attestation must set rollback_verified=true")

    for req_str in ("attested_at", "actor", "receipt_id"):
        val = receipt.get(req_str)
        if not isinstance(val, str) or not val.strip():
            reasons.append(f"attestation missing non-empty {req_str!r}")

    protocol_id = receipt.get("protocol_id")
    if not isinstance(protocol_id, str) or _is_placeholder(protocol_id):
        reasons.append("attestation missing non-placeholder protocol_id")
    else:
        ev = cap.get("evidence")
        cap_proto = str(ev.get("protocol") or "").strip() if isinstance(ev, Mapping) else ""
        if cap_proto and not _is_placeholder(cap_proto) and protocol_id.strip() != cap_proto:
            reasons.append(
                f"attestation protocol_id {protocol_id!r} != registry evidence.protocol {cap_proto!r}"
            )

    applicator = str(cap.get("applicator") or "").strip()
    if applicator in _RESTART_APPLICATORS:
        if receipt.get("smoke_check_passed") is not True:
            reasons.append(
                "restart-class attestation must set smoke_check_passed=true"
            )
        if receipt.get("restored_cleanly") is not True:
            reasons.append(
                "restart-class attestation must set restored_cleanly=true"
            )
        if receipt.get("exogenous_boundary_journaled") is not True:
            reasons.append(
                "restart-class attestation must set exogenous_boundary_journaled=true"
            )
        affected = receipt.get("affected_roles")
        if not isinstance(affected, list) or not [
            str(r).strip() for r in affected if str(r).strip()
        ]:
            reasons.append(
                "restart-class attestation must include non-empty affected_roles"
            )

    is_synthetic = bool(receipt.get("synthetic", False))
    if reject_synthetic and is_synthetic:
        reasons.append(
            "synthetic attestation receipt is refused for production promotion"
        )

    return GateResult(
        passed=not reasons,
        reasons=reasons,
        evidence={
            "receipt_present": True,
            "receipt_id": receipt.get("receipt_id"),
            "status": status or None,
            "shadowed": bool(receipt.get("shadowed") is True),
            "synthetic": is_synthetic,
            "attested_at": receipt.get("attested_at"),
            "protocol_id": protocol_id if isinstance(protocol_id, str) else None,
        },
    )


def evaluate_capability_row(
    cap: Mapping[str, Any],
    *,
    wiring: WiringContext,
    attestations: Mapping[str, Mapping[str, Any]],
    reject_synthetic_attestation: bool = False,
) -> dict[str, Any]:
    """Evaluate all 4 §C.3 promotion gates for a single capability registry row."""
    cap_id = str(cap.get("id") or "")
    actionable_by = str(cap.get("actionable_by") or "").strip()
    promotion_state = str(cap.get("promotion_state") or "").strip()

    external_gate = str(cap.get("external_gate") or "").strip() or None
    if actionable_by.startswith("gated:"):
        external_gate = actionable_by.removeprefix("gated:").strip()
    external_gate_cleared = external_gate is None

    gates = {
        "descriptor_and_applicator_wired": _evaluate_descriptor_and_applicator(
            cap, wiring
        ),
        "range_validated": _evaluate_range_validated(cap, wiring),
        "kill_condition_written": _evaluate_kill_condition_written(cap),
        "shadowed_trial_attested": _evaluate_shadowed_trial_attested(
            cap,
            attestations,
            reject_synthetic=reject_synthetic_attestation,
        ),
    }

    all_gates_passed = all(g.passed for g in gates.values())
    blocking_reasons: list[str] = []
    for gate_name in GATE_NAMES:
        for reason in gates[gate_name].reasons:
            blocking_reasons.append(f"{gate_name}: {reason}")
    if not external_gate_cleared:
        blocking_reasons.append(f"external_gate: {external_gate}")

    already_promoted = (
        actionable_by == "autopilot" and promotion_state == "promoted"
    )
    qualifies_for_promotion = (
        all_gates_passed and external_gate_cleared and actionable_by == "operator"
    )

    if already_promoted and all_gates_passed:
        status = "already_promoted"
    elif qualifies_for_promotion:
        status = "qualified"
    else:
        status = "blocked"

    return {
        "id": cap_id,
        "present_in_registry": True,
        "kind": cap.get("kind"),
        "surface": cap.get("surface"),
        "applicator": cap.get("applicator"),
        "roles": list(cap.get("roles") or []),
        "risk": cap.get("risk"),
        "actionable_by": actionable_by,
        "promotion_state": promotion_state,
        "external_gate_cleared": external_gate_cleared,
        "external_gate": external_gate,
        "gates": {name: gates[name].to_dict() for name in GATE_NAMES},
        "all_gates_passed": all_gates_passed,
        "qualifies_for_promotion": qualifies_for_promotion,
        "already_promoted": already_promoted,
        "status": status,
        "blocking_reasons": blocking_reasons,
    }


def _missing_capability_evaluation(cap_id: str) -> dict[str, Any]:
    missing_gate = GateResult(
        passed=False,
        reasons=[f"capability {cap_id!r} missing from registry"],
        evidence={"present_in_registry": False},
    ).to_dict()
    return {
        "id": cap_id,
        "present_in_registry": False,
        "kind": None,
        "surface": None,
        "applicator": None,
        "roles": [],
        "risk": None,
        "actionable_by": None,
        "promotion_state": None,
        "external_gate_cleared": False,
        "external_gate": "missing_from_registry",
        "gates": {name: copy.deepcopy(missing_gate) for name in GATE_NAMES},
        "all_gates_passed": False,
        "qualifies_for_promotion": False,
        "already_promoted": False,
        "status": "blocked",
        "blocking_reasons": [f"capability {cap_id!r} missing from registry"],
    }


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _append_audit_log(
    audit_log_path: Path,
    report: Mapping[str, Any],
    *,
    timestamp_utc: str | None = None,
) -> Path:
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    apply_res = report.get("apply_result") or {}
    rows_compact = [
        {
            "id": row["id"],
            "status": row["status"],
            "actionable_by_before": row.get("actionable_by"),
            "actionable_by_after": (
                "autopilot"
                if row["id"] in (apply_res.get("promoted_ids") or [])
                else row.get("actionable_by")
            ),
            "promotion_state_before": row.get("promotion_state"),
            "promotion_state_after": (
                "promoted"
                if row["id"] in (apply_res.get("promoted_ids") or [])
                else row.get("promotion_state")
            ),
            "gates": {
                name: bool(row["gates"][name]["passed"]) for name in GATE_NAMES
            },
        }
        for row in report.get("rows", [])
    ]
    entry = {
        "schema": AUDIT_LOG_SCHEMA,
        "report_schema": REPORT_SCHEMA,
        "timestamp_utc": timestamp_utc
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": report.get("mode"),
        "registry_path": report.get("registry_path"),
        "target_path": apply_res.get("target_path") if apply_res else None,
        "cohort": report.get("cohort"),
        "cohort_ids": list(report.get("cohort_ids") or []),
        "summary": copy.deepcopy(report.get("summary") or {}),
        "promoted_ids": list(apply_res.get("promoted_ids") or []),
        "already_promoted_ids": [
            r["id"] for r in report.get("rows", []) if r.get("already_promoted")
        ],
        "blocked_ids": [
            r["id"] for r in report.get("rows", []) if r.get("status") == "blocked"
        ],
        "rollback_performed": bool(apply_res.get("rollback_performed", False)),
        "error": apply_res.get("error"),
        "rows": rows_compact,
    }
    line = json.dumps(entry, sort_keys=True) + "\n"
    with audit_log_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return audit_log_path


def run_promotion_pass(
    *,
    registry_path: Path | str | None = None,
    capability_ids: Sequence[str] | None = None,
    include_all_capabilities: bool = False,
    attestations: (
        Path | str | Mapping[str, Any] | Sequence[Mapping[str, Any]] | None
    ) = None,
    wiring: WiringContext | None = None,
    apply: bool = False,
    out_path: Path | str | None = None,
    allow_production_write: bool = False,
    audit_log_path: Path | str | None = None,
    post_write_validator: Callable[[Path], None] | None = None,
    audit_timestamp_utc: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Run one §C.3 W4 promotion audit/apply pass.

    Returns ``(report_dict, exit_code)``.
    Exit code is ``0`` on success (including dry-run audit with blocked rows)
    and non-zero when an apply/validation step fails and rolls back or refuses.
    """
    resolved_registry = (
        Path(registry_path)
        if registry_path is not None
        else DEFAULT_CAPABILITY_REGISTRY
    )
    resolved_target = Path(out_path) if out_path is not None else resolved_registry
    is_prod_target = (
        resolved_target.resolve() == DEFAULT_CAPABILITY_REGISTRY.resolve()
    )

    # Validate source capability registry first (fail-closed on malformed YAML/schema).
    capabilities = load_capability_registry(resolved_registry)
    by_id = {str(cap["id"]): cap for cap in capabilities}

    if include_all_capabilities:
        target_ids = tuple(str(cap["id"]) for cap in capabilities)
        cohort_label = "all"
    elif capability_ids is not None:
        target_ids = tuple(str(cid).strip() for cid in capability_ids if str(cid).strip())
        cohort_label = "custom"
    else:
        target_ids = FIRST_COHORT_IDS
        cohort_label = "first_cohort"

    ctx = wiring if wiring is not None else load_wiring_context()
    loaded_attestations = load_attestations(attestations)

    rows: list[dict[str, Any]] = []
    for cap_id in target_ids:
        cap = by_id.get(cap_id)
        if cap is None:
            rows.append(_missing_capability_evaluation(cap_id))
        else:
            rows.append(
                evaluate_capability_row(
                    cap,
                    wiring=ctx,
                    attestations=loaded_attestations,
                    reject_synthetic_attestation=(apply and is_prod_target),
                )
            )

    qualified_ids = [r["id"] for r in rows if r["qualifies_for_promotion"]]
    already_promoted_ids = [r["id"] for r in rows if r["already_promoted"]]
    blocked_ids = [r["id"] for r in rows if r["status"] == "blocked"]

    gate_pass_counts = {
        gate_name: sum(1 for r in rows if r["gates"][gate_name]["passed"])
        for gate_name in GATE_NAMES
    }

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "mode": "apply" if apply else "dry_run",
        "registry_path": str(resolved_registry),
        "cohort": cohort_label,
        "cohort_ids": list(target_ids),
        "summary": {
            "total_evaluated": len(rows),
            "qualified_count": len(qualified_ids),
            "already_promoted_count": len(already_promoted_ids),
            "blocked_count": len(blocked_ids),
            "promoted_count": 0,
            "gate_pass_counts": gate_pass_counts,
        },
        "rows": rows,
        "apply_result": None,
    }

    exit_code = 0
    if apply:
        apply_result: dict[str, Any] = {
            "status": "no_changes",
            "target_path": str(resolved_target),
            "promoted_ids": [],
            "already_promoted_ids": list(already_promoted_ids),
            "file_written": False,
            "rollback_performed": False,
            "error": None,
        }

        if is_prod_target and not allow_production_write:
            apply_result["status"] = "refused"
            apply_result["error"] = (
                "refusing to modify production capability_registry.yaml without "
                "--out <path> or explicit --yes-modify-production"
            )
            report["apply_result"] = apply_result
            if audit_log_path is not None:
                _append_audit_log(
                    Path(audit_log_path), report, timestamp_utc=audit_timestamp_utc
                )
            return report, 2

        raw_doc = yaml.safe_load(resolved_registry.read_text(encoding="utf-8"))
        if not isinstance(raw_doc, dict) or not isinstance(
            raw_doc.get("capabilities"), list
        ):
            apply_result["status"] = "error"
            apply_result["error"] = "source registry is not a valid YAML capability map"
            report["apply_result"] = apply_result
            if audit_log_path is not None:
                _append_audit_log(
                    Path(audit_log_path), report, timestamp_utc=audit_timestamp_utc
                )
            return report, 1

        qualify_set = set(qualified_ids)
        updated_doc = copy.deepcopy(raw_doc)
        flipped_ids: list[str] = []
        for entry in updated_doc["capabilities"]:
            if isinstance(entry, dict) and str(entry.get("id") or "") in qualify_set:
                entry["actionable_by"] = "autopilot"
                entry["promotion_state"] = "promoted"
                flipped_ids.append(str(entry["id"]))

        target_existed = resolved_target.exists()
        prior_target_bytes = (
            resolved_target.read_bytes() if target_existed else None
        )
        candidate_bytes = yaml.safe_dump(
            updated_doc, sort_keys=False, allow_unicode=True
        ).encode("utf-8")

        # Idempotent no-op when target already exists with identical content and
        # zero rows flipped.
        if (
            not flipped_ids
            and target_existed
            and prior_target_bytes == candidate_bytes
        ):
            apply_result["status"] = "no_changes"
            report["apply_result"] = apply_result
            if audit_log_path is not None:
                _append_audit_log(
                    Path(audit_log_path), report, timestamp_utc=audit_timestamp_utc
                )
            return report, 0

        if not flipped_ids and resolved_target.resolve() == resolved_registry.resolve():
            apply_result["status"] = "no_changes"
            report["apply_result"] = apply_result
            if audit_log_path is not None:
                _append_audit_log(
                    Path(audit_log_path), report, timestamp_utc=audit_timestamp_utc
                )
            return report, 0

        tmp_validate = resolved_target.with_name(
            f".{resolved_target.name}.validate.{os.getpid()}"
        )
        try:
            resolved_target.parent.mkdir(parents=True, exist_ok=True)
            tmp_validate.write_bytes(candidate_bytes)
            load_capability_registry(tmp_validate)
            _write_bytes_atomic(resolved_target, candidate_bytes)
            if post_write_validator is not None:
                post_write_validator(resolved_target)
            # Re-validate the final target path after replace.
            load_capability_registry(resolved_target)
        except Exception as exc:  # noqa: BLE001 - rollback fail-closed on any failure
            rollback_ok = True
            try:
                if target_existed and prior_target_bytes is not None:
                    _write_bytes_atomic(resolved_target, prior_target_bytes)
                elif not target_existed and resolved_target.exists():
                    resolved_target.unlink()
            except OSError:
                rollback_ok = False
            apply_result["status"] = "rolled_back"
            apply_result["rollback_performed"] = rollback_ok
            apply_result["file_written"] = False
            apply_result["promoted_ids"] = []
            apply_result["error"] = str(exc)
            report["summary"]["promoted_count"] = 0
            report["apply_result"] = apply_result
            if audit_log_path is not None:
                _append_audit_log(
                    Path(audit_log_path), report, timestamp_utc=audit_timestamp_utc
                )
            return report, 1
        finally:
            if tmp_validate.exists():
                try:
                    tmp_validate.unlink()
                except OSError:
                    pass

        apply_result["status"] = "applied" if flipped_ids else "written_no_flips"
        apply_result["promoted_ids"] = flipped_ids
        apply_result["file_written"] = True
        report["summary"]["promoted_count"] = len(flipped_ids)
        report["apply_result"] = apply_result

    if audit_log_path is not None:
        _append_audit_log(
            Path(audit_log_path), report, timestamp_utc=audit_timestamp_utc
        )

    return report, exit_code


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="W4 §C.3 capability registry promotion audit & apply workflow."
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Path to capability_registry.yaml (defaults to repo registry).",
    )
    parser.add_argument(
        "--capability",
        action="append",
        dest="capabilities",
        default=None,
        help="Specific capability id to evaluate (repeatable). Defaults to W4 first cohort.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate every capability in the registry instead of only the W4 first cohort.",
    )
    parser.add_argument(
        "--attestations",
        type=Path,
        default=None,
        help="Path to JSON/YAML shadowed trial attestation receipts.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit gates without changing the registry (default).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Apply qualifying operator -> autopilot flips (requires --out or --yes-modify-production).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Target output registry path for --apply (leaves source registry untouched).",
    )
    parser.add_argument(
        "--yes-modify-production",
        action="store_true",
        help="Explicitly authorize in-place mutation of production capability_registry.yaml.",
    )
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=None,
        help="Optional JSONL path to append an epyc.w4_promotion_audit.v1 record.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional JSON path to write the epyc.w4_promotion_pass.v1 report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report, rc = run_promotion_pass(
            registry_path=args.registry,
            capability_ids=args.capabilities,
            include_all_capabilities=args.all,
            attestations=args.attestations,
            apply=args.apply,
            out_path=args.out,
            allow_production_write=args.yes_modify_production,
            audit_log_path=args.audit_log,
        )
    except (CapabilityRegistryError, FileNotFoundError, ValueError) as exc:
        print(json.dumps({"schema": REPORT_SCHEMA, "error": str(exc)}, indent=2), file=sys.stderr)
        return 2

    rendered = json.dumps(report, indent=2, sort_keys=False)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
