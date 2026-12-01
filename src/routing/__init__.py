"""Routing uncertainty estimation and calibrated escalation triggers (URE-1)."""

from __future__ import annotations

from src.routing.cache_affinity import (
    CacheAffinityEstimate,
    PrefixSlotRegistry,
    ServerSlotKey,
    SessionStickinessState,
    StickinessDecision,
    cache_affinity_stickiness_enabled,
    evaluate_session_stickiness,
    load_kv_slot_retention_policy,
    normalize_server_url,
    prefix_digest,
    resolve_server_slot,
    score_server_slot_affinity,
)
from src.routing.uncertainty_escalation import (
    CalibrationReport,
    UncertaintyCalibrator,
    UncertaintyEstimate,
    UncertaintyWeights,
    assess_routing_uncertainty,
    calibrate_uncertainty,
    compute_uncertainty,
    emit_uncertainty_escalation_shadow,
    uncertainty_escalation_enabled,
)

__all__ = [
    "CacheAffinityEstimate",
    "CalibrationReport",
    "PrefixSlotRegistry",
    "ServerSlotKey",
    "SessionStickinessState",
    "StickinessDecision",
    "UncertaintyCalibrator",
    "UncertaintyEstimate",
    "UncertaintyWeights",
    "assess_routing_uncertainty",
    "cache_affinity_stickiness_enabled",
    "calibrate_uncertainty",
    "compute_uncertainty",
    "emit_uncertainty_escalation_shadow",
    "evaluate_session_stickiness",
    "load_kv_slot_retention_policy",
    "normalize_server_url",
    "prefix_digest",
    "resolve_server_slot",
    "score_server_slot_affinity",
    "uncertainty_escalation_enabled",
]
