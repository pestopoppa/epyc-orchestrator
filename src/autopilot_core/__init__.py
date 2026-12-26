"""Shared autopilot-core abstractions importable by scripts/autopilot and src/api."""

from importlib import import_module
from typing import Any

from src.autopilot_core.action_identity import (
    EPHEMERAL_ACTION_KEYS,
    action_signature,
    canonical_action,
    config_fingerprint,
    config_fingerprint_from_row,
)
from src.autopilot_core.journal_reconstruction import (
    latest_journal_run_rows,
    reconstruct_archive_from_journal_rows,
)
from src.autopilot_core.learning_exclusions import (
    BENIGN_LEARNING_EXCLUSIONS,
    NON_CORRUPT_LEARNING_EXCLUSIONS,
    WITHIN_NOISE_EXCLUSIONS,
    classify_learning_exclusion,
)
from src.autopilot_core.multitier_decision import (
    DEFAULT_MAX_ATTEMPTS_PER_TIER,
    MULTITIER_POLICY_VERSION,
    REQUIRED_VALIDATION_TIERS,
    TierValidationVerdict,
    build_tier_baseline_evidence,
    build_tier_candidate_evidence,
    evaluate_tier_validation,
)
from src.autopilot_core.pareto_math import dominates, hypervolume, median_objectives
from src.autopilot_core.protected_actions import (
    PROTECTED_ACTION_CLASSES,
    PROTECTED_ACTION_CONTRACT_VERSION,
    PROTECTED_ACTION_ESCALATION_REASON,
    PROTECTED_ACTION_NAMES,
    PROTECTED_ACTION_ORDER,
    PROTECTED_ACTION_REGISTRY,
    ProtectedActionAssessment,
    ProtectedActionClass,
    ProtectedActionMatch,
    ProtectedActionSpec,
    classify_protected_action,
    is_protected_action,
    protected_action_contract_digest,
)
from src.autopilot_core.sequential_verdict import (
    AXIS_QUALITY,
    AXIS_RATE,
    AxisRefutation,
    CandidateSequentialView,
    DEFAULT_POLICY,
    SEQ_REFUTATION_SCHEMA,
    STATE_ACCUMULATING,
    STATE_CONFIRMED,
    STATE_REFUTED,
    EProcessState,
    EProcessUpdate,
    SequentialPolicy,
    TrialStatistic,
    axis_refutation,
    baseline_profile_from_trials,
    empirical_ville_false_positive_rate,
    journal_seq_block,
    quality_trial_statistic,
    rate_noninferiority_z,
    rebuild_candidate_view,
    refutation_record,
)
from src.autopilot_core.tier_specs import (
    LEGACY_OBJECTIVE_POLICY,
    OBJECTIVE_AXES_3D,
    RATE_3D_OBJECTIVE_POLICY,
    TASK_RATE_OBJECTIVE_POLICY,
    SEQ_RATE_MIN_SECONDS_PER_QUESTION,
    goodput_qph_from,
    goodput_qph_from_row,
    quality_from,
    quality_from_row,
    row_carries_eval_measurement,
    seq_task_rate_qph,
    seq_task_rate_qph_from,
    seq_task_rate_qph_from_row,
    rate_3d_objectives_from,
    rate_3d_objectives_from_row,
    task_rate_objectives_from,
    task_rate_objectives_from_row,
    task_rate_qph_from,
    task_rate_qph_from_row,
)

__all__ = [
    "AXIS_QUALITY",
    "AXIS_RATE",
    "AxisRefutation",
    "BENIGN_LEARNING_EXCLUSIONS",
    "CandidateSequentialView",
    "DEFAULT_POLICY",
    "EProcessState",
    "EProcessUpdate",
    "EPHEMERAL_ACTION_KEYS",
    "LEGACY_OBJECTIVE_POLICY",
    "MULTITIER_POLICY_VERSION",
    "OBJECTIVE_AXES_3D",
    "NON_CORRUPT_LEARNING_EXCLUSIONS",
    "PROTECTED_ACTION_CLASSES",
    "PROTECTED_ACTION_CONTRACT_VERSION",
    "PROTECTED_ACTION_ESCALATION_REASON",
    "PROTECTED_ACTION_NAMES",
    "PROTECTED_ACTION_ORDER",
    "PROTECTED_ACTION_REGISTRY",
    "ProtectedActionAssessment",
    "ProtectedActionClass",
    "ProtectedActionMatch",
    "ProtectedActionSpec",
    "REQUIRED_VALIDATION_TIERS",
    "RATE_3D_OBJECTIVE_POLICY",
    "RLVR_REWARD_POLICY",
    "RLVR_VERIFIER_SCHEMA_VERSION",
    "RLVRReward",
    "RLVRRewardComponents",
    "RLVRRewardSignal",
    "RLVRTierSpec",
    "RLVRVerifierConfig",
    "EvalTowerRLVRVerifier",
    "SEQ_REFUTATION_SCHEMA",
    "STATE_ACCUMULATING",
    "STATE_CONFIRMED",
    "STATE_REFUTED",
    "SequentialPolicy",
    "TASK_RATE_OBJECTIVE_POLICY",
    "TierValidationVerdict",
    "TrialStatistic",
    "WITHIN_NOISE_EXCLUSIONS",
    "action_signature",
    "axis_refutation",
    "baseline_profile_from_trials",
    "build_tier_baseline_evidence",
    "build_tier_candidate_evidence",
    "canonical_action",
    "classify_learning_exclusion",
    "classify_protected_action",
    "config_fingerprint",
    "config_fingerprint_from_row",
    "dominates",
    "empirical_ville_false_positive_rate",
    "evaluate_tier_validation",
    "goodput_qph_from",
    "goodput_qph_from_row",
    "is_protected_action",
    "protected_action_contract_digest",
    "quality_from",
    "quality_from_row",
    "row_carries_eval_measurement",
    "hypervolume",
    "journal_seq_block",
    "latest_journal_run_rows",
    "median_objectives",
    "quality_trial_statistic",
    "rate_noninferiority_z",
    "rate_3d_objectives_from",
    "rate_3d_objectives_from_row",
    "rebuild_candidate_view",
    "reconstruct_archive_from_journal_rows",
    "refutation_record",
    "rlvr_reward_from_result",
    "rlvr_verifiers_enabled",
    "spec_for_rlvr_tier",
    "verify_eval_result",
    "verify_t0_result",
    "verify_t1_result",
    "verify_t2_result",
    "task_rate_objectives_from",
    "task_rate_objectives_from_row",
    "SEQ_RATE_MIN_SECONDS_PER_QUESTION",
    "seq_task_rate_qph",
    "seq_task_rate_qph_from",
    "seq_task_rate_qph_from_row",
    "task_rate_qph_from",
    "task_rate_qph_from_row",
    "DEFAULT_MAX_ATTEMPTS_PER_TIER",
]

# DRIFT-4: lazily expose rlvr_tiers facade symbols via PEP 562 __getattr__ so
# importing unrelated src.autopilot_core.* submodules never eagerly imports
# rlvr_tiers at package-import time.
_LAZY_RLVR_EXPORTS: frozenset[str] = frozenset(
    {
        "RLVR_REWARD_POLICY",
        "RLVRReward",
        "RLVRTierSpec",
        "rlvr_reward_from_result",
        "spec_for_rlvr_tier",
    }
)

_LAZY_RLVR_VERIFIER_EXPORTS: frozenset[str] = frozenset(
    {
        "EvalTowerRLVRVerifier",
        "RLVR_VERIFIER_SCHEMA_VERSION",
        "RLVRRewardComponents",
        "RLVRRewardSignal",
        "RLVRVerifierConfig",
        "rlvr_verifiers_enabled",
        "verify_eval_result",
        "verify_t0_result",
        "verify_t1_result",
        "verify_t2_result",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_RLVR_EXPORTS:
        module = import_module("src.autopilot_core.rlvr_tiers")
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _LAZY_RLVR_VERIFIER_EXPORTS:
        module = import_module("src.autopilot_core.rlvr_verifiers")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_RLVR_EXPORTS | _LAZY_RLVR_VERIFIER_EXPORTS)

