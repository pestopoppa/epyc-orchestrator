"""Single source of truth for the module-level ``AUTOPILOT_*`` env knobs (LOOP-82 B1-11/B1-16).

``autopilot.py`` binds its historical module constants as aliases of ``SETTINGS`` so every
existing name (and monkeypatch) keeps working; new callers may pass an ``AutopilotSettings``
explicitly instead of re-reading ``os.environ``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

from src.autopilot_core.multitier_decision import DEFAULT_MAX_ATTEMPTS_PER_TIER
from src.autopilot_core.tier_specs import DEFAULT_FRONTIER_TIER

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def truthy(value: str | None) -> bool:
    """The one env-flag parser: opt-in unless the value is 1/true/yes/on."""
    return str(value or "").strip().lower() in _TRUE


def _not_falsy(value: str | None) -> bool:
    """Default-on flag parser: off only for 0/false/no/off."""
    return str(value).strip().lower() not in _FALSE


def _clamped(env: Mapping[str, str], name: str, default: float, minimum: float, cast: type) -> Any:
    try:
        return max(minimum, cast(env.get(name, str(default))))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class AutopilotSettings:
    blacklist_render_cap: int = 18
    multitier_promotion: bool = False
    multitier_max_attempts_per_tier: int = DEFAULT_MAX_ATTEMPTS_PER_TIER
    operator_outbox_render_cap: int = 5
    prior_decision_digest_cap: int = 4
    planner_journal_summary_limit: int = 12
    planner_structured_insights_limit: int = 18
    seq_baseline_profile_limit: int = 120
    seq_baseline_profile_min_trials: int = 3
    seq_prior_obs_limit: int = 120
    seq_baseline_rate_min_trials: int = 3
    seq_baseline_refresh_cadence: int = 10
    ap55_regime_refresh_min_trials: int = 3
    ap55_seed_rerun_max_attempts: int = 3
    seq_baseline_block_retry_cadence: int = 5
    seq_baseline_reference_stale_after_s: float = 48 * 3600.0
    seq_promotion_final_confirm_e: float = 100.0
    seq_promotion_delta_ci_alpha: float = 0.05
    seq_alpha_wealth_budget: float = 1.0
    seq_promotion_fresh_eval_tier: int = 2
    seq_candidate_replay_enabled: bool = True
    seq_candidate_replay_min_combined_e: float = 0.9
    seq_candidate_replay_min_quality_e: float = 1.0
    seq_candidate_replay_min_k: int = 6
    seq_candidate_replay_max_k: int = 60
    max_consecutive_skip: int = 4
    invalid_blacklist_threshold: int = 2
    max_consecutive_rejected_drafts: int = 4
    max_consecutive_planner_deterministic_blocks: int = 4
    seq_gate_preflight_enabled: bool = True
    seq_gate_preflight_min_seq_rows: int = 20
    seq_gate_preflight_recent_window: int = 40
    seq_gate_preflight_max_rate_e: float = 2.0
    quota_memory_threshold: int = 2000
    max_consecutive_passive: int = 3
    higher_tier_probe_guard: bool = True
    higher_tier_probe_tiers: tuple[int, ...] = (2, 3)
    higher_tier_probe_min_gap_trials: int = 12
    higher_tier_probe_stale_trials: int = 24
    higher_tier_probe_min_trials_per_tier: int = 3
    planner_hints_enabled: bool = False
    suppressed_numeric_surfaces: frozenset[str] = frozenset()
    pause_poll_s: float = 1.0
    health_backoff_s: float = 10.0

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "AutopilotSettings":
        env = os.environ if environ is None else environ

        def i(name: str, default: int) -> int:
            return int(env.get(f"AUTOPILOT_{name}", str(default)))

        def f(name: str, default: float) -> float:
            return float(env.get(f"AUTOPILOT_{name}", str(default)))

        d = cls()
        tiers = tuple(
            int(p)
            for p in env.get("AUTOPILOT_HIGHER_TIER_PROBE_TIERS", "2,3").split(",")
            if p.strip().isdigit() and int(p) > DEFAULT_FRONTIER_TIER
        ) or (2, 3)
        return cls(
            blacklist_render_cap=i("BLACKLIST_RENDER_CAP", d.blacklist_render_cap),
            multitier_promotion=truthy(env.get("AUTOPILOT_MULTITIER_PROMOTION", "0")),
            multitier_max_attempts_per_tier=i(
                "MULTITIER_MAX_ATTEMPTS_PER_TIER", DEFAULT_MAX_ATTEMPTS_PER_TIER
            ),
            operator_outbox_render_cap=i("OPERATOR_OUTBOX_RENDER_CAP", 5),
            prior_decision_digest_cap=i("PRIOR_DECISION_DIGEST_CAP", 4),
            planner_journal_summary_limit=i("PLANNER_JOURNAL_SUMMARY_LIMIT", 12),
            planner_structured_insights_limit=i("PLANNER_STRUCTURED_INSIGHTS_LIMIT", 18),
            seq_baseline_profile_limit=i("SEQ_BASELINE_PROFILE_LIMIT", 120),
            seq_baseline_profile_min_trials=i("SEQ_BASELINE_PROFILE_MIN_TRIALS", 3),
            seq_prior_obs_limit=i("SEQ_PRIOR_OBS_LIMIT", 120),
            seq_baseline_rate_min_trials=i("SEQ_BASELINE_RATE_MIN_TRIALS", 3),
            seq_baseline_refresh_cadence=i("SEQ_BASELINE_REFRESH_CADENCE", 10),
            ap55_regime_refresh_min_trials=i("AP55_REGIME_REFRESH_MIN_TRIALS", 3),
            ap55_seed_rerun_max_attempts=i("AP55_SEED_RERUN_MAX_ATTEMPTS", 3),
            seq_baseline_block_retry_cadence=i("SEQ_BASELINE_BLOCK_RETRY_CADENCE", 5),
            seq_baseline_reference_stale_after_s=float(
                env.get("AUTOPILOT_SEQ_BASELINE_REFERENCE_STALE_AFTER_S", str(48 * 3600))
            ),
            seq_promotion_final_confirm_e=f("SEQ_PROMOTION_FINAL_CONFIRM_E", 100.0),
            seq_promotion_delta_ci_alpha=f("SEQ_PROMOTION_DELTA_CI_ALPHA", 0.05),
            seq_alpha_wealth_budget=f("SEQ_ALPHA_WEALTH_BUDGET", 1.0),
            seq_promotion_fresh_eval_tier=i("SEQ_PROMOTION_FRESH_EVAL_TIER", 2),
            seq_candidate_replay_enabled=_not_falsy(env.get("AUTOPILOT_SEQ_CANDIDATE_REPLAY", "1")),
            seq_candidate_replay_min_combined_e=f("SEQ_CANDIDATE_REPLAY_MIN_COMBINED_E", 0.9),
            seq_candidate_replay_min_quality_e=f("SEQ_CANDIDATE_REPLAY_MIN_QUALITY_E", 1.0),
            seq_candidate_replay_min_k=i("SEQ_CANDIDATE_REPLAY_MIN_K", 6),
            seq_candidate_replay_max_k=i("SEQ_CANDIDATE_REPLAY_MAX_K", 60),
            max_consecutive_skip=i("MAX_CONSECUTIVE_SKIP", 4),
            invalid_blacklist_threshold=i("INVALID_BLACKLIST_THRESHOLD", 2),
            max_consecutive_rejected_drafts=i("MAX_CONSECUTIVE_REJECTED_DRAFTS", 4),
            max_consecutive_planner_deterministic_blocks=i(
                "MAX_CONSECUTIVE_PLANNER_DETERMINISTIC_BLOCKS", 4
            ),
            seq_gate_preflight_enabled=_not_falsy(env.get("AUTOPILOT_SEQ_GATE_PREFLIGHT", "1")),
            seq_gate_preflight_min_seq_rows=i("SEQ_GATE_PREFLIGHT_MIN_SEQ_ROWS", 20),
            seq_gate_preflight_recent_window=i("SEQ_GATE_PREFLIGHT_RECENT_WINDOW", 40),
            seq_gate_preflight_max_rate_e=f("SEQ_GATE_PREFLIGHT_MAX_RATE_E", 2.0),
            quota_memory_threshold=i("QUOTA_MEMORY_THRESHOLD", 2000),
            max_consecutive_passive=i("MAX_CONSECUTIVE_PASSIVE", 3),
            higher_tier_probe_guard=_not_falsy(env.get("AUTOPILOT_HIGHER_TIER_PROBE_GUARD", "1")),
            higher_tier_probe_tiers=tiers,
            higher_tier_probe_min_gap_trials=i("HIGHER_TIER_PROBE_MIN_GAP_TRIALS", 12),
            higher_tier_probe_stale_trials=i("HIGHER_TIER_PROBE_STALE_TRIALS", 24),
            higher_tier_probe_min_trials_per_tier=i("HIGHER_TIER_PROBE_MIN_TRIALS_PER_TIER", 3),
            planner_hints_enabled=truthy(env.get("AUTOPILOT_PLANNER_HINTS", "")),
            suppressed_numeric_surfaces=frozenset(
                s.strip()
                for s in env.get("AUTOPILOT_SUPPRESSED_NUMERIC_SURFACES", "").split(",")
                if s.strip()
            ),
            pause_poll_s=_clamped(env, "AUTOPILOT_PAUSE_POLL_S", 1.0, 0.1, float),
            health_backoff_s=_clamped(env, "AUTOPILOT_HEALTH_BACKOFF_S", 10.0, 0.1, float),
        )


SETTINGS = AutopilotSettings.from_env()
