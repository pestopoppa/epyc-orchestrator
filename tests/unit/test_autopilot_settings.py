"""LOOP-82 (B1-11 / B1-16): unified AutopilotSettings & single truthy parser."""

from __future__ import annotations

import dataclasses

import actions
import autopilot
from autopilot_settings import SETTINGS, AutopilotSettings, truthy


def test_truthy_accepts_canonical_values_and_rejects_falsy():
    for raw in ("1", "true", "TRUE", " yes ", "On"):
        assert truthy(raw) is True
    for raw in (None, "", "0", "false", "no", "off", "2"):
        assert truthy(raw) is False


def test_settings_from_env_and_dataclasses_replace():
    parsed = AutopilotSettings.from_env(
        {
            "AUTOPILOT_MULTITIER_PROMOTION": "yes",
            "AUTOPILOT_BLACKLIST_RENDER_CAP": "25",
            "AUTOPILOT_SEQ_CANDIDATE_REPLAY": "0",
            "AUTOPILOT_PLANNER_HINTS": "true",
            "AUTOPILOT_SUPPRESSED_NUMERIC_SURFACES": "think_harder, escalation",
            "AUTOPILOT_PAUSE_POLL_S": "0.01",
        }
    )
    assert parsed.multitier_promotion is True
    assert parsed.blacklist_render_cap == 25
    assert parsed.seq_candidate_replay_enabled is False
    assert parsed.planner_hints_enabled is True
    assert parsed.suppressed_numeric_surfaces == frozenset({"think_harder", "escalation"})
    # Clamped to minimum 0.1s.
    assert parsed.pause_poll_s == 0.1

    flipped = dataclasses.replace(SETTINGS, multitier_promotion=True)
    assert flipped.multitier_promotion is True
    assert SETTINGS.multitier_promotion is False


def test_autopilot_module_aliases_match_settings():
    s = autopilot.SETTINGS
    assert autopilot.BLACKLIST_RENDER_CAP == s.blacklist_render_cap
    assert autopilot.MULTITIER_PROMOTION_ENABLED == s.multitier_promotion
    assert autopilot.MULTITIER_MAX_ATTEMPTS_PER_TIER == s.multitier_max_attempts_per_tier
    assert autopilot.SEQ_BASELINE_REFRESH_CADENCE == s.seq_baseline_refresh_cadence
    assert autopilot.HIGHER_TIER_PROBE_TIERS == s.higher_tier_probe_tiers
    assert autopilot.PAUSE_POLL_S == s.pause_poll_s
    assert autopilot.HEALTH_BACKOFF_S == s.health_backoff_s


def test_actions_multitier_runtime_enabled_honors_settings_and_env(monkeypatch):
    monkeypatch.setenv("AUTOPILOT_MULTITIER_PROMOTION", "0")
    assert actions._multitier_runtime_enabled() is False
    assert actions._multitier_runtime_enabled(
        dataclasses.replace(SETTINGS, multitier_promotion=True)
    ) is True

    monkeypatch.setenv("AUTOPILOT_MULTITIER_PROMOTION", "yes")
    assert actions._multitier_runtime_enabled() is True
    assert actions._multitier_runtime_enabled(
        dataclasses.replace(SETTINGS, multitier_promotion=False)
    ) is False


def test_authority_gate_env_is_lazily_derived_and_cached():
    gate_env = autopilot.AUTOPILOT_REQUIRED_GATE_ENV
    assert isinstance(gate_env, dict)
    assert gate_env == autopilot._authority_gate_env()
