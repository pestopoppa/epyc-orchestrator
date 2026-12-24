"""Strict fast-mode no-architect guard."""

from __future__ import annotations

import inspect

import pytest

from src.api.routes.chat_pipeline import direct_stage
from src.routing import effort_controller as ec


@pytest.mark.parametrize("effort", ["quality", "balanced", "max"])
def test_non_fast_allows_architect(effort):
    assert ec.architect_escalation_allowed(effort) is True


def test_fast_blocks_pre_route_but_allows_fallback():
    p = ec.resolve_effort_profile("fast")
    assert p.allow_architect_pre_route is False
    assert p.allow_architect_delegation is False
    assert ec.architect_escalation_allowed("fast") is True


def test_ultra_fast_blocks_pre_route_and_fallback():
    p = ec.resolve_effort_profile("ultra_fast")
    assert p.allow_architect_pre_route is False
    assert p.allow_architect_delegation is False
    assert ec.architect_escalation_allowed("ultra_fast") is False


@pytest.mark.parametrize("effort", ["quality", "balanced", "fast", "ultra_fast"])
def test_four_tiers_validate_and_normalize(effort):
    assert effort in ec.VALID_ROUTING_EFFORTS
    assert ec.resolve_routing_effort(f" {effort.upper()} ") == effort
    from src.api.models.requests import ChatRequest

    assert ChatRequest(prompt="x", routing_effort=effort).routing_effort == effort


def test_quality_balanced_unchanged():
    assert ec.resolve_effort_profile("quality").allow_architect_pre_route is True
    assert ec.resolve_effort_profile("balanced").allow_architect_pre_route is True
    assert ec.resolve_effort_profile("balanced").architect_pre_route_min_prob == 0.55


def test_direct_stage_gates_wired():
    src = inspect.getsource(direct_stage)
    # uncertainty gate, post_frontdoor, post_specialist seams all consult the guard
    assert src.count("architect_escalation_allowed") >= 3
    assert "_arch_ok(getattr(request" in src
    assert "ultra_fast_no_architect" in src
