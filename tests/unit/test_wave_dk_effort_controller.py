"""Strict fast-mode no-architect guard."""

from __future__ import annotations

import inspect

import pytest

from src.api.routes.chat_pipeline import direct_stage
from src.routing import effort_controller as ec


@pytest.mark.parametrize("effort", ["quality", "balanced", "max"])
def test_non_fast_allows_architect(effort):
    assert ec.architect_escalation_allowed(effort) is True


def test_fast_blocks_architect_everywhere():
    assert ec.architect_escalation_allowed("fast") is False
    assert ec.resolve_effort_profile("fast").allow_architect_pre_route is False
    assert ec.resolve_effort_profile("fast").allow_architect_delegation is False


def test_direct_stage_gates_wired():
    src = inspect.getsource(direct_stage)
    # uncertainty gate, post_frontdoor, post_specialist seams all consult the guard
    assert src.count("architect_escalation_allowed") >= 3
    assert "_arch_ok(getattr(request" in src
    assert "fast_no_architect" in src
