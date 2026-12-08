"""Offline contract for the optional compact C3 catalog."""
import os

import pytest

from scripts.benchmark.codemode_ab.arms import ARM_ENV, arm_env, compact_catalog
from scripts.benchmark.codemode_ab.compact_prompt_audit import classify, reduction
from src.prompt_builders.tool_selector import render_tools_block


def test_catalog_preserves_names_and_discovery():
    tools = [{"name": "first_tool", "description": "First tool.\nMore detail.", "parameters": {}},
             {"name": "second_tool", "description": "Second tool.", "parameters": {}}]
    with arm_env("C3"):
        current = render_tools_block(tools, ["first_tool", "second_tool"])
    with arm_env("compact"):
        compact = compact_catalog(tools, ["first_tool", "second_tool"])
    assert all(t["name"] in compact for t in tools)
    assert "describe_tool(name)" in compact and "schema" in compact
    assert "FINAL(answer)" in compact
    with arm_env("C3"):
        assert render_tools_block(tools, ["first_tool", "second_tool"]) == current
    assert ARM_ENV["compact"] == ARM_ENV["C3"]


def test_reduction_and_thresholds():
    assert reduction(400, 300) == 25
    assert reduction(400, 300) == reduction(400, 300)
    assert classify(25) == "target"
    assert classify(24.99) == "intermediate"
    assert classify(10) == "intermediate"
    assert classify(9.99) == "futility"


@pytest.mark.parametrize("arm", ["C3", "compact"])
def test_ambient_compact_prompt_flag_does_not_leak_into_arm(monkeypatch, arm):
    monkeypatch.setenv("ORCHESTRATOR_CODEMODE_PROMPT_COMPACT", "1")
    with arm_env(arm):
        assert "ORCHESTRATOR_CODEMODE_PROMPT_COMPACT" not in os.environ
    assert os.environ["ORCHESTRATOR_CODEMODE_PROMPT_COMPACT"] == "1"
