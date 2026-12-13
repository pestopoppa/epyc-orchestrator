"""Offline contract for the optional compact C3 catalog."""
import os

import pytest

from scripts.benchmark.codemode_ab import run_probe, score_v2
from scripts.benchmark.codemode_ab.arms import ARM_ENV, ARMS, REPL_ARMS, arm_env, compact_catalog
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


def test_c3_compact_arm_and_validation(monkeypatch, tmp_path):
    flag = "ORCHESTRATOR_CODEMODE_PROMPT_COMPACT"
    monkeypatch.setenv(flag, "ambient")
    assert ARM_ENV["C3_compact"] == {**ARM_ENV["C3"], flag: "1"}
    assert "C3_compact" in ARMS and "C3_compact" in REPL_ARMS
    with arm_env("C3_compact"):
        assert os.environ[flag] == "1"
    assert os.environ[flag] == "ambient"
    assert run_probe.main(["--out", str(tmp_path), "--arms", "C3,C3_compact", "--dry-run"]) == 0
    assert run_probe.main(["--out", str(tmp_path), "--arms", "C3_unknown", "--dry-run"]) == 3


@pytest.mark.parametrize(("compact_tokens", "decision"), [(75, "stop_on_answer"), (91, "stop_on_futility"), (80, "intermediate"), (90, "intermediate")])
def test_compact_paired_contrast(compact_tokens, decision):
    records = []
    for i in range(6):
        for arm, tokens in (("C3", 100), ("C3_compact", compact_tokens)):
            records.append({"model": "m", "task_id": str(i), "seed": 0, "arm": arm, "stage": 1,
                            "n": 20, "tier": "static", "success": True, "in_tokens": tokens,
                            "out_tokens": 10, "wall_s": 1, "turns": 1, "failed_snippet_rate": 0,
                            "param_accuracy": None, "duplicate_writes": 0})
    cell = score_v2.evaluate(records)["cells"]["m|CM_COMPACT|all"]
    assert cell["d_success"] == 0 and cell["d_success_ci95"] == [0, 0]
    assert cell["c3_input_tokens_per_episode"] == 100
    assert cell["c3_compact_input_tokens_per_episode"] == compact_tokens
    assert cell["input_tokens_delta_per_episode"] == compact_tokens - 100
    assert cell["token_cut_pct"] == 100 - compact_tokens
    assert cell["decision"] == decision
    assert cell["stop_on_answer"] == (decision == "stop_on_answer")
    assert cell["stop_on_futility"] == (decision == "stop_on_futility")
    records[1]["success"] = False
    if decision == "stop_on_answer":
        assert not score_v2.evaluate(records)["cells"]["m|CM_COMPACT|all"]["stop_on_answer"]


def test_selected_compact_tools_keep_file_helpers_and_cut():
    from src.prompt_builders.codemode_prompt import compact_tools_text, COMPACT_TOOLS_SELECTED
    sel = compact_tools_text(selector_active=True)
    assert sel is COMPACT_TOOLS_SELECTED
    assert "read_file(path)" in sel and "list_dir(path)" in sel
