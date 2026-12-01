"""CM-COMPACT Step 1: no-inference prompt-token measurement & compact variant contract tests."""

from __future__ import annotations

import ast
import json

import pytest

from scripts.benchmark.codemode_ab.measure_cm_compact_tokens import measure_cm_compact
from src.features import _REGISTRY_BY_NAME, features, reset_features
from src.flag_env import reset_cache as reset_flag_cache
from src.prompt_builders import codemode_prompt as cp
from src.prompt_builders.builder import PromptBuilder
from src.prompt_builders.types import PromptConfig, PromptStyle
from src.repl_environment.security import ASTSecurityVisitor


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "no_runtime_flags.json"))
    for k in (cp.ENV_PROMPT, cp.ENV_COMPACT, cp.ENV_STUBS):
        monkeypatch.delenv(k, raising=False)
    reset_features()
    reset_flag_cache()
    yield
    reset_features()
    reset_flag_cache()


def test_compact_flag_defaults_false_and_off_is_byte_identical(monkeypatch):
    spec = _REGISTRY_BY_NAME["codemode_prompt_compact"]
    assert spec.default_test is False and spec.default_prod is False
    assert features().codemode_prompt_compact is False

    b = PromptBuilder(PromptConfig(style=PromptStyle.MINIMAL, codemode=True))
    baseline = b.build_root_lm_prompt(state="s", original_prompt="task", turn=0)
    monkeypatch.setenv(cp.ENV_PROMPT, "v2")
    v2_only = b.build_root_lm_prompt(state="s", original_prompt="task", turn=0)
    assert baseline != v2_only
    # Compact off leaves both QA/coding (codemode=False) and v2 byte-identical.
    b_qa = PromptBuilder(PromptConfig(style=PromptStyle.MINIMAL, codemode=False))
    qa_off = b_qa.build_root_lm_prompt(state="s", original_prompt="task", turn=0)
    monkeypatch.setenv(cp.ENV_COMPACT, "1")
    assert b_qa.build_root_lm_prompt(state="s", original_prompt="task", turn=0) == qa_off


def test_compact_prompt_retains_contract_and_passes_ast_guard(monkeypatch):
    monkeypatch.setenv(cp.ENV_PROMPT, "v2")
    monkeypatch.setenv(cp.ENV_COMPACT, "1")
    monkeypatch.setenv(cp.ENV_STUBS, "1")
    b = PromptBuilder(PromptConfig(style=PromptStyle.MINIMAL, codemode=True))
    out = b.build_root_lm_prompt(state="s", original_prompt="task", turn=0)

    for bad in ("STOP generating", "shortestPalindrome", "run_python_code", "ALWAYS test", "Wait for the result"):
        assert bad not in out
    for required in ("open()", "eval()", "os", "pathlib", "read_file", "peek", "list_dir", "file_write_safe", "FINAL("):
        assert required in out

    example_code = out.split("```python")[1].split("```")[0]
    v = ASTSecurityVisitor()
    v.visit(ast.parse(example_code))
    assert not v.violations


def test_measure_cm_compact_reports_full_66_task_table_and_ge_25pct_cut():
    report = measure_cm_compact(seeds=[0, 1, 2])
    summary = report["summary"]
    assert summary["n_tasks"] == 66
    assert len(report["tasks"]) == 66
    assert set(report["by_family"]) == {"N-CSV", "N-LEDGER", "N-QUOTE", "N-STAT", "S-AGG", "S-FILT"}
    assert summary["current_mean_tokens"] > summary["compact_mean_tokens"] > 0
    assert summary["mean_pct_reduction"] >= 25.0
    assert summary["median_pct_reduction"] >= 25.0
    assert summary["all_tasks_ge_25pct"] is True
    assert summary["projected_verdict"] == "projected_stop_on_answer_ge_25pct"
    # Ensure report is clean JSON-serializable
    dumped = json.dumps(report)
    assert len(dumped) > 1000
