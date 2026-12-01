"""Regression tests for LOOP-87 / D6 REPL & tools consolidation (A4-12..16, A4-19..21, A4-23)."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.repl_environment import REPLEnvironment
from src.repl_environment._fence_rules import (
    HOOK_RECURSIVE_COMMANDS,
    RECURSIVE_COMMANDS,
    parse_argv,
)
from src.repl_environment._paths import (
    file_allowlist,
    frecency_enabled,
    is_path_under_any,
    project_root,
    reset_fallback_warnings,
)
from src.repl_environment.combined_ops import _feature_enabled as combined_ops_enabled
from src.repl_environment.context_bundle import ContextBundle
from src.repl_environment.schema_prompt import (
    render_schema_preamble,
    render_schema_retry_prompt,
    validate_against_schema,
)


def test_a4_12_dead_repl_symbols_removed():
    from src.repl_environment import environment, file_exploration, knowledge_fence, safe_pickle

    assert not hasattr(knowledge_fence, "shell_split")
    assert not hasattr(safe_pickle, "is_safely_picklable")
    assert not hasattr(file_exploration._FileExplorationMixin, "_read_file_page")
    for name in (
        "FileToolsContract",
        "DocumentToolsContract",
        "RoutingContract",
        "ProcedureToolsContract",
        "StateContract",
    ):
        assert not hasattr(environment, name)


def test_a4_13_repl_import_does_not_load_graph_helpers():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.repl_environment; assert 'src.graph.helpers' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_a4_13_schema_prompt_helpers():
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    ok, err, parsed = validate_against_schema('{"x": 42}', schema)
    assert ok is True and err is None and parsed == {"x": 42}

    ok2, err2, _ = validate_against_schema('{"x": "bad"}', schema)
    assert ok2 is False and err2 is not None

    preamble = render_schema_preamble(schema)
    assert "JSON Schema" in preamble and '"x"' in preamble
    retry = render_schema_retry_prompt("do task", schema, "bad type", "x" * 600)
    assert "truncated 100 chars" in retry and "do task" in retry


def test_a4_15_structured_mode_bundle_caps_before_spill_and_no_double_count():
    """Structured mode must cap bundle output BEFORE _spill_output and count errors once."""
    primitives = MagicMock()
    primitives.llm_call = MagicMock(return_value="should not be called")

    repl = REPLEnvironment(
        context="ctx",
        structured_mode=True,
        llm_primitives=primitives,
    )
    bundle = ContextBundle.from_payload(
        {"sections": {"item": "payload"}},
        print_cap_bytes=256,
    )
    repl.attach_context_bundle(bundle)

    # Normal oversize output: capped to <=256 bytes BEFORE spill, so worker is never called.
    res = repl.execute('print("A" * 5000)')
    assert res.error is None
    assert primitives.llm_call.call_count == 0
    assert bundle.accounting()["totals"]["turns_capped"] == 1

    # Error turn: output + error capped ONCE (not double-counted).
    res_err = repl.execute('print("B" * 500)\nraise ValueError("E" * 500)')
    assert res_err.error is not None
    # One cap for stdout, one cap for error -> total 3 (not 4+ from double-capping)
    assert bundle.accounting()["totals"]["turns_capped"] == 3


def test_a4_16_unified_env_bool_flags(monkeypatch):
    monkeypatch.setenv("REPL_COMBINED_OPS", "yes")
    monkeypatch.setenv("REPL_FRECENCY", "YES")
    assert combined_ops_enabled() is True
    assert frecency_enabled() is True

    monkeypatch.setenv("REPL_COMBINED_OPS", "0")
    monkeypatch.setenv("REPL_FRECENCY", "off")
    assert combined_ops_enabled() is False
    assert frecency_enabled() is False


@pytest.mark.parametrize(
    "words,commands,rec_cmds,grep_flag_aware,exp_cmds,exp_paths,exp_rec",
    [
        (["-la", "/tmp/foo"], ["ls"], HOOK_RECURSIVE_COMMANDS, False, ["ls"], ["/tmp/foo"], False),
        (["-R", "/tmp/foo"], ["ls"], HOOK_RECURSIVE_COMMANDS, False, ["ls"], ["/tmp/foo"], True),
        (
            ["--file=/tmp/a.txt", "pattern"],
            ["grep"],
            HOOK_RECURSIVE_COMMANDS,
            False,
            ["grep"],
            ["/tmp/a.txt"],
            True,  # hook treats grep as unconditionally recursive
        ),
        (
            ["pattern", "/tmp/a.txt"],
            ["grep"],
            frozenset(RECURSIVE_COMMANDS),
            True,
            ["grep"],
            ["/tmp/a.txt"],
            False,  # shell layer requires -r/-R/--recursive
        ),
        (
            ["-rn", "pattern", "/tmp/dir"],
            ["grep"],
            frozenset(RECURSIVE_COMMANDS),
            True,
            ["grep"],
            ["/tmp/dir"],
            True,
        ),
        (
            ["nice", "-n", "19", "find", "/tmp/x"],
            ["nice"],
            HOOK_RECURSIVE_COMMANDS,
            False,
            ["nice", "19", "find", "x"],
            ["/tmp/x"],
            True,
        ),
    ],
)
def test_a4_19_parse_argv(words, commands, rec_cmds, grep_flag_aware, exp_cmds, exp_paths, exp_rec):
    got_cmds, got_paths, got_rec = parse_argv(
        words,
        commands,
        "/tmp",
        recursive_commands=rec_cmds,
        grep_flag_aware=grep_flag_aware,
        exists_fn=lambda _p: False,
    )
    assert got_cmds == exp_cmds
    assert got_paths == exp_paths
    assert got_rec is exp_rec


def test_a4_20_21_path_fallbacks_warn_once_and_reject_sibling_prefix(caplog, monkeypatch, tmp_path):
    reset_fallback_warnings()
    with patch("src.config.get_config", side_effect=RuntimeError("no host config")):
        with caplog.at_level(logging.WARNING, logger="src.repl_environment._paths"):
            r1 = project_root()
            r2 = project_root()
            a1 = file_allowlist()
            a2 = file_allowlist()
    assert r1 == r2 == Path.cwd()
    assert a1 == a2
    warnings = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warnings) == 2  # once for project_root, once for file_allowlist

    # Sibling-prefix rejection (even without trailing slash on root)
    allowed_dir = tmp_path / "repo"
    sibling_dir = tmp_path / "repo-evil"
    allowed_dir.mkdir()
    sibling_dir.mkdir()
    secret = sibling_dir / "secret.txt"
    secret.write_text("nope")
    assert is_path_under_any(str(secret), [str(allowed_dir)]) is False
    assert is_path_under_any(str(allowed_dir / "ok.txt"), [str(allowed_dir)]) is True

    # Dynamic ALLOWED_FILE_PATHS (not frozen at import)
    monkeypatch.setenv("ORCHESTRATOR_PATHS_LLM_ROOT", str(tmp_path / "custom_llm"))
    with patch("src.config.get_config", side_effect=RuntimeError("off-host")):
        assert str(tmp_path / "custom_llm") + "/" in REPLEnvironment.ALLOWED_FILE_PATHS


def test_a4_23_spill_output_logs_warning_once_and_counts(caplog):
    primitives = MagicMock()
    primitives.llm_call = MagicMock(side_effect=RuntimeError("worker down"))

    repl = REPLEnvironment(context="ctx", llm_primitives=primitives)
    big = "\n".join(f"line {i} " + ("x" * 100) for i in range(100))

    with caplog.at_level(logging.WARNING, logger="src.repl_environment.environment"):
        repl._spill_output(big)
        repl._spill_output(big)

    assert repl._spill_summary_failures == 2
    warn_recs = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "_spill_output worker summary failed" in r.getMessage()
    ]
    assert len(warn_recs) == 1
