"""ARCH-1: eval_tower concurrency/rubric sidecar split."""

from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path

import pytest

AUTOPILOT = Path(__file__).resolve().parents[2] / "scripts" / "autopilot"
sys.path.insert(0, str(AUTOPILOT))

import eval_tower  # noqa: E402
import eval_tower_concurrency as conc  # noqa: E402
import eval_tower_rubric as rubric  # noqa: E402


def test_split_modules_are_run_manifest_sources() -> None:
    from autopilot import _run_manifest_source_paths

    sources = _run_manifest_source_paths()
    for name in ("eval_tower_concurrency", "eval_tower_rubric"):
        assert sources[name] == AUTOPILOT / f"{name}.py"
        assert sources[name].is_file()


@pytest.mark.parametrize(
    "name",
    [
        "ConcurrencyDecision",
        "_live_role_ports",
        "_iso_within_days",
        "_runtime_facts_stack_numa_mode",
        "_EVAL_FANOUT_UNKNOWN_MODE",
        "_valid_stack_numa_modes",
        "_resolve_stack_numa_mode_for_fanout",
        "_full_first_live_concurrency",
        "_eval_scoring_concurrency",
    ],
)
def test_concurrency_reexport_identity(name: str) -> None:
    assert getattr(eval_tower, name) is getattr(conc, name)


@pytest.mark.parametrize(
    "name",
    [
        "_RUBRIC_THRESHOLD_WARNED_SUITES",
        "_is_rubric_scored_question",
        "_warn_rubric_threshold_suite",
        "_configured_rubric_judge_roles",
        "_rubric_judge_validity_gate_enabled",
        "_filter_validated_rubric_judge_roles",
        "_rubric_judge_timeout_s",
        "_extract_json_object",
        "_scores_from_rubric_payload",
        "_parse_rubric_judge_scores",
    ],
)
def test_rubric_reexport_identity(name: str) -> None:
    assert getattr(eval_tower, name) is getattr(rubric, name)


def _boom(*_args: object) -> bool:
    raise RuntimeError("probe exploded")


def test_failed_probe_is_loud_and_returns_reason(monkeypatch, caplog) -> None:
    monkeypatch.delenv("AUTOPILOT_EVAL_CONCURRENCY", raising=False)
    monkeypatch.setattr(eval_tower, "_same_role_matrix_allows_eval_fanout", _boom)
    with caplog.at_level(logging.WARNING, logger="autopilot.eval"):
        decision = eval_tower.decide_eval_concurrency(["frontdoor"])
    assert decision.width == 1
    assert "concurrency_probe_failed role=frontdoor" in decision.degraded_reason
    assert "probe exploded" in decision.degraded_reason
    assert "eval fan-out DEGRADED" in caplog.text


def test_topology_import_failure_is_loud(monkeypatch, caplog) -> None:
    monkeypatch.delenv("AUTOPILOT_EVAL_CONCURRENCY", raising=False)
    monkeypatch.setitem(sys.modules, "src.runtime.instance_topology", None)
    with caplog.at_level(logging.WARNING, logger="autopilot.eval"):
        decision = conc.decide_eval_concurrency(["frontdoor"])
    assert decision.width == 1
    assert "topology_import_failed" in decision.degraded_reason
    assert "topology_import_failed" in caplog.text


def test_env_override_is_not_degraded_and_reasons_do_not_leak(monkeypatch) -> None:
    monkeypatch.setenv("AUTOPILOT_EVAL_CONCURRENCY", "3")
    assert conc.decide_eval_concurrency() == conc.ConcurrencyDecision(3, None)


def test_rubric_helpers(monkeypatch, caplog) -> None:
    assert rubric._is_rubric_scored_question({"scoring_method": "rubric"})
    assert not rubric._is_rubric_scored_question({"suite": "math"})
    assert rubric._parse_rubric_judge_scores('```json\n{"scores": {"a": 0.5, "b": 7}}\n```') == {
        "a": 0.5
    }
    monkeypatch.setenv("AUTOPILOT_RUBRIC_JUDGE_TIMEOUT_S", "bad")
    assert rubric._rubric_judge_timeout_s(30) == 30
    rubric._RUBRIC_THRESHOLD_WARNED_SUITES.discard("arch1_suite")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="autopilot.eval"):
        rubric._warn_rubric_threshold_suite({"suite": "arch1_suite"}, undeclared=True)
        rubric._warn_rubric_threshold_suite({"suite": "arch1_suite"}, undeclared=True)
    assert sum("arch1_suite" in r.getMessage() for r in caplog.records) == 1
    rubric._RUBRIC_THRESHOLD_WARNED_SUITES.discard("arch1_suite")


def test_default_timeout_is_resolved_lazily(monkeypatch) -> None:
    monkeypatch.setenv("AUTOPILOT_EVAL_REQUEST_TIMEOUT_S", "1234")
    assert eval_tower._default_eval_timeout() == 1234
    assert eval_tower.EvalTower().timeout == 1234
    assert eval_tower.EvalTower(timeout=7).timeout == 7
    assert isinstance(eval_tower.DEFAULT_TIMEOUT, int)


@pytest.mark.parametrize(
    "filename", ["eval_tower.py", "eval_tower_concurrency.py", "eval_tower_rubric.py"]
)
def test_no_sys_path_mutation_inside_functions(filename: str) -> None:
    tree = ast.parse((AUTOPILOT / filename).read_text())
    offenders = [
        node.lineno
        for fn in ast.walk(tree)
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in {"sys.path.insert", "sys.path.append"}
    ]
    assert offenders == []
