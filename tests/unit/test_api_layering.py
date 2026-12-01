"""Layering guards for src/api (audit A1-09, A1-10)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

API_DIR = Path(__file__).resolve().parents[2] / "src" / "api"
# config.py's PYTEST_CURRENT_TEST uses are a separate strict-mode security gate.
_ENV_SNIFF_ALLOWED = {"config.py"}


def _py_files():
    return sorted(API_DIR.rglob("*.py"))


def test_api_does_not_import_analysis_scripts():
    offenders = []
    for path in _py_files():
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "scripts.analysis"
            ):
                offenders.append(f"{path.name}:{node.lineno}")
            elif isinstance(node, ast.Import):
                offenders += [
                    f"{path.name}:{node.lineno}"
                    for a in node.names
                    if a.name.startswith("scripts.analysis")
                ]
    assert offenders == []


def test_api_does_not_mutate_sys_path():
    offenders = [
        p.name for p in _py_files() if "sys.path.insert" in p.read_text()
    ]
    assert offenders == []


def test_api_does_not_sniff_pytest_env():
    offenders = [
        p.name
        for p in _py_files()
        if p.name not in _ENV_SNIFF_ALLOWED and "PYTEST_CURRENT_TEST" in p.read_text()
    ]
    assert offenders == []


def test_role_aliases_does_not_create_bare_stack_manifest_module():
    from src.api.routes.dashboard_topology import role_aliases

    role_aliases("frontdoor")
    assert "stack_manifest" not in sys.modules


def test_runtime_mode_configure_roundtrip():
    from src.api_runtime_mode import configure, get_mode

    mode = get_mode()
    before = (mode.run_lifespan, mode.watch_disconnect, mode.inline_plan_calls)
    try:
        configure(run_lifespan=True, watch_disconnect=True, inline_plan_calls=False)
        assert (mode.run_lifespan, mode.watch_disconnect, mode.inline_plan_calls) == (
            True,
            True,
            False,
        )
    finally:
        configure(
            run_lifespan=before[0], watch_disconnect=before[1], inline_plan_calls=before[2]
        )
