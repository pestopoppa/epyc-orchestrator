"""Import-layering and module-identity guard tests (LOOP-88 / D7: A5-03, A5-08, A5-09)."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _iter_scripts_imports(py_path: Path) -> tuple[list[int], list[int]]:
    """Return (top_level_linenos, nested_linenos) of ``scripts.*`` imports in ``py_path``."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    top_stmts = set(tree.body)
    top_level: list[int] = []
    nested: list[int] = []
    for node in ast.walk(tree):
        is_scripts = False
        if isinstance(node, ast.Import):
            is_scripts = any(
                alias.name == "scripts" or alias.name.startswith("scripts.")
                for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            is_scripts = mod == "scripts" or mod.startswith("scripts.")
        if is_scripts:
            if node in top_stmts:
                top_level.append(node.lineno)
            else:
                nested.append(node.lineno)
    return top_level, nested


def _run_python_probe(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


# ── A5-03: src <-> scripts layering ─────────────────────────────────────────


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/cli_orch.py",
        "src/api/routes/dashboard_topology.py",
    ],
)
def test_no_top_level_scripts_imports_in_d7_src_modules(rel_path: str) -> None:
    top_level, _ = _iter_scripts_imports(REPO_ROOT / rel_path)
    assert top_level == [], f"{rel_path} has top-level scripts.* imports at lines {top_level}"


def test_src_to_scripts_import_ratchet() -> None:
    """Prevent new top-level or nested src -> scripts imports from regressing A5-03."""
    top_level_hits: list[tuple[str, int]] = []
    nested_count = 0
    for py_path in sorted(SRC_DIR.rglob("*.py")):
        top_lines, nested_lines = _iter_scripts_imports(py_path)
        rel = str(py_path.relative_to(REPO_ROOT))
        for lineno in top_lines:
            top_level_hits.append((rel, lineno))
        nested_count += len(nested_lines)

    # Only pre-existing dashboard.py top-level imports remain; no other src/ file may add one.
    non_dashboard_top = [(p, ln) for p, ln in top_level_hits if p != "src/api/routes/dashboard.py"]
    assert non_dashboard_top == [], f"Unexpected top-level src -> scripts imports: {non_dashboard_top}"
    assert len(top_level_hits) <= 5
    # Ratchet ceiling for function-local src -> scripts imports (measured: 85).
    assert nested_count <= 90, f"src -> scripts nested import count grew to {nested_count}"


def test_importing_cli_orch_does_not_load_scripts_server() -> None:
    proc = _run_python_probe(
        "import sys, src.cli_orch; "
        "leaked = sorted(m for m in sys.modules if m == 'scripts.server' or m.startswith('scripts.server.')); "
        "assert not leaked, f'leaked scripts.server modules: {leaked}'"
    )
    assert proc.returncode == 0, proc.stderr


def test_loading_dashboard_topology_directly_does_not_load_scripts_server() -> None:
    """dashboard_topology itself imports no scripts.server.* at module import time.

    (Loaded via spec_from_file_location to isolate it from src/api/routes/__init__.py
    which eagerly imports dashboard.py.)
    """
    proc = _run_python_probe(
        "import importlib.util, sys; "
        "from pathlib import Path; "
        "spec = importlib.util.spec_from_file_location("
        "'_isolated_dashboard_topology', Path('src/api/routes/dashboard_topology.py')); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "leaked = sorted(m for m in sys.modules if m == 'scripts.server' or m.startswith('scripts.server.')); "
        "assert not leaked, f'leaked scripts.server modules: {leaked}'"
    )
    assert proc.returncode == 0, proc.stderr


def test_importing_src_config_does_not_load_stack_manifest_or_stack_paths() -> None:
    proc = _run_python_probe(
        "import sys, src.config; "
        "forbidden = {'scripts.server.stack_manifest', 'scripts.server.stack_paths', "
        "'scripts.server.runtime_facts_manifest', 'scripts.server.orchestrator_stack'}; "
        "leaked = sorted(forbidden & set(sys.modules)); "
        "assert not leaked, f'src.config pulled in heavy scripts.server modules: {leaked}'"
    )
    assert proc.returncode == 0, proc.stderr


def test_stack_paths_does_not_import_src_config_at_import_time() -> None:
    proc = _run_python_probe(
        "import sys, scripts.server.stack_paths as sp; "
        "assert 'src.config' not in sys.modules, 'stack_paths imported src.config at import time'; "
        "val = sp._HEALTH_SERVER_STARTUP; "
        "assert isinstance(val, int) and val > 0"
    )
    assert proc.returncode == 0, proc.stderr


# ── A5-09: No bare stack_manifest / stack_numa imports or import-time logging ─


def test_no_bare_stack_manifest_or_stack_numa_imports() -> None:
    pattern = re.compile(r"^\s*(?:import|from)\s+(?:stack_manifest|stack_numa)\b")
    offenders: list[str] = []
    for root in (SRC_DIR, SCRIPTS_DIR):
        for py_path in sorted(root.rglob("*.py")):
            if "autopilot" in py_path.parts:
                continue
            for lineno, line in enumerate(
                py_path.read_text(encoding="utf-8", errors="replace").splitlines(),
                start=1,
            ):
                if pattern.match(line):
                    offenders.append(f"{py_path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert offenders == [], "Bare stack_manifest/stack_numa imports found:\n" + "\n".join(offenders)


def test_dashboard_topology_role_aliases_does_not_create_bare_modules() -> None:
    proc = _run_python_probe(
        "import sys; "
        "from src.api.routes.dashboard_topology import role_aliases; "
        "aliases = role_aliases('frontdoor'); "
        "assert isinstance(aliases, list); "
        "assert 'stack_manifest' not in sys.modules, 'bare stack_manifest leaked'; "
        "assert 'stack_numa' not in sys.modules, 'bare stack_numa leaked'"
    )
    assert proc.returncode == 0, proc.stderr


def test_contention_matrix_import_does_not_configure_root_logger() -> None:
    proc = _run_python_probe(
        "import logging, scripts.server.contention_matrix; "
        "assert not logging.getLogger().handlers, 'contention_matrix called basicConfig at import time'"
    )
    assert proc.returncode == 0, proc.stderr


# ── A5-08: No bare seeding_* imports or dual-module identity ─────────────────


def test_no_bare_seeding_imports_in_benchmark_scripts() -> None:
    pattern = re.compile(r"^\s*(?:from|import)\s+seeding_[a-z_]+\b")
    offenders: list[str] = []
    bench_dir = SCRIPTS_DIR / "benchmark"
    for py_path in sorted(bench_dir.glob("*.py")):
        for lineno, line in enumerate(
            py_path.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            if pattern.match(line):
                offenders.append(f"{py_path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert offenders == [], "Bare seeding_* imports found:\n" + "\n".join(offenders)


def test_seed_specialist_routing_import_does_not_load_bare_seeding_types() -> None:
    proc = _run_python_probe(
        "import sys, scripts.benchmark.seed_specialist_routing; "
        "assert 'seeding_types' not in sys.modules, 'bare seeding_types leaked'; "
        "assert 'seeding_scoring' not in sys.modules, 'bare seeding_scoring leaked'"
    )
    assert proc.returncode == 0, proc.stderr
