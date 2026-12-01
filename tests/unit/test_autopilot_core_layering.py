"""B5-05: src/autopilot_core is the pure layer; it never imports scripts.*.

Modules may import src.* (e.g. the lazy src.registry.kernel_paths in
infra_fingerprint) but never scripts.* at module scope. Lazy scripts imports and
sys.path mutation are allowed only for the listed harness modules, each with its
reason; a new entry is a reviewable layering decision.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[2] / "src" / "autopilot_core"
MODULES = sorted(CORE.glob("*.py"))

# Function-scope only: these drive the real autopilot by path at call time.
LAZY_SCRIPTS_ALLOWLIST = {
    "known_null_corpus.py": "offline known-null harness loads safety_gate/autopilot by path",
}


def _scripts_offenders(nodes: list[ast.AST]) -> list[str]:
    offenders: list[str] = []
    for root in nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Import):
                offenders += [a.name for a in node.names if a.name.split(".")[0] == "scripts"]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] == "scripts":
                    offenders.append(node.module)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"insert", "append"}
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "path"
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "sys"
            ):
                offenders.append(f"sys.path.{node.func.attr} at line {node.lineno}")
    return offenders


def _module_scope(tree: ast.Module) -> list[ast.AST]:
    """Top-level statements, without descending into def/class bodies."""
    return [
        node
        for node in tree.body
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_core_module_does_not_import_scripts_at_module_scope(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders = _scripts_offenders(_module_scope(tree))
    assert not offenders, f"{path.name}: {offenders}"


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_core_module_lazy_scripts_use_is_allowlisted(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders = _scripts_offenders([tree])
    if path.name in LAZY_SCRIPTS_ALLOWLIST:
        return
    assert not offenders, f"{path.name}: {offenders}"


def test_allowlist_entries_still_exist() -> None:
    names = {p.name for p in MODULES}
    assert set(LAZY_SCRIPTS_ALLOWLIST) <= names


def test_core_package_found_modules() -> None:
    assert any(p.name == "sequential_inputs.py" for p in MODULES)
