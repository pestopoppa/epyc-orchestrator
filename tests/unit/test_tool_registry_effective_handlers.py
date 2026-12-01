"""Effective tool handler & manifest resolution guards (A4-09, A4-22).

Replays the production lifespan registration order (YAML load -> builtin tools)
and verifies:
1. Every remaining src/tools/*/manifest.json (module, function) resolves via importlib.
2. Production-dead src/tools/{file,code} modules are removed and never registered.
3. Lifespan-order registration binds concrete callable handlers for core tools
   (read_file, list_files, run_tests, lint_python) from live modules.
4. No manifest advertises an unresolvable handler.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from src.builtin_tools import register_builtin_tools
from src.registry.tool_registry import load_from_yaml
from src.tool_registry import ToolRegistry

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_TOOLS_DIR = _REPO_ROOT / "src" / "tools"
_TOOL_REGISTRY_YAML = _REPO_ROOT / "orchestration" / "tool_registry.yaml"


def test_all_tool_manifests_resolve_handlers():
    """Every (module, function) in src/tools/*/manifest.json must resolve via importlib."""
    manifests = sorted(_SRC_TOOLS_DIR.glob("*/manifest.json"))
    assert manifests, "Expected at least one plugin manifest under src/tools/"

    checked = 0
    for manifest_path in manifests:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in data.get("tools", []):
            mod_name = entry.get("module")
            fn_name = entry.get("function")
            assert mod_name and fn_name, f"{manifest_path}: incomplete entry {entry!r}"
            mod = importlib.import_module(mod_name)
            handler = getattr(mod, fn_name, None)
            assert callable(handler), (
                f"{manifest_path}: {mod_name}.{fn_name} does not resolve to a callable"
            )
            checked += 1

    assert checked >= 5


def test_dead_src_tools_file_and_code_removed():
    """A4-09: production-dead src/tools/{file,code} stacks must stay deleted."""
    assert not (_SRC_TOOLS_DIR / "file").exists()
    assert not (_SRC_TOOLS_DIR / "code").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.tools.file")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.tools.code")


def test_lifespan_order_effective_handlers():
    """Replay API lifespan order (YAML load -> register_builtin_tools) and pin handlers."""
    registry = ToolRegistry()
    loaded = load_from_yaml(registry, _TOOL_REGISTRY_YAML)
    assert loaded > 0
    register_builtin_tools(registry)

    expected_live_modules = {"src.builtin_tools", "orchestration.tools.system", "orchestration.tools.code"}
    for tool_name in ("read_file", "list_files", "run_tests", "lint_python"):
        tool = registry._tools.get(tool_name)
        assert tool is not None, f"{tool_name} missing after lifespan registration"
        assert callable(tool.handler), f"{tool_name} handler not callable"
        assert tool.handler.__module__ in expected_live_modules, (
            f"{tool_name} unexpectedly served by {tool.handler.__module__}"
        )
        assert not tool.handler.__module__.startswith("src.tools.file")
        assert not tool.handler.__module__.startswith("src.tools.code")


def test_tool_registry_yaml_handlers_resolve():
    """Every tool in orchestration/tool_registry.yaml with a module/function resolves."""
    import yaml

    data = yaml.safe_load(_TOOL_REGISTRY_YAML.read_text(encoding="utf-8")) or {}
    tools_cfg = data.get("tools", {})
    assert tools_cfg, "tool_registry.yaml has no tools"

    resolved = 0
    for name, spec in tools_cfg.items():
        if not isinstance(spec, dict):
            continue
        impl = spec.get("implementation") or {}
        mod_name = impl.get("module")
        fn_name = impl.get("function")
        if not mod_name or not fn_name:
            continue
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name, None)
        assert callable(fn), f"YAML tool {name}: {mod_name}.{fn_name} not callable"
        resolved += 1

    assert resolved > 0
