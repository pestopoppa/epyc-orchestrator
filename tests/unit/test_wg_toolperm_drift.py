"""Regression tests for WG-TOOLPERM-DRIFT (worker_general web exposure parity)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from orchestration.tools.executor import ToolRegistry as LegacyToolRegistry
from src.features import Features, reset_features, set_features
from src.registry.tool_registry import ToolCategory
from src.tools.surface_cap import build_repo_tool_registry

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_REGISTRY_PATH = REPO_ROOT / "orchestration" / "model_registry.yaml"
_AUDITOR_CANDIDATES = (
    Path("/workspace/repos/epyc-inference-research/scripts/benchmark/eng_hygiene_offline_auditor.py"),
    REPO_ROOT.parent / "epyc-inference-research" / "scripts" / "benchmark" / "eng_hygiene_offline_auditor.py",
)


class _FakeExecutor:
    def __init__(self) -> None:
        self._tools = {
            "web_search": {"name": "web_search", "category": "web"},
            "http_get": {"name": "http_get", "category": "web"},
            "read_file": {"name": "read_file", "category": "file"},
            "json_query": {"name": "json_query", "category": "data"},
            "calculate": {"name": "calculate", "category": "math"},
            "summarize": {"name": "summarize", "category": "llm"},
            "run_tests": {"name": "run_tests", "category": "code"},
            "run_shell": {"name": "run_shell", "category": "system"},
        }

    def get_tool_spec(self, tool_name: str) -> dict | None:
        return self._tools.get(tool_name)

    def list_tools(self) -> list[dict]:
        return list(self._tools.values())

    def execute(self, tool_name: str, **kwargs):
        return {"tool": tool_name, "kwargs": kwargs}


def _load_model_registry_roles() -> dict:
    data = yaml.safe_load(MODEL_REGISTRY_PATH.read_text(encoding="utf-8")) or {}
    return data["roles"]


def _load_offline_auditor():
    auditor_path = next((p for p in _AUDITOR_CANDIDATES if p.is_file()), None)
    if auditor_path is None:
        pytest.skip("epyc-inference-research eng_hygiene_offline_auditor.py not present")
    module_name = "_wg_toolperm_offline_auditor"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, auditor_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_legacy_executor_matches_model_registry_tool_permissions() -> None:
    roles = _load_model_registry_roles()

    wg_tp = roles["worker_general"]["tool_permissions"]
    assert wg_tp["web_access"] is False
    assert "web" not in wg_tp["allowed_categories"]
    assert set(wg_tp["allowed_categories"]) == {"file", "data"}
    assert "write_file" in wg_tp.get("forbidden_tools", [])

    wg_legacy = LegacyToolRegistry.ROLE_PERMISSIONS["worker_general"]
    assert "web" not in wg_legacy
    assert wg_legacy == set(wg_tp["allowed_categories"])

    fd_tp = roles["frontdoor"]["tool_permissions"]
    assert fd_tp["web_access"] is True
    assert LegacyToolRegistry.ROLE_PERMISSIONS["frontdoor"] == set(fd_tp["allowed_categories"])


def test_legacy_executor_denies_web_for_worker_general() -> None:
    registry = LegacyToolRegistry(_FakeExecutor())

    assert registry._check_permission("web_search", "worker_general") is False
    assert registry._check_permission("http_get", "worker_general") is False
    assert registry._check_permission("calculate", "worker_general") is False
    assert registry._check_permission("summarize", "worker_general") is False
    assert registry._check_permission("run_tests", "worker_general") is False
    assert registry._check_permission("run_shell", "worker_general") is False
    assert registry._check_permission("read_file", "worker_general") is True
    assert registry._check_permission("json_query", "worker_general") is True

    wg_listed = {t["name"]: t["category"] for t in registry.list_tools("worker_general")}
    assert wg_listed == {"read_file": "file", "json_query": "data"}

    with pytest.raises(PermissionError, match="cannot use tool"):
        registry.invoke("web_search", "worker_general", query="test")

    assert registry._check_permission("web_search", "frontdoor") is True
    assert registry._check_permission("read_file", "frontdoor") is True
    assert registry._check_permission("json_query", "frontdoor") is True
    assert registry._check_permission("summarize", "frontdoor") is False


@pytest.mark.parametrize("cascading", [False, True])
def test_production_registry_denies_web_and_write_file_for_worker_general(cascading: bool) -> None:
    try:
        set_features(Features(cascading_tool_policy=cascading))
        registry = build_repo_tool_registry(REPO_ROOT)

        web_tools = [
            tool.name
            for tool in registry._tools.values()
            if tool.category == ToolCategory.WEB
        ]
        assert web_tools, "expected registered web tools"
        for tool_name in web_tools:
            assert registry.can_use_tool("worker_general", tool_name) is False

        assert registry.can_use_tool("worker_general", "write_file") is False
        assert registry.can_use_tool("worker_general", "read_file") is True
        assert registry.can_use_tool("worker_general", "json_query") is True

        wg_listed = registry.list_tools(role="worker_general")
        assert all(t["category"] != "web" for t in wg_listed)
        assert all(t["name"] != "write_file" for t in wg_listed)

        assert registry.can_use_tool("frontdoor", "web_search") is True
        if cascading:
            assert registry.can_use_tool("frontdoor", "web_search", context={"no_web": True}) is False
    finally:
        reset_features()


def test_eng_hygiene_offline_auditor_reports_zero_web_and_category_drift() -> None:
    auditor = _load_offline_auditor()
    report = auditor.audit_wg_toolperm_drift(REPO_ROOT)

    assert report["web_drifts"] == []
    assert len(report["web_drifts"]) == 0
    assert report["category_drifts"] == []
    assert report["executor_only_roles"] == []
    assert "worker_general" in report["restricted_roles"]
