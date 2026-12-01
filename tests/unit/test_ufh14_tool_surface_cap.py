"""UFH14-TOOLS-1: Unit tests for per-role tool surface counter, cap enforcer, and audit CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.audit.audit_tool_surface import find_hygiene_violations, main as audit_main
from src.features import reset_features
from src.registry.tool_registry import Tool, ToolCategory
from src.tools.surface_cap import (
    DEFAULT_ROLE_CAPS,
    CapEnforcementResult,
    OverflowPolicy,
    RoleSurfaceCap,
    ToolSurfaceCapExceededError,
    audit_repo_tool_surface,
    build_repo_tool_registry,
    count_role_surface,
    enforce_surface_cap,
    enumerate_serving_roles,
    estimate_tokens,
    get_role_cap,
    measure_tool,
    surface_digest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _tool(name: str, desc: str = "desc", params: dict | None = None, cat: str = "data") -> dict:
    return {
        "name": name,
        "description": desc,
        "category": cat,
        "parameters": params or {"x": {"type": "string", "required": True}},
        "mcp_backed": False,
    }


@pytest.fixture(autouse=True)
def _reset_feature_cache(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_TOOL_SURFACE_CAP", raising=False)
    reset_features()
    yield
    reset_features()


def test_live_repo_enumeration_and_role_counts():
    registry = build_repo_tool_registry(REPO_ROOT)
    assert len(registry._tools) == 66

    serving_roles, alias_roles, local_entries = enumerate_serving_roles(
        REPO_ROOT, registry=registry
    )
    assert set(serving_roles) == {
        "frontdoor",
        "coder_escalation",
        "ingest_long_context",
        "architect_general",
        "architect_critic",
        "worker_general",
        "worker_math",
        "worker_vision",
        "vision_escalation",
        "worker_summarize",
        "toolrunner",
    }
    assert set(alias_roles) == {"worker", "worker_explore", "worker_fast"}
    assert "qwen38_27b_q8_local" in local_entries

    report = audit_repo_tool_surface(REPO_ROOT, include_tool_details=True)
    assert report["offline_only"] is True
    assert report["zero_live_inference"] is True
    assert report["global_registry"]["n_total_tools"] == 66
    assert report["global_registry"]["json_bytes"] > 10000
    assert report["global_registry"]["estimated_tokens"] > 3000

    per_role = report["per_role"]
    assert per_role["frontdoor"]["n_registry_tools"] == 37
    assert per_role["frontdoor"]["n_repl_globals"] == 55
    assert per_role["frontdoor"]["n_surface_total"] == 92

    assert per_role["worker_general"]["n_registry_tools"] == 27
    assert per_role["worker_general"]["n_repl_globals"] == 55
    assert per_role["worker_general"]["n_surface_total"] == 82

    for single_tool_role in (
        "coder_escalation",
        "ingest_long_context",
        "architect_general",
        "architect_critic",
        "worker_math",
        "worker_vision",
        "worker_summarize",
        "toolrunner",
    ):
        assert per_role[single_tool_role]["n_registry_tools"] == 1
        assert per_role[single_tool_role]["registry_tool_names"] == ["deterministic_compute"]
        assert per_role[single_tool_role]["n_repl_globals"] == 55
        assert per_role[single_tool_role]["n_surface_total"] == 56

    assert per_role["vision_escalation"]["n_registry_tools"] == 0
    assert per_role["vision_escalation"]["n_repl_globals"] == 55
    assert per_role["vision_escalation"]["n_surface_total"] == 55

    blocks = report["prompt_tool_blocks"]
    assert (
        blocks["VERBOSE_ROOT_LM_TOOLS"]["estimated_tokens"]
        > blocks["DEFAULT_ROOT_LM_TOOLS"]["estimated_tokens"]
        > blocks["COMPACT_ROOT_LM_TOOLS"]["estimated_tokens"]
        > blocks["V2_TOOLS"]["estimated_tokens"]
    )


def test_live_repo_enumeration_with_scripts_adds_two_repl_globals():
    report_no_scripts = audit_repo_tool_surface(REPO_ROOT, include_scripts=False, include_alias_roles=False)
    report_with_scripts = audit_repo_tool_surface(REPO_ROOT, include_scripts=True, include_alias_roles=False)
    assert report_no_scripts["per_role"]["frontdoor"]["n_repl_globals"] == 55
    assert report_with_scripts["per_role"]["frontdoor"]["n_repl_globals"] == 57
    extra = set(report_with_scripts["per_role"]["frontdoor"]["repl_globals"]) - set(
        report_no_scripts["per_role"]["frontdoor"]["repl_globals"]
    )
    assert extra == {"SCRIPT", "find_scripts"}


def test_token_estimation_and_tool_dataclass_footprint_compatibility():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2

    tool_obj = Tool(
        name="alpha_tool",
        description="Compute alpha value",
        category=ToolCategory.MATH,
        parameters={"n": {"type": "integer", "required": True}},
    )
    tool_dict = {
        "name": "alpha_tool",
        "description": "Compute alpha value",
        "category": "math",
        "parameters": {"n": {"type": "integer", "required": True}},
        "mcp_backed": False,
    }
    fp_obj = measure_tool(tool_obj)
    fp_dict = measure_tool(tool_dict)
    assert fp_obj == fp_dict
    assert surface_digest([tool_obj, _tool("beta_tool")]) == surface_digest(
        [_tool("beta_tool"), tool_dict]
    )


def test_count_role_surface_aggregates_counts_bytes_tokens_and_categories():
    tools = [
        _tool("z_tool", cat="web"),
        _tool("a_tool", cat="data"),
        _tool("m_tool", cat="data"),
    ]
    metrics = count_role_surface(
        "frontdoor",
        tools,
        repl_globals=["FINAL", "peek", "grep", "peek"],
        has_explicit_permissions=True,
    )
    assert metrics.role == "frontdoor"
    assert metrics.n_registry_tools == 3
    assert [t.name for t in metrics.registry_tools] == ["a_tool", "m_tool", "z_tool"]
    assert metrics.n_repl_globals == 3
    assert metrics.repl_globals == ("FINAL", "grep", "peek")
    assert metrics.n_surface_total == 6
    assert metrics.categories == {"data": 2, "web": 1}
    assert metrics.registry_json_bytes > 0
    assert metrics.registry_estimated_tokens == sum(t.estimated_tokens for t in metrics.registry_tools)


def test_opt_in_disabled_by_default_preserves_surface_and_reports_overflow():
    tools = [_tool(f"t_{i:02d}") for i in range(15)]
    res = enforce_surface_cap("frontdoor", tools)
    assert isinstance(res, CapEnforcementResult)
    assert res.enforced is False
    assert res.pruned is False
    assert res.visible_count == 15
    assert res.deferred_count == 0
    assert res.would_exceed_count is True
    assert len(res.overflow_tools) == 3

    summary = res.to_summary_dict()
    assert summary["count_reduction_pct"] == 0.0
    assert summary["would_exceed_count"] is True


def test_feature_flag_enables_opt_in_cap_when_enforce_is_none(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_TOOL_SURFACE_CAP", "1")
    reset_features()
    tools = [_tool(f"t_{i:02d}") for i in range(15)]
    res = enforce_surface_cap("frontdoor", tools, enforce=None)
    assert res.enforced is True
    assert res.pruned is True
    assert res.visible_count == DEFAULT_ROLE_CAPS["frontdoor"].max_tools
    assert res.deferred_count == 3


def test_deterministic_priority_pruning_and_order_invariance():
    tools_a = [_tool(n) for n in ("zeta", "alpha", "beta", "gamma", "delta", "epsilon")]
    tools_b = list(reversed(tools_a))
    cap = RoleSurfaceCap(
        role="custom_role",
        max_tools=3,
        max_tokens=10000,
        priority_tools=("zeta", "gamma"),
        overflow_policy=OverflowPolicy.PRUNE,
    )

    res_a = enforce_surface_cap("custom_role", tools_a, cap=cap, enforce=True)
    res_b = enforce_surface_cap("custom_role", tools_b, cap=cap, enforce=True)

    names_a = [t["name"] for t in res_a.visible_tools]
    names_b = [t["name"] for t in res_b.visible_tools]
    assert names_a == ["zeta", "gamma", "alpha"]
    assert names_b == names_a
    assert [t["name"] for t in res_a.deferred_tools] == ["beta", "delta", "epsilon"]
    assert all(res_a.deferred_reasons[n] == "count_cap" for n in ("beta", "delta", "epsilon"))
    assert res_a.visible_surface_sha256 == res_b.visible_surface_sha256

    # Explicit allowlist overrides cap priority order cleanly
    res_allow = enforce_surface_cap(
        "custom_role",
        tools_a,
        cap=cap,
        allowlist=["epsilon", "beta"],
        enforce=True,
    )
    assert [t["name"] for t in res_allow.visible_tools] == ["epsilon", "beta", "zeta"]


def test_token_budget_cap_prunes_independently_of_count_cap():
    small_1 = _tool("small_1", desc="hi")
    small_2 = _tool("small_2", desc="ok")
    huge = _tool("huge", desc="x" * 1000)
    budget = measure_tool(small_1).estimated_tokens + measure_tool(small_2).estimated_tokens
    cap = RoleSurfaceCap(
        role="worker_math",
        max_tools=10,
        max_tokens=budget,
        priority_tools=("small_1", "huge", "small_2"),
    )
    res = enforce_surface_cap("worker_math", [huge, small_2, small_1], cap=cap, enforce=True)
    assert [t["name"] for t in res.visible_tools] == ["small_1", "small_2"]
    assert [t["name"] for t in res.deferred_tools] == ["huge"]
    assert res.deferred_reasons == {"huge": "token_budget"}
    assert res.visible_tokens <= budget


def test_live_frontdoor_and_worker_general_cap_enforcement():
    registry = build_repo_tool_registry(REPO_ROOT)

    fd_tools = registry.list_tools(role="frontdoor")
    fd_res = enforce_surface_cap("frontdoor", fd_tools, enforce=True)
    assert fd_res.uncapped_count == 37
    assert fd_res.visible_count == 12
    assert fd_res.deferred_count == 25
    assert fd_res.visible_tokens <= DEFAULT_ROLE_CAPS["frontdoor"].max_tokens
    assert [t["name"] for t in fd_res.visible_tools] == list(
        DEFAULT_ROLE_CAPS["frontdoor"].priority_tools
    )

    wg_tools = registry.list_tools(role="worker_general")
    wg_res = enforce_surface_cap("worker_general", wg_tools, enforce=True)
    assert wg_res.uncapped_count == 27
    assert wg_res.visible_count == 10
    assert wg_res.deferred_count == 17
    assert wg_res.visible_tokens <= DEFAULT_ROLE_CAPS["worker_general"].max_tokens
    assert [t["name"] for t in wg_res.visible_tools] == list(
        DEFAULT_ROLE_CAPS["worker_general"].priority_tools
    )


def test_fail_loud_diagnostics_on_count_token_and_repl_overflow():
    tools = [_tool("a"), _tool("b"), _tool("c")]
    cap = RoleSurfaceCap(
        role="worker_math",
        max_tools=2,
        max_tokens=100,
        max_repl_globals=2,
        overflow_policy=OverflowPolicy.FAIL_LOUD,
    )

    with pytest.raises(ToolSurfaceCapExceededError) as exc_info:
        enforce_surface_cap(
            "worker_math",
            tools,
            cap=cap,
            enforce=True,
            repl_globals=["FINAL", "peek", "grep"],
        )
    msg = str(exc_info.value)
    assert "worker_math" in msg
    assert "tools=3>2" in msg
    assert "repl_globals=3>2" in msg
    assert exc_info.value.report.would_exceed_count is True
    assert exc_info.value.report.would_exceed_repl_globals is True

    # Within all limits succeeds without raising
    ok_res = enforce_surface_cap(
        "worker_math",
        tools[:2],
        cap=cap,
        enforce=True,
        repl_globals=["FINAL", "peek"],
    )
    assert ok_res.visible_count == 2
    assert ok_res.pruned is False


def test_invalid_inputs_fail_loudly():
    with pytest.raises(ValueError, match="non-empty"):
        RoleSurfaceCap(role="", max_tools=1)
    with pytest.raises(ValueError, match="max_tools"):
        RoleSurfaceCap(role="frontdoor", max_tools=-1)
    with pytest.raises(ValueError, match="max_tokens"):
        RoleSurfaceCap(role="frontdoor", max_tools=1, max_tokens=-5)
    with pytest.raises(ValueError, match="Duplicate tool name"):
        enforce_surface_cap("frontdoor", [_tool("dup"), _tool("dup")], enforce=True)
    with pytest.raises(ValueError, match="non-empty 'name'"):
        measure_tool({"description": "missing name"})
    with pytest.raises(ValueError, match="non-empty string"):
        get_role_cap("")


def test_audit_cli_emits_hygiene_clean_json_and_fail_on_overflow(tmp_path, capsys):
    out_file = tmp_path / "audit.json"
    rc = audit_main(["--repo-root", str(REPO_ROOT), "--output", str(out_file)])
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert out_file.read_text(encoding="utf-8") == captured.out
    assert find_hygiene_violations(data) == []
    assert data["per_role"]["frontdoor"]["n_registry_tools"] == 37

    rc_fail = audit_main(["--repo-root", str(REPO_ROOT), "--fail-on-overflow"])
    assert rc_fail == 1
    err_data = json.loads(capsys.readouterr().err)
    assert err_data["error"] == "tool_surface_cap_exceeded"
    failed_roles = {f["summary"]["role"] for f in err_data["failures"]}
    assert "frontdoor" in failed_roles
    assert "worker_general" in failed_roles


def test_hygiene_validator_catches_forbidden_patterns():
    bad = {
        "path": "/t" + "mp/leak.json",
        "long_id": int("123456" + "789012"),
        "float_prec": 0.1234567,
        "tag": "[bel" + "ief: clm_123]",
    }
    violations = find_hygiene_violations(bad)
    assert len(violations) == 4
