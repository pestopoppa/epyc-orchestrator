"""Unit tests for EV-24 GAIA web-egress contamination guard and runner hooks."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import pytest

from src.security.gaia_egress_guard import (
    DEFAULT_REGISTRY_PATH,
    GaiaEgressCheckRequest,
    GaiaEgressGuardResult,
    GaiaWebEgressError,
    assert_gaia_web_egress_safe,
    audit_registry_web_access,
    evaluate_gaia_egress,
    is_direct_execution_mode,
    is_gaia_suite,
    resolve_role_web_access,
)

_BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "scripts" / "benchmark"


def _load_benchmark_module(alias: str, filename: str):
    if str(_BENCHMARK_DIR) not in sys.path:
        sys.path.insert(0, str(_BENCHMARK_DIR))
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, _BENCHMARK_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


# ── 1. Live model_registry.yaml audit ────────────────────────────────────────


def test_live_model_registry_web_access_audit():
    audit = audit_registry_web_access(DEFAULT_REGISTRY_PATH)

    assert "frontdoor" in audit
    assert audit["frontdoor"] is True

    web_enabled_roles = sorted(role for role, enabled in audit.items() if enabled)
    assert web_enabled_roles == ["frontdoor"]

    for expected_non_web in (
        "worker_general",
        "coder_escalation",
        "architect_general",
        "architect_critic",
        "ingest_long_context",
        "worker_math",
    ):
        assert expected_non_web in audit
        assert audit[expected_non_web] is False


# ── 2. Suite & mode matching ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "suite_name",
    [
        "gaia",
        "GAIA",
        "gaia_val",
        "gaia-validation",
        "gaia_165",
        "gaia165",
        "hf:gaia",
        "gaia/2023_all",
        "eval_gaia_dev",
    ],
)
def test_is_gaia_suite_matches_variants_case_insensitively(suite_name: str):
    assert is_gaia_suite(suite_name) is True


@pytest.mark.parametrize(
    "suite_name",
    ["", "   ", "simpleqa", "gpqa", "mmlu_pro", "math", "usaco", "nostalgia"],
)
def test_is_gaia_suite_rejects_non_gaia(suite_name: str):
    assert is_gaia_suite(suite_name) is False


@pytest.mark.parametrize("mode", ["direct", "DIRECT", "direct_completion", " direct "])
def test_is_direct_execution_mode_true_only_for_direct(mode: str):
    assert is_direct_execution_mode(mode) is True


@pytest.mark.parametrize(
    "mode",
    ["repl", "REPL", "delegated", "react", "agentic", "auto", "", "edit"],
)
def test_is_direct_execution_mode_false_for_non_direct(mode: str):
    assert is_direct_execution_mode(mode) is False


# ── 3. Contaminating vs safe combinations ────────────────────────────────────


@pytest.mark.parametrize("suite_name", ["gaia", "gaia_val", "gaia-validation", "gaia_165", "GAIA"])
@pytest.mark.parametrize("mode", ["repl", "delegated", "react", "agentic", ""])
def test_contaminating_gaia_frontdoor_non_direct_refused_fail_closed(
    suite_name: str, mode: str
):
    req = GaiaEgressCheckRequest(
        suite_name=suite_name,
        execution_mode=mode,
        role_name="frontdoor",
    )
    res = evaluate_gaia_egress(req)

    assert isinstance(res, GaiaEgressGuardResult)
    assert res.allowed is False
    assert res.suite_is_gaia is True
    assert res.contaminated_combination is True
    assert res.web_access_enabled is True
    assert res.role_name == "frontdoor"
    assert "direct" in res.remediation.lower()
    assert "network_egress_blocked=True" in res.remediation

    with pytest.raises(GaiaWebEgressError) as exc_info:
        assert_gaia_web_egress_safe(req)
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.result == res


def test_gaia_direct_frontdoor_allowed_cleanly():
    res = assert_gaia_web_egress_safe("gaia", "direct", "frontdoor")
    assert res.allowed is True
    assert res.suite_is_gaia is True
    assert res.contaminated_combination is False
    assert res.web_access_enabled is True
    assert res.remediation == ""

    res2 = assert_gaia_web_egress_safe("gaia_165", "direct_completion", "frontdoor")
    assert res2.allowed is True
    assert res2.contaminated_combination is False


@pytest.mark.parametrize(
    "non_web_role",
    ["coder_escalation", "worker_general", "architect_general", "worker_math"],
)
def test_gaia_repl_non_web_roles_allowed_cleanly(non_web_role: str):
    res = assert_gaia_web_egress_safe("gaia", "repl", non_web_role)
    assert res.allowed is True
    assert res.suite_is_gaia is True
    assert res.contaminated_combination is False
    assert res.web_access_enabled is False
    assert res.remediation == ""


@pytest.mark.parametrize("suite_name", ["simpleqa", "gpqa", "mmlu_pro", "math", "nostalgia"])
def test_non_gaia_repl_frontdoor_allowed_cleanly(suite_name: str):
    res = assert_gaia_web_egress_safe(suite_name, "repl", "frontdoor")
    assert res.allowed is True
    assert res.suite_is_gaia is False
    assert res.contaminated_combination is False
    assert res.web_access_enabled is True


# ── 4. Future-proofing & fail-closed missing metadata ────────────────────────


def test_custom_role_with_web_access_true_refused_in_gaia_repl():
    with pytest.raises(GaiaWebEgressError) as exc_explicit:
        assert_gaia_web_egress_safe(
            "gaia_val",
            "repl",
            "custom_researcher",
            role_web_access=True,
        )
    assert exc_explicit.value.result is not None
    assert exc_explicit.value.result.contaminated_combination is True
    assert exc_explicit.value.result.web_access_enabled is True

    custom_map = {
        "custom_agent_a": {"tool_permissions": {"web_access": True}},
        "custom_agent_b": {"web_access": True},
        "custom_agent_c": {"tool_permissions": {"allowed_categories": ["web", "file"]}},
        "custom_safe_worker": {"tool_permissions": {"web_access": False}},
    }
    for bad_role in ("custom_agent_a", "custom_agent_b", "custom_agent_c"):
        with pytest.raises(GaiaWebEgressError):
            assert_gaia_web_egress_safe(
                "gaia-validation",
                "repl",
                bad_role,
                role_configs=custom_map,
            )

    safe_res = assert_gaia_web_egress_safe(
        "gaia-validation",
        "repl",
        "custom_safe_worker",
        role_configs=custom_map,
    )
    assert safe_res.allowed is True
    assert safe_res.web_access_enabled is False


@pytest.mark.parametrize(
    ("role_name", "role_configs", "registry_path"),
    [
        ("unknown_future_role", None, None),
        ("", None, None),
        ("coder_escalation", None, Path("/nonexistent/model_registry.yaml")),
        ("opaque_role", {"opaque_role": {}}, None),
        ("opaque_role", {"opaque_role": None}, None),
        ("opaque_role", {"opaque_role": {"web_access": None}}, None),
    ],
)
def test_missing_or_unknown_role_metadata_fails_closed_on_gaia_repl(
    role_name: str,
    role_configs: dict | None,
    registry_path: Path | None,
):
    with pytest.raises(GaiaWebEgressError) as exc_info:
        assert_gaia_web_egress_safe(
            "gaia",
            "repl",
            role_name,
            role_configs=role_configs,
            registry_path=registry_path,
        )
    res = exc_info.value.result
    assert res is not None
    assert res.allowed is False
    assert res.contaminated_combination is True
    assert res.web_access_enabled is True


def test_frontdoor_always_fails_closed_even_if_registry_absent_or_flag_false():
    enabled, src = resolve_role_web_access(
        "frontdoor",
        role_web_access=False,
        registry_path=Path("/nonexistent/model_registry.yaml"),
    )
    assert enabled is True
    assert src == "frontdoor_fail_closed"

    with pytest.raises(GaiaWebEgressError):
        assert_gaia_web_egress_safe(
            "gaia",
            "repl",
            "frontdoor",
            role_web_access=False,
            registry_path=Path("/nonexistent/model_registry.yaml"),
        )


# ── 5. Air-gapped override & explicit unsafe override ────────────────────────


def test_network_egress_blocked_allows_gaia_repl_frontdoor_with_provenance():
    res = assert_gaia_web_egress_safe(
        "gaia_165",
        "repl",
        "frontdoor",
        network_egress_blocked=True,
    )
    assert res.allowed is True
    assert res.suite_is_gaia is True
    assert res.contaminated_combination is False
    assert res.web_access_enabled is True
    assert "network_egress_blocked=True" in res.reason
    assert "air-gapped" in res.reason
    assert res.remediation == ""


def test_allow_unsafe_override_permits_while_marking_contaminated():
    res = assert_gaia_web_egress_safe(
        "gaia",
        "repl",
        "frontdoor",
        allow_unsafe_override=True,
    )
    assert res.allowed is True
    assert res.suite_is_gaia is True
    assert res.contaminated_combination is True
    assert res.web_access_enabled is True
    assert "allow_unsafe_override=True" in res.reason


# ── 6. Benchmark / seeding runner hook integration tests ─────────────────────


def test_seeding_eval_3way_aborts_gaia_before_any_model_or_api_call():
    seeding_eval = _load_benchmark_module("seeding_eval_ev24_test", "seeding_eval.py")

    gaia_prompt = {
        "suite": "gaia",
        "id": "gaia_0001",
        "prompt": "What is the answer?",
        "expected": "42",
    }

    with (
        patch.object(seeding_eval, "_erase_slots") as erase_mock,
        patch.object(seeding_eval, "_eval_single_config") as eval_cfg_mock,
        patch.object(seeding_eval, "_call_orchestrator_with_slot_poll") as call_mock,
    ):
        with pytest.raises(GaiaWebEgressError):
            seeding_eval.evaluate_question_3way(
                prompt_info=gaia_prompt,
                url="http://localhost:8000",
                timeout=60,
                client=Mock(),
                dry_run=True,
            )

    erase_mock.assert_not_called()
    eval_cfg_mock.assert_not_called()
    call_mock.assert_not_called()


def test_seeding_eval_single_config_and_per_role_abort_gaia_before_api_call():
    seeding_eval = _load_benchmark_module("seeding_eval_ev24_test", "seeding_eval.py")

    with (
        patch.object(seeding_eval, "_erase_slots") as erase_mock,
        patch.object(seeding_eval, "_call_orchestrator_with_slot_poll") as call_mock,
    ):
        with pytest.raises(GaiaWebEgressError):
            seeding_eval._eval_single_config(
                prompt="Question",
                expected="42",
                scoring_method="exact_match",
                scoring_config={},
                role="frontdoor",
                mode="repl",
                url="http://localhost:8000",
                timeout=60,
                client=Mock(),
                allow_delegation=False,
                suite="gaia_val",
            )
    erase_mock.assert_not_called()
    call_mock.assert_not_called()

    with patch.object(seeding_eval, "_eval_single_config") as eval_cfg_mock:
        with pytest.raises(GaiaWebEgressError):
            seeding_eval.evaluate_question_per_role(
                prompt_info={"suite": "gaia", "prompt": "Q", "expected": "A"},
                active_roles=[
                    {"name": "coder_escalation", "is_heavy": False},
                    {"name": "frontdoor", "is_heavy": True},
                ],
                url="http://localhost:8000",
                timeout=60,
                client=Mock(),
                dry_run=True,
            )
    eval_cfg_mock.assert_not_called()


def test_seeding_legacy_evaluate_question_aborts_gaia_repl_frontdoor_before_api_call():
    seeding_legacy = _load_benchmark_module("seeding_legacy_ev24_test", "seeding_legacy.py")

    gaia_prompt = {
        "suite": "gaia",
        "id": "gaia_0002",
        "prompt": "Question",
        "expected": "42",
    }

    with (
        patch.object(seeding_legacy, "call_orchestrator_forced") as call_mock,
        patch.object(seeding_legacy, "_wait_for_heavy_models_idle") as wait_mock,
    ):
        with pytest.raises(GaiaWebEgressError):
            seeding_legacy.evaluate_question(
                prompt_info=gaia_prompt,
                combos=[("worker_math", "direct"), ("frontdoor", "repl")],
                alias_map={},
                modes=["direct", "repl"],
                url="http://localhost:8000",
                timeout=60,
                client=Mock(),
                dry_run=True,
            )

    call_mock.assert_not_called()
    wait_mock.assert_not_called()


def test_seeding_legacy_allows_gaia_direct_frontdoor_and_repl_coder():
    seeding_legacy = _load_benchmark_module("seeding_legacy_ev24_test", "seeding_legacy.py")

    gaia_prompt = {
        "suite": "gaia",
        "id": "gaia_0003",
        "prompt": "What is 2+2?",
        "expected": "4",
    }

    with (
        patch.object(seeding_legacy, "ROLE_PORT", {"frontdoor": 8080, "coder_escalation": 8083}),
        patch.object(seeding_legacy, "HEAVY_PORTS", set()),
        patch.object(
            seeding_legacy,
            "call_orchestrator_forced",
            return_value={"answer": "4", "tokens_generated": 1},
        ) as call_mock,
        patch.object(seeding_legacy, "score_answer_or_error", return_value=(True, None)),
        patch.object(seeding_legacy, "compute_comparative_rewards", return_value={}),
    ):
        comp = seeding_legacy.evaluate_question(
            prompt_info=gaia_prompt,
            combos=[("frontdoor", "direct"), ("coder_escalation", "repl")],
            alias_map={},
            modes=["direct", "repl"],
            url="http://localhost:8000",
            timeout=60,
            client=Mock(),
            dry_run=True,
        )

    assert comp is not None
    assert set(comp.role_results.keys()) == {"frontdoor:direct", "coder_escalation:repl"}
    assert call_mock.call_count == 2


def test_batch_3way_entrypoints_abort_gaia_before_health_check_or_sampling():
    if str(_BENCHMARK_DIR) not in sys.path:
        sys.path.insert(0, str(_BENCHMARK_DIR))

    for mod_name in ("seed_specialist_routing", "seed_specialist_routing_v2"):
        mod = importlib.import_module(mod_name)
        with (
            patch.object(mod, "_check_server_health") as health_mock,
            patch.object(mod, "sample_unseen_questions") as sample_mock,
            patch.object(mod, "evaluate_question_3way") as eval_mock,
        ):
            with pytest.raises(GaiaWebEgressError):
                mod.run_batch_3way(
                    suites=["gaia"],
                    sample_per_suite=1,
                    seed=1,
                    url="http://localhost:8000",
                    timeout=60,
                    session_id="ev24-test",
                    dry_run=True,
                )
        health_mock.assert_not_called()
        sample_mock.assert_not_called()
        eval_mock.assert_not_called()
