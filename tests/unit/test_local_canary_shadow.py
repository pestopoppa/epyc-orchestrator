"""Verify the saved-canary report through the actual system-card entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.autopilot.gen_system_card import main
from src.autopilot_core.local_canary import (
    CanaryEvidence,
    DiagnosticPacket,
    ShadowScenario,
    build_shadow_report,
    paid_costs,
    shadow_plan,
)

ROOT = Path(__file__).resolve().parents[2]
DESCRIPTORS = ROOT / "orchestration/model_descriptors.yaml"
Q38FN = "qwen3.8-flash-next-ud-iq4_xs"
MODEL_IDS = {Q38FN, "qwen3.8-27b-q8_0", "qwen3.6-35b-a3b-mtp-q8_0"}
W66 = "q38fn-DS41-W-66-detailed-off-common:0"
MM = "q38fn-MM-5-detailed-off-common:0"


@pytest.fixture(scope="module")
def evidence():
    return CanaryEvidence.model_validate_json(
        (ROOT / "orchestration/local_canary_evidence.json").read_bytes()
    )


@pytest.fixture(scope="module")
def report(evidence):
    return build_shadow_report(DESCRIPTORS, evidence)


def _scenario(**changes):
    return ShadowScenario.model_validate(
        {
            "task": "DS41-W-66",
            "brief": "detailed",
            "constrained": True,
            "deterministic_acceptance": True,
            "deadline_s": 4200,
            "fallback_reserve_s": 600,
            "local_phase_budget_s": 3600,
            "available_devices": ["cpu"],
            **changes,
        }
    )


def _packet(**changes):
    return DiagnosticPacket.model_validate(
        {
            "scope": "diagnostic",
            "privacy_approved": True,
            "failure": True,
            "expected_invariant": True,
            "symbol_signatures": True,
            "necessary_snippets_only": True,
            **changes,
        }
    )


def test_actual_cli_renders_fresh_plan_without_loading_live_card(tmp_path, capsys, monkeypatch):
    def forbidden_live_read(*args, **kwargs):
        pytest.fail("offline report loaded a live system card")

    monkeypatch.setattr(
        "scripts.autopilot.gen_system_card.generate_system_card", forbidden_live_read
    )
    scenario_file = tmp_path / "scenario.json"
    scenario_file.write_text(
        _scenario(
            task="AP-FRESH-VISION-DIMENSIONS",
            local_execution_context="C22 CPU 0-71",
            task_analogy={
                "reference_task": "MM-5",
                "basis": "Deterministically tested vision geometry",
                "exploratory": False,
            },
        ).model_dump_json()
    )
    assert main(["--local-canary-shadow", "--local-canary-scenario", str(scenario_file)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["descriptor_version"] == 3
    assert result["plan"]["task"] == "AP-FRESH-VISION-DIMENSIONS"
    assert result["plan"]["action"] == "local_first"
    assert result["plan"]["preferred_hints"] == [MM]
    assert result["plan"]["evidence_match"] == "analogy"
    assert result["plan"]["local_execution_context"] == "C22 CPU 0-71"
    assert result["serving_contexts"]["q38fn-cpu"]["historical_cpu_affinity"] == "0-95"
    assert result["plan"]["metered_cost_frontier"] == []
    assert result["plan"]["unknown_cost_or_export_scope"] == [MM]


def test_cli_protects_default_card_from_shadow_output(tmp_path):
    sentinel = tmp_path / "system_card.md"
    sentinel.write_text("operator-owned report")
    with pytest.raises(SystemExit) as exc:
        main(["--local-canary-shadow", "--output", str(sentinel)])
    assert exc.value.code == 2
    assert sentinel.read_text() == "operator-owned report"


def test_replays_current_descriptors_and_full_repeat_matrix(evidence, report, tmp_path):
    assert set(report["observation_counts_by_model"]) == MODEL_IDS
    assert len(evidence.phases) == 111
    assert len(report["observations"]) == 80
    assert sum(row["branch"] == "initial" for row in report["observations"].values()) == 28
    missing = tmp_path / "missing_descriptors.yaml"
    missing.write_text("descriptor_version: 3\nmodels: []\n")
    with pytest.raises(ValueError, match="absent from compiled descriptors"):
        build_shadow_report(missing, evidence)


def test_exact_vision_retains_two_accepted_arms_and_requires_its_original_checks(evidence, report):
    key = "fresh-vision:patch-first"
    binding = evidence.observations[key].trusted_task_checks
    options = {
        "task": "AP-FRESH-VISION-DIMENSIONS",
        "compatible_serving_contexts": ["q38fn-c22-cpu-0-71-single-slot"],
    }
    plan = shadow_plan(evidence, _scenario(**options, trusted_task_checks=binding), MODEL_IDS)
    assert plan["action"] == "local_first"
    assert set(plan["preferred_hints"]) == {key, "fresh-vision:stock"}
    assert plan["historical_main_only"] is None
    row = report["observations"][key]
    assert row["accepted_by_deadline"] is True
    assert row["task_elapsed_s"] == 166.064
    assert row["paid"]["usage"]["output_tokens"]["total"] is None
    for checks in (None, binding.model_copy(update={"source_revision": "0" * 40})):
        plan = shadow_plan(evidence, _scenario(**options, trusted_task_checks=checks), MODEL_IDS)
        assert plan["preferred_hints"] == []


def test_similar_vision_hint_is_advisory_and_requires_fresh_complete_owner_checks(evidence):
    key = "fresh-vision:patch-first"
    binding = evidence.observations[key].trusted_task_checks
    checks = binding.model_copy(update={"task_sha256": "1" * 64, "source_revision": "2" * 40})
    options = {
        "task": "NEW-NARROW-RESIZE-TASK",
        "vision_geometry_advisory": "oversized-single-pixel-axes",
        "trusted_task_checks": checks,
        "compatible_serving_contexts": ["q38fn-c22-cpu-0-71-single-slot"],
    }
    plan = shadow_plan(evidence, _scenario(**options), MODEL_IDS)
    assert plan["evidence_match"] == "vision_geometry_advisory"
    assert plan["action"] == "local_first"
    assert set(plan["preferred_hints"]) == {key, "fresh-vision:stock"}
    assert set(plan["fresh_owner_checks_required"]["required_surfaces"]) == set(
        binding.required_surfaces
    )
    negatives = (
        {"trusted_task_checks": None},
        {"trusted_task_checks": binding},
        {
            "trusted_task_checks": checks.model_copy(
                update={"required_surfaces": ["one_pixel_axes"]}
            )
        },
        {"compatible_serving_contexts": None},
        {"compatible_serving_contexts": ["q38fn-cpu"]},
        {"vision_geometry_advisory": None},
        {
            "vision_geometry_advisory": None,
            "task_analogy": {
                "reference_task": "AP-FRESH-VISION-DIMENSIONS",
                "basis": "general vision",
                "exploratory": True,
            },
        },
    )
    for overrides in negatives:
        plan = shadow_plan(evidence, _scenario(**(options | overrides)), MODEL_IDS)
        assert plan["preferred_hints"] == []
        assert plan["action"] == "owner_fallback"

    rejected = evidence.model_copy(deep=True)
    rejected.phases[key].qualified_check = "fail"
    plan = shadow_plan(rejected, _scenario(**options), MODEL_IDS)
    assert plan["preferred_hints"] == ["fresh-vision:stock"]


def test_historical_costs_and_scope_are_preserved(report):
    rows = report["observations"]
    w66, mm = rows[W66], rows[MM]
    assert w66["worker_wall_s"]["total"] == pytest.approx(3393.222, abs=0.001)
    assert w66["accepted_per_worker_hour"] == pytest.approx(3600 / 3393.222)
    assert w66["accepted_by_deadline"] is None
    assert w66["paid"]["usage"]["cached_input_tokens"]["total"] == 104064
    assert w66["paid"]["usage"]["uncached_input_tokens"]["total"] == 17774
    assert w66["historical_metered_cli_token_delta"]["output_tokens"] == -1243
    assert mm["historical_metered_cli_token_delta"]["uncached_input_tokens"] == 16484
    assert w66["paid"]["widest_export_scope"] is None
    assert len(rows["27b-TU-GR-1-detailed-off-common:2"]["historical_main_only"]["paid_calls"]) == 2
    overhead = report["campaign_overhead_excluded_from_per_arm_costs"]
    assert overhead["repeat_management"]["usage"]["output_tokens"] == 878166
    assert overhead["a3b_manager_goal"]["goal_tokens"] == 8474625


def test_paid_approved_report_and_owner_rejection_do_not_impute_acceptance(report):
    rows = report["observations"]
    incorrect = rows["27b-TU-GR-1-detailed-off-common:2"]
    assert incorrect["candidate_check"] == "fail"
    assert incorrect["owner"] == "rejected"
    assert incorrect["phases"]["27b-TU-GR-1-detailed-off-common:2"]["checks"] == ["pass", "fail"]
    assert not incorrect["owner_accepted_check_passed_candidate"]
    assert any(
        call["advisory"] == "ACCEPT" for call in incorrect["paid"]["recorded_calls"].values()
    )
    assert incorrect["accepted_per_worker_hour"] == 0


def test_warning_not_delivered_and_censored_parent_survives_repair(report):
    rows = report["observations"]
    warning_id = "27b-MM-5-detailed-off-common-drive-v1-default-control-toolwarn-v2:0"
    phase = rows[warning_id]["phases"][warning_id]
    assert phase["warning_enabled"] and phase["warnings_delivered"] == 0
    assert len(phase["guidance"]) == 1
    continued = rows["q38fn-PFXC-A3-detailed-off-common-ci-paid-artifact-fresh:2"]
    assert continued["owner_accepted_check_passed_candidate"]
    assert continued["has_censored_ancestor"] and not continued["final_phase_censored"]
    assert continued["worker_wall_s"]["total"] == pytest.approx(5155.387, abs=0.001)
    assert len(continued["paid"]["recorded_calls"]) == 3
    assert continued["paid"]["usage"]["uncached_input_tokens"]["total"] == 79456
    late = rows["a3b:DS41-W-66:detailed:gpu-OFF-off-common-on-sampling:protocol-arm"]
    assert late["owner"] == "accepted"
    assert late["final_phase_censored"]
    assert not late["owner_accepted_check_passed_candidate"]


def test_unknown_cost_and_failed_paid_review_stay_visible(report):
    rows = report["observations"]
    unknown = rows["a3b:DS41-W-66:detailed:cpu-OFF-off-recommended:protocol-arm"]
    assert unknown["paid"]["usage"]["output_tokens"]["total"] is None
    initial_light_off = "a3b:DS41-W-66:accurate-light-v2:gpu-OFF-off-common-light:protocol-arm"
    first = rows[initial_light_off]
    assert first["phases"]["a3b:gpu-DS41-W-66-off-common-light-v2"]["checks"] == ["pass"]
    assert first["candidate_check"] == "fail"
    assert first["owner"] == "rejected"
    calls = first["paid"]["recorded_calls"]
    assert len(calls) == 2
    assert all(call["advisory"] == "ACCEPT" for call in calls.values())
    assert any("failed review qualification" in call["qualification"] for call in calls.values())


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, "local_first"),
        ({"candidate_check": "pass"}, "owner_acceptance"),
        ({"candidate_check": "pass", "owner": "accepted"}, "retain_accepted_artifact"),
        ({"candidate_check": "pass", "owner": "accepted", "elapsed_s": 4201}, "deadline_reached"),
        (
            {"candidate_check": "pass", "owner": "accepted", "phase_censored": True},
            "owner_fallback",
        ),
        ({"local_phase_budget_s": 3601}, "owner_fallback"),
        ({"brief": "accurate-light-v2"}, "owner_fallback"),
        ({"available_devices": []}, "owner_fallback"),
        ({"deterministic_acceptance": False}, "owner_fallback"),
        (
            {"candidate_check": "fail", "actionable_local_diagnostic": True},
            "local_deterministic_repair",
        ),
    ],
)
def test_policy_acceptance_and_deadline_boundaries(evidence, options, expected):
    plan = shadow_plan(evidence, _scenario(**options), MODEL_IDS)
    assert plan["action"] == expected


def test_paid_fallback_accepts_only_a_minimized_approved_diagnostic(evidence):
    options = {
        "candidate_check": "fail",
        "elapsed_s": 3600,
        "phase_censored": True,
        "paid_help_budgeted": True,
    }
    plan = shadow_plan(evidence, _scenario(**options, packet=_packet()), MODEL_IDS)
    assert plan["action"] == "targeted_paid_diagnosis_or_review"
    assert not plan["paid_packet"]["authorizes_export"]
    for changes in (
        {"scope": "full_context"},
        {"scope": "review_bundle"},
        {"privacy_approved": False},
        {"symbol_signatures": False},
        {"necessary_snippets_only": False},
    ):
        plan = shadow_plan(evidence, _scenario(**options, packet=_packet(**changes)), MODEL_IDS)
        assert plan["action"] == "owner_fallback"


def test_local_repair_takes_precedence_over_paid_fallback(evidence):
    plan = shadow_plan(
        evidence,
        _scenario(
            candidate_check="fail",
            actionable_local_diagnostic=True,
            paid_help_budgeted=True,
            packet=_packet(),
        ),
        MODEL_IDS,
    )
    assert plan["action"] == "local_deterministic_repair"


def test_cost_frontier_compares_paid_dimensions_and_export_scope(evidence):
    evidence = evidence.model_copy(deep=True)
    original = evidence.observations[W66]
    (base_id,) = original.paid_calls
    original_call = evidence.paid_calls[base_id]
    original_call.export_scope = "diagnostic"
    for name, scope, cached, uncached, output in (
        ("dominated", "review_bundle", 104064, 17774, 813),
        ("split_tradeoff", "diagnostic", 105000, 17774, 600),
        ("unknown", None, 1, 1, 1),
    ):
        evidence.paid_calls[name] = original_call.model_copy(
            update={
                "export_scope": scope,
                "usage": {
                    "input_tokens": cached + uncached,
                    "cached_input_tokens": cached,
                    "uncached_input_tokens": uncached,
                    "output_tokens": output,
                    "reasoning_output_tokens": 0,
                },
            }
        )
        evidence.observations[name] = original.model_copy(update={"paid_calls": [name]})
    plan = shadow_plan(evidence, _scenario(), MODEL_IDS)
    assert plan["metered_cost_frontier"] == [W66, "split_tradeoff"]
    assert plan["unknown_cost_or_export_scope"] == ["unknown"]
    assert "dominated" not in plan["preferred_hints"]


def test_partial_paid_counter_and_reused_advice(evidence):
    evidence = evidence.model_copy(deep=True)
    (call_id,) = evidence.observations[W66].paid_calls
    evidence.paid_calls[call_id].usage["cached_input_tokens"] = None
    cost = paid_costs(evidence, [call_id, call_id], complete=True)
    assert len(cost["recorded_calls"]) == 1
    assert cost["usage"]["cached_input_tokens"] == {
        "total": None,
        "known_sum": None,
        "unknown_count": 1,
    }
    assert cost["usage"]["uncached_input_tokens"]["total"] == 17774
