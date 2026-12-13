"""Pin the operator-authorized 2026-12-10 Bucket A1 launch posture."""

import json

import pytest

from scripts.validate.runtime_flags_drift import main as drift_main
from src.feature_waves import PRODUCTION_FEATURE_WAVE_OVERRIDES, production_feature_env
from src.features import FEATURE_ENV_PREFIX, _REGISTRY_BY_NAME, get_features
from src.runtime_flag_spec import compute_drift, load_spec, spec_coverage, sync_spec

BUCKET_A1 = (
    "accurate_token_counting",
    "chat_finish_reason",
    "codemode_guards",
    "compaction_failed_action_ledger",
    "delegation_untrusted_data_field",
    "derived_prefill_timeout",
    "empty_output_vacuity_guard",
    "explicit_repl_max_tokens_contract",
    "harness_failure_ratio_guard",
    "patch_pre_gate_dispatch",
    "prefix_len_router",
    "repl_answer_force",
    "repl_explicit_egress_bounds",
    "repl_plan_narration_nudge",
    "repl_syntax_loop_breaker",
    "repl_think_fence_continue",
    "repl_tool_arg_validation",
    "stream_degeneration_guard",
    "test_result_skip_aware",
    "thinking_budget_headroom",
    "tool_call_arg_leak_guard",
    "tool_call_parse_error_retry",
    "web_fetch_guard",
)
BUCKET_B = (
    "context_compression",
    "dcp_pre_assembly",
    "history_append_only",
    "prompt_stable_prefix",
    "reasoning_runaway_retry",
    "repl_thinking_budget",
    "repl_turn_memory",
    "review_before_commit_consult",
    "spill_extractive_summary",
    "tool_output_bound",
    "v1_chat_routing_parity",
)
HELD_A1: set[str] = set()
PROMOTED_DEFAULT_PROD = {"thinking_budget_headroom"}
BUCKET_C_SAMPLE = (
    "binding_routing",
    "compaction_shadow",
    "deepconf",
    "tool_selector_shadow",
    "ure_uncertainty_escalation",
)


@pytest.mark.parametrize("name", BUCKET_A1)
def test_bucket_a1_production_env_honors_rollout_and_hold(name):
    spec = _REGISTRY_BY_NAME[name]
    enabled = name not in HELD_A1
    # Rollout policy stays separate from defaults, except flags promoted to default_prod (S3-P2c).
    assert spec.default_prod is (name in PROMOTED_DEFAULT_PROD)
    assert PRODUCTION_FEATURE_WAVE_OVERRIDES[name] is enabled
    assert production_feature_env()[f"{FEATURE_ENV_PREFIX}{spec.env_var}"] == (
        "1" if enabled else "0"
    )
    assert load_spec().expected_posture()[name] is enabled


@pytest.mark.parametrize("name", BUCKET_B + BUCKET_C_SAMPLE)
def test_policy_knobs_and_dormant_features_remain_off(name):
    spec = _REGISTRY_BY_NAME[name]
    assert production_feature_env()[f"{FEATURE_ENV_PREFIX}{spec.env_var}"] == "0"
    assert name not in PRODUCTION_FEATURE_WAVE_OVERRIDES


def test_launch_env_resolves_bucket_a1_without_policy_dependencies(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "absent.json"))
    for spec in _REGISTRY_BY_NAME.values():
        monkeypatch.delenv(f"ORCHESTRATOR_{spec.env_var}", raising=False)
    for key, value in production_feature_env().items():
        monkeypatch.setenv(key, value)
    resolved = get_features(production=True)
    for name in BUCKET_A1:
        assert getattr(resolved, name) is (name not in HELD_A1)
    for name in BUCKET_B + BUCKET_C_SAMPLE:
        assert getattr(resolved, name) is False


def test_runtime_flags_drift_clean_with_existing_spec_pins(tmp_path, capsys):
    spec = load_spec()
    assert spec_coverage(spec) == ([], [])
    _, added, removed = sync_spec(spec)
    assert not added and not removed
    # Model the declared overlay, including pre-existing OCR pins. A fresh
    # worktree lacks that live state; never read or rewrite the serving overlay.
    live = tmp_path / "runtime_flags.json"
    live.write_text(
        json.dumps(
            {
                "version": 1,
                "flags": {
                    name: {"value": entry.expected, "set_by": "unit-test"}
                    for name, entry in spec.flags.items()
                    if not entry.follows_baseline
                },
            }
        )
    )
    assert compute_drift(spec, live) == []
    assert drift_main(["--strict", "--live", str(live)]) == 0
    assert "No drift:" in capsys.readouterr().out
