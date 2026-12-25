"""Pin the Bucket A2 production rollout (9/10 enabled + repl_tool_arg_validation unblocked)."""

import json

import pytest

from scripts.validate.runtime_flags_drift import main as drift_main
from src.feature_waves import PRODUCTION_FEATURE_WAVE_OVERRIDES, production_feature_env
from src.features import FEATURE_ENV_PREFIX, _REGISTRY_BY_NAME, get_features
from src.flag_env import flag_env
from src.runtime_flag_spec import compute_drift, load_spec, spec_coverage, sync_spec

BUCKET_A2 = (
    "autopilot_explicit_parent_id",
    "autopilot_speed_physical_bound",
    "control_token_neutraliser",
    "deploy_ancestry_guard",
    "repl_child_lane",
    "server_log_crash_class",
    "tool_output_attest_canary",
    "tool_output_envelope",
    "tool_preexec_gate",
    "tool_process_cpu_pin",
)
HELD_A2 = {"autopilot_speed_physical_bound"}


@pytest.mark.parametrize("name", BUCKET_A2)
def test_a2_production_posture(name):
    spec = _REGISTRY_BY_NAME[name]
    assert spec.default_prod is False
    enabled = name not in HELD_A2
    assert PRODUCTION_FEATURE_WAVE_OVERRIDES[name] is enabled
    assert production_feature_env()[FEATURE_ENV_PREFIX + spec.env_var] == ("1" if enabled else "0")
    assert load_spec().expected_posture()[name] is enabled


def test_launch_env_resolves_bucket_a1_and_a2(monkeypatch, tmp_path):
    from tests.unit.test_feature_waves_bucket_a1 import BUCKET_A1, BUCKET_B, BUCKET_C_SAMPLE

    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "absent.json"))
    for spec in _REGISTRY_BY_NAME.values():
        monkeypatch.delenv(spec.env_name, raising=False)
    for key, value in production_feature_env().items():
        monkeypatch.setenv(key, value)
    resolved = get_features(production=True)
    for name in BUCKET_A1:
        assert getattr(resolved, name) is True
    for name in BUCKET_A2:
        assert getattr(resolved, name) is (name not in HELD_A2)
    for name in BUCKET_B + BUCKET_C_SAMPLE:
        assert getattr(resolved, name) is False


def test_no_other_default_off_flags_are_enabled():
    """Guard every dormant Bucket B/C flag without maintaining a partial sample."""
    from tests.unit.test_feature_waves_bucket_a1 import BUCKET_A1, HELD_A1

    allowed = (
        (set(BUCKET_A1) - HELD_A1)
        | (set(BUCKET_A2) - HELD_A2)
        | {
            "specialist_routing",
            "model_fallback",
            "final_schema_validation",
            "v1_subagent_link",
            "v1_escalation",
            "thinking_roles_chat_lane",
            "exec_write_flags",
            "repl_embedding_pool",
            "tool_selector",
            "trajectory_artifact",
            # v13.1 operator-approved promotions
            "typed_decisions_cpu_sidecar",
            "epd3_canonical_embedding_text",
            "repl_turn_memory",
            "codemode_prompt_v2",
            "codemode_prompt_compact",
            "codemode_stubs",
            "structured_read_only",
            "toc_supersede_repl_log",
            "ri25_delegation_record_capture",
            # Wave A operator promotions
            "decision_model_prefix_cache",
            "decision_model_pre_routing",
            # 30-Day Audit P0.1 and P0.2 promotions
            "decision_model_routing_v2",
            "worker_fast_routing",
            "worker_fast_repl_batch",
            "worker_fast_escalation_brief",
            "worker_fast_format_rescue",
            "worker_fast_tool_compress",
            # 2026-12-13 operator promotion (v13.1)
            "architect_delegation",
            "parallel_execution",
        }
    )
    enabled = {name for name, value in PRODUCTION_FEATURE_WAVE_OVERRIDES.items() if value}
    assert enabled == allowed


@pytest.mark.parametrize("name", ("autopilot_explicit_parent_id", "autopilot_speed_physical_bound"))
def test_autopilot_guard_reads_production_wave(monkeypatch, tmp_path, name):
    spec = _REGISTRY_BY_NAME[name]
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "absent.json"))
    monkeypatch.delenv(spec.env_name, raising=False)
    monkeypatch.setenv(FEATURE_ENV_PREFIX + spec.env_var, "1")
    assert flag_env().get(spec.env_name) == "1"
    monkeypatch.setenv(spec.env_name, "0")
    assert flag_env().get(spec.env_name) == "0"


def test_runtime_flags_drift_is_hermetic(tmp_path, capsys):
    spec = load_spec()
    assert spec_coverage(spec) == ([], [])
    _, added, removed = sync_spec(spec)
    assert not added and not removed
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


def test_architect_delegation_and_parallel_execution_promoted_cleanly(monkeypatch):
    """Both flags are production-on together and validate with 0 errors."""
    assert PRODUCTION_FEATURE_WAVE_OVERRIDES["architect_delegation"] is True
    assert PRODUCTION_FEATURE_WAVE_OVERRIDES["parallel_execution"] is True
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", "/nonexistent/runtime_flags.json")
    for k, v in production_feature_env().items():
        monkeypatch.setenv(k, v)
    f = get_features(production=True)
    assert f.memrl and f.architect_delegation and f.parallel_execution
    assert f.validate() == []
