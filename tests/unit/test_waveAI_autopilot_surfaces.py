"""Wave AI-1 discovery, bounds, and reversible environment trials."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from scripts.autopilot import config_applicator as ca
from scripts.autopilot import seed_operator_strategies as seeds
from scripts.autopilot.species.numeric_swarm import PARAM_SPACES
from scripts.autopilot.species.structural_lab import StructuralLab
from src.features import Features, _FEATURE_REGISTRY, _REGISTRY_BY_NAME

FLAGS = ("corvus_file_registry", "interwhen_verify_monitor", "pandora_voi_routing")
KNOBS = [
    ("pandora_voi.cost_g", "ORCHESTRATOR_PANDORA_VOI_COST_G", 0.005, 0.20, 0.025, "float"),
    ("corvus.max_files", "ORCHESTRATOR_CORVUS_MAX_FILES", 4, 32, 12, "int"),
    (
        "verify_monitor.max_interventions",
        "ORCHESTRATOR_VERIFY_MONITOR_MAX_INTERVENTIONS",
        1,
        6,
        2,
        "int",
    ),
    (
        "delegation.coder_reasoning_budget",
        "ORCHESTRATOR_DELEGATION_CODER_REASONING_BUDGET",
        0,
        2048,
        768,
        "int",
    ),
    (
        "delegation.architect_synthesis_min_tokens",
        "ORCHESTRATOR_DELEGATION_SYNTH_MIN_TOKENS",
        256,
        2048,
        1024,
        "int",
    ),
]


def test_flags_discovered_default_off():
    schema = {row["name"]: row for row in StructuralLab().flag_schema()}
    for name in FLAGS:
        spec = _REGISTRY_BY_NAME[name]
        assert spec in _FEATURE_REGISTRY
        assert spec.default_test is False and spec.default_prod is False
        assert spec.env_var == name.upper()
        assert Features().summary()[name] is False
        assert schema[name]["default_prod"] is False
        assert name in ca.HOT_SWAP_FEATURES


@pytest.mark.parametrize("name,env,low,high,default,kind", KNOBS)
def test_numeric_roundtrip(monkeypatch, name, env, low, high, default, kind):
    specs = {spec.name: spec for space in PARAM_SPACES.values() for spec in space}
    spec = specs[name]
    assert (spec.low, spec.high, spec.param_type) == (low, high, kind)
    assert ca.WAVE_AI_KNOB_SPECS[name].default == default
    for value in (low, default, high):
        assert ca.validate_knob_params({name: value}) is None
        assert ca.classify_params({name: value})["env_restart"] == {name: value}
        result = ca.EnvRestartApplicator(restart=False).apply({name: value})
        assert result.payload["env_changes"] == {env: str(value)}
    for value in (low - 1, high + 1, float("nan"), float("inf"), True, "invalid"):
        assert ca.validate_knob_params({name: value})
        assert ca.apply_params({name: value}, dry_run=True)["status"] == "error"

    response = Mock()
    response.json.return_value = {"pid": 12345, "flags": {}}
    monkeypatch.setattr(ca.httpx, "get", lambda *a, **k: response)
    live = {env: str(default)}
    monkeypatch.setattr(
        Path, "read_bytes", lambda self: "\0".join(f"{k}={v}" for k, v in live.items()).encode()
    )
    before = ca.capture_reversible_param_preimage({name: high})
    assert before["env"] == {env: {"present": True, "value": str(default)}}

    def restart(**kwargs):
        live.update(kwargs.get("env_overrides", {}))
        for key in kwargs.get("env_unset", []):
            live.pop(key, None)
        return {"status": "ok"}

    monkeypatch.setattr(ca, "restart_api", restart)
    monkeypatch.setattr(ca, "_reload_api_via_stack", restart)
    monkeypatch.setattr(ca, "_live_api_env", lambda keys: dict(live))
    assert not ca.EnvRestartApplicator().apply({name: high}).failed
    assert live[env] == str(high)
    assert ca.restore_reversible_param_preimage(before)["status"] == "ok"
    assert live[env] == str(default)
    live.clear()
    before = ca.capture_reversible_param_preimage({name: high})
    assert not ca.EnvRestartApplicator().apply({name: high}).failed
    assert ca.restore_reversible_param_preimage(before)["status"] == "ok"
    assert env not in live


def test_seed_bindings():
    path = Path(__file__).resolve().parents[2] / "scripts/autopilot/operator_seed_strategies.yaml"
    rows = yaml.safe_load(path.read_text())
    slugs = {
        "corvus-file-registry",
        "interwhen-verify-monitor",
        "pandora-voi-routing",
        "delegation-budget-distill",
    }
    selected = [row for row in rows if row["slug"] in slugs]
    assert len(selected) == 4
    assert all(row["tranche"] == "green" and row["bind_status"] == "live" for row in selected)
    identifiers = {key for row in selected for key in row["bind_identifiers"]}
    assert set(FLAGS) | {row[0] for row in KNOBS} <= identifiers
    assert seeds.audit_identifiers(seeds.load_seed_rows(path))["ok"]
