"""DM-LoRA v4 promotion and v3 rollback on :8198."""

from pathlib import Path

import pytest
import yaml

from src.typed_decisions import predispatch_classifier as pc

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = "KnowLine-4B-Gen5.5-dm-counterfactual-v3-r16-f16.gguf"
TEMPS = {
    "fast_worker_gate": 1.84,
    "route_tier": 3.1112,
    "thinking_tier": 9.78,
    "post_frontdoor": 4.3523,
    "post_specialist": 5.4099,
}


V4_ADAPTER = "KnowLine-4B-Gen5.5-dm-counterfactual-v4-r16-f16.gguf"
V4_TEMPS = {
    "fast_worker_gate": 2.6626,
    "route_tier": 2.6736,
    "thinking_tier": 8.8600,
    "post_frontdoor": 3.6283,
    "post_specialist": 3.8813,
}


def _walk(o, key):
    if isinstance(o, dict):
        if key in o:
            yield o[key]
        for v in o.values():
            yield from _walk(v, key)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v, key)


def test_launch_manifest_pins_lora():
    data = yaml.safe_load((ROOT / "orchestration/launch_manifest.yaml").read_text())
    servers = [
        s for v in data.values() if isinstance(v, list) for s in v
        if isinstance(s, dict) and s.get("port") == 8198
    ]
    assert servers
    argv = servers[0]["argv"]
    i = argv.index("--lora")
    assert argv[i + 1] == "{models_dir}/lora/" + V4_ADAPTER
    assert "DM-LoRA v4" in servers[0]["description"]


@pytest.mark.parametrize(
    ("profile", "adapter", "temps", "status"),
    [("v3", ADAPTER, TEMPS, "rollback"), ("v4", V4_ADAPTER, V4_TEMPS, "active_production")],
)
def test_registry_pins(profile, adapter, temps, status):
    data = yaml.safe_load((ROOT / "orchestration/model_registry.yaml").read_text())
    (pin,) = _walk(data, f"dm_lora_{profile}")
    assert pin["adapter"].endswith(adapter)
    assert pin["temperatures"] == temps
    assert pin["status"] == status
    if profile == "v3":
        assert pin["fast_worker_gate"] == {"mode": "enforce", "tau": 0.80}
    if profile == "v4":
        assert pin["sha256"] == "fa07828779fa613f1c83e3114329e069604cd16464b821840f1cd78e9925584c"


@pytest.mark.parametrize(
    ("profile", "temps", "profile_env"),
    [("v3", TEMPS, pc.dm_lora_v3_env), ("v4", V4_TEMPS, pc.dm_lora_v4_env)],
)
def test_classifier_profile(monkeypatch, profile, temps, profile_env):
    tau = "0.75" if profile == "v4" else "0.80"
    env = profile_env()
    assert env["ORCHESTRATOR_DM_LORA_PROFILE"] == profile
    assert env["ORCHESTRATOR_DM_LORA_ENABLED"] == "1"
    assert float(env["ORCHESTRATOR_DM_ROUTE_TIER_TEMPERATURE"]) == temps["route_tier"]
    assert env["ORCHESTRATOR_DM_FAST_WORKER_GATE"] == "enforce"
    assert env["ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD"] == tau
    monkeypatch.delenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", raising=False)
    for k in env:
        monkeypatch.delenv(k, raising=False)
    assert pc._dm_lora_route_tier_temperature() == 2.12
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_PROFILE", profile)
    assert pc._dm_lora_route_tier_temperature() == temps["route_tier"]
    assert pc._dm_lora_thinking_tier_temperature() == temps["thinking_tier"]
    monkeypatch.setenv("ORCHESTRATOR_DM_ROUTE_TIER_TEMPERATURE", "2.0")
    assert pc._dm_lora_route_tier_temperature() == 2.0


_GATE_ENVS = (
    "ORCHESTRATOR_DM_LORA_PROFILE", "ORCHESTRATOR_DM_LORA_TEMPERATURE",
    "ORCHESTRATOR_DM_POST_FRONTDOOR_TEMPERATURE", "ORCHESTRATOR_DM_POST_SPECIALIST_TEMPERATURE",
    "ORCHESTRATOR_DM_FAST_WORKER_TEMPERATURE", "ORCHESTRATOR_DM_FAST_WORKER_GATE",
    "ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD",
)


def _clean(monkeypatch):
    for k in _GATE_ENVS:
        monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize(("profile", "temps"), [("v3", TEMPS), ("v4", V4_TEMPS)])
def test_transition_gates_profile(monkeypatch, profile, temps):
    from src.typed_decisions import transition_gates as tg

    _clean(monkeypatch)
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_PROFILE", profile)
    assert tg.post_frontdoor_temperature() == temps["post_frontdoor"]
    assert tg.post_specialist_temperature() == temps["post_specialist"]
    assert tg.fast_worker_gate_temperature() == temps["fast_worker_gate"]
    assert tg.fast_worker_gate_mode() == "enforce"
    assert tg.fast_worker_gate_threshold() == (0.75 if profile == "v4" else 0.80)
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_TEMPERATURE", "3.0")
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_GATE", "shadow")
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD", "0.9")
    assert tg.post_frontdoor_temperature() == 3.0
    assert tg.fast_worker_gate_mode() == "shadow"
    assert tg.fast_worker_gate_threshold() == 0.9


def test_transition_gates_legacy_unchanged(monkeypatch):
    from src.typed_decisions import transition_gates as tg

    _clean(monkeypatch)
    assert tg.post_frontdoor_temperature() == 2.12
    assert tg.post_specialist_temperature() == 2.12
    assert tg.fast_worker_gate_temperature() == 2.12
    assert tg.fast_worker_gate_mode() == "off"
    assert tg.fast_worker_gate_threshold() == 0.85


def test_v4_gate_tau_075_v3_rollback_untouched():
    assert pc.DM_LORA_V4_FAST_WORKER_GATE == ("enforce", 0.75)
    assert pc.DM_LORA_V3_FAST_WORKER_GATE == ("enforce", 0.80)
