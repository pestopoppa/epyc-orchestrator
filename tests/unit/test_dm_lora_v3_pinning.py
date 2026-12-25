"""Package 1.2: DM-LoRA v3 (:8198) pinned in managed restart config."""

from pathlib import Path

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


def _walk(o):
    if isinstance(o, dict):
        if "dm_lora_v3" in o:
            yield o["dm_lora_v3"]
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def test_launch_manifest_pins_lora():
    data = yaml.safe_load((ROOT / "orchestration/launch_manifest.yaml").read_text())
    servers = [
        s for v in data.values() if isinstance(v, list) for s in v
        if isinstance(s, dict) and s.get("port") == 8198
    ]
    assert servers
    argv = servers[0]["argv"]
    i = argv.index("--lora")
    assert argv[i + 1] == "{models_dir}/lora/" + ADAPTER
    assert "DM-LoRA v3" in servers[0]["description"]


def test_registry_pins_v3():
    data = yaml.safe_load((ROOT / "orchestration/model_registry.yaml").read_text())
    pins = list(_walk(data))
    assert len(pins) == 1
    assert pins[0]["adapter"].endswith(ADAPTER)
    assert pins[0]["temperatures"] == TEMPS
    assert pins[0]["fast_worker_gate"] == {"mode": "enforce", "tau": 0.80}


def test_classifier_profile(monkeypatch):
    assert pc.DM_LORA_V3_TEMPERATURES == TEMPS
    assert pc.DM_LORA_V3_FAST_WORKER_GATE == ("enforce", 0.80)
    env = pc.dm_lora_v3_env()
    assert env["ORCHESTRATOR_DM_FAST_WORKER_GATE"] == "enforce"
    assert env["ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD"] == "0.80"
    for k in list(env):
        monkeypatch.delenv(k, raising=False)
    assert pc._dm_lora_route_tier_temperature() == 2.12
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_PROFILE", "v3")
    assert pc._dm_lora_route_tier_temperature() == 3.1112
    assert pc._dm_lora_thinking_tier_temperature() == 9.78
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


def test_transition_gates_v3_profile(monkeypatch):
    from src.typed_decisions import transition_gates as tg

    _clean(monkeypatch)
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_PROFILE", "v3")
    assert tg.post_frontdoor_temperature() == 4.3523
    assert tg.post_specialist_temperature() == 5.4099
    assert tg.fast_worker_gate_temperature() == 1.84
    assert tg.fast_worker_gate_mode() == "enforce"
    assert tg.fast_worker_gate_threshold() == 0.80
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
