from types import SimpleNamespace

import pytest

from scripts.server import orchestrator_stack as osk
from src.typed_decisions import predispatch_classifier as pc

SVC = SimpleNamespace(name="routing_decider_priority", port=8198)


def test_default_unset_is_not_v6(monkeypatch, tmp_path):
    monkeypatch.delenv("ORCHESTRATOR_DM_LORA_PROFILE", raising=False)
    assert not pc.dm_lora_v6_profile_active()
    lora = tmp_path / "lora"
    lora.mkdir()
    for n in (pc.DM_LORA_V5_ADAPTER, pc.DM_LORA_V6_ADAPTER):
        (lora / n).write_bytes(b"x")
    monkeypatch.setitem(osk._PATHS, "models_dir", tmp_path)
    assert osk._dm_lora_adapter(SVC) == ("v5", lora / pc.DM_LORA_V5_ADAPTER)


def test_v6_profile_values(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_PROFILE", "v6")
    assert pc.dm_lora_v6_profile_active()
    assert pc.DM_LORA_V6_ADAPTER.endswith("v6-r16-f16.gguf")
    assert dict(pc.active_dm_lora_temperatures()) == {
        "fast_worker_gate": 2.0302,
        "route_tier": 2.8723,
        "thinking_tier": 5.7692,
        "post_frontdoor": 3.4691,
        "post_specialist": 4.8664,
    }
    assert pc.DM_LORA_V6_FAST_WORKER_GATE == ("enforce", 0.78)
    assert pc.dm_lora_v6_env()["ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD"] == "0.78"


def test_v6_adapter_selected_and_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_PROFILE", "v6")
    (tmp_path / "m").mkdir()
    monkeypatch.setitem(osk._PATHS, "models_dir", tmp_path / "m")
    (tmp_path / "m" / "lora").mkdir()
    with pytest.raises(FileNotFoundError):
        osk._dm_lora_adapter(SVC)
    p = tmp_path / "m" / "lora" / pc.DM_LORA_V6_ADAPTER
    p.write_bytes(b"x")
    assert osk._dm_lora_adapter(SVC) == ("v6", p)
