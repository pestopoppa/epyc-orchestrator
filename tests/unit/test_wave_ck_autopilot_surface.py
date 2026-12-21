"""Coverage for the DM-LoRA calibration and transition gate tuning surface."""

import pytest

from scripts.autopilot import config_applicator as applicator
from scripts.autopilot.species.numeric_swarm import SURFACES

CASES = [
    ("lora_temperature", 1.0, 4.0, "ORCHESTRATOR_DM_LORA_TEMPERATURE", 2.12),
    ("post_frontdoor_threshold", 0.40, 0.85, "ORCHESTRATOR_DM_POST_FRONTDOOR_THRESHOLD", 0.7),
    ("post_specialist_threshold", 0.45, 0.90, "ORCHESTRATOR_DM_POST_SPECIALIST_THRESHOLD", 0.75),
    ("post_frontdoor_arch_threshold", 0.70, 0.99, "ORCHESTRATOR_DM_POST_FRONTDOOR_ARCH_THRESHOLD", 0.99),
]


@pytest.mark.parametrize("key,low,high,env,_v", CASES)
def test_dm_surface(key, low, high, env, _v) -> None:
    param = f"dm.{key}"
    specs = SURFACES[param]
    assert len(specs) == 1
    assert (specs[0].name, specs[0].low, specs[0].high, specs[0].param_type) == (
        param, low, high, "float"
    )
    assert applicator.ENV_PARAMS["dm"][key] == env


@pytest.mark.parametrize("original", ["1.5", None])
@pytest.mark.parametrize("key,low,high,env,value", CASES)
def test_dm_apply_and_restore(monkeypatch, original, key, low, high, env, value) -> None:
    param = f"dm.{key}"
    live = {} if original is None else {env: original}
    preimage = {
        "schema_version": applicator.PARAM_PREIMAGE_SCHEMA,
        "status": "ok",
        "reversible": True,
        "params": [param],
        "hot_swap": {},
        "env": {env: {"present": original is not None, "value": original}},
    }

    def restart(env_overrides=None, url=""):
        live.update(env_overrides)
        return {"status": "ok"}

    def reload_stack(*, env_overrides, env_unset, url):
        live.update(env_overrides)
        for k in env_unset:
            live.pop(k, None)
        return {"status": "ok"}

    def capture(params, url=""):
        return {**preimage, "env": {env: {"present": env in live, "value": live.get(env)}}}

    monkeypatch.setattr(applicator, "_live_api_env", lambda keys: dict(live))
    monkeypatch.setattr(applicator, "restart_api", restart)
    monkeypatch.setattr(applicator, "_reload_api_via_stack", reload_stack)
    monkeypatch.setattr(applicator, "capture_reversible_param_preimage", capture)

    assert applicator.apply_params({param: value})["status"] == "ok"
    assert float(live[env]) == value
    assert applicator.restore_reversible_param_preimage(preimage)["status"] == "ok"
    assert live == ({} if original is None else {env: original})


def test_post_specialist_max_busy_surface():
    spec = SURFACES["dm.post_specialist_max_busy"][0]
    assert (spec.name, spec.low, spec.high, spec.param_type) == (
        "dm.post_specialist_max_busy", 1, 4, "int"
    )
    assert applicator.ENV_PARAMS["dm"]["post_specialist_max_busy"] == (
        "ORCHESTRATOR_DM_POST_SPECIALIST_MAX_BUSY"
    )
