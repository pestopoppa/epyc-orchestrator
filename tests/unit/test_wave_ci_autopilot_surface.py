"""Coverage for the synthesis queue offload tuning surface."""

import pytest

from scripts.autopilot import config_applicator as applicator
from scripts.autopilot.species.numeric_swarm import SURFACES

PARAM = "delegation.synthesis_queue_offload_depth"
ENV = "ORCHESTRATOR_DELEGATION_SYNTHESIS_QUEUE_OFFLOAD_DEPTH"


def test_synthesis_queue_offload_surface() -> None:
    specs = SURFACES[PARAM]
    assert len(specs) == 1
    assert (specs[0].name, specs[0].low, specs[0].high, specs[0].param_type) == (
        PARAM, 1, 6, "int"
    )
    assert applicator.ENV_PARAMS["delegation"]["synthesis_queue_offload_depth"] == ENV


@pytest.mark.parametrize("original", ["2", None])
def test_synthesis_queue_offload_apply_and_restore(monkeypatch, original) -> None:
    live = {} if original is None else {ENV: original}
    preimage = {
        "schema_version": applicator.PARAM_PREIMAGE_SCHEMA,
        "status": "ok",
        "reversible": True,
        "params": [PARAM],
        "hot_swap": {},
        "env": {ENV: {"present": original is not None, "value": original}},
    }

    def restart(env_overrides=None, url=""):
        live.update(env_overrides)
        return {"status": "ok"}

    def reload_stack(*, env_overrides, env_unset, url):
        live.update(env_overrides)
        for key in env_unset:
            live.pop(key, None)
        return {"status": "ok"}

    def capture(params, url=""):
        return {**preimage, "env": {ENV: {"present": ENV in live, "value": live.get(ENV)}}}

    monkeypatch.setattr(applicator, "_live_api_env", lambda keys: dict(live))
    monkeypatch.setattr(applicator, "restart_api", restart)
    monkeypatch.setattr(applicator, "_reload_api_via_stack", reload_stack)
    monkeypatch.setattr(applicator, "capture_reversible_param_preimage", capture)

    assert applicator.apply_params({PARAM: 6})["status"] == "ok"
    assert live[ENV] == "6"
    assert applicator.restore_reversible_param_preimage(preimage)["status"] == "ok"
    assert live == ({} if original is None else {ENV: original})
