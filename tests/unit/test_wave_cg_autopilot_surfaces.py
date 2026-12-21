"""Coverage for dynamic reasoning-policy mutation surfaces."""

import pytest

from scripts.autopilot.config_applicator import ENV_PARAMS, classify_params
from scripts.autopilot.species.numeric_swarm import SURFACES


@pytest.mark.parametrize(
    ("name", "low", "high", "env_var"),
    [
        ("thinking.frontdoor_hard_budget", 256, 1536, "ORCHESTRATOR_FRONTDOOR_HARD_THINKING_BUDGET"),
        ("delegation.ds41f_concise_effort", 10, 35, "ORCHESTRATOR_DS41F_CONCISE_EFFORT"),
        ("delegation.ds41f_concise_budget_tokens", 768, 2560, "ORCHESTRATOR_DS41F_CONCISE_BUDGET_TOKENS"),
        ("delegation.ds41f_deep_effort", 20, 60, "ORCHESTRATOR_DS41F_DEEP_EFFORT"),
        ("delegation.ds41f_deep_budget_tokens", 1024, 3584, "ORCHESTRATOR_DS41F_DEEP_BUDGET_TOKENS"),
        ("delegation.ds41f_queue_concise_depth", 1, 5, "ORCHESTRATOR_DS41F_QUEUE_CONCISE_DEPTH"),
    ],
)
def test_reasoning_policy_surface(name, low, high, env_var):
    specs = SURFACES[name]
    assert len(specs) == 1
    assert (specs[0].name, specs[0].low, specs[0].high, specs[0].param_type) == (
        name, low, high, "int"
    )
    section, param = name.split(".", 1)
    assert ENV_PARAMS[section][param] == env_var
    assert classify_params({name: low})["env_restart"] == {name: low}
