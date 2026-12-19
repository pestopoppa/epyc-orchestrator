"""Coverage for delegation and long-context mutation surfaces."""

import pytest

from scripts.autopilot.config_applicator import ENV_PARAMS, classify_params
from scripts.autopilot.species.numeric_swarm import SURFACES


@pytest.mark.parametrize(
    ("surface", "name", "low", "high"),
    [
        ("chat_long_context", "chat.long_context_threshold_chars", 12000, 26000),
        ("delegation.ds41f_architect_effort", "delegation.ds41f_architect_effort", 15, 75),
        ("delegation.ds41f_architect_budget_tokens", "delegation.ds41f_architect_budget_tokens", 512, 3584),
        ("delegation.ds41f_max_unclosed_think_chars", "delegation.ds41f_max_unclosed_think_chars", 2048, 10240),
        ("delegation.ds41f_synthesis_budget_tokens", "delegation.ds41f_synthesis_budget_tokens", 512, 2048),
        ("delegation.specialist_turn_n_tokens_default", "delegation.specialist_turn_n_tokens_default", 256, 2048),
    ],
)
def test_numeric_surface(surface, name, low, high):
    specs = SURFACES[surface]
    assert len(specs) == 1
    assert (specs[0].name, specs[0].low, specs[0].high, specs[0].param_type) == (
        name, low, high, "int"
    )


@pytest.mark.parametrize(
    ("name", "env_var"),
    [
        ("ds41f_synthesis_budget_tokens", "ORCHESTRATOR_DS41F_ARCHITECT_SYNTHESIS_BUDGET_TOKENS"),
        ("specialist_turn_n_tokens_default", "ORCHESTRATOR_DELEGATION_SPECIALIST_TURN_N_TOKENS_DEFAULT"),
    ],
)
def test_delegation_environment_mapping(name, env_var):
    assert ENV_PARAMS["delegation"][name] == env_var
    assert classify_params({f"delegation.{name}": 1024})["env_restart"] == {
        f"delegation.{name}": 1024
    }
