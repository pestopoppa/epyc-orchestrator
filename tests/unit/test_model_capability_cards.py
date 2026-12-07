"""Capability cards are validated and do not alter legacy NUMA wiring."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from scripts.server.stack_numa import NUMA_CONFIG, resolve_numa_config_from_cards
from src.config.model_capability_cards import (
    CapabilityCards,
    contention_pair_key,
    load_model_capability_cards,
)


@pytest.fixture
def cards():
    return load_model_capability_cards()


def test_active_lineup_and_role_references(cards):
    assert cards.resolve_role_capability("frontdoor").model_id == "Qwen3.6-35B-A3B"
    assert cards.resolve_role_capability("architect_critic").model_id == "Qwen3.8-27B"
    assert cards.resolve_role_capability("architect_general").model_id == "Qwen3.8-Flash-Next"
    assert cards.resolve_role_capability("worker_vision").model_id == "Qwen3-VL-30B-A3B-Instruct"


@pytest.mark.parametrize("role", ["frontdoor", "worker"])
def test_swap_changes_only_reference(cards, role):
    before = cards.model_dump()
    swapped = cards.simulate_role_swap(role, "Qwen4-35B-A3B")
    after = swapped.model_dump()
    before["role_references"][role] = "Qwen4-35B-A3B"
    assert after == before
    assert swapped.resolve_role_capability(role) == cards.models["Qwen4-35B-A3B"]
    assert cards.resolve_role_capability(role, "Qwen4-35B-A3B") == swapped.resolve_role_capability(
        role
    )
    assert cards.resolve_role_capability(role).model_id == "Qwen3.6-35B-A3B"


def test_invalid_references_and_fields(cards):
    data = cards.model_dump()
    data["role_references"]["worker"] = "missing"
    with pytest.raises(ValidationError):
        CapabilityCards.model_validate(data)
    data = cards.model_dump()
    data["models"]["Qwen4-35B-A3B"]["model_id"] = "mismatch"
    with pytest.raises(ValidationError):
        CapabilityCards.model_validate(data)
    data = cards.model_dump()
    data["models"]["Qwen4-35B-A3B"]["spec_dec_recipe"]["p_min"] = 1.1
    with pytest.raises(ValidationError):
        CapabilityCards.model_validate(data)
    data = cards.model_dump()
    data["models"]["Qwen4-35B-A3B"]["unexpected"] = True
    with pytest.raises(ValidationError):
        CapabilityCards.model_validate(data)
    with pytest.raises(KeyError):
        cards.simulate_role_swap("missing", "Qwen4-35B-A3B")
    with pytest.raises(KeyError):
        cards.simulate_role_swap("worker", "missing")


def test_pair_key_symmetry_and_shape_identity():
    key = contention_pair_key("a", "full", "b", "half")
    assert key == contention_pair_key("b", "half", "a", "full")
    assert key != contention_pair_key("a", "half", "b", "full")


def test_measurement_roundtrip_and_validation(cards):
    data = cards.model_dump()
    model = data["models"]["Qwen4-35B-A3B"]
    model["swap_cost_hot_s"] = {
        "median": 2.0,
        "interval": [1.0, 3.0],
        "n": 4,
        "receipt_refs": ["receipt"],
    }
    model["partial_offload_curve"] = {"mi210": [{"ngl_fraction": 0.5, "decode_tps": 10.0}]}
    loaded = CapabilityCards.model_validate(data)
    assert CapabilityCards.model_validate_json(loaded.model_dump_json()) == loaded
    model["swap_cost_hot_s"]["interval"] = [3.0, 4.0]
    with pytest.raises(ValidationError):
        CapabilityCards.model_validate(data)
    model["swap_cost_hot_s"]["interval"] = [1.0, 3.0]
    model["partial_offload_curve"]["mi210"][0]["ngl_fraction"] = 1.1
    with pytest.raises(ValidationError):
        CapabilityCards.model_validate(data)


def test_opt_in_preserves_legacy_numa(cards):
    before = deepcopy(NUMA_CONFIG)
    resolved = resolve_numa_config_from_cards("frontdoor")
    assert resolved["optimal_solo_shape"] == cards.models["Qwen3.6-35B-A3B"].optimal_solo_shape
    assert (
        resolve_numa_config_from_cards("frontdoor", "Qwen4-35B-A3B")["optimal_solo_shape"] is None
    )
    assert NUMA_CONFIG == before
