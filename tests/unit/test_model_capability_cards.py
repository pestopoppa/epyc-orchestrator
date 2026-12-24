"""Capability cards are validated and do not alter legacy NUMA wiring."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from scripts.server.stack_numa import (
    NUMA_CONFIG,
    resolve_numa_config_from_cards,
    resolve_role_numa,
)
from src.config.model_capability_cards import (
    CapabilityCards,
    contention_pair_key,
    load_model_capability_cards,
)


@pytest.fixture
def cards():
    return load_model_capability_cards()


def test_active_lineup_and_role_references(cards):
    expected = {
        "frontdoor": "Qwen4-35B-A3B",
        "coder_escalation": "Qwen3.8-Flash-Next",
        "architect_general": "DeepSeek-V4.1-Flash",
        "worker_fast": "LFM2.5-1.2B-Instruct",
        "worker_explore": "Qwen4-35B-A3B",
        "embedder": "embeddinggemma-2-BF16",
    }
    for role, model_id in expected.items():
        assert cards.resolve_role_capability(role).model_id == model_id
    assert cards.resolve_role_capability("worker_vision").model_id == "Qwen3-VL-30B-A3B-Instruct"


@pytest.mark.parametrize("role", ["frontdoor", "worker"])
def test_swap_changes_only_reference(cards, role):
    before = cards.model_dump()
    swapped = cards.simulate_role_swap(role, "Qwen3.6-35B-A3B")
    after = swapped.model_dump()
    before["role_references"][role] = "Qwen3.6-35B-A3B"
    assert after == before
    assert swapped.resolve_role_capability(role) == cards.models["Qwen3.6-35B-A3B"]
    assert cards.resolve_role_capability(role, "Qwen3.6-35B-A3B") == swapped.resolve_role_capability(
        role
    )
    assert cards.resolve_role_capability(role).model_id == "Qwen4-35B-A3B"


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
    assert resolved["optimal_solo_shape"] == cards.models["Qwen4-35B-A3B"].optimal_solo_shape
    swapped = resolve_numa_config_from_cards("frontdoor", "Qwen3.6-35B-A3B")
    assert swapped["optimal_solo_shape"] == "NUMA_FULL"
    assert NUMA_CONFIG == before


def test_role_swap_needs_no_recipe_edit(cards):
    """Swapping the card reference changes capability only; wiring is untouched."""
    for role in NUMA_CONFIG:
        base = resolve_role_numa(role, cards=cards)
        assert base["wiring"] is NUMA_CONFIG[role]
    base = resolve_role_numa("frontdoor", cards=cards)
    swapped = resolve_role_numa(
        "frontdoor", cards=cards.simulate_role_swap("frontdoor", "Qwen3.6-35B-A3B")
    )
    assert swapped["wiring"] == base["wiring"] == NUMA_CONFIG["frontdoor"]
    assert swapped["capability"]["model_id"] == "Qwen3.6-35B-A3B"
    assert base["capability"]["model_id"] == "Qwen4-35B-A3B"


def test_fallback_when_role_has_no_card():
    out = resolve_role_numa("no_such_role")
    assert out == {"wiring": None, "capability": None}
    assert resolve_role_numa("eval_batch_frontdoor")["wiring"] is NUMA_CONFIG["eval_batch_frontdoor"]


# KVU-24: per-role NUMA_CONFIG readers were migrated onto resolve_role_numa().
# Remaining files are documented exclusions: they need the WHOLE map (topology
# fingerprints, port enumeration, cross-role validation) or are hot launch paths
# whose tests monkeypatch the module-level NUMA_CONFIG name.
_NUMA_CONFIG_WHOLE_MAP_ALLOWLIST = {
    "affinity_preflight.py", "autokernel_enrollment.py", "contention_matrix.py",
    "dynamic_stack_evidence_packet.py", "gpu_shadow_lane_preflight.py",
    "gpu_shadow_lane_stage0.py", "launch_affinity.py", "orchestrator_stack.py",
    "placement_feasibility.py", "preflight_gate.py", "realized_fleet.py",
    "stack_manifest.py",
}


def test_no_unmigrated_per_role_numa_config_readers_in_scripts_server():
    import re
    from pathlib import Path

    server = Path(__file__).resolve().parents[2] / "scripts" / "server"
    per_role = re.compile(r"\bNUMA_CONFIG\s*\.get\(\s*(?:role|primary)\b|\bNUMA_CONFIG\[\s*(?:role|primary)\b")
    offenders = []
    for path in server.glob("**/*.py"):
        if path.name == "stack_numa.py" or path.name in _NUMA_CONFIG_WHOLE_MAP_ALLOWLIST:
            continue
        if "NUMA_CONFIG" in re.sub(r"#.*|\"\"\"[\s\S]*?\"\"\"", "", path.read_text()):
            offenders.append(path.name)
    assert not offenders, f"unmigrated NUMA_CONFIG readers: {offenders}"
    for name in ("stack_prewarm.py", "preflight_gate.py"):
        assert not per_role.search((server / name).read_text()), name
