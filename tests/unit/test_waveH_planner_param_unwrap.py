import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

from controller_io import _unwrap_planner_scalar_params as unwrap  # noqa: E402
from controller_io import validate_single_variable  # noqa: E402


def test_unwraps_top_level_turns():
    a = unwrap({"type": "consult_gate_probe", "turns": {"value": 10, "reasoning": "x"}, "tier": 2})
    assert a["turns"] == 10 and a["tier"] == 2


def test_unwraps_params_and_overrides():
    a = unwrap({"type": "numeric_trial", "params": {"k": {"value": 0.5, "rationale": "r"}},
                "overrides": {"n": {"value": True, "note": "n"}}})
    assert a["params"] == {"k": 0.5} and a["overrides"] == {"n": True}


def test_preserves_structured_dicts():
    flags = {"value": 1, "other": 2}
    a = unwrap({"type": "structural_experiment", "flags": flags, "cfg": {"a": 1},
                "x": {"value": [1, 2]}, "y": {"value": 3, "extra": 1}})
    assert a["flags"] == flags and a["cfg"] == {"a": 1}
    assert a["x"] == {"value": [1, 2]} and a["y"] == {"value": 3, "extra": 1}


def test_validator_accepts_wrapped_turns():
    a = {"type": "consult_gate_probe", "turns": {"value": 10, "reasoning": "x"}}
    err = validate_single_variable(a)
    assert a["turns"] == 10
    assert not err or "turns" not in err
