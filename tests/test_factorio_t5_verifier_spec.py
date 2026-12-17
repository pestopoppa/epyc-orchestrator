from pathlib import Path

import pytest

from src.autopilot_core.tier_specs import (
    DEFAULT_FRONTIER_TIER,
    TIER_SPECS,
    spec_for,
    validate_factorio_t5_export,
)

H = "a" * 64


def _m():
    return {"worlds": [
        {"world_id": "c1", "category": "circuits", "save_sha256": H, "frozen": True},
        {"world_id": "r1", "category": "repair", "save_sha256": H, "frozen": True},
    ]}


def _r(wid, passed=True, **kw):
    d = {"world_id": wid, "no_change_control_passed": False, "known_failure_control_passed": False,
         "unseen_shift_replay": True, "headless_isolated": True, "passed": passed}
    d.update(kw)
    return d


def test_spec_for():
    assert spec_for(5).label.startswith("T5 (FactorioBench")
    assert set(TIER_SPECS) == {0, 1, 2, 3}
    assert spec_for(3).label == "T3 (expert/hard workflow eval)"
    assert DEFAULT_FRONTIER_TIER == 1


def test_missing_as_failure():
    out = validate_factorio_t5_export(_m(), [_r("c1")])
    assert out["total"] == 2 and out["passed"] == 1 and out["pass_rate"] == 0.5
    assert out["missing_worlds"] == ["r1"] and out["frontier_eligible"] is False


def test_full_pass():
    out = validate_factorio_t5_export(_m(), [_r("c1"), _r("r1")])
    assert out["pass_rate"] == 1.0 and out["missing_worlds"] == []


@pytest.mark.parametrize("mut", [
    lambda m: m["worlds"].pop(),
    lambda m: m["worlds"][1].update(category="circuits"),
    lambda m: m["worlds"][0].pop("save_sha256"),
    lambda m: m["worlds"][0].update(save_sha256="zz"),
    lambda m: m["worlds"][0].update(frozen=False),
])
def test_bad_manifest(mut):
    m = _m()
    mut(m)
    with pytest.raises(ValueError):
        validate_factorio_t5_export(m, [])


@pytest.mark.parametrize("kw", [
    {"no_change_control_passed": True},
    {"known_failure_control_passed": True},
    {"headless_isolated": False},
    {"unseen_shift_replay": None},
])
def test_bad_results(kw):
    with pytest.raises(ValueError):
        validate_factorio_t5_export(_m(), [_r("c1", **kw)])


def test_doc():
    p = Path(__file__).parents[1] / "docs/experiments/factorio_t5_verifier_pilot_spec.md"
    t = p.read_text()
    for k in ("circuits", "repair", "44/60", "no-change", "unseen-shift", "missing-as-failure"):
        assert k in t
    assert "replaces T4" not in t and "does not replace T4" in t
