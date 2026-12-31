"""Regression tests for rotation after a critic rejects a numeric draft fallback."""

import importlib

import pytest

autopilot = importlib.import_module("autopilot")

SURFACES = ("memrl_retrieval", "repl_budget", "routing")
W8_PRESSURE = "W8 replay pressure: no accumulating candidate exists."


def _numeric_action(surface, params):
    return {"type": "numeric_trial", "surface": surface, "params": params}


@pytest.fixture
def static_fallback(monkeypatch):
    monkeypatch.setattr(autopilot, "_dispatchable_numeric_surfaces", lambda: SURFACES)
    return _numeric_action(
        autopilot.SAFE_FALLBACK_NUMERIC_SURFACE, dict(autopilot.SAFE_FALLBACK_NUMERIC_PARAMS)
    )


def test_static_fallback_rotates_across_surfaces(static_fallback):
    for trial_counter, surface in enumerate((*SURFACES, SURFACES[0])):
        rationale = {"critic_reject_numeric_fallback": True, "falsifier": "original"}
        action, updated, skip, repaired = autopilot._repair_critic_reject_fallback_for_w8(
            static_fallback,
            [],
            rationale,
            trial_counter=trial_counter,
            w8_replay_pressure_text=W8_PRESSURE,
        )

        assert action == _numeric_action(surface, {})
        assert updated["critic_reject_numeric_fallback_rotated"] is True
        assert updated["critic_reject_numeric_fallback_original"] == static_fallback
        assert updated["critic_reject_numeric_fallback_original"] is not static_fallback
        assert updated["falsifier"] == "original"
        assert skip is None
        assert repaired is True


@pytest.mark.parametrize(
    ("params", "rationale"),
    [
        ({"memrl_retrieval.semantic_k": 15}, {}),
        ({"memrl_retrieval.semantic_k": 20}, {"critic_reject_numeric_fallback": True}),
    ],
)
def test_explicit_numeric_trial_is_untouched(params, rationale):
    explicit = _numeric_action(autopilot.SAFE_FALLBACK_NUMERIC_SURFACE, params)
    action, updated, skip, repaired = autopilot._repair_critic_reject_fallback_for_w8(
        explicit, [], rationale, trial_counter=1, w8_replay_pressure_text=W8_PRESSURE
    )

    assert action is explicit
    assert "critic_reject_numeric_fallback_rotated" not in updated
    assert skip is None
    assert repaired is True


@pytest.mark.parametrize("blocked_surfaces", [SURFACES[:1], SURFACES])
def test_static_fallback_respects_surface_blacklist(static_fallback, blocked_surfaces):
    blacklist = [
        {
            "pattern": _numeric_action(surface, {}),
            "scope": "surface",
            "reason": f"blocked {surface}",
        }
        for surface in blocked_surfaces
    ]
    rationale = {"critic_reject_numeric_fallback": True}
    action, updated, skip, repaired = autopilot._repair_critic_reject_fallback_for_w8(
        static_fallback, blacklist, rationale, trial_counter=0, w8_replay_pressure_text=W8_PRESSURE
    )

    if blocked_surfaces == SURFACES:
        assert action is static_fallback
        assert updated is rationale
        assert isinstance(skip, autopilot.SkipOutcome)
        assert skip.status == "skipped"
        assert f"blocked {SURFACES[-1]}" in skip.reason
        assert repaired is False
    else:
        assert action == _numeric_action(SURFACES[1], {})
        assert skip is None
        assert repaired is True
