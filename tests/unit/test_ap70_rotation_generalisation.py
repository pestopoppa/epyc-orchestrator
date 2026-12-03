"""AP-70 rotation-boundary generalisation drop observer (observe-only)."""

from __future__ import annotations

import copy
import math

import pytest

from src.autopilot_core.rotation_generalisation_observer import (
    DROP_DEFINITION,
    STATUS_COMPLETE,
    STATUS_INCOMPLETE,
    RotationGeneralisationObserver,
    RotationObserverError,
    RotationPlan,
    summarize_rows,
    t_sf,
)


def _observer(k: int = 4, alpha: float = 0.05) -> RotationGeneralisationObserver:
    return RotationGeneralisationObserver(RotationPlan(study_id="s1", planned_k=k, alpha=alpha))


def _feed(obs: RotationGeneralisationObserver, pairs: list[tuple[float, float]], start: int = 0) -> list[dict]:
    return [
        obs.record_boundary(outgoing_rotation=start + i, incoming_rotation=start + i + 1, q_outgoing=a, q_incoming=b)
        for i, (a, b) in enumerate(pairs)
    ]


# --- plan ------------------------------------------------------------------


@pytest.mark.parametrize("sid", ["", "   ", None])
def test_plan_requires_study_id(sid):
    with pytest.raises(RotationObserverError):
        RotationPlan(study_id=sid, planned_k=3)


@pytest.mark.parametrize("k", [0, 1, -2, True, 2.0])
def test_plan_rejects_bad_k(k):
    with pytest.raises(RotationObserverError):
        RotationPlan(study_id="s", planned_k=k)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_plan_rejects_bad_alpha(alpha):
    with pytest.raises(RotationObserverError):
        RotationPlan(study_id="s", planned_k=3, alpha=alpha)


def test_plan_is_frozen_and_serialises():
    plan = RotationPlan(study_id="s", planned_k=5)
    with pytest.raises(AttributeError):
        plan.planned_k = 9  # type: ignore[misc]
    d = plan.to_dict()
    assert d["planned_k"] == 5
    assert d["drop_definition"] == DROP_DEFINITION
    assert d["affects_selection"] is False


# --- record ----------------------------------------------------------------


def test_record_journals_drop_and_both_indices():
    obs = _observer()
    row = obs.record_boundary(outgoing_rotation=3, incoming_rotation=4, q_outgoing=0.8, q_incoming=0.6, incumbent_id="inc-7")
    assert row["outgoing_rotation"] == 3
    assert row["incoming_rotation"] == 4
    assert row["drop"] == pytest.approx(0.2)
    assert row["incumbent_id"] == "inc-7"
    assert row["study_id"] == "s1"
    assert row["boundary_index"] == 0
    assert row["affects_selection"] is False


def test_record_rejects_non_adjacent_rotation():
    with pytest.raises(RotationObserverError, match="outgoing_rotation \\+ 1"):
        _observer().record_boundary(outgoing_rotation=1, incoming_rotation=3, q_outgoing=1, q_incoming=1)


def test_record_rejects_duplicate_or_out_of_order_boundary():
    obs = _observer()
    _feed(obs, [(1, 1)], start=5)
    with pytest.raises(RotationObserverError, match="strictly increasing"):
        obs.record_boundary(outgoing_rotation=5, incoming_rotation=6, q_outgoing=1, q_incoming=1)
    with pytest.raises(RotationObserverError, match="strictly increasing"):
        obs.record_boundary(outgoing_rotation=2, incoming_rotation=3, q_outgoing=1, q_incoming=1)
    assert len(obs.observations) == 1


@pytest.mark.parametrize("rot", [-1, True, 1.0, "1", None])
def test_record_rejects_bad_rotation_index(rot):
    with pytest.raises(RotationObserverError):
        _observer().record_boundary(outgoing_rotation=rot, incoming_rotation=2, q_outgoing=1, q_incoming=1)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, None, "0.5", True])
def test_record_rejects_nonfinite_or_nonnumeric_scores(bad):
    obs = _observer()
    with pytest.raises(RotationObserverError):
        obs.record_boundary(outgoing_rotation=0, incoming_rotation=1, q_outgoing=bad, q_incoming=0.5)
    with pytest.raises(RotationObserverError):
        obs.record_boundary(outgoing_rotation=0, incoming_rotation=1, q_outgoing=0.5, q_incoming=bad)
    assert obs.observations == ()


def test_k_is_fixed_no_reading_past_k():
    obs = _observer(k=2)
    _feed(obs, [(1, 0.5), (1, 0.4)])
    assert obs.is_complete
    with pytest.raises(RotationObserverError, match="already reached"):
        obs.record_boundary(outgoing_rotation=10, incoming_rotation=11, q_outgoing=0, q_incoming=1)


def test_observations_view_is_immutable_tuple():
    obs = _observer()
    _feed(obs, [(1, 0)])
    view = obs.observations
    assert isinstance(view, tuple)
    with pytest.raises(AttributeError):
        view[0].q_outgoing = 9  # type: ignore[misc]


# --- summary ---------------------------------------------------------------


def test_summary_incomplete_reports_no_statistics():
    obs = _observer(k=4)
    _feed(obs, [(1, 0), (1, 0)])
    s = obs.summary()
    assert s["status"] == STATUS_INCOMPLETE
    assert s["boundaries_observed"] == 2
    assert s["boundaries_missing"] == 2
    assert s["mean_drop"] is None and s["se"] is None and s["p_value_one_sided"] is None
    assert s["significant_drop"] is False
    assert s["affects_selection"] is False


def test_summary_mean_and_se_match_hand_computation():
    obs = _observer(k=4)
    _feed(obs, [(0.9, 0.7), (0.8, 0.7), (0.85, 0.6), (0.7, 0.65)])
    drops = [0.2, 0.1, 0.25, 0.05]
    mean = sum(drops) / 4
    sd = math.sqrt(sum((d - mean) ** 2 for d in drops) / 3)
    s = obs.summary()
    assert s["status"] == STATUS_COMPLETE
    assert s["mean_drop"] == pytest.approx(mean)
    assert s["se"] == pytest.approx(sd / 2)
    assert s["t_stat"] == pytest.approx(mean / (sd / 2))


def test_significant_drop_flagged():
    obs = _observer(k=6)
    _feed(obs, [(0.8, 0.6), (0.82, 0.61), (0.79, 0.58), (0.81, 0.62), (0.8, 0.59), (0.83, 0.6)])
    s = obs.summary()
    assert s["significant_drop"] is True
    assert s["p_value_one_sided"] < 0.001


def test_noise_not_flagged():
    obs = _observer(k=6)
    _feed(obs, [(0.7, 0.72), (0.71, 0.69), (0.7, 0.7), (0.68, 0.7), (0.72, 0.7), (0.7, 0.71)])
    s = obs.summary()
    assert s["significant_drop"] is False
    assert s["p_value_one_sided"] > 0.05


def test_generalisation_gain_is_not_a_drop():
    obs = _observer(k=4)
    _feed(obs, [(0.5, 0.7), (0.5, 0.75), (0.5, 0.72), (0.5, 0.71)])
    s = obs.summary()
    assert s["mean_drop"] < 0
    assert s["significant_drop"] is False
    assert s["p_value_one_sided"] > 0.95


def test_alpha_controls_flag():
    pairs = [(0.8, 0.7), (0.8, 0.78), (0.8, 0.75), (0.8, 0.81)]
    strict, loose = _observer(k=4, alpha=0.001), _observer(k=4, alpha=0.5)
    _feed(strict, pairs)
    _feed(loose, pairs)
    assert strict.summary()["significant_drop"] is False
    assert loose.summary()["significant_drop"] is True


@pytest.mark.parametrize(
    ("drop", "expected_flag", "expected_p"),
    [(0.1, True, 0.0), (-0.1, False, 1.0), (0.0, False, 0.5)],
)
def test_zero_variance_edge_cases(drop, expected_flag, expected_p):
    obs = _observer(k=3)
    _feed(obs, [(0.5 + drop, 0.5)] * 3)
    s = obs.summary()
    assert s["se"] == pytest.approx(0.0, abs=1e-12)
    assert s["significant_drop"] is expected_flag
    assert s["p_value_one_sided"] == pytest.approx(expected_p, abs=1e-9)


def test_summary_is_pure_and_repeatable():
    obs = _observer(k=3)
    _feed(obs, [(1, 0.5), (1, 0.6), (1, 0.7)])
    before = copy.deepcopy(obs.observations)
    assert obs.summary() == obs.summary()
    assert obs.observations == before


# --- observe-only contract -------------------------------------------------


def test_observe_only_never_mutates_external_state():
    selection_state = {"incumbent": "inc-1", "archive": [1, 2], "baseline": 0.7}
    snapshot = copy.deepcopy(selection_state)
    obs = _observer(k=3)
    for i in range(3):
        obs.record_boundary(
            outgoing_rotation=i, incoming_rotation=i + 1, q_outgoing=0.9, q_incoming=0.1,
            incumbent_id=selection_state["incumbent"],
        )
    s = obs.summary()
    assert s["significant_drop"] is True
    assert selection_state == snapshot
    assert s["affects_selection"] is False


# --- replay ----------------------------------------------------------------


def test_summarize_rows_roundtrip_and_filters_other_studies():
    plan = RotationPlan(study_id="s1", planned_k=3)
    obs = RotationGeneralisationObserver(plan)
    rows = _feed(obs, [(0.9, 0.7), (0.8, 0.75), (0.85, 0.6)])
    noise = {"study_id": "other", "outgoing_rotation": 0, "incoming_rotation": 1, "q_outgoing": 0, "q_incoming": 9}
    replay = summarize_rows(plan, [noise, *reversed(rows)])
    assert replay == obs.summary()


def test_summarize_rows_caps_at_k():
    plan = RotationPlan(study_id="s1", planned_k=2)
    rows = [
        {"study_id": "s1", "outgoing_rotation": i, "incoming_rotation": i + 1, "q_outgoing": 1.0, "q_incoming": 0.5 + i / 10}
        for i in range(5)
    ]
    s = summarize_rows(plan, rows)
    assert s["boundaries_observed"] == 2
    assert s["mean_drop"] == pytest.approx(0.45)


def test_summarize_rows_incomplete():
    plan = RotationPlan(study_id="s1", planned_k=5)
    s = summarize_rows(plan, [{"study_id": "s1", "outgoing_rotation": 0, "incoming_rotation": 1, "q_outgoing": 1, "q_incoming": 0}])
    assert s["status"] == STATUS_INCOMPLETE


def test_summarize_rows_rejects_corrupt_row():
    plan = RotationPlan(study_id="s1", planned_k=2)
    with pytest.raises(RotationObserverError):
        summarize_rows(plan, [{"study_id": "s1", "outgoing_rotation": 0, "incoming_rotation": 1, "q_outgoing": None, "q_incoming": 0}])


# --- t distribution --------------------------------------------------------


@pytest.mark.parametrize(
    ("t", "df", "expected"),
    [
        (0.0, 5, 0.5),
        (2.015048, 5, 0.05),  # one-sided t_{0.95,5}
        (1.833113, 9, 0.05),  # one-sided t_{0.95,9}
        (2.763769, 28, 0.005),
        (1.0, 1, 0.25),  # Cauchy: 0.5 - atan(1)/pi
        (-2.015048, 5, 0.95),
    ],
)
def test_t_sf_reference_values(t, df, expected):
    assert t_sf(t, df) == pytest.approx(expected, abs=1e-5)


def test_t_sf_infinities_and_bad_df():
    assert t_sf(math.inf, 3) == 0.0
    assert t_sf(-math.inf, 3) == 1.0
    with pytest.raises(RotationObserverError):
        t_sf(1.0, 0)
