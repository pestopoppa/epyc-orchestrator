"""W3e — retire the -cost (neg_cost) tier-cost axis from Pareto dominance.

`task_rate_3d_v8_no_cost` builds (quality, rate, reliability). Historical 4D policies
(`legacy_4d_v1`, `task_rate_4d_v1..v7`) keep replaying under their own 4D builders.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.autopilot import safety_gate  # noqa: E402
from scripts.autopilot.pareto_archive import ParetoArchive, ParetoEntry  # noqa: E402
from src.autopilot_core import tier_specs  # noqa: E402
from src.autopilot_core.journal_reconstruction import (  # noqa: E402
    objectives_from_journal_row,
    reconstruct_archive_from_journal_rows,
)
from src.autopilot_core.pareto_math import dominates  # noqa: E402
from src.autopilot_core.tier_specs import (  # noqa: E402
    DEFAULT_REFERENCE_POINT,
    LEGACY_OBJECTIVE_POLICY,
    OBJECTIVE_AXES_3D,
    OBJECTIVE_AXES_4D,
    OBJECTIVE_AXIS_NEG_COST,
    OBJECTIVE_AXIS_RELIABILITY,
    RATE_3D_OBJECTIVE_POLICY,
    RATE_4D_OBJECTIVE_POLICY,
    RATE_AXIS_UNIT_QUESTIONS_PER_HOUR,
    TASK_RATE_REFERENCE_POINT,
    ObjectiveShapeError,
    UnmeasuredObjectiveError,
    objective_axes,
    objective_value,
    objectives_from_policy,
    rate_3d_objectives_from,
    rate_3d_objectives_from_row,
    rate_axis_unit,
    reference_point_for_policy,
    spec_for_policy,
)

FIXTURE = ROOT / "tests" / "fixtures" / "w3e_dominance_replay.json"
_ABSENT = object()


def _result(*, quality=1.5, n=50, wall_s=900.0, cost=0.25, reliability=0.9):
    kwargs = dict(
        tier=1,
        speed=50.0,
        n_questions=n,
        eval_wall_s=wall_s,
        question_results=[{"qid": f"q{i}"} for i in range(n)],
        details={"total": n, "eval_wall_s": wall_s},
    )
    for name, value in (("quality", quality), ("cost", cost), ("reliability", reliability)):
        if value is not _ABSENT:
            kwargs[name] = value
    return types.SimpleNamespace(**kwargs)


def _row(
    trial_id=1,
    *,
    quality=1.5,
    n=50,
    wall_s=900.0,
    cost=0.25,
    reliability=0.9,
    policy=RATE_3D_OBJECTIVE_POLICY,
):
    row = {
        "trial_id": trial_id,
        "tier": 1,
        "speed": 50.0,
        "n_questions": n,
        "eval_wall_s": wall_s,
        "timestamp": f"2026-12-25T00:{trial_id:02d}:00+00:00",
        "eval_details": {
            "objective_policy_live": policy,
            "question_results": [{"qid": f"q{i}"} for i in range(n)],
            "details": {"total": n, "eval_wall_s": wall_s},
        },
    }
    for name, value in (("quality", quality), ("cost", cost), ("reliability", reliability)):
        if value is not _ABSENT:
            row[name] = value
    return row


# ── policy constants ──────────────────────────────────────────────────────────


def test_policy_contract() -> None:
    assert RATE_3D_OBJECTIVE_POLICY == "task_rate_3d_v8_no_cost"
    assert OBJECTIVE_AXES_3D == ("quality", "rate", "reliability")
    assert TASK_RATE_REFERENCE_POINT == (0.0, 0.0, 0.0)
    assert rate_axis_unit(RATE_3D_OBJECTIVE_POLICY) == RATE_AXIS_UNIT_QUESTIONS_PER_HOUR
    spec = spec_for_policy(1, RATE_3D_OBJECTIVE_POLICY)
    assert spec.axes == OBJECTIVE_AXES_3D
    assert spec.reference_point == TASK_RATE_REFERENCE_POINT
    assert reference_point_for_policy(RATE_3D_OBJECTIVE_POLICY) == TASK_RATE_REFERENCE_POINT
    for policy in (None, LEGACY_OBJECTIVE_POLICY, RATE_4D_OBJECTIVE_POLICY, "task_rate_4d_v1"):
        assert spec_for_policy(1, policy) is tier_specs.spec_for(1)
        assert objective_axes(1, policy) == OBJECTIVE_AXES_4D
        assert reference_point_for_policy(policy) == DEFAULT_REFERENCE_POINT
    # The registered (default live) spec is still 4D until the operator ratifies the flip.
    assert objective_axes(1) == OBJECTIVE_AXES_4D


# ── 3D dominance: cost no longer widens the frontier ─────────────────────────


def test_cost_difference_does_not_create_dominance_or_widen_frontier() -> None:
    cheap = rate_3d_objectives_from(_result(cost=0.1))
    dear = rate_3d_objectives_from(_result(cost=0.9))
    assert cheap == dear and len(cheap) == 3
    assert not dominates(cheap, dear) and not dominates(dear, cheap)

    # Under 4D the cost difference made the cheap trial strictly dominate.
    assert dominates(
        tier_specs.rate_objectives_from(_result(cost=0.1)),
        tier_specs.rate_objectives_from(_result(cost=0.9)),
    )

    # A trial better ONLY on cost is dominated in 3D by a trial better on quality.
    better_q = rate_3d_objectives_from(_result(quality=2.0, cost=0.9))
    cheap_only = rate_3d_objectives_from(_result(quality=1.5, cost=0.0))
    assert dominates(better_q, cheap_only)

    payload = reconstruct_archive_from_journal_rows(
        [_row(1, quality=2.0, cost=0.9), _row(2, quality=1.5, cost=0.0)],
        None,
        objective_policy=RATE_3D_OBJECTIVE_POLICY,
    )
    assert payload is not None and payload["objective_policy"] == RATE_3D_OBJECTIVE_POLICY
    assert [e["trial_id"] for e in payload["frontiers_by_tier"]["1"]] == [1]
    assert all(len(e["objectives"]) == 3 for e in payload["all_entries"])


# ── RTG-23 on the 3D vector ──────────────────────────────────────────────────


@pytest.mark.parametrize("cost", [_ABSENT, None, "", float("nan")])
def test_missing_cost_does_not_block_archiving(cost) -> None:
    vector = rate_3d_objectives_from(_result(cost=cost))
    assert vector == (1.5, 200.0, 0.9)
    assert objectives_from_policy(_result(cost=cost), RATE_3D_OBJECTIVE_POLICY) == vector
    assert rate_3d_objectives_from_row(_row(cost=cost)) == vector
    # 4D still refuses the same trial (lossless legacy contract).
    with pytest.raises(UnmeasuredObjectiveError):
        tier_specs.rate_objectives_from(_result(cost=cost))


@pytest.mark.parametrize("axis", ["quality", "reliability"])
def test_missing_declared_axis_raises(axis) -> None:
    with pytest.raises(UnmeasuredObjectiveError, match=axis):
        rate_3d_objectives_from(_result(**{axis: _ABSENT}))
    assert rate_3d_objectives_from_row(_row(**{axis: None})) is None


def test_missing_rate_raises() -> None:
    with pytest.raises(UnmeasuredObjectiveError, match="task_rate"):
        rate_3d_objectives_from(_result(wall_s=0.0))
    assert rate_3d_objectives_from_row(_row(wall_s=0.0)) is None


def test_measured_zero_quality_is_kept() -> None:
    assert rate_3d_objectives_from(_result(quality=0.0))[0] == 0.0


# ── policy-aware replay ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (LEGACY_OBJECTIVE_POLICY, [1.5, 50.0, -0.25, 0.9]),
        (RATE_4D_OBJECTIVE_POLICY, [1.5, 200.0, -0.25, 0.9]),
        (RATE_3D_OBJECTIVE_POLICY, [1.5, 200.0, 0.9]),
    ],
)
def test_explicit_policy_replay(policy, expected) -> None:
    assert objectives_from_journal_row(_row(), objective_policy=policy) == expected


@pytest.mark.parametrize(
    ("stamp", "expected"),
    [
        (LEGACY_OBJECTIVE_POLICY, (1.5, 50.0, -0.25, 0.9)),
        ("", (1.5, 50.0, -0.25, 0.9)),
        ("task_rate_4d_v1", (1.5, 200.0, -0.25, 0.9)),
        (RATE_4D_OBJECTIVE_POLICY, (1.5, 200.0, -0.25, 0.9)),
        (RATE_3D_OBJECTIVE_POLICY, (1.5, 200.0, 0.9)),
    ],
)
def test_row_stamped_policy_replay(stamp, expected) -> None:
    assert tier_specs._policy_aware_objectives_from_row(_row(policy=stamp)) == expected


@pytest.mark.parametrize("policy", ["legacy_4d_v1", "task_rate_4d_v1"])
def test_4d_fixture_archives_replay_under_4d_axes(policy) -> None:
    payload = json.loads(FIXTURE.read_text())["archives"][policy]
    archive = ParetoArchive.from_archive_payload(payload)
    assert archive.objective_policy is None
    assert "best_neg_cost" in archive.summary(1)
    stamped = ParetoArchive.from_archive_payload({**payload, "objective_policy": policy})
    assert stamped.objective_policy == policy
    assert stamped.summary(1) == archive.summary(1)
    assert stamped.summary_text(1) == archive.summary_text(1)


def test_4d_reconstruction_matches_pre_w3e_shape() -> None:
    rows = [
        _row(1, policy=RATE_4D_OBJECTIVE_POLICY),
        _row(2, cost=0.1, policy=RATE_4D_OBJECTIVE_POLICY),
    ]
    payload = reconstruct_archive_from_journal_rows(
        rows, None, objective_policy=RATE_4D_OBJECTIVE_POLICY
    )
    assert payload is not None
    assert [e["trial_id"] for e in payload["frontiers_by_tier"]["1"]] == [2]
    assert all(len(e["objectives"]) == 4 for e in payload["all_entries"])


# ── archive + safety gate on 3D tuples ───────────────────────────────────────


def _archive_3d() -> ParetoArchive:
    return ParetoArchive.from_archive_payload(
        {
            "objective_policy": RATE_3D_OBJECTIVE_POLICY,
            "all_entries": [
                ParetoEntry(
                    trial_id=1, objectives=(2.0, 80.0, 0.9), eval_tier=1, species="a"
                ).to_dict(),
                ParetoEntry(
                    trial_id=2, objectives=(2.5, 60.0, 0.7), eval_tier=1, species="b"
                ).to_dict(),
                ParetoEntry(
                    trial_id=3, objectives=(1.0, 50.0, 0.5), eval_tier=1, species="c"
                ).to_dict(),
            ],
        }
    )


def test_archive_summary_and_hypervolume_3d() -> None:
    archive = _archive_3d()
    assert sorted(e.trial_id for e in archive.frontier(1)) == [1, 2]
    summary = archive.summary(1)
    assert "best_neg_cost" not in summary
    assert summary["best_quality"] == 2.5 and summary["best_speed"] == 80.0
    # HV of {(2,80,.9),(2.5,60,.7)} vs (0,0,0) = 2*80*.9 + 2.5*60*.7 - 2*60*.7 = 165
    assert archive.hypervolume(tier=1) == pytest.approx(165.0)
    text = archive.summary_text(1)
    assert "c=" not in text and "r=0.90" in text


def test_archive_update_accepts_3d_and_rejects_4d() -> None:
    archive = _archive_3d()
    archive._read_only = False
    archive.update(ParetoEntry(trial_id=4, objectives=(3.0, 90.0, 0.95), eval_tier=1, species="d"))
    assert [e.trial_id for e in archive.frontier(1)] == [4]
    with pytest.raises(ValueError, match="dimensionality"):
        archive.update(ParetoEntry(trial_id=5, objectives=(3.0, 90.0, -0.1, 0.95), eval_tier=1))


def test_archive_load_from_state_reads_live_policy() -> None:
    archive = ParetoArchive.from_archive_payload({}, read_only=False)
    archive.load(
        {
            "pareto_objective_policy": RATE_3D_OBJECTIVE_POLICY,
            "pareto_archive": {
                "all_entries": [
                    ParetoEntry(trial_id=1, objectives=(2.0, 80.0, 0.9), eval_tier=1).to_dict()
                ]
            },
        }
    )
    assert archive.objective_policy == RATE_3D_OBJECTIVE_POLICY
    assert [e.trial_id for e in archive.frontier(1)] == [1]


def test_safety_gate_3d_reads() -> None:
    archive = _archive_3d()
    best_q, ids = safety_gate._frontier_context(archive, tier=1)
    assert best_q == 2.5 and ids == frozenset({1, 2})
    fields = safety_gate.promotion_fields_from_objectives(
        (2.5, 60.0, 0.7), 1, RATE_3D_OBJECTIVE_POLICY
    )
    assert fields == {
        "quality": 2.5,
        safety_gate.PROMOTION_FIELD_TASK_RATE_QPH: 60.0,
        "reliability": 0.7,
    }
    assert "cost" not in fields
    # A 4D tuple under the 3D policy (and vice versa) is refused, never misread.
    assert (
        safety_gate.promotion_fields_from_objectives(
            (2.5, 60.0, -0.1, 0.7), 1, RATE_3D_OBJECTIVE_POLICY
        )
        is None
    )
    assert (
        safety_gate.promotion_fields_from_objectives((2.5, 60.0, 0.7), 1, RATE_4D_OBJECTIVE_POLICY)
        is None
    )
    with pytest.raises(ObjectiveShapeError):
        objective_value((2.5, 60.0, 0.7), OBJECTIVE_AXIS_RELIABILITY, 1)
    assert (
        objective_value((2.5, 60.0, 0.7), OBJECTIVE_AXIS_RELIABILITY, 1, RATE_3D_OBJECTIVE_POLICY)
        == 0.7
    )
    with pytest.raises(KeyError):
        objective_value((2.5, 60.0, 0.7), OBJECTIVE_AXIS_NEG_COST, 1, RATE_3D_OBJECTIVE_POLICY)


@pytest.mark.parametrize(
    "policy",
    [
        "task_rate_4d_v1",
        "task_rate_4d_v2_resource_lanes",
        "task_rate_4d_v3_mixed_role_split",
        "task_rate_4d_v4_long_context_guard",
        "task_rate_4d_v5_long_context_capacity_enforced",
        "task_rate_4d_v6_baseline_hardening",
        "task_rate_4d_v7_physical_cohort_exclusion",
    ],
)
def test_every_historical_rate_policy_preserves_cost_and_units(policy):
    expected = (1.5, 200.0, -0.25, 0.9)
    assert tier_specs.spec_for(1).objectives_from_row(_row(policy=policy)) == expected
    assert objectives_from_policy(_result(), policy) == expected
    payload = reconstruct_archive_from_journal_rows([_row()], None, objective_policy=policy)
    assert payload["all_entries"][0]["objectives"] == list(expected)
    fields = safety_gate.promotion_fields_from_objectives(expected, 1, policy)
    assert fields["cost"] == 0.25
    assert fields[safety_gate.PROMOTION_FIELD_TASK_RATE_QPH] == 200.0


def test_live_no_cost_representative_and_anchor(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "autopilot"))
    import autopilot

    state = {
        "pareto_objective_policy": RATE_3D_OBJECTIVE_POLICY,
        "eval_execution_instrument_id": autopilot.EVAL_EXECUTION_INSTRUMENT_ID,
        "rotation_anchors": {"0": {"hv": 180.0}},
    }
    autopilot._assert_eval_execution_instrument_state(state)
    result = _result(cost=_ABSENT)
    assert tier_specs.objectives_measurable(result, objective_policy=RATE_3D_OBJECTIVE_POLICY)
    archive = ParetoArchive.from_archive_payload(
        {"objective_policy": RATE_3D_OBJECTIVE_POLICY}, read_only=False
    )
    status, vector = autopilot._admit_representative(
        archive,
        fingerprint="fp",
        eval_result=result,
        trial_counter=1,
        effective_action={},
        species_name="a",
        timestamp=_row()["timestamp"],
        memory_count=0,
    )
    assert status == "frontier"
    assert vector == (1.5, 200.0, 0.9)
    with pytest.raises(ValueError, match="dimensionality"):
        archive.upsert_representative("fp", 1, (1.5, 200.0, -0.1, 0.9), trial_id=2)
    assert archive.reproduction_count(1, "fp") == 1
    autopilot._record_rotation_anchor(
        state, rot=1, trial_id=1, eval_result=result, eval_details_dict={}
    )
    assert state["rotation_anchors"]["1"]["hv"] == 270.0
    assert state["rotation_anchors"]["1"]["prev_rotation"] is None


def test_snapshot_tail_replays_with_the_same_3d_volume_as_full_history():
    from src.autopilot_core.journal_snapshot_replay import _fold_tail_archive_into_snapshot

    def replay(rows):
        return reconstruct_archive_from_journal_rows(
            rows, None, objective_policy=RATE_3D_OBJECTIVE_POLICY
        )

    rows = [_row(1, cost=_ABSENT), _row(2, quality=2.0)]
    merged = _fold_tail_archive_into_snapshot(replay(rows[:1]), replay(rows[1:]))
    full = replay(rows)
    assert merged["frontiers_by_tier"] == full["frontiers_by_tier"]
    assert merged["hv_history_by_tier"] == full["hv_history_by_tier"]
