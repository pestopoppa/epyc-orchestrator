import json
from dataclasses import FrozenInstanceError, replace

import pytest

from scripts.routing.eval_routing_ope import main
from src.routing.propensity_ope import (
    BoundaryPropensitySampler,
    BranchCaptureRecord,
    OffPolicyEvaluator,
    RolloutStepCost,
    replay_gap_metrics,
)


def test_support_audit_includes_unrewarded_steps(tmp_path, capsys):
    sampler = BoundaryPropensitySampler(0.5)
    early = sampler.decide(0.7, episode_id="a")
    late = replace(
        sampler.decide(0.9, reward=1, episode_id="a"),
        target_action="inspect",
        target_action_propensity=1,
    )
    other = replace(late, episode_id="b")
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(record.to_json() for record in (early, late, other)))
    assert main([str(log), "--taus", "0.5", "0.8", "--n-boot", "0"]) == 0
    supported, refused = json.loads(capsys.readouterr().out)["results"]
    assert supported["evaluable"]
    assert supported["support"]["binary_route_overlap"] == 1
    assert supported["support"]["target_action_trajectory_coverage"] == 0.5
    assert refused["reason"] == "deterministic_out_of_band_disagreement"
    assert not refused["evaluable"]
    assert {"ips", "snips", "dr"}.isdisjoint(refused)

    other = replace(other, target_action_propensity=0)
    assert OffPolicyEvaluator([other]).evaluate(0.5)["reason"] == "unsupported_target_action"


def test_bootstrap_resamples_entire_noncontiguous_episodes():
    sampler = BoundaryPropensitySampler(0.5)
    records = [
        sampler.decide(0.9, reward=reward, episode_id=episode)
        for episode, reward in (("a", 0), ("b", 0.25), ("a", 1), ("b", 0.75))
    ]
    result = OffPolicyEvaluator(records, n_boot=50).evaluate(0.5)
    for estimator in ("ips", "snips", "dr"):
        assert result[f"{estimator}_ci95"] == [0.5, 0.5]


def _rollout(arm, commands, resolved):
    # Synthetic rows following Ashritha Gonuguntla's CC BY 4.0 dataset:
    # https://huggingface.co/datasets/ashritha0907/replay-gap-trajectories/tree/3f3e9f54
    messages = [{"role": "system", "content": "Fixture"}, {"role": "user", "content": "Inspect"}]
    for i, command in enumerate(commands):
        call_id = f"call_{i}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "extra": {
                        "actions": [{"command": command, "tool_call_id": call_id}],
                    },
                },
                {
                    "role": "tool",
                    "content": "",
                    "tool_call_id": call_id,
                    "extra": {"returncode": 0},
                },
            ]
        )
    is_branch = arm == "branch"
    return {
        "run": "pilot30",
        "direction": "up",
        "instance_id": "synthetic",
        "arm": arm,
        "arm_id": "large_k2" if is_branch else "base",
        "model_alias": "large" if is_branch else None,
        "fork_step": 2 if is_branch else None,
        "messages": messages,
        "exit_status": "Submitted",
        "patch": "",
        "resolved": resolved,
        "n_steps": len(commands),
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "wall_time_s": 1.0,
        "replay_mismatches": 0 if is_branch else None,
        "replay_fidelity": [
            {
                "action_index": 0,
                "command": commands[0],
                "recorded_returncode": 0,
                "replayed_returncode": 0,
                "match": True,
            }
        ]
        if is_branch
        else None,
    }


@pytest.mark.parametrize(
    ("suffix", "distance", "divergence", "valid_fraction"),
    [
        (["pwd", "ls"], 0, None, 1),
        (["pwd", "whoami", "ls"], 1, 1, 0.5),
        (["pwd"], 1, 1, 0.5),
        ([], 2, 0, 0),
    ],
)
def test_pinned_replay_gap_schema(suffix, distance, divergence, valid_fraction):
    base = _rollout("base", ["echo ready", "pwd", "ls"], False)
    branch = _rollout("branch", ["echo ready", *suffix], True)
    metrics = replay_gap_metrics(base, branch, stitched_resolved=False)
    assert metrics["edit_distance"] == distance
    assert metrics["normalized_edit_distance"] == distance / max(2, len(suffix))
    assert metrics["first_divergent_action"] == divergence
    assert metrics["stitch_valid_fraction"] == valid_fraction
    assert metrics["replay_prefix_match_fraction"] == 1
    assert metrics["stitch_outcome_agreement"] is False
    assert (
        replay_gap_metrics(base, {**branch, "resolved": None})["stitch_outcome_agreement"] is None
    )


def test_branch_capture_round_trip_and_validation():
    costs = [RolloutStepCost(2, 100, 10, 0.25)]
    record = BranchCaptureRecord(
        "episode",
        "swap",
        2,
        "container-digest",
        "tools-digest",
        "prefix-hash",
        "endpoint",
        "model",
        "config-digest",
        costs,
    )
    costs.clear()
    assert len(record.rollout_costs) == 1
    assert BranchCaptureRecord.from_json(record.to_json()) == record
    with pytest.raises(FrozenInstanceError):
        record.branch_id = "control"
    with pytest.raises(ValueError, match="schema version"):
        replace(record, schema_version=2)
    with pytest.raises(ValueError, match="increasing steps"):
        replace(record, rollout_costs=record.rollout_costs * 2)
    with pytest.raises(ValueError, match="finite"):
        RolloutStepCost(2, 100, 10, float("nan"))
