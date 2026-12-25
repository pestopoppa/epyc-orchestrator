"""The paired runner reports four-arm SkillBank evidence and applies replay guards."""

import copy
import json

import pytest

from scripts.autopilot.skill_efficacy_paired_ab import SKILL_BANK_ARMS, main


@pytest.fixture
def preflight():
    arms = {
        label: [
            {
                "item_id": "held-out",
                "correct": label == "optimizer",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            }
        ]
        for label in SKILL_BANK_ARMS
    }
    partitions = {
        name: [{"item_id": f"{name}-{i}", "original": True, "candidate": True} for i in range(8)]
        for name in ("target", "historical", "cluster_adjacent")
    }
    partitions["target"][0]["original"] = False
    return {
        "skill_bank_benchmark": {
            "arms": arms,
            "split_provenance": {"train": ["train-only"], "held_out": ["held-out"]},
        },
        "partitions": partitions,
        "confirmation": copy.deepcopy(partitions),
        "admission_mode": "offline",
        "tau": 0.1,
        "tau_grid": [0.1],
        "null_futility": {"total_items": 8, "checkpoints": [4], "simulations": 100},
        "reopen_protect": {
            "reopen": [
                {
                    "case_id": "miss",
                    "case": -1,
                    "expected": False,
                    "prior_verdict": True,
                    "candidate_verdict": False,
                }
            ],
            "protect": [
                {
                    "case_id": "hit",
                    "case": 1,
                    "expected": True,
                    "prior_verdict": True,
                    "candidate_verdict": True,
                }
            ],
        },
        "experience_scope": {"device": "D", "workload": "W", "model": "M", "software": "S"},
    }


@pytest.mark.parametrize("veto", [None, "reopen_protect", "futility"])
def test_skillbank_cli_validates_replay_before_experience(tmp_path, capsys, preflight, veto):
    if veto == "reopen_protect":
        preflight["reopen_protect"]["protect"][0]["candidate_verdict"] = False
    elif veto == "futility":
        for row in preflight["partitions"]["target"][:4]:
            row.update(original=True, candidate=False)
        preflight["partitions"]["target"][4:8] = [
            {**row, "original": False} for row in preflight["partitions"]["target"][4:8]
        ]
        preflight["partitions"]["target"].append(
            {"item_id": "target-8", "original": False, "candidate": True}
        )
        preflight["null_futility"]["total_items"] = 9
        preflight["confirmation"] = copy.deepcopy(preflight["partitions"])
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps(preflight))
    assert main(["--preflight-json", str(path), "--model", "M", "--quant", "Q"]) == (
        2 if veto else 0
    )
    result = json.loads(capsys.readouterr().out)
    report = result["preflight"]
    assert report["skill_bank_benchmark"]["verdict"] == "GO"
    assert report["skill_bank_benchmark"]["observation_only"]
    assert report["regression_gate"]["futility"]["stop"] is (veto == "futility")
    assert report["reopen_protect"]["passed"] is (veto != "reopen_protect")
    if veto:
        assert result["blocked"]
        assert "experience_record" not in report
    else:
        assert report["experience_record"]["scope"] == preflight["experience_scope"]
        assert report["experience_record"]["requires_local_replay"]
