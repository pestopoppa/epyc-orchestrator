from copy import deepcopy

import pytest

from src.autopilot_core.selective_replay import (
    merge_selective_replay_results,
    plan_selective_replay,
)


@pytest.fixture
def journal():
    return [
        {
            "qid": str(i),
            "route": "frontdoor",
            "correct": True,
            "tools_used": 2,
            "details": {
                "role_history": ["frontdoor", "worker_general", "frontdoor"],
                "descendant_roles": ["worker_general"],
                "tool_roles": ["frontdoor", "worker_general"],
                "fork_state_hash": "shared-workspace",
                "message_prefix_hash": "shared-messages",
                "tool_observations": [
                    {"tool": "repl", "result": "counter = 1"},
                    {"tool": "repl", "result": "counter = 2"},
                ],
            },
        }
        for i in range(22)
    ]


def _plan(rows):
    return plan_selective_replay(
        rows,
        rows,
        {"architect_general"},
        baseline_fingerprint={"test": True},
        candidate_fingerprint={"test": True},
        comparable=True,
        canary_n=2,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("descendant_roles", ["architect_general"]),
        ("delegated_roles", ["architect_general"]),
        ("role_history", ["frontdoor", "architect_general"]),
        ("tool_roles", ["architect_general"]),
        ("fork_state_hash", ""),
        ("message_prefix_hash", None),
        ("tool_observations", []),
    ],
)
def test_plan_replays_targeted_or_unverifiable_trajectories(journal, field, value):
    for row in journal[:12]:
        row["details"][field] = value
    assert _plan(journal[:-1])["eligible"] is False
    result = _plan(journal[11:])
    assert result["affected_qids"] == ["11"]
    assert "11" in result["replay_qids"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("descendant_roles", ["worker_general", "worker_math"]),
        ("role_history", ["frontdoor", "frontdoor", "worker_general"]),
        ("tool_roles", ["worker_general"]),
        ("fork_state_hash", "different-workspace"),
        ("message_prefix_hash", "different-messages"),
        (
            "tool_observations",
            [
                {"tool": "repl", "result": "counter = 1"},
                {"tool": "repl", "result": "counter = 3"},
            ],
        ),
    ],
)
def test_post_fork_divergence_reruns_every_reused_question(journal, field, value):
    plan = _plan(journal)
    replayed = deepcopy([row for row in journal if row["qid"] in plan["replay_qids"]])
    diverged = replayed[0]
    diverged["details"][field] = value

    result = merge_selective_replay_results(
        replayed, journal, plan["reused_qids"], plan["canary_qids"]
    )
    assert result == {
        "canary_ok": False,
        "diverged_qids": [diverged["qid"]],
        "merged": [],
        "rerun_qids": plan["reused_qids"],
    }
    assert set(plan["replay_qids"] + result["rerun_qids"]) == {row["qid"] for row in journal}


def test_candidate_loses_trajectory_evidence(journal):
    plan = _plan(journal)
    replayed = deepcopy([row for row in journal if row["qid"] in plan["replay_qids"]])
    diverged = replayed[0]
    del diverged["details"]["message_prefix_hash"]

    result = merge_selective_replay_results(
        replayed, journal, plan["reused_qids"], plan["canary_qids"]
    )
    assert result["diverged_qids"] == [diverged["qid"]]
    assert result["rerun_qids"] == plan["reused_qids"]


def test_missing_tool_evidence_fails_closed_even_when_both_rows_match(journal):
    for row in journal:
        del row["details"]
    assert _plan(journal[:-1])["eligible"] is False
    result = merge_selective_replay_results(journal[:1], journal, ["1"], ["0"])
    assert result["diverged_qids"] == ["0"]
    assert result["rerun_qids"] == ["1"]


def test_legacy_and_explicit_single_role_rows_preserve_savings(journal):
    baseline = [{key: row[key] for key in ("qid", "route", "correct")} for row in journal[:20]]
    plan = _plan(baseline)
    replayed = [
        {**row, "tools_used": 0, "details": {"role_history": ["frontdoor"]}}
        for row in baseline
        if row["qid"] in plan["replay_qids"]
    ]
    assert plan["expected_savings_frac"] == 0.9
    result = merge_selective_replay_results(
        replayed, baseline, plan["reused_qids"], plan["canary_qids"]
    )
    assert result["canary_ok"]
    assert sum(row.get("selective_reused", False) for row in result["merged"]) == 18


def test_equivalent_role_sets_and_observations_match(journal):
    plan = _plan(journal)
    replayed = deepcopy([row for row in journal if row["qid"] in plan["replay_qids"]])
    evidence = plan["baseline_trajectories"][plan["canary_qids"][0]]
    assert evidence["descendant_roles"] == ("worker_general",)
    assert evidence["tool_roles"] == ("frontdoor", "worker_general")
    assert evidence["fork_state_hash"] == "shared-workspace"
    assert evidence["message_prefix_hash"] == "shared-messages"
    for row in replayed:
        row["details"]["tool_roles"].reverse()
        row["details"]["tool_observations"][0] = {"result": "counter = 1", "tool": "repl"}
    result = merge_selective_replay_results(
        replayed, journal, plan["reused_qids"], plan["canary_qids"]
    )
    assert result["canary_ok"]
