"""Offline acceptance coverage for the pre-registered V141 gates."""

import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orchestration.repl_memory import skill_bank, swm_lite
from scripts.benchmark import jepa_swm_retrieval_ab_flip as ab


def replay(tmp_path, fixture, *options):
    source = tmp_path / "fixture.json"
    target = tmp_path / "report.json"
    source.write_text(json.dumps(fixture))
    assert ab.main(["--offline-replay", str(source), "--output", str(target), *options]) == 0
    return target.read_bytes()


def test_offline_cli_exercises_all_arms(tmp_path, monkeypatch):
    search = skill_bank.SkillBank.search_by_embedding
    score = swm_lite.JepaSwmReranker.score_candidates
    calls = []

    def observe_search(self, *args, **kwargs):
        calls.append(("search", os.environ[ab.FLAG]))
        return search(self, *args, **kwargs)

    def observe_score(self, *args, **kwargs):
        calls.append(("score", os.environ[ab.FLAG]))
        return score(self, *args, **kwargs)

    def forbid_network(*args):
        pytest.fail("offline replay attempted HTTP")

    monkeypatch.setattr(skill_bank.SkillBank, "search_by_embedding", observe_search)
    monkeypatch.setattr(swm_lite.JepaSwmReranker, "score_candidates", observe_score)
    monkeypatch.setattr(ab, "request_live", forbid_network)
    fixture = ab.replay_fixture()
    for query in fixture["queries"]:
        query["gold_ids"].append("another-relevant-skill")
    first = replay(tmp_path, fixture, "--seed", "137")
    assert first == replay(tmp_path, fixture, "--seed", "137")
    assert calls == [("search", "0"), ("search", "1"), ("score", "1")] * 16
    report = json.loads(first)
    assert report["schema"] == "v141.jepa_swm_retrieval_ab_flip.v1"
    assert report["verdict"] == "PROMOTE_DEFAULT_ON"
    assert set(report["arms"]) == set(ab.ARMS)
    assert report["gate_checks"] == dict.fromkeys(
        (
            "jepa_beats_no_memory",
            "jepa_beats_or_matches_cosine",
            "overhead_within_cap",
            "zero_errors",
        ),
        True,
    )
    for arm, expected in zip(ab.ARMS, ([], ["distractor"], ["right"]), strict=True):
        assert all(row["retrieved_ids"] == expected for row in report["arms"][arm]["queries"])
    assert report["arms"]["jepa_reranker"]["precision_at_1"] == 1
    assert report["arms"]["jepa_reranker"]["recall_at_1"] == 0.5
    delta = report["paired_deltas"]["jepa_reranker_minus_baseline_cosine"]
    assert delta["task_success_rate"] == {
        "delta": 1,
        "ci95": [1, 1],
        "wins": 8,
        "losses": 0,
        "ties": 0,
    }
    assert delta["wall_clock_ms"] == {"p50": 2, "p95": 2, "mean": 2}


@pytest.mark.parametrize(
    ("scenario", "failed_gate"),
    [
        ("control_wins", "jepa_beats_no_memory"),
        ("cosine_ties", "jepa_beats_or_matches_cosine"),
        ("cosine_wins", "jepa_beats_or_matches_cosine"),
        ("too_slow", "overhead_within_cap"),
        ("missing_outcome", "zero_errors"),
        ("scorer_fallback", "zero_errors"),
    ],
)
def test_keep_off(tmp_path, scenario, failed_gate):
    fixture = ab.replay_fixture()
    for query in fixture["queries"]:
        outcomes = query["success_by_context"]
        if scenario == "control_wins":
            outcomes.update({"": True, "right": False})
        elif scenario == "cosine_ties":
            query["gold_ids"].append("distractor")
            outcomes["distractor"] = True
        elif scenario == "cosine_wins":
            outcomes.update({"distractor": True, "right": False})
        elif scenario == "too_slow":
            query["wall_clock_ms"]["jepa_reranker"] = 30
        elif scenario == "missing_outcome":
            del outcomes["right"]
        else:
            query["query_embedding"].append(0)
            for candidate in query["candidates"]:
                candidate["embedding"].append(0)

    report = json.loads(replay(tmp_path, fixture))
    assert report["verdict"] == "KEEP_OFF"
    assert report["gate_checks"][failed_gate] is False
    if failed_gate == "zero_errors":
        assert report["error_count"] == 8
    if scenario == "control_wins":
        assert (
            report["paired_deltas"]["jepa_reranker_minus_no_memory"]["task_success_rate"]["losses"]
            == 8
        )


@pytest.mark.parametrize("diffs", [(-1, 0, 1, 1), (0, 1, 1), (-1, 1, 1), (0, 0), (-1, -1)])
def test_exact_ci_matches_enumeration(diffs):
    a = [int(value == 1) for value in diffs]
    b = [int(value == -1) for value in diffs]
    draws = sorted(sum(draw) / len(diffs) for draw in itertools.product(diffs, repeat=len(diffs)))
    assert ab.exact_paired_binary(a, b)["ci95"] == [
        draws[math.ceil(q * len(draws)) - 1] for q in (0.025, 0.975)
    ]


def test_direct_cli_and_self_test(tmp_path):
    script = Path(ab.__file__).resolve()
    for mode in ("--self-test", "--offline-replay"):
        output = tmp_path / "out.json"
        source = tmp_path / "fixture.json"
        source.write_text(json.dumps(ab.replay_fixture()))
        args = [mode, str(source)] if mode == "--offline-replay" else [mode]
        subprocess.run(
            [sys.executable, str(script), *args, "--output", str(output)],
            check=True,
            cwd=tmp_path,
        )
        assert json.loads(output.read_text())["schema"] == ab.SCHEMA


def test_live_cli_accepts_mock_transport(tmp_path, monkeypatch):
    calls = []

    def transport(url, payload):
        calls.append((url, payload))
        arm = payload["arm"]
        return {
            "arm": arm,
            "retrieved_ids": [] if arm == "no_memory" else ["right"],
            "task_success": arm == "jepa_reranker",
            "error_count": 0,
        }

    monkeypatch.setattr(ab, "request_live", transport)
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        json.dumps({"id": "q", "gold_ids": ["right"], "request": {"prompt": "go"}}) + "\n"
    )
    output = tmp_path / "out.json"
    assert (
        ab.main(
            [
                "--live-url",
                "http://127.0.0.1:8000",
                "--queries",
                str(queries),
                "--output",
                str(output),
                "--max-overhead-ms",
                "1000",
            ]
        )
        == 0
    )
    assert [payload["arm"] for _, payload in calls] == list(ab.ARMS)
    assert all(url.endswith("/benchmark/jepa-swm-retrieval") for url, _ in calls)
    report = json.loads(output.read_text())
    assert report["mode"] == "live"
    assert report["verdict"] == "PROMOTE_DEFAULT_ON"
