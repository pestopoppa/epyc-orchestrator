import copy
import hashlib
import importlib.util
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark/route_qwen4_vs_q38fn_probe.py"
SPEC = importlib.util.spec_from_file_location("route_probe", SCRIPT)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def replay():
    rows = []
    for cohort, tasks in probe.MANIFEST["cohorts"].items():
        for task in tasks:
            if cohort == probe.CODING:
                a = {
                    "tests_passed": False,
                    "security_passed": True,
                    "initial_wall_s": 10,
                    "repair_rounds_wall_s": [2],
                }
                b = {
                    "tests_passed": True,
                    "security_passed": True,
                    "initial_wall_s": 10,
                    "repair_rounds_wall_s": [2],
                }
            else:
                a = {"wall_s": 10}
                b = {"wall_s": 10}
            rows.append(
                {"cohort": cohort, "task_id": task["id"], "arms": {probe.ARM_A: a, probe.ARM_B: b}}
            )
    return {"manifest_sha256": probe.MANIFEST_SHA256, "results": rows}


def test_manifest_frozen_and_separate():
    payload = json.dumps(
        probe.MANIFEST, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    assert (
        hashlib.sha256(payload).hexdigest()
        == probe.MANIFEST_SHA256
        == "569a11456d13e4719c5209556c5cc1cffb0a6eec352c8aeef19ef0f4cc7af27f"
    )
    cohorts = probe.MANIFEST["cohorts"]
    assert len(cohorts[probe.CODING]) == 12 and len(cohorts[probe.THROUGHPUT]) == 6
    assert {t["id"] for t in cohorts[probe.CODING]}.isdisjoint(
        t["id"] for t in cohorts[probe.THROUGHPUT]
    )
    assert all(
        t["automated_test"] and t["security_check"] and len(t["files"]) >= 2
        for t in cohorts[probe.CODING]
    )


def test_repair_wall():
    assert probe.repair_inclusive_wall_s(10, [2, 3]) == 15
    with pytest.raises(ValueError):
        probe.repair_inclusive_wall_s(1, [-1])


def test_exact_tests():
    assert probe.mcnemar_exact([False] * 6, [True] * 6) == 0.03125
    assert probe.mcnemar_exact([True], [True]) == 1
    assert probe.sign_flip_exact([1] * 6) == 0.03125
    assert probe.sign_flip_exact([1, -1]) == 1
    assert probe.sign_flip_exact([0, 0]) == 1


def test_go_and_stop_gates():
    data = replay()
    assert probe.score_replay(data)["verdict"] == "GO"
    slow = copy.deepcopy(data)
    for row in slow["results"]:
        if row["cohort"] == probe.THROUGHPUT:
            row["arms"][probe.ARM_B]["wall_s"] = 20
    assert probe.score_replay(slow)["verdict"] == "STOP"
    insignificant = copy.deepcopy(data)
    for row in insignificant["results"]:
        if row["cohort"] == probe.CODING:
            row["arms"][probe.ARM_B]["tests_passed"] = False
    assert probe.score_replay(insignificant)["verdict"] == "STOP"
    faster = copy.deepcopy(insignificant)
    for row in faster["results"]:
        if row["cohort"] == probe.CODING:
            row["arms"][probe.ARM_B]["initial_wall_s"] = 5
    assert probe.score_replay(faster)["verdict"] == "GO"


def test_incomplete_replay_rejected():
    data = replay()
    data["results"].pop()
    with pytest.raises(ValueError):
        probe.score_replay(data)


def test_dry_run_no_network(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("network call")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--mode", "dry-run"])
    probe.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "OFFLINE_HARNESS_READY_AWAITING_INFERENCE_WINDOW"
    assert receipt["live_endpoints_queried"] is False
    assert receipt["manifest_sha256"] == probe.MANIFEST_SHA256


def test_live_refused():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--mode", "live"], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "requires --confirm-inference-window" in result.stderr
