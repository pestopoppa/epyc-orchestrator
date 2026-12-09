"""Partitioned replay and evaluation hygiene admission checks."""

import pytest

from scripts.autopilot.skill_efficacy_paired_ab import (
    check_backend_error_uniformity,
    evaluate_partitioned_regression_gate,
    lint_injected_skill_doc_tags,
    main,
)


@pytest.fixture
def partitions():
    return {
        name: [{"item_id": f"{name}-{i}", "original": True, "candidate": True} for i in range(4)]
        for name in ("target", "historical", "cluster_adjacent")
    }


def gate(partitions):
    return evaluate_partitioned_regression_gate(partitions, tau=0.1, tau_grid=[0, 0.1, 0.25])


def test_clean_admission_and_sensitivity(partitions):
    assert gate(partitions)["admitted"]
    partitions["historical"][0]["candidate"] = False
    result = gate(partitions)
    assert result["action"] == "retain_original"
    assert result["failures"] == [
        {"partition": "historical", "reason": "regression exceeds tolerance", "delta": -0.25}
    ]
    assert [entry["admitted"] for entry in result["tau_sensitivity"]] == [False, False, True]


def test_adjacent_and_missing_and_overlap(partitions):
    partitions["cluster_adjacent"][0]["candidate"] = False
    assert gate(partitions)["failures"][0]["partition"] == "cluster_adjacent"
    del partitions["historical"]
    assert gate(partitions)["action"] == "retain_original"
    partitions["historical"] = partitions["target"]
    assert any("overlapping" in f["reason"] for f in gate(partitions)["failures"])


@pytest.mark.parametrize(
    "doc",
    [
        "</call:skillname>",
        "<call:skillname>",
        "<tool_call>",
        "</think>",
        "<a><b></a></b>",
        "<call:skillname",
    ],
)
def test_bad_tags(doc):
    assert not lint_injected_skill_doc_tags(doc)["valid"]


def test_valid_tags():
    assert lint_injected_skill_doc_tags("<skill><example>text</example></skill>")["valid"]


def test_error_burst_and_uniform():
    records = [{"arm": "a" if i % 2 else "b", "backend_error": i % 10 == 0} for i in range(100)]
    assert check_backend_error_uniformity(records)["uniform"]
    for i in range(40, 50):
        records[i]["backend_error"] = True
    result = check_backend_error_uniformity(records)
    assert not result["uniform"]
    assert any(w["start"] == 40 and w["end"] == 50 for w in result["windows"])


def test_cross_arm_disparity():
    records = [{"arm": "a" if i % 2 else "b", "backend_error": i % 2 == 0} for i in range(40)]
    result = check_backend_error_uniformity(records)
    assert not result["uniform"]
    assert result["issues"][0]["reason"] == "cross-arm error rate disparity"


def test_cli_blocks_preflight(tmp_path, partitions, capsys):
    import json

    partitions["historical"][0]["candidate"] = False
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps({"partitions": partitions, "tau": 0.1, "tau_grid": [0.1]}))
    assert main(["--preflight-json", str(path)]) == 2
    assert '"retain_original"' in capsys.readouterr().out
