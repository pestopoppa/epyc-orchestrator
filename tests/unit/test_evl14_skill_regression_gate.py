"""Partitioned replay and evaluation hygiene admission checks."""

import copy
import json

import pytest

from scripts.autopilot.skill_efficacy_paired_ab import (
    build_experience_record,
    check_backend_error_uniformity,
    check_reopen_protect,
    evaluate_partitioned_regression_gate,
    lint_injected_skill_doc_tags,
    main,
)


@pytest.fixture
def partitions():
    result = {
        name: [{"item_id": f"{name}-{i}", "original": True, "candidate": True} for i in range(4)]
        for name in ("target", "historical", "cluster_adjacent")
    }
    result["target"][0]["original"] = False
    return result


def gate(partitions):
    return evaluate_partitioned_regression_gate(
        partitions, tau=0.1, tau_grid=[0, 0.1, 0.25], admission_mode="offline"
    )


def test_clean_admission_and_sensitivity(partitions):
    assert gate(partitions)["admitted"]
    partitions["historical"][0]["candidate"] = False
    result = gate(partitions)
    assert result["action"] == "retain_original"
    assert result["failures"] == [
        {
            "partition": "historical",
            "class": "historical_regression",
            "reason": "regression exceeds tolerance",
            "delta": -0.25,
        }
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
    partitions["historical"][0]["candidate"] = False
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps({"partitions": partitions, "tau": 0.1, "tau_grid": [0.1]}))
    assert main(["--preflight-json", str(path)]) == 2
    assert '"retain_original"' in capsys.readouterr().out


def run(partitions, **kwargs):
    kwargs.setdefault("tau", 0.1)
    kwargs.setdefault("admission_mode", "offline")
    return evaluate_partitioned_regression_gate(partitions, tau_grid=[0, 0.1, 1], **kwargs)


def test_target_drop_one_to_zero_is_rejected_at_every_tau(partitions):
    partitions["target"] = [{"item_id": "t", "original": True, "candidate": False}]
    result = run(partitions, tau=1)
    assert result["action"] == "retain_original"
    assert result["rejection_classes"] == ["target_regression"]
    assert not any(e["admitted"] for e in result["tau_sensitivity"])


def test_target_tie_and_minimum_gain(partitions):
    assert run(partitions, min_target_delta=0.25)["admitted"]
    result = run(partitions, min_target_delta=0.5)
    assert result["rejection_classes"] == ["insufficient_target_gain"]
    partitions["target"][0]["original"] = True
    assert run(partitions)["rejection_classes"] == ["insufficient_target_gain"]


@pytest.mark.parametrize("bad", [None, float("nan"), 1, "yes"])
@pytest.mark.parametrize("name", ["target", "historical", "cluster_adjacent"])
def test_invalid_scores_fail_closed(partitions, name, bad):
    partitions[name][1]["candidate"] = bad
    result = run(partitions)
    assert result["rejection_classes"] == ["integration_failure"]
    assert not any(e["admitted"] for e in result["tau_sensitivity"])


@pytest.mark.parametrize("bad", [None, {}, [], {"target": None}])
def test_missing_results_fail_closed(bad):
    assert run(bad)["rejection_classes"] == ["integration_failure"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau": None},
        {"tau": float("nan")},
        {"min_target_delta": -0.1},
        {"min_target_delta": None},
        {"aa_noise_floor": float("nan")},
        {"require_confirmation": "no"},
    ],
)
def test_invalid_thresholds_raise(partitions, kwargs):
    with pytest.raises(ValueError):
        run(partitions, **kwargs)


def test_confirmation_pass_and_hook(partitions):
    rerun = copy.deepcopy(partitions)
    for confirmation in (rerun, lambda: copy.deepcopy(partitions)):
        result = run(partitions, confirmation=confirmation, require_confirmation=True)
        assert result["admitted"]
        assert result["confirmation"]["status"] == "confirmed"


def test_confirmation_missing_reused_or_broken(partitions):
    def broken():
        raise RuntimeError("boom")

    for confirmation in (None, partitions, broken, lambda: None, {}):
        result = run(partitions, confirmation=confirmation, require_confirmation=True)
        assert not result["admitted"]
        assert "unconfirmed" in result["rejection_classes"]
        assert not any(e["admitted"] for e in result["tau_sensitivity"])


@pytest.mark.parametrize(
    ("name", "kind"),
    [("target", "target_regression"), ("historical", "historical_regression")],
)
def test_confirmation_regression_rejects(partitions, name, kind):
    rerun = copy.deepcopy(partitions)
    for row in rerun[name][:2]:
        row.update(original=True, candidate=False)
    result = run(partitions, confirmation=rerun)
    assert not result["admitted"]
    assert kind in result["rejection_classes"]


def test_aa_noise_floor(partitions):
    partitions["historical"][0]["candidate"] = False
    assert not run(partitions)["admitted"]
    result = run(partitions, aa_noise_floor=0.25)
    assert not result["admitted"]
    assert "within_aa_noise_floor" in result["rejection_classes"]
    assert result["effective_tau"] == 0.25
    assert "tau_below_aa_noise_floor" in result["warnings"]
    assert run(partitions, aa_noise_floor=0.15, noise_floor_multiplier=2)["effective_tau"] == 0.3


def test_measured_slowdown_vs_integration_failure(partitions):
    slow = {"reference_s": 1.0, "candidate_s": 1.2}
    assert run(partitions, timing=slow)["rejection_classes"] == ["measured_slowdown"]
    assert run(partitions, timing=slow, max_slowdown=0.25)["admitted"]
    invalid = {"reference_s": 1.0, "candidate_s": float("nan")}
    assert run(partitions, timing=invalid)["rejection_classes"] == ["integration_failure"]


def test_reopen_protect():
    def row(case_id, case, expected, prior):
        return {"case_id": case_id, "case": case, "expected": expected, "prior_verdict": prior}

    reopen = [row("miss", -1, False, True)]
    protect = [row("good", 1, True, True)]
    check = lambda rule, **kw: check_reopen_protect(  # noqa: E731
        rule, **{"reopen": reopen, "protect": protect, **kw}
    )["passed"]
    assert check(lambda x: x > 0)
    assert not check(lambda x: True)  # miss still not caught
    assert not check(lambda x: False)  # protected verdict changed
    assert not check(lambda x: None)
    assert not check(lambda x: x > 0, reopen=[])
    assert not check(lambda x: x > 0, protect=[])
    assert not check(lambda x: x > 0, reopen=protect)  # not a known miss


def test_experience_record_requires_scope_and_confirmation(partitions):
    scope = {"device": "d", "workload": "w", "model": "m", "software": "s"}
    confirmed = run(partitions, confirmation=copy.deepcopy(partitions))
    assert build_experience_record(confirmed, **scope)["scope"] == scope
    with pytest.raises(ValueError, match="unscoped"):
        build_experience_record(confirmed, **{**scope, "device": " "})
    with pytest.raises(ValueError, match="unconfirmed"):
        build_experience_record(run(partitions), **scope)


def test_cli_blocks_target_drop_and_missing_confirmation(tmp_path, partitions, capsys):
    path = tmp_path / "preflight.json"
    payload = {"partitions": partitions, "tau": 0.1, "tau_grid": [0.1]}
    path.write_text(json.dumps({**payload, "require_confirmation": True}))
    assert main(["--preflight-json", str(path)]) == 2
    assert '"unconfirmed"' in capsys.readouterr().out
    partitions["target"] = [{"item_id": "t", "original": True, "candidate": False}]
    path.write_text(json.dumps(payload))
    assert main(["--preflight-json", str(path)]) == 2
    assert '"target_regression"' in capsys.readouterr().out
