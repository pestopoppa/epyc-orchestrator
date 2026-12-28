import json
import sys
from copy import deepcopy

import pytest

from scripts.benchmark import s2e_oracle_nop_gate as gate


@pytest.fixture
def verifier():
    return {
        "verifier_filenames": ["tests/check_delivery.py", "tests/test.sh"],
        "assertion_constants": ["verified-delta", "84.375"],
        "hidden_test_cases": ["empty archive with duplicate entries"],
        "rubric_keys": ["delivery_sha_match"],
    }


@pytest.fixture
def sample(verifier):
    quotas = {"filesystem": 20, "structured_data": 15, "automation": 15}
    tasks = [
        {
            "task_id": f"{stratum}-{index}",
            "stratum": stratum,
            "instructions": "Create a delivery manifest and validate its checksum.",
            "verifier": deepcopy(verifier),
            "oracle_metrics": {"artifact": 1.0, "checksum": 1},
            "nop_metrics": {"artifact": 0.0, "checksum": 0},
        }
        for stratum, count in quotas.items()
        for index in range(count)
    ]
    return tasks, quotas


def test_stratified_sample_accepts_only_full_oracle_and_zero_nop(sample):
    result = gate.validate_oracle_nop_sample(*sample)
    assert result == {
        "accepted": True,
        "task_count": 50,
        "stratum_count": 3,
        "scored_task_count": 50,
        "parity_pass_count": 50,
        "m1_parity_floor_met": True,
        "oracle_pass_rate": 1.0,
        "nop_pass_rate": 0.0,
        "errors": {},
        "leakage": {},
    }


@pytest.mark.parametrize(
    ("arm", "score", "error", "oracle_rate", "nop_rate"),
    [
        ("oracle_metrics", 0.999999, "oracle_below_one", 0.98, 0.0),
        ("nop_metrics", 0.000001, "nop_above_zero", 1.0, 0.02),
        ("nop_metrics", 1, "nop_above_zero", 1.0, 0.02),
    ],
)
def test_one_partial_or_complete_failure_rejects_sample(
    sample, arm, score, error, oracle_rate, nop_rate
):
    tasks, quotas = sample
    tasks[-1][arm]["artifact"] = score
    result = gate.validate_oracle_nop_sample(tasks, quotas)
    assert result["accepted"] is False
    assert result["errors"] == {error: 1}
    assert result["oracle_pass_rate"] == oracle_rate
    assert result["nop_pass_rate"] == nop_rate
    assert result["parity_pass_count"] == 49
    assert result["m1_parity_floor_met"] is True


@pytest.mark.parametrize(("failures", "floor_met"), [(3, True), (4, False)])
def test_monitor_floor_does_not_replace_strict_gate(sample, failures, floor_met):
    tasks, quotas = sample
    for task in tasks[:failures]:
        task["oracle_metrics"]["artifact"] = 0
    result = gate.validate_oracle_nop_sample(tasks, quotas)
    assert result["accepted"] is False
    assert result["parity_pass_count"] == 50 - failures
    assert result["m1_parity_floor_met"] is floor_met


@pytest.mark.parametrize("bad_score", [True, "1.0", None, float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_scores_fail_closed(sample, bad_score):
    tasks, quotas = sample
    tasks[0]["oracle_metrics"]["artifact"] = bad_score
    result = gate.validate_oracle_nop_sample(tasks, quotas)
    assert result["errors"] == {"invalid_metric_pair": 1}
    assert result["accepted"] is False
    assert result["oracle_pass_rate"] is None
    assert result["nop_pass_rate"] is None
    assert result["m1_parity_floor_met"] is False


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda tasks, quotas: tasks.pop(), "wrong_sample_size"),
        (lambda tasks, quotas: tasks[0].update(task_id=tasks[1]["task_id"]), "duplicate_task_id"),
        (
            lambda tasks, quotas: tasks[0].update(stratum=tasks[-1]["stratum"]),
            "stratum_quota_mismatch",
        ),
        (lambda tasks, quotas: quotas.update(filesystem=True), "invalid_stratum_quotas"),
        (lambda tasks, quotas: tasks[0]["nop_metrics"].pop("checksum"), "invalid_metric_pair"),
        (lambda tasks, quotas: tasks[0].pop("oracle_metrics"), "invalid_metric_pair"),
        (lambda tasks, quotas: tasks[0].pop("verifier"), "invalid_leakage_input"),
    ],
)
def test_invalid_manifest_is_rejected(sample, change, error):
    tasks, quotas = sample
    change(tasks, quotas)
    result = gate.validate_oracle_nop_sample(tasks, quotas)
    assert result["accepted"] is False
    assert error in result["errors"]
    assert result["m1_parity_floor_met"] is False


@pytest.mark.parametrize(
    ("instructions", "category"),
    [
        ("Inspect `tests/check_delivery.py`.", "verifier_filenames"),
        ("Inspect `CHECK_DELIVERY.PY`.", "verifier_filenames"),
        ("Set the tag to Verified-Delta.", "assertion_constants"),
        ("The hidden amount is exactly 84.375.", "assertion_constants"),
        ("Use an EMPTY archive with\n  duplicate entries.", "hidden_test_cases"),
        ("Include the key `delivery_sha_match`.", "rubric_keys"),
    ],
)
def test_literal_leakage_categories(verifier, instructions, category):
    assert gate.detect_test_rubric_leakage(instructions, verifier) == [category]


@pytest.mark.parametrize(
    "instructions",
    [
        f"{action} the delivery. {detail}"
        for action in ("Validate", "Rebuild", "Review", "Document", "Archive")
        for detail in (
            "Use the public delivery manifest.",
            "Check the checksum before submitting.",
            "Run smoke_test.sh.",
            "Allow archives without entries.",
            "Keep delivery_sha_match_status readable.",
            "The public reference amount is 184.375.",
        )
    ],
)
def test_clean_prompt_controls(verifier, instructions):
    assert gate.detect_test_rubric_leakage(instructions, verifier) == []


def test_leakage_rejects_perfect_scores_without_echoing_protected_text(sample):
    tasks, quotas = sample
    tasks[0]["instructions"] = "Read check_delivery.py and return delivery_sha_match."
    result = gate.validate_oracle_nop_sample(tasks, quotas)
    assert result["accepted"] is False
    assert result["parity_pass_count"] == 50
    assert result["errors"] == {"leakage_detected": 1}
    assert result["leakage"] == {"verifier_filenames": 1, "rubric_keys": 1}
    assert "check_delivery.py" not in json.dumps(result)
    assert "delivery_sha_match" not in json.dumps(result)


def test_budget_breakdown_and_device_fit_are_deterministic():
    budget = gate.estimate_flash_reinforce_4b_budget()
    assert json.dumps(budget, sort_keys=True) == json.dumps(
        gate.estimate_flash_reinforce_4b_budget(), sort_keys=True
    )
    assert budget["memory_gib"] == {
        "base_weights": 14.901,
        "lora_adapters_and_gradients": 0.164,
        "adamw_states_and_master_weights": 0.328,
        "checkpointed_activations": 1.375,
        "rollout_kv": 8.0,
        "runtime_headroom": 2.0,
    }
    assert budget["peak_gib"] == 26.768
    assert budget["rollout_count"] == 1280
    assert budget["estimated_gpu_hours"] == 7.667
    devices = budget["devices"]
    assert {name: data["fits_vram"] for name, data in devices.items()} == {
        "T4": False,
        "L4": False,
        "A100": True,
        "MI210": True,
        "G4": True,
    }
    assert devices["A100"]["estimated_cu"] == 76.667
    assert devices["MI210"]["estimated_cu"] is None
    assert devices["MI210"]["fits_colab_budget"] is False
    assert devices["G4"]["estimated_cu"] == 94.683
    assert budget["colab_cu_spent"] == 0.0
    assert budget["m1_hold"] is True


@pytest.mark.parametrize(
    ("override", "hold_reason"),
    [
        ({"sample_accepted": False}, "strict_sample_not_accepted"),
        ({"harness_cleared": False}, "harness_adapter_not_cleared"),
        ({"operator_cu_unheld": False}, "operator_cu_hold"),
        ({"cu_ceiling": 76.666}, "no_colab_device_fits_vram_and_cu_ceiling"),
    ],
)
def test_m1_requires_each_prerequisite(override, hold_reason):
    args = {"sample_accepted": True, "harness_cleared": True, "operator_cu_unheld": True}
    args.update(override)
    result = gate.estimate_flash_reinforce_4b_budget(**args)
    assert result["m1_hold_reasons"] == [hold_reason]
    assert result["m1_hold"] is True


def test_m1_hold_clears_only_with_affordable_fit_and_prerequisites():
    result = gate.estimate_flash_reinforce_4b_budget(
        cu_ceiling=76.667, sample_accepted=True, harness_cleared=True, operator_cu_unheld=True
    )
    assert result["m1_hold_reasons"] == []
    assert result["m1_hold"] is False
    assert result["colab_cu_spent"] == 0.0


def test_cli_budget_only_reports_missing_evidence(monkeypatch, tmp_path):
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["gate", "--output", str(output)])
    assert gate.main() == 0
    report = json.loads(output.read_text())
    assert report["gate"] == {"accepted": False, "status": "no_manifest"}
    assert report["budget"]["m1_hold"] is True


def test_cli_reads_manifest_and_exports_only_aggregate_results(sample, monkeypatch, tmp_path):
    tasks, quotas = sample
    tasks[0]["instructions"] = "Create a delivery for private.person@example.invalid."
    manifest, output = tmp_path / "input.json", tmp_path / "report.json"
    manifest.write_text(json.dumps({"tasks": tasks, "expected_strata": quotas}))
    monkeypatch.setattr(sys, "argv", ["gate", "--manifest", str(manifest), "--output", str(output)])
    assert gate.main() == 0
    serialized = output.read_text()
    report = json.loads(serialized)
    assert report["gate"]["status"] == "accepted"
    assert report["budget"]["m1_hold_reasons"] == [
        "harness_adapter_not_cleared",
        "operator_cu_hold",
    ]
    assert "private.person" not in serialized
    assert tasks[0]["task_id"] not in serialized
    assert "check_delivery.py" not in serialized


@pytest.mark.parametrize(
    ("replacement", "status"),
    [
        ('"artifact": 0.0, "artifact": 0.0', "invalid_manifest"),
        ('"artifact": 1e-500', "rejected"),
    ],
)
def test_cli_fails_closed_on_duplicate_keys_and_sub_float_nop_scores(
    sample, monkeypatch, tmp_path, replacement, status
):
    tasks, quotas = sample
    manifest, output = tmp_path / "input.json", tmp_path / "report.json"
    serialized = json.dumps({"tasks": tasks, "expected_strata": quotas})
    manifest.write_text(serialized.replace('"artifact": 0.0', replacement, 1))
    monkeypatch.setattr(sys, "argv", ["gate", "--manifest", str(manifest), "--output", str(output)])
    assert gate.main() == 1
    assert json.loads(output.read_text())["gate"]["status"] == status
