"""Calibration verifies the backend-specific scoring identity."""

import json

import pytest

from src.typed_decisions.coherence_judge import CLOUD_SCORING_MODE, CalibrationStore
from src.typed_decisions.coherence_judge_calibration import run_calibration


@pytest.mark.parametrize(
    ("backend", "requested_mode", "accepted_mode", "rejected_mode"),
    [
        ("cloud:sonnet-low", "native", CLOUD_SCORING_MODE, "native"),
        ("local:champion_sidecar", "json", "json", "native"),
    ],
)
def test_calibration_checks_backend_scoring_mode(
    tmp_path, backend, requested_mode, accepted_mode, rejected_mode
):
    items = [
        {"id": mode, "category": "loop", "gold": "INCOHERENT"}
        for mode in (accepted_mode, rejected_mode)
    ]
    summary = run_calibration(
        items,
        set_sha256="set-sha",
        set_id="set",
        call=lambda item: (
            200,
            {
                "backend": backend,
                "scoring_mode": item["id"],
                "judge_key": "test-key",
                "verdict": item["gold"],
            },
        ),
        out_dir=tmp_path / "run",
        store=CalibrationStore(tmp_path / "calibrations"),
        backend=backend,
        model=None,
        scoring=requested_mode,
    )
    accepted, rejected = map(json.loads, (tmp_path / "run/rows.jsonl").read_text().splitlines())
    assert accepted["verdict"]["scoring_mode"] == accepted_mode
    assert rejected["error"]["type"] == "identity_mismatch"
    assert summary["records"][0]["scoring_mode"] == accepted_mode
