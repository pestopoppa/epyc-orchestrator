from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts.autopilot import baseline_evidence_io as bio


def test_generation_probe_requires_explicit_real_inference_attestation():
    assert (
        bio._validate_generation_probe_response(
            {"answer": "4", "mock_mode": False, "real_mode": True}
        )
        == "4"
    )

    with pytest.raises(RuntimeError, match="did not attest real inference"):
        bio._validate_generation_probe_response(
            {"answer": "4", "mock_mode": True, "real_mode": False}
        )

    with pytest.raises(RuntimeError, match="mock content"):
        bio._validate_generation_probe_response(
            {"answer": "[MOCK] 4", "mock_mode": False, "real_mode": True}
        )

    with pytest.raises(RuntimeError, match="untrustworthy answer"):
        bio._validate_generation_probe_response(
            {"answer": "5", "mock_mode": False, "real_mode": True}
        )


def test_write_immutable_and_json_safe(tmp_path: Path):
    target = tmp_path / "evidence.json"
    bio._write_immutable(target, {"ok": True, "nan": math.nan, "inf": math.inf})
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data == {"inf": None, "nan": None, "ok": True}

    with pytest.raises(FileExistsError):
        bio._write_immutable(target, {"ok": False})
