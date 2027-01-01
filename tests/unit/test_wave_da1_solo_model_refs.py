import asyncio
import json
import os

import pytest

from src.api.routes import dashboard as dash
from src.api.routes import dashboard_autopilot as autopilot

ENV = "ORCHESTRATOR_SOLO_MODEL_REFS_PATH"


@pytest.fixture
def receipt():
    return {
        "meta": {"code_sha": "abc123", "ts_end": "2026-12-23T00:00:00Z"},
        "tiers": {
            str(tier): {
                "quality": 1.51234,
                "task_rate_qph": 548.83 + tier,
                "n_questions": 50 + tier,
                "leak_count": 0,
                "pass_rate": 0.6,
            }
            for tier in range(1, 5)
        },
    }


def test_multi_tier_refs(tmp_path, monkeypatch, receipt):
    monkeypatch.setattr(autopilot, "_T4_BASELINE_DIRS", (tmp_path,))
    path = tmp_path / "override.json"
    path.write_text(json.dumps(receipt))
    monkeypatch.setenv(ENV, str(path))

    result = autopilot._load_solo_model_refs()
    assert result == {
        "source": "measured_anchor",
        "anchor_id": "qwen4",
        "artifact_path": str(path),
        "code_sha": receipt["meta"]["code_sha"],
        "timestamp": receipt["meta"]["ts_end"],
        "by_tier": result["by_tier"],
        "default_tier": "2",
    }
    assert list(result["by_tier"]) == ["1", "2", "3", "4"]
    for tier, refs in result["by_tier"].items():
        ds41f, q38fn, qwen4, lfm25 = refs
        assert [ref["id"] for ref in refs] == ["ds41f", "q38fn", "qwen4", "lfm25"]
        assert [ref["measured"] for ref in refs] == [False, False, True, False]
        assert [ref["expandX"] for ref in refs] == [True, True, True, False]
        row = receipt["tiers"][tier]
        assert qwen4["q"] == 1.512
        for key in ("n_questions", "leak_count", "pass_rate"):
            assert qwen4[key] == row[key]
        assert [ref["qph"] for ref in refs] == [
            round(row["task_rate_qph"] * ratio, 1) for ratio in (0.036, 0.22, 1.0, 2.51)
        ]
        assert 0 < lfm25["q"] < min(qwen4["q"], q38fn["q"])
        assert max(qwen4["q"], q38fn["q"]) < ds41f["q"] < 3
        assert (q38fn["q"] < qwen4["q"]) == (tier == "4")
    by_tier = result["by_tier"]
    assert by_tier["3"][1]["q"] > by_tier["2"][1]["q"]
    assert by_tier["4"][0]["q"] < by_tier["3"][0]["q"]
    assert by_tier["4"][3]["q"] < by_tier["3"][3]["q"] < by_tier["2"][3]["q"]


def test_scan_skips_invalid_receipts(tmp_path, monkeypatch, receipt):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(autopilot, "_T4_BASELINE_DIRS", (tmp_path / "missing", tmp_path))
    assert autopilot._load_solo_model_refs() is None

    receipt["tiers"]["2"]["quality"] = True
    receipt["tiers"]["3"]["task_rate_qph"] = -1
    old = tmp_path / "qwen4_solo_t1_t4_baseline_z.json"
    old.write_text(json.dumps(receipt))
    corrupt = tmp_path / "qwen4_solo_t1_t4_baseline_a.json"
    corrupt.write_text("{")
    os.utime(old, ns=(1, 1))
    os.utime(corrupt, ns=(2, 2))
    result = autopilot._load_solo_model_refs()
    assert result["artifact_path"] == str(old)
    assert list(result["by_tier"]) == ["1", "4"]
    assert result["default_tier"] == "1"
    for disabled in ("off", "none"):
        monkeypatch.setenv(ENV, disabled)
        assert autopilot._load_solo_model_refs() is None


@pytest.mark.parametrize("has_state", [False, True])
def test_pareto_response_includes_solo_refs(tmp_path, monkeypatch, receipt, has_state):
    state = tmp_path / "state.json"
    if has_state:
        state.write_text(json.dumps({"trial_counter": 1}))
    monkeypatch.setattr(dash, "_AUTOPILOT_STATE_PATH", state)
    monkeypatch.setattr(dash, "_AUTOPILOT_JOURNAL_PATH", tmp_path / "missing.jsonl")
    monkeypatch.setenv(autopilot._T4_BASELINE_ENV, "off")
    path = tmp_path / "solo.json"
    path.write_text(json.dumps(receipt))
    monkeypatch.setenv(ENV, str(path))

    body = json.loads(asyncio.run(autopilot.build_pareto_response(dash)).body)
    assert body["solo_model_refs"] == autopilot._load_solo_model_refs()
    assert body["solo_model_refs"]["artifact_path"] == str(path)

    monkeypatch.setenv(ENV, "off")
    body = json.loads(asyncio.run(autopilot.build_pareto_response(dash)).body)
    assert body["solo_model_refs"] is None
