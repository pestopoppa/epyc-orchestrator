"""Live calibration, incomplete historical coverage, and runtime integration."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.routes.chat_pipeline import routing_decision as rd
from src.routing import pandora_voi

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/benchmark/calibrate_pandora_voi.py"
spec = importlib.util.spec_from_file_location("calibrate_live", SCRIPT)
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


def rows():
    return [
        dict(
            id=str(i),
            time=i,
            f_scores={"frontdoor": 0.5, "coder_escalation": 0.5},
            g_scores={"frontdoor": 0.5, "coder_escalation": 0.5},
            route_f="frontdoor",
            route_g="frontdoor",
            sidecar_latency_ms=10 + i,
        )
        for i in reversed(range(10))
    ]


def test_split_floor_and_cli(tmp_path):
    data = rows()
    result = calibration.calibrate(data)
    assert result["schema"] == calibration.SCHEMA
    assert result["calibration_n"] == 6 and result["validation_n"] == 4
    assert result["calibration_end"] < result["validation_start"]
    assert result["split_disjoint_verified"] is True
    assert result["calibration_ids_sha256"] != result["validation_ids_sha256"]
    assert result["residuals"]["frontdoor"]["sigma"] == 0.05
    changed = rows()
    for row in changed:
        if row["time"] >= 6:
            row["g_scores"]["frontdoor"] = 100
    assert calibration.calibrate(changed)["residuals"] == result["residuals"]
    source, output, receipt = [
        tmp_path / name for name in ("rows.jsonl", "calib.json", "receipt.json")
    ]
    source.write_text("\n".join(json.dumps(r) for r in data))
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(source),
            "--output-calib",
            str(output),
            "--output-receipt",
            str(receipt),
        ],
        check=True,
    )
    assert json.loads(output.read_text()) == json.loads(receipt.read_text())
    assert len(result["validation"]["curves"]) == 5
    assert result["validation"]["curves"][0]["evaluable_n"] == 4


def test_legacy_and_tied_periods():
    data = rows()
    for row in data:
        row["f_scores"] = {"frontdoor": 0.5}
        row["g_scores"] = {"frontdoor": 1.0}
    result = calibration.calibrate(data)
    assert result["legacy_winner_only_calibration"] is True
    assert result["residuals"]["frontdoor"]["mu"] == 0.0
    assert result["legacy_observed_raw_mu"]["frontdoor"] == pytest.approx(0.5)
    assert result["validation"]["legacy_single_route_n"] == 4
    assert all(
        c["expected_sidecar_latency_saved_ms"] is None for c in result["validation"]["curves"]
    )
    for row in data:
        row["time"] = 1
    with pytest.raises(ValueError):
        calibration.calibrate(data)


def test_multi_route_only_filters_before_chronological_split():
    data = [
        dict(
            id=str(i),
            time=i,
            f_scores={"frontdoor": 0.5},
            g_scores={"frontdoor": 1.0},
            sidecar_latency_ms=10,
        )
        for i in range(20)
    ]
    data += [
        dict(
            id=str(i),
            time=i,
            f_scores={"frontdoor": 0.5, "coder": 0.3, "other": 0.2},
            g_scores={"frontdoor": 0.6 if i < 26 else 0.9, "coder": 0.25, "other": 0.15},
            sidecar_latency_ms=10,
        )
        for i in range(20, 30)
    ]
    default = calibration.calibrate(data)
    assert default["legacy_winner_only_calibration"] is True
    assert default["residuals"]["frontdoor"]["mu"] == 0.0
    assert default["multi_route_only"] is False
    result = calibration.calibrate(data, multi_route_only=True)
    assert result["multi_route_only"] is True
    assert result["multi_route_calibration_n"] == 6
    assert result["multi_route_validation_n"] == 4
    assert result["legacy_winner_only_calibration"] is False
    assert result["residuals"]["frontdoor"]["mu"] == pytest.approx(0.1)
    assert result["validation"]["legacy_single_route_n"] == 0
    assert result["split_disjoint_verified"] is True
    assert all(c["evaluable_n"] == 4 for c in result["validation"]["curves"])
    with pytest.raises(ValueError, match="need at least 2 distinct multi-route rows"):
        calibration.calibrate(data[:20], multi_route_only=True)


@pytest.mark.parametrize(
    "probabilities", [{"frontdoor": 1.0}, {"frontdoor": 0.3, "coder_escalation": 0.7}]
)
def test_shadow_expands_options(monkeypatch, tmp_path, probabilities):
    from src.api.routes.chat_pipeline import routing
    from src.typed_decisions import shadow
    from src.api.models import ChatRequest

    monkeypatch.setattr(
        routing, "features", lambda: SimpleNamespace(typed_decisions_cpu_sidecar=False)
    )
    monkeypatch.setattr(
        shadow,
        "_run",
        Mock(
            return_value=SimpleNamespace(
                decisions=[SimpleNamespace(question_id="role", probabilities=probabilities)],
                failures=[],
            )
        ),
    )
    monkeypatch.setattr(shadow, "_resolve_log_path", lambda _: None)
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_FG_LOG", str(tmp_path / "pairs.jsonl"))
    state = SimpleNamespace(routing_decision=["frontdoor"], routing_metadata={})
    routing._paired_route_shadow(
        None, state, ChatRequest(prompt="test"), {"frontdoor": 0.6, "coder_escalation": 0.4}
    )
    row = json.loads((tmp_path / "pairs.jsonl").read_text())
    assert row["g_scores"] == {
        "frontdoor": probabilities["frontdoor"],
        "coder_escalation": probabilities.get("coder_escalation", 0),
    }
    assert row["f_scores"].keys() == row["g_scores"].keys()


@pytest.mark.parametrize(
    "scale, expected", [("1.5", 1.5), ("0", 0.25), ("8", 2), ("nan", 1), ("bad", 1)]
)
def test_runtime_empirical_scale_and_reload(monkeypatch, tmp_path, scale, expected):
    path = tmp_path / "calib.json"
    payload = calibration.calibrate(rows())
    path.write_text(json.dumps(payload))
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_CALIB_PATH", str(path))
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_VOI_SIGMA_SCALE", scale)
    seen = []

    def policy(f, model, cost, inspect):
        seen.append(model)
        return pandora_voi.Decision("frontdoor", (), 0.5)

    monkeypatch.setattr(pandora_voi, "inspect_policy", policy)
    meta = {}
    rd.pandora_route({"frontdoor": 0.5, "coder_escalation": 0.5}, Mock(), meta)
    assert seen[-1]["frontdoor"].sigma == pytest.approx(0.05 * expected)
    assert meta["pandora_voi_decision"]["calibration_source"] == "empirical"
    assert meta["pandora_voi_decision"]["sigma_scale"] == expected
    payload["residuals"]["frontdoor"]["mu"] = 0.12345
    path.write_text(json.dumps(payload))
    rd.pandora_route({"frontdoor": 0.5}, Mock(), {})
    assert seen[-1]["frontdoor"].mu == 0.12345


@pytest.mark.parametrize("content", [None, "{broken", "{}", '{"schema":"wrong"}'])
def test_fail_soft(monkeypatch, tmp_path, content):
    path = tmp_path / "missing.json"
    if content is not None:
        path.write_text(content)
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_CALIB_PATH", str(path))
    monkeypatch.delenv("ORCHESTRATOR_PANDORA_VOI_SIGMA_SCALE", raising=False)
    seen = []

    def policy(f, model, cost, inspect):
        seen.append(model)
        return pandora_voi.Decision("frontdoor", (), 0.5)

    monkeypatch.setattr(pandora_voi, "inspect_policy", policy)
    meta = {}
    rd.pandora_route({"frontdoor": 0.5}, Mock(), meta)
    assert seen[0]["frontdoor"] == pandora_voi.Residual(0, 0.25, 0, 0)
    assert meta["pandora_voi_decision"]["calibration_source"] == "default"


def test_inspect_gate_logs_full_multi_route_fg(monkeypatch, tmp_path):
    from src.api.models import ChatRequest
    from src.typed_decisions import predispatch_classifier

    log = tmp_path / "gate.jsonl"
    monkeypatch.setattr(
        rd, "features", lambda: SimpleNamespace(decision_model_pre_routing=False, binding_routing=False, skillbank=False)
    )
    monkeypatch.setattr(rd, "LONG_CONTEXT_CONFIG", {"enabled": False})
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_VOI_ROUTING", "1")
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_VOI_COST_G", "0.001")
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_FG_LOG", str(log))
    monkeypatch.setattr(
        predispatch_classifier,
        "run_pre_routing_gate",
        Mock(
            return_value={
                "decision_model_used": True,
                "decision_model_elapsed_ms": 4.0,
                "decision_model_gate": {"role": "coder_escalation", "catalogues": [{"confidence": 0.9}]},
            }
        ),
    )
    rd.select_initial_route(
        ChatRequest(prompt="Implement a recursive optimizer"),
        SimpleNamespace(hybrid_router=None),
        {},
        False,
        {"frontdoor": 0.51, "coder_escalation": 0.49},
        decision_model_telemetry={},
    )
    row = json.loads(log.read_text().splitlines()[-1])
    assert len(row["f_scores"]) >= 2 and len(row["g_scores"]) >= 2
    assert row["f_scores"].keys() == row["g_scores"].keys()
    assert row["g_scores"]["coder_escalation"] == pytest.approx(0.9)
    assert row["g_scores"]["frontdoor"] == pytest.approx(0.1)
