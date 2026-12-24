import importlib.util
import json
import sys
from pathlib import Path

from scripts.autopilot.eval_tower import _routing_strategy_details
from src.api.models.responses import ChatResponse, wave_ai_telemetry

_p = Path(__file__).resolve().parents[2] / "scripts/analysis/wave_dk_routing_effort_counterfactual.py"
_s = importlib.util.spec_from_file_location("dkcf_pt", _p)
dk = importlib.util.module_from_spec(_s)
sys.modules["dkcf_pt"] = dk
_s.loader.exec_module(dk)


class _R:
    def __init__(self, md):
        self.routing_metadata = md


def _gate(p=0.7):
    return {"decision_model_gate": {"catalogues": [
        {"probabilities": {"architect_consult": 0.1}},
        {"route_tier_probs_cal": {"architect_consult": p, "simple_worker": 1 - p},
         "thinking_tier_probs_cal": {"low": 0.25, "high": 0.75}},
    ]}}


def test_present_probs_propagate():
    t = wave_ai_telemetry(_R(_gate()))
    assert t["p_architect_consult"] == 0.7
    assert t["dm_probs"] == {"low": 0.25, "high": 0.75}
    d = _routing_strategy_details(t)
    assert d["p_architect_consult"] == 0.7 and d["dm_probs"]["high"] == 0.75


def test_absent_probs_graceful():
    for md in (None, {}, {"decision_model_gate": {"catalogues": [{}]}}, {"decision_model_gate": None}):
        t = wave_ai_telemetry(_R(md))
        assert "p_architect_consult" not in t and "dm_probs" not in t
    d = _routing_strategy_details({"routing_strategy": "x", "p_architect_consult": None, "dm_probs": None})
    assert "p_architect_consult" not in d and "dm_probs" not in d
    assert _routing_strategy_details({"dm_probs": {"a": "bad"}}) == {}


def test_chatresponse_defaults_none():
    assert ChatResponse.model_fields["p_architect_consult"].default is None
    assert ChatResponse.model_fields["dm_probs"].default is None


def test_end_to_end_tau_sweep(tmp_path, capsys):
    def row(q, ok, route, p):
        det = _routing_strategy_details({"p_architect_consult": p, "dm_probs": {"architect_consult": p}})
        return {"row_type": "question_result", "result": {
            "question_id": q, "suite": "s", "correct": ok, "route": route, "latency_ms": 1000, "details": det}}

    hi = tmp_path / "q.jsonl"
    lo = tmp_path / "b.jsonl"
    hi.write_text("\n".join(json.dumps(row(q, True, "architect_general", p)) for q, p in (("a", .9), ("b", .2))))
    lo.write_text("\n".join(json.dumps(row(q, ok, "frontdoor", p)) for q, ok, p in (("a", False, .9), ("b", True, .2))))
    out = tmp_path / "o.json"
    assert dk.main(["--quality", str(hi), "--balanced", str(lo), "--tau-sweep", "--out-json", str(out)]) == 0
    res = json.loads(out.read_text())
    rows = res["tau_sweep"]["balanced"]["sweep"]["rows"]
    assert rows and any(r["arch_calls"] == 1 for r in rows)
