import importlib.util
import json
from pathlib import Path

_p = Path(__file__).resolve().parents[2] / "scripts/analysis/wave_dk_routing_effort_counterfactual.py"
_s = importlib.util.spec_from_file_location("dkcf", _p)
dk = importlib.util.module_from_spec(_s)
_s.loader.exec_module(dk)


def rec(q, ok, route="frontdoor", ms=1000, **kw):
    return {"question_id": q, "suite": "sx", "correct": ok, "route": route, "latency_ms": ms, **kw}


def write(p, rows):
    p.write_text("\n".join(json.dumps({"row_type": "question_result", "result": r}) for r in rows))
    return str(p)


def test_mcnemar_exact():
    assert dk.mcnemar_exact(0, 0) == 1.0
    assert dk.mcnemar_exact(5, 5) == 1.0
    assert abs(dk.mcnemar_exact(0, 5) - 2 / 32) < 1e-12
    assert abs(dk.mcnemar_exact(1, 9) - 2 * 11 / 1024) < 1e-12


def test_paired_and_routes_and_labels(tmp_path):
    q = write(tmp_path / "q.jsonl", [rec("a", True, "architect", 4000), rec("b", True, "coder_escalation"),
                                      rec("c", False, "frontdoor"), rec("only_q", True)])
    f = write(tmp_path / "f.jsonl", [rec("a", False, "worker_fast", 500), rec("b", True, "worker_fast", 500),
                                      rec("c", False, "worker_fast"), rec("zz", True)])
    res, labels = dk.analyze({"quality": q, "fast": f})
    assert res["n_overlap"] == 3
    pw = res["pairwise"]["quality->fast"]
    assert (pw["gains"], pw["losses"], pw["ties"]) == (0, 1, 2)
    e = res["tiers"]["quality"]["routes"]["architect_escalation"]
    assert e["calls"] == 1 and e["precision"] == 1.0 and abs(e["latency_share"] - 4 / 7) < 1e-9
    by = {lb["question_id"]: lb for lb in labels}
    assert by["a"]["min_cost_role"] == "architect_general"
    assert by["b"]["min_cost_role"] == "worker_fast"
    assert by["b"]["passing_roles"] == ["worker_fast", "coder_escalation"]
    assert by["c"]["min_cost_role"] is None
    assert res["oracle"]["distribution"] == {"architect_general": 1, "worker_fast": 1, "unsolved": 1}
    assert res["oracle"]["speedup_ceiling"] > 1.0
    assert set(by["a"]) == {"question_id", "tier", "min_cost_role", "passing_roles",
                            "effort_outcomes", "latency_by_role"}


def test_errors_excluded_and_metrics():
    recs = [dk._norm_record(rec("a", True)), dk._norm_record(rec("b", True, error="boom"))]
    m = dk.tier_metrics(recs)
    assert m["solved"] == 1 and m["errors"] == 1 and m["reliability"] == 0.5
    assert m["non_error_accuracy"] == 1.0 and m["goodput_qph"] == 1800.0


def test_journal_trial_and_missing(tmp_path):
    j = tmp_path / "j.jsonl"
    j.write_text(json.dumps({"trial_id": 7, "eval_details": {"eval_wall_s": 10, "question_results": [rec("a", True)]}}) + "\n")
    r, m = dk.load_source("7", j)
    assert len(r) == 1 and m["eval_wall_s"] == 10
    r, m = dk.load_source("8,/nonexistent/x.jsonl", j)
    assert r == [] and m["missing"]
    res, labels = dk.analyze({"quality": "7", "fast": "99"}, j)
    assert res["missing_tiers"] == ["fast"] and len(labels) == 1


def test_cli_outputs(tmp_path, capsys):
    q = write(tmp_path / "q.jsonl", [rec("a", True)])
    out, lab = tmp_path / "o.json", tmp_path / "l.jsonl"
    assert dk.main(["--quality", q, "--out-json", str(out), "--emit-dm-v3-labels", str(lab)]) == 0
    assert "| quality |" in capsys.readouterr().out
    assert json.loads(out.read_text())["n_overlap"] == 1
    assert json.loads(lab.read_text().splitlines()[0])["min_cost_role"] == "frontdoor"
