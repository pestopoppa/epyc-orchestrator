import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
import failure_forensics as ff  # noqa: E402


def _q(route, suite, ok, toks=100, **kw):
    return {"route": route, "suite": suite, "correct": ok, "tokens_generated": toks, "latency_ms": 2000, **kw}


def _row(qs, **det):
    return {"eval_details": {"question_results": qs, "details": det}}


def test_empty_returns_blank():
    assert ff.format_forensics_radar(ff.analyze_recent_trials([{"quality": 1}])) == ""
    assert ff.format_forensics_radar({}) == ""


def test_roles_pathologies_hints():
    qs = [_q("architect_general", "gpqa", False)] * 5 + [
        _q("frontdoor", "math", True),
        _q("frontdoor", "math", False, toks=0),
        _q("frontdoor", "math", False, toks=9000),
        _q("proactive_delegation", "long_context", False),
        _q("frontdoor", "x", False, error=True, error_detail="tool timeout", disposition="scoring_failed"),
    ]
    rep = ff.analyze_recent_trials(
        [_row(qs, think_leak_telemetry={"n_stray_think_close": 2}, eval_client_transport_timeout_count=1)]
    )
    p = rep["pathologies"]
    assert p["orphan_think_leaks"] == 2 and p["empty_answers"] == 1
    assert p["length_truncations"] == 1 and p["timeouts"] == 2 and p["tool_errors"] == 1
    assert p["long_context_delegation_fails"] == 1
    assert rep["per_role"]["architect_general"]["accuracy_pct"] == 0.0
    assert any("architect_synthesis" in h for h in rep["actionable_hints"])
    out = ff.format_forensics_radar(rep)
    assert out.startswith("## Failure Forensics Radar") and len(out.splitlines()) <= 15
    assert out == ff.format_forensics_radar(rep)


def test_window_and_cli(tmp_path, capsys):
    import json
    j = tmp_path / "j.jsonl"
    j.write_text("\n".join(json.dumps(_row([_q("frontdoor", "s", i == 0)])) for i in range(5)) + "\n")
    assert ff.analyze_recent_trials([_row([_q("frontdoor", "s", True)])] * 5, window=2)["window"] == 2
    assert ff.main(["--journal", str(j), "--window", "2"]) == 0
    assert "Failure Forensics Radar" in capsys.readouterr().out
