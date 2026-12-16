import importlib.util
import json
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts/benchmark/harness_failure_code_tagger.py"
_spec = importlib.util.spec_from_file_location("hfct", _p)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def q(**kw):
    base = {"suite": "general", "correct": False, "tools_used": 1, "latency_ms": 1000, "route": "coder_escalation"}
    base.update(kw)
    return m.normalize_question_result(base)


def test_premature_conf():
    assert "PREMATURE_SUCCESS_NO_CHECK" in m.tag_item(q(confidence=0.9))


def test_premature_no_tools():
    assert "PREMATURE_SUCCESS_NO_CHECK" in m.tag_item(q(suite="coder", tools_used=0))


def test_stale_edit():
    it = q(tools_called=["edit_file"])
    assert "STALE_OR_UNVERIFIED_EDIT" in m.tag_item(it)
    ok = q(tools_called=["edit_file", "run_tests"])
    assert "STALE_OR_UNVERIFIED_EDIT" not in m.tag_item(ok)


def test_stall():
    assert "LOOP_OR_BUDGET_STALL" in m.tag_item(q(latency_ms=90000))
    assert "LOOP_OR_BUDGET_STALL" in m.tag_item(q(error=True, error_detail="request timed out"))


def test_format():
    assert "FORMAT_OR_CONTRACT_MISMATCH" in m.tag_item(q(error=True, error_detail="parse failure"))


def test_wrong_tier():
    assert "WRONG_TIER_OR_TOOL_UNDERUSE" in m.tag_item(q(suite="agentic", route="frontdoor", tools_used=0))
    assert "WRONG_TIER_OR_TOOL_UNDERUSE" not in m.tag_item(q(suite="agentic", route="coder_escalation", tools_used=0))


def test_context():
    assert "CONTEXT_OVERFLOW_OR_TRUNCATION" in m.tag_item(q(retrieval_compaction={"x": 1}))


def test_correct_not_tagged():
    assert m.tag_item(q(correct=True)) == []


def test_ufh_turns():
    call = {"name": "edit", "args": {"f": 1}}
    tr = {"success": False, "turns": [{"role": "assistant", "text": "done", "tool_calls": [call]}]}
    assert "STALE_OR_UNVERIFIED_EDIT" in m.tag_item(m.normalize_trajectory(tr))
    loop = {"success": False, "events": [{"type": "tool_call", "name": "ls", "args": {}}] * 3}
    assert "LOOP_OR_BUDGET_STALL" in m.tag_item(m.normalize_trajectory(loop))


def _journal(tmp_path):
    rows = [{"eval_details": {"question_results": [q(confidence=0.95, suite="a")] * 3 + [q(suite="b", latency_ms=95000)]}}]
    p = tmp_path / "autopilot_journal_x.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def test_journal_and_ranking(tmp_path):
    r = m.build_receipt([str(_journal(tmp_path)), str(tmp_path / "nope.jsonl")])
    assert r["schema"] == m.SCHEMA and r["total_items_scanned"] == 4
    assert r["inputs"]["missing"]
    rec = r["ranked_fix_recommendations"]
    assert rec[0]["code"] == "PREMATURE_SUCCESS_NO_CHECK" and rec[0]["count"] == 3
    assert [x["count"] for x in rec] == sorted((x["count"] for x in rec), reverse=True)
    assert r["per_suite_top_failure_code"]["b"]["top_code"] == "LOOP_OR_BUDGET_STALL"
    assert "NO_GO" in r["note"]


def test_cli(tmp_path):
    out = tmp_path / "o" / "r.json"
    assert m.main(["--input", str(_journal(tmp_path)), "--output", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["schema"] == "epyc.harness_failure_code_tagger.v1"
    assert d["failure_items_tagged"] == 4
