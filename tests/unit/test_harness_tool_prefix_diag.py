import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "analysis" / "harness_tool_prefix_diag.py"
_spec = importlib.util.spec_from_file_location("harness_tool_prefix_diag", SCRIPT)
diag = importlib.util.module_from_spec(_spec)
sys.modules["harness_tool_prefix_diag"] = diag
_spec.loader.exec_module(diag)


def _session(msgs, **kw):
    return {"session_id": "s", "messages": msgs, **kw}


BASE = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q1"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f"}}]},
    {"role": "tool", "tool_call_id": "1", "content": "result" * 20},
    {"role": "assistant", "content": "done"},
]


def test_tool_share_no_tools_is_zero():
    r = diag.analyze_session(_session([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]))
    assert r["tool_share"] == 0.0
    assert r["total_chars"] > 0


def test_tool_share_counts_defs_calls_results():
    plain = diag.analyze_session(_session(BASE))
    with_defs = diag.analyze_session(_session(BASE, tools=[{"name": "f", "description": "x" * 100}]))
    assert 0 < plain["tool_share"] < 1
    assert with_defs["tool_share"] > plain["tool_share"]
    assert with_defs["tool_tokens_est"] > plain["tool_tokens_est"]


def test_containment_hit_append_only():
    r = diag.analyze_session(_session(BASE))
    assert r["turn_pairs"] == 1
    assert r["containment_hit"] == 1.0


def test_containment_cache_busting_mutation():
    # explicit snapshots: second prompt rewrites the system message
    p1 = [{"role": "system", "content": "sys t=1"}, {"role": "user", "content": "a"}]
    p2 = [{"role": "system", "content": "sys t=2"}, {"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    r = diag.analyze_session({"prompts": [p1, p2]})
    assert r["containment_hit"] == 0.0


def test_containment_tools_change_busts():
    rec = {"prompts": [[{"role": "user", "content": "a"}], [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]]}
    assert diag.analyze_session(rec)["containment_hit"] == 1.0


def test_single_turn_has_no_containment():
    r = diag.analyze_session(_session([{"role": "user", "content": "hi"}]))
    assert r["containment_hit"] is None


def test_prefix_cache_metadata():
    r = diag.analyze_session(_session(BASE, prefix_cache={"cached_tokens": 50, "prompt_tokens": 100}))
    assert r["reported_cache_ratio"] == 0.5


def test_empty_and_malformed_lines():
    good = json.dumps(_session(BASE))
    rep = diag.analyze_lines(["", "{not json", "[1,2]", good, "   "])
    assert rep["malformed_lines"] == 2
    assert rep["empty_lines"] == 2
    assert rep["aggregate"]["sessions"] == 1


def test_empty_input_aggregate():
    rep = diag.analyze_lines([])
    assert rep["aggregate"]["tool_share"] == 0.0
    assert rep["aggregate"]["containment_hit"] is None


def test_aggregate_weighted_and_deterministic():
    lines = [json.dumps(_session(BASE)), json.dumps({"prompts": [[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]]})]
    a, b = diag.analyze_lines(lines), diag.analyze_lines(lines)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["aggregate"]["turn_pairs"] == 2
    assert a["aggregate"]["containment_hit"] == 0.5


def test_cli_roundtrip(tmp_path):
    inp = tmp_path / "t.jsonl"
    out = tmp_path / "o.json"
    inp.write_text(json.dumps(_session(BASE)) + "\nbad\n")
    p = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(inp), "--output", str(out), "--json"],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == json.loads(out.read_text())
    assert json.loads(out.read_text())["malformed_lines"] == 1


def test_cli_missing_input(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPT), "--input", str(tmp_path / "nope")], capture_output=True, text=True)
    assert p.returncode == 2
