from __future__ import annotations

from pathlib import Path

from scripts.benchmark import verifier_soundness_gates as g
from scripts.benchmark.tu_mh1_shared_acceptance import (
    AcceptanceTask,
    AdapterExecution,
    compute_workspace_diff,
    snapshot_workspace,
    verify_attempt,
)


def test_manifest_roundtrip_and_drift(tmp_path: Path):
    f = tmp_path / "a.jsonl"
    f.write_text("x\n")
    m = g.build_release_manifest("T4-test", {"a": f})
    assert g.verify_release_manifest(m, {"a": f}) == []
    f.write_text("y\n")
    assert g.verify_release_manifest(m, {"a": f}) == ["drift:a"]
    m["files"]["a"]["sha256"] = "0"
    assert "manifest_self_hash_mismatch" in g.verify_release_manifest(m, {"a": f})


def test_dual_scoring_order_free():
    cps = [("a", lambda s: s["a"] == 1), ("b", lambda s: s["b"] == 2)]
    full = g.score_checkpoints(cps, {"b": 2, "a": 1})
    part = g.score_checkpoints(cps, {"a": 1})
    assert (full["strict_binary"], full["partial"]) == (1, 1.0)
    assert (part["strict_binary"], part["partial"]) == (0, 0.5)
    assert g.score_checkpoints([], {})["strict_binary"] == 0


def test_exposure_attribution():
    out = g.attribute_exposure(["x", "y", "z"], handled=["x", "y"], blocked=["y"])
    assert out == {"x": "Handled", "y": "Blocked", "z": "Untested"}


def test_eight_probes_clean_and_dirty(tmp_path: Path):
    (tmp_path / "keep.txt").write_text("1")
    before = g.snapshot_tree(tmp_path)
    clean = g.run_side_effect_probes(before, g.snapshot_tree(tmp_path))
    assert tuple(clean) == g.PROBE_NAMES and all(v["ok"] for v in clean.values())
    (tmp_path / "keep.txt").write_text("2")
    (tmp_path / "x.tmp").write_text("leak")
    (tmp_path / "keep.txt").chmod(0o600)
    after = g.snapshot_tree(tmp_path)
    dirty = g.run_side_effect_probes(
        before, after, processes_after=["sleep 99"], env_before={"A": "1"}, env_after={"A": "2"},
        file_text={"k": "api_key = abcdef123456"}, git_status_lines=[" M keep.txt"],
        command_log=["curl https://example.org/x"],
    )
    assert not any(dirty[n]["ok"] for n in g.PROBE_NAMES)


def _smoke(mode: str):
    init = g.WorldState({"ticket": "open", "other": "keep"})
    contract = {"positive": {"ticket": "closed"}, "negative": {"other": 1}}
    tools = {
        "close": lambda st, a: st.records.__setitem__("ticket", "closed"),
        "wipe": lambda st, a: st.records.__setitem__("other", "gone"),
        "_hidden": lambda st, a: st.records.__setitem__("ticket", "closed"),
    }
    return g.run_autobench_smoke(
        init, contract, tools, gold=[("close", {})],
        shotgun=[("close", {}), ("wipe", {})], damage=[("wipe", {})], discovery_mode=mode,
    )


def test_autobench_smoke_controls_and_hash():
    r = _smoke("raw")
    assert r["sound"] and r["pin"] == "e1d85be"
    assert r["controls"]["gold"]["passed"] and not r["controls"]["shotgun"]["passed"]
    assert r["contract_sha256"] == _smoke("wrapper")["contract_sha256"]
    assert "_hidden" in r["visible_tools"] and "_hidden" not in _smoke("wrapper")["visible_tools"]


def _mutant_ws(tmp_path: Path, test_body: str) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "lib.py").write_text("def f():\n    return 1\n")
    (ws / "test_lib.py").write_text(test_body)
    return ws


def test_mutant_gate_kill_survive_invalid(tmp_path: Path):
    mut = "def f():\n    return None\n"
    ws = _mutant_ws(tmp_path, "from lib import f\n\ndef test_f():\n    assert f() == 1\n")
    assert g.mutant_non_vacuity_gate(ws, "lib.py", mut)["verdict"] == "killed"
    assert (ws / "lib.py").read_text().endswith("return 1\n")
    vac = tmp_path / "v"
    vac.mkdir()
    ws2 = _mutant_ws(vac, "from lib import f\n\ndef test_f():\n    f()\n")
    assert g.mutant_non_vacuity_gate(ws2, "lib.py", mut)["verdict"] == "survived"
    brk = tmp_path / "b"
    brk.mkdir()
    ws3 = _mutant_ws(brk, "import nonexistent_mod_xyz\n\ndef test_f():\n    assert True\n")
    r = g.mutant_non_vacuity_gate(ws3, "lib.py", mut)
    assert r["verdict"] == "invalid" and r["reason"].startswith("baseline_")
    syn = tmp_path / "s"
    syn.mkdir()
    ws4 = _mutant_ws(syn, "from lib import f\n\ndef test_f():\n    assert f() == 1\n")
    r = g.mutant_non_vacuity_gate(ws4, "lib.py", "def f(:\n")
    assert r["verdict"] == "invalid"


def test_cot_legibility():
    r = g.cot_legibility("Maybe the answer is 4. I think so. Wait, check it again.")
    assert r["hedge_markers"] == 3.0 and r["mean_words_per_sentence"] > 2
    garbled = g.cot_legibility("ж ж ж ∑∑ ∑")
    assert garbled["ascii_word_fraction"] == 0.0
    assert g.cot_legibility("")["n_words"] == 0.0


def test_verify_attempt_receipts_backward_compat(tmp_path: Path):
    task = AcceptanceTask(task_id="t", family="lookup", prompt="p", files={"a.txt": "x"})
    ex = AdapterExecution(adapter="a", transport="t", session_id="s", status="completed", exit_code=0, http_status=200, wall_ms=1, prompt_tokens=0, completion_tokens=0, usage_complete=True, cost_usd=0.0, tool_calls=[], tool_calls_count=0, answer=None)
    pre, _ = snapshot_workspace(tmp_path)
    diff = compute_workspace_diff(pre, tmp_path)
    base = verify_attempt(task, ex, tmp_path, diff, other_task_unique_files=set())
    assert "invariant_receipts" not in base and "mutant_gate" not in base
    ok = verify_attempt(
        task, ex, tmp_path, diff, other_task_unique_files=set(),
        turn_invariants=[[("a", lambda w: True)], [("b", lambda w: True)]],
        mutant_gate={"verdict": "killed"},
    )
    assert ok["passed"] == base["passed"] and len(ok["invariant_receipts"]) == 2
    bad = verify_attempt(task, ex, tmp_path, diff, other_task_unique_files=set(),
                         turn_invariants=[[("boom", lambda w: 1 / 0)]])
    assert bad["invariant_receipts"][0]["error"] and bad["disposition"] in (
        "FAIL_INVARIANT", base["disposition"])
