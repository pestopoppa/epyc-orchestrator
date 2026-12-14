"""Wave B: read-time era decay, EG2 threshold, seed CLI helpers."""
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from orchestration.repl_memory.retriever import TwoPhaseRetriever


def _r(**kw):
    cfg = dict(era_decay_half_life_days=0.0, era_model_mismatch_penalty=0.0,
               era_current_model_id="", eg2_min_similarity=None, eg2_dim=256,
               min_similarity=0.5)
    cfg.update(kw)
    r = TwoPhaseRetriever.__new__(TwoPhaseRetriever)
    r.config = SimpleNamespace(**cfg)
    return r


def _m(age_days, q=0.827, model_id=None):
    t = datetime.now(timezone.utc) - timedelta(days=age_days)
    return SimpleNamespace(updated_at=t, created_at=t, model_id=model_id)


def test_disabled_is_noop():
    assert _r()._era_adjusted_q(_m(100), 0.827) == 0.827


def test_decay_shrinks_old_not_fresh():
    r = _r(era_decay_half_life_days=63.0)
    old = r._era_adjusted_q(_m(25), 0.827)
    assert 0.74 < old < 0.76
    assert r._era_adjusted_q(_m(0), 0.827) > 0.82
    assert old < r._era_adjusted_q(_m(1), 0.9)


def test_model_mismatch_penalty():
    r = _r(era_model_mismatch_penalty=0.5, era_current_model_id="v13.1")
    assert abs(r._era_adjusted_q(_m(0, model_id=None), 0.8) - 0.65) < 1e-6
    assert r._era_adjusted_q(_m(0, model_id="v13.1"), 0.8) == 0.8


def test_eg2_threshold_only_for_256d():
    r = _r(eg2_min_similarity=0.3)
    assert r._effective_min_similarity(np.zeros(256)) == 0.3
    assert r._effective_min_similarity(np.zeros(1024)) == 0.5


def test_cli_percentiles():
    p = Path(__file__).resolve().parents[2] / "scripts/memory/seed_v13p1_episodic.py"
    spec = importlib.util.spec_from_file_location("seed13", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rep = mod.percentile_report(list(np.linspace(0, 1, 101)))
    assert rep["p50"] == 0.5 and set(rep) == {f"p{x}" for x in mod.PERCENTILES}
    assert mod.recommend_threshold(rep) == 0.25


def test_join_tasks_progress_schema(tmp_path):
    import json
    p = Path(__file__).resolve().parents[2] / "scripts/memory/seed_v13p1_episodic.py"
    spec = importlib.util.spec_from_file_location("seed13b", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ev = [
        {"event_type": "task_started", "task_id": "a", "data": {"objective": "do x", "task_type": "chat"}},
        {"event_type": "routing_decision", "task_id": "a", "data": {"routing": ["coder"]}},
        {"event_type": "task_completed", "task_id": "a", "outcome": "success", "data": {"producer_role": "coder"}},
        {"event_type": "task_started", "task_id": "b", "data": {"objective": "do y"}},
        {"event_type": "task_failed", "task_id": "b", "outcome": "failure", "data": {}},
        {"event_type": "task_started", "task_id": "c", "data": {"objective": "orphan"}},
    ]
    f = tmp_path / "l.jsonl"
    f.write_text("\n".join(json.dumps(e) for e in ev) + "\nnot json\n")
    rows = mod.join_tasks(f)
    assert [mod.initial_q(r) for r in rows] == [0.85, 0.25]
    assert rows[0]["routing"] == ["coder"] and rows[0]["producer_role"] == "coder"
    assert len(list(mod.iter_log(f))) == 3


# ---- seed-graded / benchmark-venn ------------------------------------------
import hashlib
import json
import sqlite3


def _mod(name):
    p = Path(__file__).resolve().parents[2] / "scripts/memory/seed_v13p1_episodic.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _journal(tmp_path, trials):
    f = tmp_path / "j.jsonl"
    f.write_text("\n".join(json.dumps(
        {"trial_id": tid, "eval_details": {"question_results": qrs}}) for tid, qrs in trials) + "\n")
    return f


def _qr(qid, route, correct, lat=0, **kw):
    return {"question_id": qid, "qid": qid, "suite": "general", "route": route,
            "correct": correct, "latency_ms": lat, **kw}


def test_graded_q_bimodal():
    m = _mod("sg1")
    assert m.graded_q(False, 10) == 0.15
    assert abs(m.graded_q(True, 0) - 0.95) < 1e-9
    assert abs(m.graded_q(True, 30000) - 0.90) < 1e-9
    assert abs(m.graded_q(True, 10 ** 7) - 0.85) < 1e-9
    assert m.graded_q(True, None) == 0.85


def test_load_graded_dedup_skip_and_summary(tmp_path):
    m = _mod("sg2")
    j = _journal(tmp_path, [
        (1515, [_qr("old", "frontdoor", True)]),  # below min-trial
        (1516, [_qr("a", "frontdoor", True, 0), _qr("b", "coder", False),
                _qr("c", "", True), _qr("d", "coder", True, infra_failed=True),
                {"qid": "e", "route": "coder", "correct": True, "suite": "s"}]),
        (1517, [_qr("a", "frontdoor", False)]),
    ])
    g = m.load_graded(j, 1516, {"a": "prompt A"})
    rows = {(r["question_id"], r["route"]): r for r in g["rows"]}
    assert set(rows) == {("a", "frontdoor"), ("b", "coder"), ("e", "coder")}
    a = rows[("a", "frontdoor")]
    assert a["n_obs"] == 2 and a["win_rate"] == 0.5 and abs(a["q"] - (0.95 + 0.15) / 2) < 1e-9
    assert a["prompt"] == "prompt A" and a["resolved"]
    assert rows[("b", "coder")]["prompt"] == "general: b" and not rows[("b", "coder")]["resolved"]
    s = m.graded_summary(g)
    assert s["unique_question_route_pairs"] == 3 and s["total_graded_rows"] == 4
    assert s["skipped_rows"] == 2
    assert s["q_le_0.3"] == 1 and s["q_ge_0.7"] == 1
    assert abs(s["resolved_prompt_pct"] - 33.33) < 0.01
    assert s["per_route"]["coder"]["n"] == 2


def test_prompt_pool_lookup_by_id_and_qid(tmp_path):
    m = _mod("sg3")
    pool = tmp_path / "pool.jsonl"
    h = hashlib.sha1("math\x00what is 2+2".encode()).hexdigest()[:16]
    pool.write_text(json.dumps({"__pool_metadata__": True}) + "\n"
                    + json.dumps({"id": "q1", "suite": "math", "prompt": "what is 2+2"}) + "\n"
                    + "garbage\n" + json.dumps({"id": "q2", "suite": "x", "prompt": ""}) + "\n")
    idx = m.load_prompt_pool(str(pool))
    assert idx["q1"] == "what is 2+2" and idx[h] == "what is 2+2" and "q2" not in idx
    assert m.load_prompt_pool(str(tmp_path / "missing.jsonl")) == {}


def test_seed_graded_dry_run_and_main(tmp_path, capsys):
    m = _mod("sg4")
    j = _journal(tmp_path, [(1600, [_qr("a", "frontdoor", True), _qr("b", "coder", False)])])
    rc = m.main(["seed-graded", "--journal", str(j), "--pool", str(tmp_path / "none"),
                 "--store-dir", str(tmp_path / "s")])
    out = capsys.readouterr().out
    assert rc == 0 and "dry-run" in out and '"unique_question_route_pairs": 2' in out
    assert not (tmp_path / "s").exists()
    assert m.main(["seed-graded", "--journal", str(tmp_path / "nope")]) == 2


def test_neutralize_transport_seeded_sqlite(tmp_path):
    m = _mod("sg5")
    db = tmp_path / "episodic.db"
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE memories (id TEXT, q_value REAL, model_id TEXT)")
    con.executemany("INSERT INTO memories VALUES (?,?,?)",
                    [("1", 0.85, "v13.1"), ("2", 0.85, "v13.1"), ("3", 0.95, "v13.1-graded")])
    con.commit()
    con.close()
    assert m.neutralize_transport_seeded(tmp_path) == 2
    con = sqlite3.connect(str(db))
    rows = dict(con.execute("SELECT id, q_value FROM memories").fetchall())
    con.close()
    assert rows == {"1": 0.5, "2": 0.5, "3": 0.95}


def test_auroc():
    m = _mod("sg6")
    assert m._auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0])) == 1.0
    assert m._auroc(np.array([0.5, 0.5]), np.array([1, 0])) == 0.5


def test_benchmark_venn_synthetic_256d():
    m = _mod("sg7")
    rng = np.random.default_rng(0)
    n = 640
    x = rng.normal(size=(n, 256)).astype(np.float32)
    routes = ["frontdoor" if i % 2 else "coder" for i in range(n)]
    w = rng.normal(size=256)
    q = np.where((x @ w > 0) == (np.arange(n) % 2 == 1), 0.9, 0.15)
    groups = np.array([f"q{i // 2}" for i in range(n)], dtype=object)
    res = m.venn_benchmark(x, routes, q, groups, bootstrap_repeats=20)
    assert set(res) == {"n_items", "grouped_cv_ece", "ece_upper_bound", "auroc",
                        "awr_vs_knn", "gate_pass"}
    assert res["n_items"] > 0 and 0.0 <= res["grouped_cv_ece"] <= 1.0
    assert res["gate_pass"] == (res["n_items"] >= 500 and res["ece_upper_bound"] <= 0.05)


def _fake_embedder(monkeypatch, dim=16):
    import orchestration.repl_memory.embedder as emb

    class _E:
        def __init__(self, *a, **k):
            pass

        def embed_text(self, text, side=None):
            r = np.random.default_rng(abs(hash(text)) % (2**32))
            return r.normal(size=dim).astype(np.float32)

    monkeypatch.setattr(emb, "TaskEmbedder", _E)


def _seed_args(m, j, store, **kw):
    return ["seed-graded", "--journal", str(j), "--pool", str(store.parent / "none"),
            "--store-dir", str(store), "--dim", "16", "--apply", *kw.get("extra", [])]


def test_seed_graded_idempotent_upsert(tmp_path, monkeypatch, capsys):
    m = _mod("sg8")
    _fake_embedder(monkeypatch)
    store = tmp_path / "s"
    j = _journal(tmp_path, [(1600, [_qr("a", "frontdoor", True), _qr("b", "coder", False)])])
    assert m.main(_seed_args(m, j, store)) == 0
    assert '"inserted": 2' in capsys.readouterr().out
    j2 = _journal(tmp_path, [(1601, [_qr("a", "frontdoor", False), _qr("b", "coder", False),
                                     _qr("c", "coder", True)])])
    assert m.main(_seed_args(m, j2, store)) == 0
    assert '"inserted": 1, "updated": 2' in capsys.readouterr().out
    con = sqlite3.connect(str(store / "episodic.db"))
    rows = con.execute("SELECT action, q_value, update_count FROM memories").fetchall()
    con.close()
    assert len(rows) == 3
    assert sorted(r[2] for r in rows) == [0, 1, 1]


def test_benchmark_venn_dedups_by_question_route(tmp_path, monkeypatch, capsys):
    m = _mod("sg9")
    from types import SimpleNamespace as NS

    class _S:
        def __init__(self, *a, **k):
            pass

        def get_all_memories(self, include_embeddings=False):
            e = np.ones(16, dtype=np.float32)
            return [NS(id=f"i{i}", model_id="mm", embedding=e, action="coder", q_value=0.1 * i,
                       context={"question_id": "q", "task_type": "t"}, updated_at=f"2026-01-0{i}",
                       created_at="") for i in range(1, 4)]

    import orchestration.repl_memory.episodic_store as es
    monkeypatch.setattr(es, "EpisodicStore", _S)
    seen = {}

    def fake(x, routes, q, groups, **kw):
        seen["q"] = list(q)
        return {"n_items": len(q)}

    monkeypatch.setattr(m, "venn_benchmark", fake)
    a = m.argparse.Namespace(store_dir=str(tmp_path), dim=16, model_id="mm", journal=None,
                             min_trial=0, group_by="question")
    assert m.cmd_benchmark_venn(a) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["raw_rows"] == 3 and out["dedup_rows"] == 1 and seen["q"] == [0.30000000000000004]
