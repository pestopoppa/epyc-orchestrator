import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "memory"))
import calibrate_venn_disjoint as c  # noqa: E402


def _pool(tmp_path, per_suite=30):
    p = tmp_path / "pool.jsonl"
    rows = [{"__pool_metadata__": True}]
    for s in ("a", "b", "c"):
        for i in range(per_suite):
            rows.append({"id": f"{s}{i}", "suite": s, "prompt": f"p {s} {i}",
                         "expected": "x", "scoring_method": "exact_match"})
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def test_reserved_and_disjoint(tmp_path):
    pool = _pool(tmp_path)
    core = tmp_path / "core_x.jsonl"
    core.write_text(json.dumps({"id": "a0", "suite": "a", "prompt": "p a 0"}) + "\n")
    jr = tmp_path / "j.jsonl"
    qh = c.stable_qid("b", "p b 1")
    jr.write_text(json.dumps({"eval_details": {"question_results": [{"question_id": qh}]}}) + "\n")
    ex = c.collect_reserved_eval_ids(pool, [str(tmp_path / "core_*.jsonl")], jr)
    assert {"a0", "b1"} <= ex  # hash id bridged to pool id
    drawn = c.sample_disjoint_pool(pool, ex, n=60, seed=1)
    ids = {c.qid_of(q) for q in drawn}
    assert not ids & ex and len(drawn) == 60
    assert c.sample_disjoint_pool(pool, ex, n=60, seed=1) == drawn


def test_stratified(tmp_path):
    drawn = c.sample_disjoint_pool(_pool(tmp_path), set(), n=30, seed=3)
    counts = {s: sum(q["suite"] == s for q in drawn) for s in "abc"}
    assert counts == {"a": 10, "b": 10, "c": 10}


def test_resume(tmp_path):
    c.append_row(tmp_path, {"question_id": "a1"})
    c.append_row(tmp_path, {"question_id": "a2"})
    assert c.load_done(tmp_path) == {"a1", "a2"}


def test_fit_save_load(tmp_path):
    rng = np.random.default_rng(0)
    n, d = 700, 8
    centers = rng.normal(size=(2, d)).astype(np.float32)
    x, routes, q, g = [], [], [], []
    for i in range(n):
        k = i % 2
        v = centers[k] + 0.1 * rng.normal(size=d).astype(np.float32)
        r = "r0" if i % 3 else "r1"
        x.append(v)
        routes.append(r)
        g.append(f"q{i}")
        q.append(float((k == 0) == (r == "r0")))
    part = {"x": x, "routes": routes, "q": q, "groups": g}
    out = tmp_path / "h.npz"
    m = c.fit_checkpoint([part], out)
    assert m["n_items"] > 0 and isinstance(m["gate_pass"], bool)
    assert out.exists() and Path(str(out) + ".manifest.json").exists()
    from orchestration.repl_memory.venn_bilinear_head import BilinearHead
    head, meta = BilinearHead.load(out)
    assert meta["report"]["gate_pass"] == m["gate_pass"]
    with pytest.raises(ValueError):
        c.fit_checkpoint([{"x": [], "routes": [], "q": [], "groups": []}], out)


def test_exclude_suites(tmp_path):
    pool = _pool(tmp_path)
    cands = c.disjoint_candidates(pool, set(), "a, b")
    assert set(cands) == {"c"}
    drawn = c.sample_disjoint_pool(pool, set(), n=60, seed=1, exclude_suites="b")
    assert {q["suite"] for q in drawn} == {"a", "c"}
    assert c.main(["plan", "--pool", str(pool), "--eval-file", str(tmp_path / "none"),
                   "--journal", str(tmp_path / "nj"), "--exclude-suites", "a,b", "--n", "5"]) == 0


def test_checkpoint_router_compat(tmp_path):
    from src.features import Features, reset_features, set_features
    from orchestration.repl_memory.hybrid_router import HybridRouter

    rng = np.random.default_rng(0)
    d = 8
    centers = rng.normal(size=(2, d)).astype(np.float32)
    x, routes, q, g = [], [], [], []
    for i in range(700):
        k = i % 2
        x.append(centers[k] + 0.1 * rng.normal(size=d).astype(np.float32))
        routes.append("frontdoor:direct,x" if k == 0 else "coder_escalation")
        q.append(1.0)
        g.append(f"q{i}")
    out = tmp_path / "h.npz"
    m = c.fit_checkpoint([{"x": x, "routes": routes, "q": q, "groups": g}], out)
    from orchestration.repl_memory.venn_bilinear_head import BilinearHead
    head, _ = BilinearHead.load(out)
    assert head.state_dim == d == m["input_dim"]
    assert head.options == tuple(m["options"]) == ("coder_escalation", "frontdoor:direct")
    assert head.option_vectors.shape == (2, head.option_dim)

    class R:
        embedder = None

        def update_last_role(self, r):
            pass

    set_features(Features(venn_bilinear_head=True))
    try:
        head.calibrated = True
        r = HybridRouter(retriever=R(), rule_based_router=object(), venn_bilinear_head=head,
                         venn_confidence_threshold=0.0)
        r._live_routing_roles = {"frontdoor", "coder_escalation"}
        got = r._try_venn_bilinear_route({"venn_state_vector": centers[0]})
        assert got in (["frontdoor"], ["coder_escalation"])
    finally:
        reset_features()


def test_fit_drops_rare_normalized_routes(tmp_path):
    rng = np.random.default_rng(42)
    routes = ["a,first"] * 350 + ["b"] * 350 + ["rare,x", "rare,y"]
    part = {"x": rng.normal(size=(len(routes), 8)), "routes": routes,
            "q": [float(i % 2) for i in range(len(routes))],
            "groups": [f"q{i}" for i in range(len(routes))]}
    out = tmp_path / "h.npz"
    manifest = c.fit_checkpoint([part], out, min_route_samples=3)
    assert manifest["options"] == ["a", "b"]
    assert manifest["dropped_rare_routes"] == {"rare": 2}
    assert manifest["n_groups"] == 700
    assert json.loads(Path(str(out) + ".manifest.json").read_text())["dropped_rare_routes"] == {"rare": 2}
    with pytest.raises(ValueError, match="fewer than 2 routes"):
        c.fit_checkpoint([part], out, min_route_samples=351)
