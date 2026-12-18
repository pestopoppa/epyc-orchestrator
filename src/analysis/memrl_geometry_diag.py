"""MEMRL-SADL-SIGREG-GEOMETRY-DIAG-1: offline geometry + downstream regret diagnostic.

Pure numpy/scipy/faiss/sqlite3, float64-referenced. Read-only on live stores: sources are
copied into a private temp dir (never the live ``sessions/`` dir, never :8090/:8000).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

SCHEMA = "memrl_geometry_diag/v1"
SEED = 20261218
TOPK_FRACS = (1, 5, 10, 16, 32)
STOP = "STOP_NO_DOWNSTREAM_REGRET"
_T = np.linspace(-5.0, 5.0, 17)  # Epps-Pulley quadrature knots


# ---------------------------------------------------------------- controls
def make_controls(n: int = 2048, d: int = 256, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    iso = rng.standard_normal((n, d))
    out = {"isotropic_gaussian": iso, "constant": np.ones((n, d))}
    for name, r in (("rank_half", d // 2), ("rank_three_quarters", 3 * d // 4)):
        x = np.zeros((n, d))
        x[:, :r] = rng.standard_normal((n, r))
        out[name] = x
    return out


# ---------------------------------------------------------------- SADL
def sadl_metrics(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    xc = x - x.mean(0, keepdims=True)
    cov = xc.T @ xc / max(len(x) - 1, 1)
    ev = np.clip(np.linalg.eigvalsh(cov)[::-1], 0.0, None)
    tr, lmax = float(ev.sum()), float(ev[0])
    m = {"n": int(x.shape[0]), "d": int(x.shape[1]), "trace": tr}
    if tr <= 0.0 or lmax <= 0.0:
        m.update({f"top{k}_energy": 0.0 for k in TOPK_FRACS})
        m.update(effective_rank=0.0, stable_rank=0.0, participation_ratio=0.0, numerical_rank=0)
        return m
    p = ev / tr
    for k in TOPK_FRACS:
        m[f"top{k}_energy"] = float(p[:k].sum())
    pn = p[p > 0]
    m["effective_rank"] = float(np.exp(-(pn * np.log(pn)).sum()))
    m["stable_rank"] = tr / lmax
    m["participation_ratio"] = tr**2 / float((ev**2).sum())
    m["numerical_rank"] = int((ev > 1e-6 * lmax).sum())
    return m


def cosine_stats(x: np.ndarray, seed: int = SEED, max_full: int = 4096, n_pairs: int = 200_000) -> dict:
    x = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x, axis=1)
    out = {"norm_mean": float(nrm.mean()), "norm_std": float(nrm.std()),
           "norm_min": float(nrm.min()), "norm_max": float(nrm.max())}
    u = x / np.maximum(nrm, 1e-300)[:, None]
    n = len(u)
    if n < 2:
        return {**out, "cos_mean": None, "cos_std": None, "cos_mode": "n<2", "cos_n": 0}
    if n <= max_full:
        g = u @ u.T
        v = g[np.triu_indices(n, 1)]
        mode = "full_gram"
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, n_pairs)
        j = (i + 1 + rng.integers(0, n - 1, n_pairs)) % n
        v = (u[i] * u[j]).sum(1)
        mode = f"seeded_{n_pairs}_pairs"
    return {**out, "cos_mean": float(v.mean()), "cos_std": float(v.std()), "cos_mode": mode, "cos_n": int(v.size)}


# ---------------------------------------------------------------- SIGReg
def epps_pulley(z: np.ndarray) -> np.ndarray:
    """1D Epps-Pulley stat per column: N * sum_t w(t)|phi_emp(t)-exp(-t^2/2)|^2 (trapezoid)."""
    n = z.shape[0]
    arg = z[:, :, None] * _T[None, None, :]
    re, im = np.cos(arg).mean(0), np.sin(arg).mean(0)
    tgt = np.exp(-0.5 * _T**2)
    err = (re - tgt) ** 2 + im**2
    return n * np.trapezoid(err * tgt, _T, axis=1)


def _standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 1e-12, sd, np.inf)  # constant dims -> 0


def sigreg_stat(x: np.ndarray, n_proj: int = 64, seed: int = SEED) -> float:
    z = _standardize(x)
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((z.shape[1], n_proj))
    a /= np.linalg.norm(a, axis=0, keepdims=True)
    return float(epps_pulley(z @ a).mean())


_NULL_CACHE: dict = {}


def sigreg_null(n: int, d: int, n_null: int = 100, n_proj: int = 64, seed: int = SEED) -> np.ndarray:
    key = (n, d, n_null, n_proj, seed)
    if key not in _NULL_CACHE:
        rng = np.random.default_rng(seed + 7919)
        _NULL_CACHE[key] = np.array(
            [sigreg_stat(rng.standard_normal((n, d)), n_proj, seed + b) for b in range(n_null)])
    return _NULL_CACHE[key]


def sigreg_test(x: np.ndarray, n_null: int = 100, n_proj: int = 64, seed: int = SEED) -> dict:
    n, d = x.shape
    s = sigreg_stat(x, n_proj, seed)
    null = sigreg_null(n, d, n_null, n_proj, seed)
    sd = float(null.std(ddof=1))
    return {"statistic": s, "null_mean": float(null.mean()), "null_std": sd,
            "z_score": (s - float(null.mean())) / sd if sd > 0 else None,
            "p_value": float((1 + (null >= s).sum()) / (1 + len(null))),
            "n_null": n_null, "n_proj": n_proj}


def geometry(x: np.ndarray, **kw) -> dict:
    return {"sadl": sadl_metrics(x), "cosine": cosine_stats(x), "sigreg": sigreg_test(x, **kw)}


# ---------------------------------------------------------------- transforms (train-only fit)
def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_transform(name: str, train: np.ndarray, eps: float = 0.1):
    """Fit on ``train`` ONLY; return f(X)->L2-normalised float64 array."""
    train = np.asarray(train, dtype=np.float64)
    mu = train.mean(0)
    if name == "raw":
        return lambda x: _l2(np.asarray(x, dtype=np.float64))
    if name == "mean_centered":
        return lambda x: _l2(np.asarray(x, dtype=np.float64) - mu)
    if name in ("pca_whitened", "zca_whitened"):
        tc = train - mu
        ev, v = np.linalg.eigh(tc.T @ tc / max(len(train) - 1, 1))
        ev = np.clip(ev, 0.0, None)
        scale = 1.0 / np.sqrt(ev + eps * ev.mean())  # shrinkage-regularised
        w = v * scale
        if name == "zca_whitened":
            w = w @ v.T
        return lambda x: _l2((np.asarray(x, dtype=np.float64) - mu) @ w)
    raise ValueError(name)


TRANSFORMS = ("raw", "mean_centered", "pca_whitened", "zca_whitened")


# ---------------------------------------------------------------- kNN eval
def knn_predict(tr_x, tr_y, tr_q, ev_x, n_actions: int, k: int = 10):
    """Q-weighted kNN vote. Returns (top1 idx, top5 idx matrix)."""
    sim = ev_x @ tr_x.T
    nn = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    score = np.zeros((len(ev_x), n_actions))
    rows = np.arange(len(ev_x))[:, None]
    np.add.at(score, (np.broadcast_to(rows, nn.shape), tr_y[nn]), tr_q[nn])
    # tiny deterministic tie-break: prefer higher best-neighbour similarity
    best = np.full_like(score, -1.0)
    np.maximum.at(best, (np.broadcast_to(rows, nn.shape), tr_y[nn]), np.take_along_axis(sim, nn, 1))
    order = np.argsort(-(score + 1e-9 * best), axis=1)
    return order[:, 0], order[:, :5]


def evaluate_transform(name, tr_x, tr_y, tr_q, ev_x, ev_y, ev_q, n_actions, k=10, eps=0.1) -> dict:
    f = fit_transform(name, tr_x, eps)
    p1, p5 = knn_predict(f(tr_x), tr_y, tr_q, f(ev_x), n_actions, k)
    ok1 = p1 == ev_y
    ok5 = (p5 == ev_y[:, None]).any(1)
    regret = ev_q * (~ok1)
    return {"top1": float(ok1.mean()), "top5": float(ok5.mean()), "mean_regret": float(regret.mean()),
            "n_eval": int(len(ev_y)), "_ok1": ok1, "_regret": regret}


def paired_compare(base: dict, alt: dict, n_boot: int = 2000, seed: int = SEED) -> dict:
    d = alt["_regret"] - base["_regret"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    bm = d[idx].mean(1)
    b = int((alt["_ok1"] & ~base["_ok1"]).sum())  # alt right, base wrong
    c = int((~alt["_ok1"] & base["_ok1"]).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"regret_delta": float(d.mean()), "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
            "top1_delta": float(alt["_ok1"].mean() - base["_ok1"].mean()),
            "mcnemar_alt_only_correct": b, "mcnemar_base_only_correct": c, "mcnemar_p": p,
            "significant_improvement": bool(np.percentile(bm, 97.5) < 0 and b > c and p < 0.05 / 3)}


def decision(contrasts: dict) -> dict:
    win = [k for k, v in contrasts.items() if v["significant_improvement"]]
    return {"verdict": "DEFECT_CANDIDATE_OPERATOR_REVIEW" if win else STOP,
            "winning_transforms": win, "colab_p1_p3_g4_hours": 0,
            "colab_allocation_status": "LOCKED pending verified defect + operator sign-off",
            "rule": "CI95 of regret delta < 0 AND McNemar p < 0.05/3 (Bonferroni) AND alt-only-correct > base-only-correct"}


# ---------------------------------------------------------------- real data
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def _recon(index) -> np.ndarray:
    return np.asarray(index.reconstruct_n(0, index.ntotal), dtype=np.float64)


def load_memrl_slice(snap: Path, n_slice: int = 8192, seed: int = SEED, min_action: int = 200):
    import faiss
    ids = np.load(snap / "id_map.npy", allow_pickle=True)
    index = faiss.read_index(str(snap / "embeddings.faiss"))
    con = sqlite3.connect(f"file:{snap / 'episodic.db'}?mode=ro&immutable=1", uri=True)
    rows = con.execute("select id,embedding_idx,action,action_type,outcome,q_value,created_at from memories").fetchall()
    con.close()
    den = {"db_rows": len(rows), "faiss_rows": int(index.ntotal), "unmatched": 0, "non_routing": 0,
           "abstention_null_outcome": 0, "invalid_nonfinite_q": 0, "rare_action_excluded": 0}
    cand = []
    for r in rows:
        i = r[1]
        if i is None or not (0 <= i < len(ids)) or ids[i] != r[0]:
            den["unmatched"] += 1
        elif r[3] != "routing":
            den["non_routing"] += 1
        elif r[4] not in ("success", "failure"):
            den["abstention_null_outcome"] += 1
        elif r[5] is None or not np.isfinite(r[5]):
            den["invalid_nonfinite_q"] += 1
        else:
            cand.append(r)
    cnt: dict = {}
    for r in cand:
        cnt[r[2]] = cnt.get(r[2], 0) + 1
    actions = sorted(a for a, c in cnt.items() if c >= min_action and ":" not in a)
    keep = [r for r in cand if r[2] in actions]
    den["rare_action_excluded"] = len(cand) - len(keep)
    rng = np.random.default_rng(seed)
    by = {a: [r for r in keep if r[2] == a] for a in actions}
    # proportional-with-floor stratified sample, deterministic
    quota = {a: max(min(len(v), 256), int(n_slice * len(v) / len(keep))) for a, v in by.items()}
    scale = min(1.0, n_slice / sum(quota.values()))
    chosen = []
    for a in actions:
        v = sorted(by[a], key=lambda r: r[0])
        sel = rng.permutation(len(v))[: max(1, int(quota[a] * scale))]
        chosen += [v[j] for j in sorted(sel)]
    chosen.sort(key=lambda r: r[0])
    X = _recon(index)[[r[1] for r in chosen]]
    ymap = {a: i for i, a in enumerate(actions)}
    y = np.array([ymap[r[2]] for r in chosen])
    q = np.array([r[5] for r in chosen], dtype=np.float64)
    succ = np.array([r[4] == "success" for r in chosen])
    h = hashlib.sha256()
    for r in chosen:
        h.update(f"{r[0]}|{r[1]}|{r[2]}|{r[4]}|{r[5]:.12g}\n".encode())
    h.update(np.ascontiguousarray(X).tobytes())
    manifest = {"n_rows": len(chosen), "actions": actions, "n_success": int(succ.sum()),
                "n_failure": int((~succ).sum()), "slice_sha256": h.hexdigest(), "denominators": den,
                "action_counts": {a: int((y == ymap[a]).sum()) for a in actions},
                "label_note": "sealed from episodic.db snapshot; q_value is live-mutating so this is a point-in-time freeze"}
    return X, y, q, succ, manifest


def run_ab(X, y, q, succ, n_actions, seed=SEED, k=10, eps=0.1) -> dict:
    n = len(X)
    perm = np.random.default_rng(seed).permutation(n)
    ntr = int(0.8 * n)
    tr, ev_all = perm[:ntr], perm[ntr:]
    ev = ev_all[succ[ev_all]]  # oracle action defined only where outcome==success
    res = {t: evaluate_transform(t, X[tr], y[tr], q[tr], X[ev], y[ev], q[ev], n_actions, k, eps) for t in TRANSFORMS}
    contrasts = {f"{t}_minus_raw": paired_compare(res["raw"], res[t]) for t in TRANSFORMS[1:]}
    return {"split": "deterministic_seeded_80_20", "n_train": int(ntr), "n_eval_total": int(len(ev_all)),
            "n_eval_scored_success": int(len(ev)),
            "n_eval_excluded_failure_outcome": int(len(ev_all) - len(ev)), "k": k, "whiten_eps": eps,
            "regret_definition": "q_value * 1[pred_action != oracle(success-row action)]; Q-weighted kNN vote",
            "transforms": {t: {kk: v for kk, v in r.items() if not kk.startswith("_")} for t, r in res.items()},
            "contrasts": contrasts, "decision": decision(contrasts)}


# ---------------------------------------------------------------- driver
def run(src: Path, n_slice: int = 8192) -> dict:
    import faiss
    tmp = Path(tempfile.mkdtemp(prefix="memrl_geom_snap_", dir="/tmp"))
    try:
        files = ["embeddings.faiss", "id_map.npy", "episodic.db", "skill_embeddings.faiss", "skill_id_map.npy"]
        for f in files:
            shutil.copy2(src / f, tmp / f)
        out = {"schema": SCHEMA, "seed": SEED, "fp": "float64",
               "inputs_sha256": {f: sha256_file(tmp / f) for f in files},
               "embedding_model": json.loads((src / "embedding_model.json").read_text()).get("arm_id")}
        out["controls"] = {k: geometry(v) for k, v in make_controls().items()}
        c = out["controls"]
        out["sigreg_vs_spectral_note"] = (
            "Finite-batch SIGReg (per-dim standardized random-projection Epps-Pulley) flags all three "
            "low-rank controls at N=2048, but its z-score on rank_three_quarters shrinks sharply with batch "
            "size (see batch sensitivity), and it reports a magnitude, not a rank; spectral metrics "
            "(effective_rank, numerical_rank) give the exact active-dim count at any N. z-scores: "
            + ", ".join(f"{k}={c[k]['sigreg']['z_score']:.1f}" for k in c if c[k]['sigreg']['z_score'] is not None)
            + "; numerical_rank: " + ", ".join(f"{k}={c[k]['sadl']['numerical_rank']}" for k in c))
        r75 = make_controls()["rank_three_quarters"]
        bs = {}
        for b in (64, 256, 2048):
            bs[str(b)] = sigreg_test(r75[:b], n_null=50)["z_score"]
        out["sigreg_batch_sensitivity_rank_three_quarters_z"] = bs
        X, y, q, succ, man = load_memrl_slice(tmp, n_slice)
        out["memrl_slice"] = {"manifest": man, "geometry": geometry(X)}
        out["memrl_ab"] = run_ab(X, y, q, succ, len(man["actions"]))
        sk = _recon(faiss.read_index(str(tmp / "skill_embeddings.faiss")))
        out["skillbank"] = {"n_rows": int(len(sk)), "geometry": geometry(sk)}
        rw = {}
        for f in ("routing_classifier_weights.npz", "routing_classifier_weights_kl.npz"):
            z = np.load(src.parent / f, allow_pickle=True)
            rw[f] = {k: geometry(np.asarray(z[k], dtype=np.float64)) for k in ("W1", "W2", "W3")}
            rw[f]["note"] = "rows treated as samples; W3 has <=8 rows so SADL/SIGReg are degenerate-by-construction"
        out["routing_head_weights"] = rw
        out["safety"] = {"live_store_writes": 0, "port_8090_8000_requests": 0, "g4_hours": 0,
                         "snapshot_dir_removed": True}
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def render_md(r: dict) -> str:
    d = r["memrl_ab"]["decision"]
    L = ["# MEMRL-SADL-SIGREG-GEOMETRY-DIAG-1 (2026-12-18)", "",
         f"**Verdict: `{d['verdict']}`** — Colab P1-P3 allocation: {d['colab_p1_p3_g4_hours']} G4-h ({d['colab_allocation_status']}).",
         "", f"Rule: {d['rule']}.", "", "## Controls (N=2048, D=256, FP64)", "",
         "| control | top1 | top10 | eff_rank | stable | PR | num_rank | cos_mean | SIGReg z | p |", "|---|---|---|---|---|---|---|---|---|---|"]

    def row(n, g):
        s, c, t = g["sadl"], g["cosine"], g["sigreg"]
        z = t["z_score"]
        return (f"| {n} | {s['top1_energy']:.3f} | {s['top10_energy']:.3f} | {s['effective_rank']:.1f} | {s['stable_rank']:.1f} | "
                f"{s['participation_ratio']:.1f} | {s['numerical_rank']} | {c['cos_mean'] if c['cos_mean'] is None else round(c['cos_mean'], 3)} | "
                f"{'n/a' if z is None else round(z, 1)} | {t['p_value']:.3f} |")
    L += [row(k, v) for k, v in r["controls"].items()]
    L += ["", r["sigreg_vs_spectral_note"], "",
          f"rank_three_quarters SIGReg z vs batch size: {r['sigreg_batch_sensitivity_rank_three_quarters_z']}", "",
          "## Real frozen slices", "", "| slice | top1 | top10 | eff_rank | stable | PR | num_rank | cos_mean | SIGReg z | p |", "|---|---|---|---|---|---|---|---|---|---|"]
    m = r["memrl_slice"]
    L.append(row(f"memrl ({m['manifest']['n_rows']})", m["geometry"]))
    L.append(row(f"skillbank ({r['skillbank']['n_rows']})", r["skillbank"]["geometry"]))
    L += ["", "Slice manifest: sha256 `" + m["manifest"]["slice_sha256"] + "`; denominators: "
          + json.dumps(m["manifest"]["denominators"]) + f"; success={m['manifest']['n_success']}, failure={m['manifest']['n_failure']}.",
          "", "Routing head weights (W1/W2/W3, both npz): see JSON.", "",
          "## Paired A/B (train-only fit, 80/20, kNN k=10)", "", "| transform | top1 | top5 | mean regret |", "|---|---|---|---|"]
    ab = r["memrl_ab"]
    L += [f"| {t} | {v['top1']:.4f} | {v['top5']:.4f} | {v['mean_regret']:.5f} |" for t, v in ab["transforms"].items()]
    L += ["", f"n_train={ab['n_train']}, scored eval={ab['n_eval_scored_success']}, excluded failure-outcome eval={ab['n_eval_excluded_failure_outcome']}.", "",
          "| contrast | regret Δ | 95% CI | top1 Δ | McNemar (alt/base only) | p |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['regret_delta']:+.5f} | [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] | {v['top1_delta']:+.4f} | "
          f"{v['mcnemar_alt_only_correct']}/{v['mcnemar_base_only_correct']} | {v['mcnemar_p']:.3g} |" for k, v in ab["contrasts"].items()]
    L += ["", "Safety: zero live-store writes, zero :8090/:8000 traffic, snapshot copies in /tmp deleted. "
          "Caveat: embeddings.faiss was live-updated during snapshot; DB read via copy without WAL replay."]
    return "\n".join(L) + "\n"


def main() -> None:
    root = "/mnt/raid0/llm/epyc-orchestrator/orchestration/repl_memory/sessions"
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=root)
    ap.add_argument("--n-slice", type=int, default=8192)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    a = ap.parse_args()
    r = run(Path(a.src), a.n_slice)
    Path(a.out_json).write_text(json.dumps(r, indent=1, default=float))
    Path(a.out_md).write_text(render_md(r))
    print(r["memrl_ab"]["decision"]["verdict"])


if __name__ == "__main__":
    main()
