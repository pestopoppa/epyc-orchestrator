"""CPU-only real-trace slip detector with split-conformal calibration (RTG-STITCH).

Reads project progress-log JSONL (event_type/task_id/data schema). Terminal
events (task_completed/task_failed) supply the trajectory label only and are
never turned into steps. No external dataset imports.
"""
from __future__ import annotations

import glob
import json
import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

FEATURES = [
    "step_index", "progress_ratio", "novel_argument_spans",
    "ungrounded_observation_tokens", "duplicate_tool_invocations",
    "ignored_error_flags", "premature_submissions", "n_steps",
]
STEP_EVENTS = {
    "routing_decision", "routing_fallback", "escalation_triggered",
    "plan_reviewed", "exploration_completed", "task_started",
}
_TOK = re.compile(r"[A-Za-z0-9_]{3,}")
_ERR = re.compile(r"error|fail|timeout|exception|invalid", re.I)


def load_trajectories(paths: list[str] | None = None, max_tasks: int = 4000,
                      max_files: int = 40) -> list[dict[str, Any]]:
    """Group events by task_id -> {'task_id','events','label'} (label 1 = failure)."""
    if paths is None:
        paths = sorted(glob.glob("/mnt/raid0/llm/epyc-orchestrator/logs/progress/*.jsonl"))
        paths = paths[:: max(1, len(paths) // max_files)][:max_files]
    tasks: dict[str, dict[str, Any]] = defaultdict(lambda: {"events": [], "label": None})
    for p in paths:
        try:
            fh = open(p, encoding="utf-8")
        except OSError:
            continue
        with fh:
            for line in fh:
                if '"task_' not in line and '"routing_' not in line and '"escal' not in line \
                        and '"plan_' not in line and '"explor' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                t = tasks[ev.get("task_id", "")]
                et = ev.get("event_type")
                if et == "task_completed":
                    t["label"] = 0
                elif et == "task_failed":
                    t["label"] = 1
                elif et in STEP_EVENTS:
                    t["events"].append(ev)
        if len(tasks) >= max_tasks * 3:
            break
    out = []
    for tid, t in tasks.items():
        if t["label"] is not None and len(t["events"]) >= 2:
            out.append({"task_id": tid, **t})
        if len(out) >= max_tasks:
            break
    return out


def fixture_trajectories(n: int = 120, seed: int = 0) -> list[dict[str, Any]]:
    """Deterministic offline fixture in the real progress-log format."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        bad = int(rng.random() < 0.4)
        evs = [{"event_type": "task_started", "data": {"objective": f"solve task {i} alpha beta"}}]
        for s in range(int(rng.integers(3, 9))):
            dup = bad and rng.random() < 0.5
            evs.append({"event_type": "routing_decision",
                        "data": {"routing": ["frontdoor" if dup else f"role{s}"],
                                 "note": f"tok{int(rng.integers(0, 50))} " * (2 + 3 * bad)}})
            if bad and rng.random() < 0.4:
                evs.append({"event_type": "routing_fallback",
                            "data": {"reason": "error timeout", "phase": "A"}})
        evs.append({"event_type": "exploration_completed",
                    "data": {"query": "q", "tokens_spent": 0 if bad else 10}})
        out.append({"task_id": f"fx-{i}", "events": evs, "label": bad})
    return out


def extract_step_features(events: list[dict[str, Any]]) -> np.ndarray:
    """(n_steps, len(FEATURES)) provenance indicators per step."""
    n = len(events)
    seen: set[str] = set()
    sigs: set[str] = set()
    rows = []
    prev_err = False
    for i, ev in enumerate(events):
        d = ev.get("data") or {}
        txt = json.dumps(d, sort_keys=True, default=str)
        toks = set(_TOK.findall(txt.lower()))
        new = toks - seen
        novel = len(new) if i else 0
        ungrounded = len(new) if ev.get("event_type") != "task_started" else 0
        sig = ev.get("event_type", "") + "|" + json.dumps(d.get("routing", d.get("kind")), default=str)
        dup = int(sig in sigs)
        err = bool(_ERR.search(txt))
        ignored = int(prev_err and ev.get("event_type") not in ("escalation_triggered", "routing_fallback"))
        prem = int(ev.get("event_type") == "exploration_completed"
                   and d.get("tokens_spent", 1) == 0 and i < n - 1) \
            + int(ev.get("event_type") == "exploration_completed" and d.get("tokens_spent", 1) == 0)
        rows.append([i, i / max(1, n - 1), novel, ungrounded, dup, ignored, prem, n])
        seen |= toks
        sigs.add(sig)
        prev_err = err
    return np.asarray(rows, dtype=np.float64)


def build_dataset(trajs: list[dict[str, Any]]):
    """Returns per-step X, y, groups (trajectory idx)."""
    X, y, g = [], [], []
    for gi, t in enumerate(trajs):
        f = extract_step_features(t["events"])
        X.append(f)
        y += [t["label"]] * len(f)
        g += [gi] * len(f)
    return np.vstack(X), np.asarray(y), np.asarray(g)


def causal_features(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Per-step [x, causal cumulative mean, causal cumulative max] within trajectory."""
    out = np.zeros((len(X), 3 * X.shape[1]))
    for gi in np.unique(g):
        idx = np.where(g == gi)[0]
        x = X[idx]
        cm = np.cumsum(x, 0) / np.arange(1, len(x) + 1)[:, None]
        out[idx] = np.hstack([x, cm, np.maximum.accumulate(x, 0)])
    return out


def mlp_param_count(d_in: int, hidden_dim: int) -> int:
    return d_in * hidden_dim + hidden_dim + hidden_dim * hidden_dim + hidden_dim + hidden_dim + 1


def make_model(name: str, hidden_dim: int = 850, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    if name == "positional":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
    if name == "gbdt":
        return HistGradientBoostingClassifier(max_iter=60, max_depth=3, random_state=seed)
    if name == "seq":
        return make_pipeline(StandardScaler(), MLPClassifier(
            (hidden_dim, hidden_dim), max_iter=30, random_state=seed, early_stopping=False))
    raise ValueError(name)


def _inputs(name: str, X: np.ndarray, g: np.ndarray) -> np.ndarray:
    if name == "positional":
        return X[:, :2]
    if name == "gbdt":
        return X
    return causal_features(X, g)


def traj_scores(step_scores: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids = np.unique(g)
    return ids, np.array([step_scores[g == i].max() for i in ids])


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    cmp = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(cmp / (len(pos) * len(neg)))


def conformal_quantile(passing_scores, alpha: float) -> float:
    """Exact finite-sample split-conformal threshold: the ceil((n+1)(1-alpha))-th
    smallest passing score (inf if that rank exceeds n). Monotone: lower alpha -> >=."""
    s = np.sort(np.asarray(passing_scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1 - alpha) - 1e-12)
    return float("inf") if k > n else float(s[max(k, 1) - 1])


def kfold_evaluate(trajs, name: str, k: int = 5, alpha_list=(0.05, 0.10),
                   hidden_dim: int = 850, seed: int = 0) -> dict[str, Any]:
    """Trajectory-grouped k-fold CV; conformal threshold from passing calibration
    trajectories only (half of the train fold's passes), FPR on held-out passes."""
    X, y, g = build_dataset(trajs)
    Z = _inputs(name, X, g)
    ntraj = len(trajs)
    lab = np.array([t["label"] for t in trajs])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ntraj)
    folds = np.array_split(perm, k)
    aucs, fprs = [], {a: [] for a in alpha_list}
    for fi in range(k):
        test = set(folds[fi].tolist())
        rest = [i for i in perm if i not in test]
        cal_pass = {i for i in rest if lab[i] == 0}
        cal_pass = set(sorted(cal_pass)[: len(cal_pass) // 3])
        train = set(rest) - cal_pass
        tr = np.isin(g, list(train))
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_model(name, hidden_dim, seed).fit(Z[tr], y[tr])
        sc = m.predict_proba(Z)[:, 1]
        ids, ts = traj_scores(sc, g)
        ts_map = dict(zip(ids.tolist(), ts.tolist()))
        te = sorted(test)
        yt = lab[te]
        st = np.array([ts_map[i] for i in te])
        aucs.append(auroc(yt, st))
        cal = [ts_map[i] for i in cal_pass]
        for a in alpha_list:
            thr = conformal_quantile(cal, a)
            p = st[yt == 0]
            if len(p):
                fprs[a].append(float((p > thr).mean()))
    return {"model": name, "auroc_mean": float(np.nanmean(aucs)) if aucs else float("nan"),
            "auroc_folds": aucs,
            "fpr": {str(a): (float(np.mean(v)) if v else float("nan")) for a, v in fprs.items()}}


def benchmark_latency_ms(name: str, trajs, hidden_dim: int = 850, reps: int = 20) -> float:
    import time
    X, y, g = build_dataset(trajs)
    Z = _inputs(name, X, g)
    m = make_model(name, hidden_dim).fit(Z, y)
    one = Z[g == g[0]]
    t0 = time.perf_counter()
    for _ in range(reps):
        m.predict_proba(one)
    return (time.perf_counter() - t0) / reps * 1000.0
