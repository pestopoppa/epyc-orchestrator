#!/usr/bin/env python3
"""Frozen synthetic, CPU-only reference calibration screen; no deployment claim."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import optimize, sparse
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.llm_primitives.stat_tests import expected_calibration_error  # noqa: E402

GRID = 0.01
TOL = 1e-8


def quantize(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("invalid probabilities")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-8):
        raise ValueError("probabilities must sum to one")
    # Quantize the first K-1 coordinates; preserve the simplex exactly.
    q = np.round(p[:, :-1] / GRID) * GRID
    q = np.column_stack((q, 1 - q.sum(axis=1)))
    if (q < -1e-10).any():
        raise ValueError("quantization left simplex")
    return np.maximum(q, 0)


def project(primary, reference, tol=TOL, maxiter=1000):
    """Minimize weighted KL(q_primary || primary) over compatible joint masses.

    Sparse variables are outcome masses on observed primary/reference pairs.
    Pair marginals and reference conditional outcome marginals are fixed.
    """
    p = quantize(primary)
    r = quantize(reference)
    if p.shape != r.shape or not len(p):
        raise ValueError("paired nonempty vectors required")
    ps, pi = np.unique(p, axis=0, return_inverse=True)
    rs, ri = np.unique(r, axis=0, return_inverse=True)
    pairs, counts = np.unique(np.column_stack((pi, ri)), axis=0, return_counts=True)
    w = counts / len(p)
    e, k = len(pairs), p.shape[1]
    pm = np.bincount(pairs[:, 0], weights=w, minlength=len(ps))
    rm = np.bincount(pairs[:, 1], weights=w, minlength=len(rs))
    # Omit the redundant last reference outcome constraint.
    rows, cols, data = [], [], []
    for i, (_, j) in enumerate(pairs):
        for c in range(k):
            rows.append(i)
            cols.append(i * k + c)
            data.append(1.0)
            if c < k - 1:
                rows.append(e + j * (k - 1) + c)
                cols.append(i * k + c)
                data.append(1.0)
    a = sparse.coo_matrix((data, (rows, cols)), shape=(e + len(rs) * (k - 1), e * k)).tocsr()
    b = np.r_[w, (rm[:, None] * rs[:, :-1]).ravel()]
    initial = (w[:, None] * rs[pairs[:, 1]]).ravel()
    safe_p = np.clip(ps, 1e-12, 1)

    def objective(x):
        agg = np.zeros_like(ps)
        np.add.at(agg, pairs[:, 0], x.reshape(e, k))
        q = np.clip(agg / pm[:, None], 1e-15, 1)
        return float(np.sum(agg * np.log(q / safe_p)))

    def gradient(x):
        agg = np.zeros_like(ps)
        np.add.at(agg, pairs[:, 0], x.reshape(e, k))
        q = np.clip(agg / pm[:, None], 1e-15, 1)
        return (np.log(q / safe_p) + 1)[pairs[:, 0]].ravel()

    result = optimize.minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(0, None)] * (e * k),
        constraints=[optimize.LinearConstraint(a.toarray(), b, b)],
        options={"ftol": tol, "maxiter": maxiter},
    )
    x = result.x
    residual = float(max(np.max(np.abs(a @ x - b)), max(0.0, -float(np.min(x)))))
    agg = np.zeros_like(ps)
    np.add.at(agg, pairs[:, 0], x.reshape(e, k))
    return {
        "map": {tuple(row): val / mass for row, val, mass in zip(ps, agg, pm)},
        "residual": residual,
        "success": bool(result.success),
        "status": str(result.message),
        "objective": float(result.fun),
    }


def reference_gate(primary, reference, labels):
    p, r = quantize(primary), quantize(reference)
    y = np.asarray(labels, dtype=int)
    if p.shape != r.shape or len(y) != len(p) or len(y) < 20:
        return False
    onehot = np.eye(p.shape[1])[y]
    brier = np.mean(np.sum((r - onehot) ** 2, axis=1))
    uniform = np.mean(np.sum((1 / p.shape[1] - onehot) ** 2, axis=1))
    if np.std(p.ravel()) < 1e-12 or np.std(r.ravel()) < 1e-12:
        return False
    corr = np.corrcoef(p.ravel(), r.ravel())[0, 1]
    conf = r.max(axis=1)
    ece = expected_calibration_error(conf, r.argmax(axis=1) == y)
    return bool(np.isfinite(corr) and corr > 0.3 and brier < uniform and ece < 0.12)


def apply_adapter(primary, fit, gate, threshold=1e-7):
    p = np.asarray(primary, dtype=float)
    q = quantize(p)
    refused = (
        not gate
        or not fit["success"]
        or not np.isfinite(fit["residual"])
        or fit["residual"] > threshold
    )
    if refused:
        return p.copy(), True, 0
    out = np.array([fit["map"].get(tuple(row), row) for row in q])
    coverage = sum(tuple(row) in fit["map"] for row in q)
    return out, False, coverage


def metrics(p, y):
    p = np.asarray(p)
    y = np.asarray(y, dtype=int)
    return {
        "log_loss": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean()),
        "brier": float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1))),
        "ece": float(expected_calibration_error(p.max(axis=1), p.argmax(axis=1) == y)),
    }


def fit_baselines(p, y):
    logits = np.log(np.clip(p, 1e-12, 1))
    k = p.shape[1]

    def loss(z):
        return metrics(z, y)["log_loss"]

    ts = optimize.minimize_scalar(
        lambda t: loss(softmax(logits / t, axis=1)), bounds=(0.1, 10), method="bounded"
    )

    # Regularized Dirichlet calibration: affine transformation of log probabilities.
    def obj(v):
        a, b = v[: k * k].reshape(k, k), v[k * k :]
        return loss(softmax(logits @ a + b, axis=1)) + 1e-3 * np.sum((a - np.eye(k)) ** 2)

    da = optimize.minimize(obj, np.r_[np.eye(k).ravel(), np.zeros(k)], method="BFGS")
    return float(ts.x), da.x[: k * k].reshape(k, k), da.x[k * k :]


def fixture(seed, n=1200):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, n)
    truth = np.where(group == 0, 0.2, 0.8)
    y = (rng.random(n) < truth).astype(int)
    primary1 = np.where(group == 0, 0.05, 0.95)
    return np.column_stack((1 - primary1, primary1)), np.column_stack((1 - truth, truth)), y


def run():
    p, r, y = fixture(10)
    pd, rd, yd = fixture(11)
    pe, re, ye = fixture(12)
    fit = project(p, r)
    gate = reference_gate(pd, rd, yd)
    mapped, refused, covered = apply_adapter(pe, fit, gate)
    t, a, b = fit_baselines(p, y)
    logits = np.log(pe)
    outputs = {
        "primary": pe,
        "bregman": mapped,
        "temperature_scaling": softmax(logits / t, axis=1),
        "daca_dirichlet_affine": softmax(logits @ a + b, axis=1),
    }
    results = {name: metrics(value, ye) for name, value in outputs.items()}
    controls = {}
    for name, ref in (
        ("dummy", np.full_like(rd, 0.5)),
        ("shuffled", rd[np.random.default_rng(42).permutation(len(rd))]),
    ):
        control_gate = reference_gate(pd, ref, yd)
        out, denied, _ = apply_adapter(pe, fit, control_gate)
        controls[name] = {
            "gate_passed": control_gate,
            "refused": denied,
            "identity": bool(np.array_equal(out, pe)),
        }
    return {
        "fixture": "synthetic binary; seeds 10/11/12; disjoint generated rows",
        "fit_labels_used": "supervised baselines only",
        "limitations": "Synthetic screen; diagnostic gate is necessary, not proof of reference calibration. No compatible local JSONL selected.",
        "n_fit": len(p),
        "n_diagnostic": len(pd),
        "n_evaluation": len(pe),
        "solver": {k: v for k, v in fit.items() if k != "map"},
        "reference_gate_passed": gate,
        "refused": refused,
        "coverage": covered / len(pe),
        "metrics": results,
        "deltas_bregman_minus_baseline": {
            name: {metric: results["bregman"][metric] - value for metric, value in vals.items()}
            for name, vals in results.items()
            if name != "bregman"
        },
        "negative_controls": controls,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
