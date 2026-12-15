"""Deterministic CPU numerical regression corpus for chunked GDN inversion."""

import argparse
import json
from pathlib import Path

import numpy as np


def quantize(x, precision):
    x = np.asarray(x, dtype=np.float32)
    if precision == "fp16":
        return x.astype(np.float16).astype(np.float32)
    if precision == "bf16":
        bits = x.copy().view(np.uint32)
        bits += np.uint32(0x7FFF) + ((bits >> 16) & 1)
        return (bits & np.uint32(0xFFFF0000)).view(np.float32)
    return x


def corpus():
    cases = []
    for c in (16, 64):
        for shape in ("baseline", "collinear", "rank_deficient"):
            for beta in (0.0, 0.0001, 1.0, 1.99):
                for g in (-10.0, -0.00001, 0.0):
                    for precision in ("fp32", "fp16", "bf16"):
                        case_id = f"{c}-{shape}-{beta}-{g}-{precision}"
                        cases.append(
                            dict(id=case_id, c=c, shape=shape, beta=beta, g=g, precision=precision)
                        )
    return cases


def matrix(case):
    c = case["c"]
    rng = np.random.default_rng(20261215 + c)
    keys = rng.normal(size=(c, 16))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    if case["shape"] != "baseline":
        keys = keys[0] + (0.0001 if case["shape"] == "collinear" else 0) * keys
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    keys = quantize(keys, case["precision"]).astype(np.float64)
    beta = float(quantize([case["beta"]], case["precision"])[0])
    g = float(quantize([case["g"]], case["precision"])[0])
    distance = np.arange(c)[:, None] - np.arange(c)[None, :]
    gamma = np.exp(g * np.maximum(distance, 0))
    return np.eye(c) + np.tril(beta * gamma * (keys @ keys.T), -1)


def forward(a, dtype=np.float64):
    a = np.asarray(a, dtype=dtype)
    n = len(a)
    x = np.eye(n, dtype=dtype)
    for i in range(n):
        for j in range(i):
            x[i] = (x[i] - a[i, j] * x[j]).astype(dtype)
    return x


def mxr(a, block, refinement):
    a = np.asarray(a, dtype=np.float32)
    n = len(a)
    if n <= block:
        # Finite Neumann product: (I-L)(I+L²)(I+L⁴)...
        lower = np.eye(n, dtype=np.float32) - a
        x = np.eye(n, dtype=np.float32) + lower
        power = lower @ lower
        size = 2
        while size < n:
            x = x @ (np.eye(n, dtype=np.float32) + power)
            power = power @ power
            size *= 2
    else:
        mid = n // 2
        left = mxr(a[:mid, :mid], block, 0)
        right = mxr(a[mid:, mid:], block, 0)
        x = np.zeros_like(a)
        x[:mid, :mid] = left
        x[mid:, mid:] = right
        x[mid:, :mid] = -right @ a[mid:, :mid] @ left
    for _ in range(refinement):
        x = x + (np.eye(n, dtype=np.float32) - x @ a) @ x
    return x


def buggy_squaring(a):
    # Deliberately omit the final power needed by the full matrix.
    a = np.asarray(a, dtype=np.float32)
    n = len(a)
    lower = np.eye(n, dtype=np.float32) - a
    x = np.eye(n, dtype=np.float32) + lower
    power = lower @ lower
    size = 2
    while size < n // 2:
        x = x @ (np.eye(n, dtype=np.float32) + power)
        power = power @ power
        size *= 2
    return x


def evaluate(a, x, reference, tolerance, chunks=128):
    x = np.asarray(x, dtype=np.float64)
    finite = int(np.size(x) - np.isfinite(x).sum())
    with np.errstate(over="ignore", invalid="ignore"):
        residual = float(np.linalg.norm(a @ x - np.eye(len(a)), ord=np.inf))
        error = float(np.linalg.norm(x - reference, ord=np.inf))
        # Stable affine recurrence driven by the inverse's action on a fixed vector.
        drive = np.linspace(-1, 1, len(a))
        state = np.zeros(len(a))
        ref_state = np.zeros(len(a))
        for _ in range(chunks):
            state = 0.99 * state + x @ drive
            ref_state = 0.99 * ref_state + reference @ drive
        drift = float(np.max(np.abs(state - ref_state)))
    passed = finite == 0 and all(
        np.isfinite(v) and v <= limit
        for v, limit in ((residual, tolerance), (error, tolerance), (drift, tolerance * 100))
    )
    return dict(
        residual=residual, error=error, nonfinite=finite, state_drift=drift, passed=bool(passed)
    )


def gate(expected_ids, results):
    expected = set(expected_ids)
    actual = [r["id"] for r in results]
    missing = sorted(expected - set(actual))
    unexpected = sorted(set(actual) - expected)
    duplicates = len(actual) != len(set(actual))
    return dict(
        passed=bool(
            not missing and not unexpected and not duplicates and all(r["passed"] for r in results)
        ),
        missing=missing,
        unexpected=unexpected,
        duplicates=duplicates,
        failures=sum(not r["passed"] for r in results),
    )


def run():
    cases = corpus()
    solvers = {
        "forward_fp32": (lambda a: forward(a, np.float32), 0.002),
        "forward_fp16": (lambda a: forward(a, np.float16), 0.2),
        "mxr_8_0": (lambda a: mxr(a, 8, 0), 0.002),
        "mxr_8_1": (lambda a: mxr(a, 8, 1), 0.002),
        "mxr_16_0": (lambda a: mxr(a, 16, 0), 0.002),
        "mxr_16_1": (lambda a: mxr(a, 16, 1), 0.002),
        "planted_bug": (buggy_squaring, 0.002),
    }
    results = {name: [] for name in solvers}
    for case in cases:
        a = matrix(case)
        ref = forward(a)
        for name, (solver, tolerance) in solvers.items():
            result = evaluate(a, solver(a), ref, tolerance)
            results[name].append(dict(id=case["id"], **result))
    ids = [case["id"] for case in cases]
    return dict(
        corpus_size=len(cases),
        cases=cases,
        results=results,
        gates={name: gate(ids, rows) for name, rows in results.items()},
        tolerances={name: tol for name, (_, tol) in solvers.items()},
        recurrence_chunks=128,
        seed=20261215,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    receipt = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    for name, result in receipt["gates"].items():
        print(f"{name}: {'PASS' if result['passed'] else 'FAIL'} ({result['failures']} failures)")
    print(f"corpus: {receipt['corpus_size']}")


if __name__ == "__main__":
    main()
