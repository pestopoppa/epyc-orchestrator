#!/usr/bin/env python3
"""Fail-closed KV-quant scale gates (KVQ-LOCAL-AFFINE-AND-SCALE-GATES-1).

Pure offline NumPy checks, zero GPU / llama.cpp:

(a) ``nonunit_scale_gate``: a dequant path must be exercised with ``k_scale != 1.0``
    and match a dequantized-FP32 reference. ``k_scale == 1.0`` is refused because it
    masks the classic "scale ignored" bug.
(b) ``require_scales`` / ``fail_closed_load``: repack/convert loaders refuse to proceed
    when any quantized tensor lacks its scale tensor, naming every missing tensor.
(c) ``swa_boundary_probes`` / ``run_swa_probe_gate``: greedy needle probes at positions
    ``w-1, w, w+1, 2w`` for the sliding layers of a Gemma4-style hybrid
    (sliding/global) layer pattern; an off-by-one window flips the greedy token.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import json
import sys
from typing import Any

import numpy as np

SCHEMA_VERSION = "epyc.kvq_scale_gates.v1"
TASK_ID = "KVQ-LOCAL-AFFINE-AND-SCALE-GATES-1"


class ScaleGateError(RuntimeError):
    """Raised when a scale gate refuses (fail-closed)."""


class MissingScaleError(ScaleGateError):
    def __init__(self, missing: Sequence[str]):
        self.missing = sorted(missing)
        super().__init__("missing scale tensors: " + ", ".join(self.missing))


# ---------------------------------------------------------------- (a) non-unit k_scale
def reference_dequant_fp32(q: np.ndarray, block_scale: np.ndarray, k_scale: float) -> np.ndarray:
    """FP32 reference: ``q * block_scale * k_scale`` (block_scale broadcast per row)."""
    q32 = np.asarray(q, dtype=np.float32)
    s = np.asarray(block_scale, dtype=np.float32).reshape(-1, 1)
    return q32 * s * np.float32(k_scale)


def nonunit_scale_gate(
    dequant_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
    q: np.ndarray,
    block_scale: np.ndarray,
    k_scale: float,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Compare ``dequant_fn`` against the FP32 reference at a mandatory non-unit scale."""
    if not np.isfinite(k_scale) or k_scale <= 0:
        raise ScaleGateError(f"k_scale must be finite and positive, got {k_scale!r}")
    if np.isclose(k_scale, 1.0, rtol=0.0, atol=1e-3):
        raise ScaleGateError("k_scale must be non-unit (|k_scale-1| > 1e-3); 1.0 masks scale bugs")
    if not np.any(np.asarray(q) != 0):
        raise ScaleGateError("q fixture is all-zero; cannot detect scale bugs")
    ref = reference_dequant_fp32(q, block_scale, k_scale)
    got = np.asarray(dequant_fn(q, block_scale, k_scale), dtype=np.float32)
    if got.shape != ref.shape:
        return {"pass": False, "k_scale": k_scale, "reason": f"shape {got.shape} != {ref.shape}"}
    if not np.all(np.isfinite(got)):
        return {"pass": False, "k_scale": k_scale, "reason": "non-finite output"}
    err = np.abs(got - ref)
    ok = bool(np.all(err <= atol + rtol * np.abs(ref)))
    return {
        "pass": ok,
        "k_scale": float(k_scale),
        "max_abs_err": float(err.max()),
        "reason": "" if ok else "dequant mismatch vs FP32 reference at non-unit k_scale",
    }


# ------------------------------------------------------------ (b) missing-scale check
DEFAULT_QUANT_SUFFIXES = (".attn_k.weight", ".attn_v.weight")
DEFAULT_SCALE_SUFFIX = "_scale"


def expected_scale_name(tensor: str, scale_suffix: str = DEFAULT_SCALE_SUFFIX) -> str:
    """``blk.0.attn_k.weight`` -> ``blk.0.attn_k.weight_scale``."""
    return tensor + scale_suffix


def require_scales(
    tensor_names: Iterable[str],
    *,
    quantized: Iterable[str] | None = None,
    quant_suffixes: Sequence[str] = DEFAULT_QUANT_SUFFIXES,
    scale_suffix: str = DEFAULT_SCALE_SUFFIX,
) -> list[str]:
    """Return the scale tensor names verified present; raise ``MissingScaleError`` naming
    every missing one. If ``quantized`` is None, quantized tensors are inferred by suffix."""
    names = set(tensor_names)
    targets = sorted(set(quantized) if quantized is not None
                     else {n for n in names if n.endswith(tuple(quant_suffixes))})
    missing = [expected_scale_name(t, scale_suffix) for t in targets
               if expected_scale_name(t, scale_suffix) not in names]
    if missing:
        raise MissingScaleError(missing)
    return [expected_scale_name(t, scale_suffix) for t in targets]


def fail_closed_load(
    tensors: Mapping[str, Any],
    loader: Callable[[Mapping[str, Any]], Any],
    **kwargs: Any,
) -> Any:
    """Wrap a repack/convert loader: verify scales first, never call the loader otherwise.
    Also refuses non-finite or non-positive scale values."""
    present = require_scales(tensors.keys(), **kwargs)
    bad = [n for n in present
           if not np.all(np.isfinite(np.asarray(tensors[n], dtype=np.float64)))
           or np.any(np.asarray(tensors[n], dtype=np.float64) <= 0)]
    if bad:
        raise ScaleGateError("invalid (non-finite/non-positive) scale tensors: " + ", ".join(sorted(bad)))
    return loader(tensors)


# ------------------------------------------------------------ (c) SWA boundary probes
def swa_boundary_probes(window: int) -> list[int]:
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    return [window - 1, window, window + 1, 2 * window]


def gemma4_layer_types(n_layers: int, sliding_per_global: int = 5) -> list[str]:
    """Gemma-style hybrid pattern: ``sliding_per_global`` sliding layers then one global."""
    period = sliding_per_global + 1
    return ["global" if (i + 1) % period == 0 else "sliding" for i in range(n_layers)]


def reference_swa_visible(pos: int, window: int) -> np.ndarray:
    """Causal SWA (llama.cpp convention): query ``pos`` sees key ``j`` iff
    ``0 <= pos - j < window`` (exactly ``window`` keys incl. itself once warmed up)."""
    j = np.arange(pos + 1)
    return (pos - j) < window


def reference_global_visible(pos: int, window: int) -> np.ndarray:  # noqa: ARG001
    return np.ones(pos + 1, dtype=bool)


def _greedy_needle(visible: np.ndarray, pos: int, window: int, vocab: int) -> int:
    """Greedy token for a needle probe: key ``pos-window`` (first key just outside the
    window) carries a dominant logit + token ``1``; key ``pos-window+1`` (oldest in-window)
    carries a moderate logit + token ``2``; all others token ``0`` with zero logit."""
    logits = np.zeros(pos + 1)
    values = np.zeros((pos + 1, vocab))
    values[:, 0] = 1.0
    out_idx = pos - window
    in_idx = pos - window + 1
    if out_idx >= 0:
        logits[out_idx] = 50.0
        values[out_idx] = 0.0
        values[out_idx, 1] = 1.0
    if in_idx >= 0:
        logits[in_idx] = 25.0
        values[in_idx] = 0.0
        values[in_idx, 2] = 1.0
    z = np.where(visible, logits, -np.inf)
    p = np.exp(z - z.max())
    p /= p.sum()
    return int(np.argmax(p @ values))


def run_swa_probe_gate(
    candidate_visible: Callable[[int, int, str], np.ndarray],
    *,
    window: int,
    n_layers: int = 12,
    sliding_per_global: int = 5,
    vocab: int = 4,
) -> dict[str, Any]:
    """Probe every layer at ``w-1, w, w+1, 2w``; fail closed on any mask or greedy mismatch.

    ``candidate_visible(pos, window, layer_type) -> bool[pos+1]``.
    """
    probes = swa_boundary_probes(window)
    failures: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for layer, kind in enumerate(gemma4_layer_types(n_layers, sliding_per_global)):
        ref_fn = reference_swa_visible if kind == "sliding" else reference_global_visible
        for pos in probes:
            ref = ref_fn(pos, window)
            try:
                got = np.asarray(candidate_visible(pos, window, kind), dtype=bool)
            except Exception as exc:  # fail closed on candidate crash
                failures.append({"layer": layer, "type": kind, "pos": pos, "reason": f"error: {exc}"})
                continue
            if got.shape != ref.shape:
                failures.append({"layer": layer, "type": kind, "pos": pos,
                                 "reason": f"mask shape {got.shape} != {ref.shape}"})
                continue
            tok_ref = _greedy_needle(ref, pos, window, vocab)
            tok_got = _greedy_needle(got, pos, window, vocab)
            row = {"layer": layer, "type": kind, "pos": pos, "greedy_ref": tok_ref,
                   "greedy_got": tok_got, "mask_equal": bool(np.array_equal(got, ref))}
            results.append(row)
            if not row["mask_equal"] or tok_ref != tok_got:
                failures.append({**row, "reason": "mask/greedy mismatch"})
    return {"pass": not failures and bool(results), "window": window, "probes": probes,
            "n_checked": len(results), "failures": failures}


# ---------------------------------------------------------------------------- CLI
def self_test() -> dict[str, Any]:
    rng = np.random.default_rng(0)
    q = rng.integers(-8, 8, size=(4, 32)).astype(np.int8)
    s = rng.uniform(0.01, 0.1, size=4).astype(np.float32)
    good = nonunit_scale_gate(reference_dequant_fp32, q, s, 2.5)
    buggy = nonunit_scale_gate(lambda q_, s_, _k: reference_dequant_fp32(q_, s_, 1.0), q, s, 2.5)
    try:
        require_scales(["blk.0.attn_k.weight"])
        missing_refused = False
    except MissingScaleError:
        missing_refused = True

    def correct(pos: int, w: int, kind: str) -> np.ndarray:
        return reference_swa_visible(pos, w) if kind == "sliding" else reference_global_visible(pos, w)

    swa = run_swa_probe_gate(correct, window=8)
    ok = good["pass"] and not buggy["pass"] and missing_refused and swa["pass"]
    return {"schema_version": SCHEMA_VERSION, "task_id": TASK_ID, "pass": ok,
            "nonunit_good": good, "nonunit_bug_caught": not buggy["pass"],
            "missing_scale_refused": missing_refused, "swa": {k: swa[k] for k in ("pass", "probes", "n_checked")}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", default=True)
    ap.parse_args(argv)
    res = self_test()
    json.dump(res, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
