"""Reusable native hot-path verification gate (profile share + replay/holdout/kill-switch).

Contract only: no code generation. A native port is admitted only when the
profile justifies it, provenance is sandboxed + human-reviewed, outputs match
the reference exactly on train/holdout/edge inputs, and it is measurably faster.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

NATIVE_HOTPATH_GO_SHARE_PCT = 10.0
DEFAULT_DISABLE_ENV = "ORCHESTRATOR_DISABLE_NATIVE_HOTPATH"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class NativePortProvenance:
    sandboxed_no_network_build: bool
    human_reviewed: bool
    untrusted_agent_generated: bool = False
    reviewer: str = ""


def is_holdout_index(k: int) -> bool:
    return (k % 5) == 4


def is_kill_switch_active(
    env_var: str = DEFAULT_DISABLE_ENV, environ: Mapping[str, str] | None = None
) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get(env_var, "")).strip().lower() in _TRUTHY


def evaluate_profile_share_gate(
    hotspots: Sequence[Mapping[str, Any]],
    *,
    threshold_pct: float = NATIVE_HOTPATH_GO_SHARE_PCT,
) -> dict[str, Any]:
    ranked = sorted(
        (dict(h) for h in hotspots),
        key=lambda h: float(h.get("share_pct", 0.0) or 0.0),
        reverse=True,
    )
    top = ranked[0] if ranked else None
    top_share = float(top.get("share_pct", 0.0) or 0.0) if top else 0.0
    go = top is not None and top_share >= threshold_pct
    return {
        "verdict": "GO_HUMAN_REVIEWED_PORT" if go else "STOP_ON_FUTILITY",
        "threshold_pct": threshold_pct,
        "top_share_pct": top_share,
        "top_hotspot": top,
        "ranked": ranked,
    }


def _provenance_ok(p: NativePortProvenance) -> bool:
    return (
        p.sandboxed_no_network_build is True
        and p.human_reviewed is True
        and p.untrusted_agent_generated is False
    )


def _time_ns(fn: Callable[[Any], Any], inputs: Sequence[Any], timer: Callable[[], float]) -> float:
    t0 = timer()
    for x in inputs:
        fn(x)
    return (timer() - t0) * 1e9


def verify_native_candidate(
    reference_fn: Callable[[Any], Any],
    candidate_fn: Callable[[Any], Any],
    corpus: Sequence[Any],
    *,
    edge_cases: Sequence[Any] = (),
    provenance: NativePortProvenance,
    disable_env: str = DEFAULT_DISABLE_ENV,
    environ: Mapping[str, str] | None = None,
    min_speedup: float = 1.05,
    timer: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": False,
        "active": False,
        "verdict": "",
        "train_n": 0,
        "holdout_n": 0,
        "edge_n": len(edge_cases),
        "parity_ok": False,
        "slower": None,
        "speedup": None,
        "reference_ms": None,
        "candidate_ms": None,
        "provenance_ok": _provenance_ok(provenance),
    }
    if not result["provenance_ok"]:
        result["verdict"] = "REJECT_PROVENANCE"
        return result
    if is_kill_switch_active(disable_env, environ):
        result.update(ok=True, active=False, verdict="BYPASSED_KILL_SWITCH", parity_ok=True)
        return result

    train = [x for k, x in enumerate(corpus) if not is_holdout_index(k)]
    holdout = [x for k, x in enumerate(corpus) if is_holdout_index(k)]
    result["train_n"], result["holdout_n"] = len(train), len(holdout)
    if not holdout:
        result["verdict"] = "REJECT_NO_HOLDOUT"
        return result

    for k, x in enumerate(corpus):
        bucket = "holdout" if is_holdout_index(k) else "train"
        if reference_fn(x) != candidate_fn(x):
            result.update(verdict="REJECT_PARITY", mismatch={"index": k, "bucket": bucket})
            return result
    for i, x in enumerate(edge_cases):
        if reference_fn(x) != candidate_fn(x):
            result.update(verdict="REJECT_PARITY", mismatch={"index": i, "bucket": "edge"})
            return result
    result["parity_ok"] = True

    ref_ns = _time_ns(reference_fn, holdout, timer)
    cand_ns = _time_ns(candidate_fn, holdout, timer)
    slower = cand_ns > ref_ns / min_speedup
    result.update(
        slower=slower,
        speedup=(ref_ns / cand_ns) if cand_ns > 0 else float("inf"),
        reference_ms=ref_ns / 1e6,
        candidate_ms=cand_ns / 1e6,
    )
    if slower:
        result["verdict"] = "REJECT_SLOWER"
        return result
    result.update(ok=True, active=True, verdict="ACCEPT")
    return result
