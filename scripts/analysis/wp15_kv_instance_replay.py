#!/usr/bin/env python3
"""WP-15 offline replay: round-robin / random vs KV-length-aware instance selection.

Input: request-trace JSONL, one request per line. Accepted shapes (flat or dispatch.v1):
  request_id, ts_arrival, ts_end (epoch seconds or ISO-8601), session_key | session.key,
  prompt_tokens (or request.prompt_chars, converted at ``chars_per_token``),
  n_tokens_budget | request.n_tokens_budget, cached_prompt_tokens (optional).

Each request holds its chosen instance from ts_arrival until ts_end. Arms are scored
by token imbalance (max/mean reserved tokens at arrival), the fraction of prompt tokens
re-prefilled when a returning session leaves its sticky (previous) instance, and
queue-free load regime strata (fleet in-flight count at arrival). Offline only.
"""
from __future__ import annotations

import argparse
import heapq
import json
import random
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

DEFAULT_CHARS_PER_TOKEN = 3.576
KV_THRESHOLD = 1.05
LOAD_BUCKETS = ((0, 1, "idle"), (2, 3, "light"), (4, 7, "busy"), (8, 10**9, "saturated"))


@dataclass(frozen=True)
class Req:
    request_id: str
    ts_arrival: float
    ts_end: float
    session: str | None
    prompt_tokens: int
    budget: int
    cached_tokens: int

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.budget


def _ts(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def parse_record(rec: dict[str, Any], idx: int = 0, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> Req | None:
    """Return a Req, or None when arrival/end/prompt length are unusable."""
    arrival = _ts(rec.get("ts_arrival"))
    end = _ts(rec.get("ts_end"))
    if arrival is None or end is None or end < arrival:
        return None
    request = rec.get("request") if isinstance(rec.get("request"), dict) else {}
    pt = rec.get("prompt_tokens")
    if pt is None:
        chars = request.get("prompt_chars", rec.get("prompt_chars"))
        if not isinstance(chars, (int, float)) or chars_per_token <= 0:
            return None
        pt = chars / chars_per_token
    budget = rec.get("n_tokens_budget", request.get("n_tokens_budget")) or 0
    sess = rec.get("session_key")
    if sess is None and isinstance(rec.get("session"), dict):
        sess = rec["session"].get("key")
    return Req(
        request_id=str(rec.get("request_id") or f"row{idx}"),
        ts_arrival=arrival,
        ts_end=end,
        session=str(sess) if sess else None,
        prompt_tokens=max(0, int(round(pt))),
        budget=max(0, int(budget)),
        cached_tokens=max(0, int(rec.get("cached_prompt_tokens") or 0)),
    )


def load_trace(path: Path, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> list[Req]:
    """Load, skip malformed lines, merge by arrival time (multi-worker logs)."""
    out: list[Req] = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                r = parse_record(rec, i, chars_per_token)
                if r:
                    out.append(r)
    out.sort(key=lambda r: (r.ts_arrival, r.request_id))
    return out


class Fleet:
    """Per-instance in-flight requests and reserved tokens, with time-ordered release."""

    def __init__(self, speeds: list[float]):
        if not speeds or any(s <= 0 for s in speeds):
            raise ValueError("speeds must be a non-empty list of positive weights")
        self.speeds = list(speeds)
        self.n = len(speeds)
        self.tokens = [0] * self.n
        self.reqs = [0] * self.n
        self._heap: list[tuple[float, int, int, int]] = []
        self._seq = 0

    def advance(self, now: float) -> None:
        while self._heap and self._heap[0][0] <= now:
            _, _, inst, tok = heapq.heappop(self._heap)
            self.tokens[inst] -= tok
            self.reqs[inst] -= 1

    def place(self, inst: int, req: Req) -> None:
        self.tokens[inst] += req.total
        self.reqs[inst] += 1
        self._seq += 1
        heapq.heappush(self._heap, (req.ts_end, self._seq, inst, req.total))

    @property
    def in_flight(self) -> int:
        return sum(self.reqs)

    def norm_loads(self) -> list[float]:
        """Reserved tokens per unit of shape speed."""
        return [self.tokens[i] / self.speeds[i] for i in range(self.n)]

    def weighted_mean(self) -> float:
        """Speed-weighted fleet mean load (tokens per unit speed): sum(tokens) / sum(speeds)."""
        return sum(self.tokens) / sum(self.speeds)

    def weighted_imbalance(self) -> float | None:
        """max(tokens_i / speed_i) / speed-weighted fleet mean; None when the fleet is empty."""
        mean = self.weighted_mean()
        return max(self.norm_loads()) / mean if mean > 0 else None


Selector = Callable[[Fleet, Req, int | None], int]


def make_round_robin() -> Selector:
    state = {"i": -1}

    def sel(fleet: Fleet, req: Req, sticky: int | None) -> int:
        state["i"] = (state["i"] + 1) % fleet.n
        return state["i"]

    return sel


def make_random(seed: int = 0) -> Selector:
    rng = random.Random(seed)  # local RNG only; no global state
    return lambda fleet, req, sticky: rng.randrange(fleet.n)


def make_kv_aware(use_total: bool = True, threshold: float = KV_THRESHOLD) -> Selector:
    """Token-balanced rule (WP-15 arm a/b).

    Instance i qualifies when tokens_i + length <= ``threshold`` x speed_i x the
    speed-weighted fleet mean (sum(tokens)/sum(speeds)), i.e. the 1.05x cap is scaled by
    shape speed; an empty instance always qualifies. Among qualifiers pick the fewest
    requests (ties: lowest normalised tokens, lowest index). If none qualify, pick the
    lowest normalised token load.
    """

    def sel(fleet: Fleet, req: Req, sticky: int | None) -> int:
        length = req.total if use_total else req.prompt_tokens
        norm = fleet.norm_loads()
        cap = threshold * fleet.weighted_mean()
        ok = [i for i in range(fleet.n) if norm[i] + length / fleet.speeds[i] <= cap or fleet.tokens[i] == 0]
        if ok:
            return min(ok, key=lambda i: (fleet.reqs[i], norm[i], i))
        return min(range(fleet.n), key=lambda i: (norm[i], i))

    return sel


def make_weighted(a: float, b: float) -> Selector:
    """Minimize weighted reserved KV tokens and in-flight requests; ties use index."""
    if a < 0 or b < 0 or a + b == 0:
        raise ValueError("weights must be non-negative and not both zero")
    return lambda fleet, req, sticky: min(
        range(fleet.n), key=lambda i: (a * fleet.tokens[i] + b * fleet.reqs[i], i)
    )


def make_sticky_p2c(waiting_threshold: int, seed: int = 0) -> Selector:
    """Keep sticky placement until in-flight exceeds threshold; cold sessions use P2C.

    The input trace has no queue length, so in-flight is a load proxy, not waiting.
    """
    if waiting_threshold < 0:
        raise ValueError("threshold must be non-negative")
    rng = random.Random(seed)

    def sel(fleet: Fleet, req: Req, sticky: int | None) -> int:
        if sticky is not None and fleet.in_flight <= waiting_threshold:
            return sticky
        choices = rng.sample(range(fleet.n), min(2, fleet.n))
        return min(choices, key=lambda i: (fleet.reqs[i], i))

    return sel


def make_two_tier(boundary: int) -> Selector:
    """Route total length to half instances (indices 1+) or full (index 0)."""
    if boundary < 0:
        raise ValueError("boundary must be non-negative")

    def sel(fleet: Fleet, req: Req, sticky: int | None) -> int:
        if fleet.n < 2:
            return 0
        if req.total > boundary:
            return 0
        return min(range(1, fleet.n), key=lambda i: (fleet.reqs[i], fleet.tokens[i], i))

    sel.tier_boundary = boundary
    return sel


def _bucket(n: int) -> str:
    for lo, hi, name in LOAD_BUCKETS:
        if lo <= n <= hi:
            return name
    return LOAD_BUCKETS[-1][2]


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def replay(trace: list[Req], selector: Selector, speeds: list[float]) -> dict[str, Any]:
    """Re-simulate placement; return per-load-regime metrics (never pooled)."""
    fleet = Fleet(speeds)
    last_inst: dict[str, int] = {}
    strata: dict[str, dict[str, list[float]]] = {}
    moved_total = moved_reprefill = ret_prompt = 0
    previous_tier: dict[str, bool] = {}
    crossings = migrations = 0
    boundary = getattr(selector, "tier_boundary", None)
    for req in sorted(trace, key=lambda r: r.ts_arrival):
        fleet.advance(req.ts_arrival)
        regime = _bucket(fleet.in_flight)
        sticky = last_inst.get(req.session) if req.session else None
        inst = selector(fleet, req, sticky)
        if boundary is not None and req.session:
            long = req.total > boundary
            if req.session in previous_tier and previous_tier[req.session] != long:
                crossings += 1
                migrations += int(sticky is not None and inst != sticky)
            previous_tier[req.session] = long
        # speed-weighted imbalance measured after placement
        fleet.place(inst, req)
        st = strata.setdefault(regime, {"imb": [], "ratio": [], "left": []})
        imb = fleet.weighted_imbalance()
        if imb is not None:
            st["imb"].append(imb)
        if sticky is not None:
            ret_prompt += req.prompt_tokens
            left = inst != sticky
            moved_total += int(left)
            if left:
                # a moved session re-prefills its prompt (cache lives on the old instance)
                moved_reprefill += req.prompt_tokens
            st["left"].append(1.0 if left else 0.0)
            st["ratio"].append((req.prompt_tokens if left else max(0, req.prompt_tokens - req.cached_tokens))
                               / max(1, req.prompt_tokens))
        if req.session:
            last_inst[req.session] = inst
    out: dict[str, Any] = {"strata": {}, "returning_requests": sum(len(v["left"]) for v in strata.values())}
    for name, v in strata.items():
        out["strata"][name] = {
            "n": len(v["imb"]),
            "imbalance_mean": statistics.fmean(v["imb"]) if v["imb"] else None,
            "imbalance_p95": _pct(v["imb"], 0.95),
            "sticky_leave_rate": statistics.fmean(v["left"]) if v["left"] else None,
            "reprefill_fraction": statistics.fmean(v["ratio"]) if v["ratio"] else None,
        }
    out["sticky_leave_total"] = moved_total
    out["reprefill_prompt_fraction"] = (moved_reprefill / ret_prompt) if ret_prompt else None
    if boundary is not None:
        out["tier_crossings"] = crossings
        out["tier_crossing_migrations"] = migrations
    return out


def build_arms(seed: int = 0, valley: int | None = None) -> dict[str, Selector]:
    arms = {
        "round_robin": make_round_robin(),
        "random": make_random(seed),
        "kv_prompt": make_kv_aware(use_total=False),
        "kv_total": make_kv_aware(use_total=True),
    }
    for a, b in ((1, 0), (1, 1000), (0, 1)):
        arms[f"weighted_{a}_{b}"] = make_weighted(a, b)
    for threshold in (1, 2, 5):
        arms[f"sticky_p2c_{threshold}"] = make_sticky_p2c(threshold, seed)
    for boundary in (2048, 4096, 8192, 16384):
        arms[f"two_tier_{boundary}"] = make_two_tier(boundary)
    if valley is not None:
        arms[f"two_tier_valley_{valley}"] = make_two_tier(valley)
    return arms


def score(trace: list[Req], speeds: list[float], seed: int = 0, valley: int | None = None) -> dict[str, Any]:
    return {name: replay(trace, sel, speeds) for name, sel in build_arms(seed, valley).items()}


def split_window(trace: list[Req], fit_fraction: float = 0.5) -> tuple[list[Req], list[Req]]:
    """Fit = earlier window, holdout = later window (by arrival time)."""
    s = sorted(trace, key=lambda r: r.ts_arrival)
    k = int(len(s) * fit_fraction)
    return s[:k], s[k:]


def verdict(fit: dict[str, Any], hold: dict[str, Any], arm: str, base: str = "round_robin") -> dict[str, Any]:
    """Keep ``arm`` only if imbalance gain beats window-to-window variation and re-prefill does not rise."""

    def mean_imb(res: dict[str, Any]) -> float | None:
        vals = [s["imbalance_mean"] for s in res["strata"].values() if s["imbalance_mean"] is not None]
        return statistics.fmean(vals) if vals else None

    gains = []
    for w in (fit, hold):
        b, a = mean_imb(w[base]), mean_imb(w[arm])
        if b is None or a is None:
            return {"keep": False, "reason": "insufficient data"}
        gains.append(b - a)
    variation = abs(gains[0] - gains[1])
    rp_b, rp_a = hold[base]["reprefill_prompt_fraction"], hold[arm]["reprefill_prompt_fraction"]
    reprefill_up = rp_a is not None and rp_b is not None and rp_a > rp_b + 1e-12
    keep = min(gains) > variation and not reprefill_up
    return {"keep": keep, "gains": gains, "window_variation": variation, "reprefill_up": reprefill_up}


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--speeds", default="1.0,0.5,0.5", help="comma list: full + half instances")
    ap.add_argument("--chars-per-token", type=float, default=DEFAULT_CHARS_PER_TOKEN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-fraction", type=float, default=0.5)
    ap.add_argument("--valley", type=int, help="optional prompt-length histogram valley boundary")
    args = ap.parse_args(list(argv) if argv is not None else None)
    speeds = [float(x) for x in args.speeds.split(",")]
    trace = load_trace(args.trace, args.chars_per_token)
    if not trace:
        print(json.dumps({"error": "no usable records"}))
        return 2
    fit, hold = split_window(trace, args.fit_fraction)
    fit_res, hold_res = score(fit, speeds, args.seed, args.valley), score(hold, speeds, args.seed, args.valley)
    report = {
        "n": len(trace),
        "fit": fit_res,
        "holdout": hold_res,
        "verdicts": {a: verdict(fit_res, hold_res, a) for a in ("kv_prompt", "kv_total")},
    }
    json.dump(report, sys.stdout, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
