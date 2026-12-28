#!/usr/bin/env python3
"""TD-11 offline action-support & propensity-saturation audit (read-only)."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

SCHEMA = "td11.propensity_support_audit.v1"
ROWS_SQL = (
    "SELECT action, outcome, context FROM memories "
    "WHERE action_type='routing' AND outcome IN ('success','failure')"
)


def load_rows(db_path: str | Path) -> list[tuple[str, float, str]]:
    """Read routing rows via a read-only SQLite URI (never mutates)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        raw = con.execute(ROWS_SQL).fetchall()
    finally:
        con.close()
    return [(str(a or ""), 1.0 if o == "success" else 0.0, str(c or "")) for a, o, c in raw]


def _r(x: float) -> float:
    return round(float(x), 6)


def ess(weights: Sequence[float]) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2."""
    s2 = sum(w * w for w in weights)
    return (sum(weights) ** 2 / s2) if s2 > 0 else 0.0


def audit(
    rows: Iterable[tuple[str, float, str]],
    *,
    min_support: int = 30,
    epsilon: float = 0.01,
    clip: float = 20.0,
    min_reward_var: float = 1e-3,
) -> dict:
    rows = list(rows)
    n = len(rows)
    by_a: dict[str, list[float]] = defaultdict(list)
    strata: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for a, y, ctx in rows:
        by_a[a].append(y)
        strata[ctx].append((a, y))

    # strata saturation (reward mean exactly 0 or 1)
    sat1 = sum(1 for v in strata.values() if all(y == 1.0 for _, y in v))
    sat0 = sum(1 for v in strata.values() if all(y == 0.0 for _, y in v))
    ns = len(strata)

    # per-stratum propensity of the logged action; clipped IPS weights
    weights: list[float] = []
    clipped = 0
    for v in strata.values():
        cnt: dict[str, int] = defaultdict(int)
        for a, _ in v:
            cnt[a] += 1
        for a, _ in v:
            p = cnt[a] / len(v)
            w = 1.0 / p
            if w > clip:
                w, clipped = clip, clipped + 1
            weights.append(w)
    single_action_strata = sum(1 for v in strata.values() if len({a for a, _ in v}) == 1)

    actions: dict[str, dict] = {}
    for a, ys in sorted(by_a.items()):
        k = len(ys)
        pos = sum(ys)
        rate = pos / k
        var = rate * (1 - rate)
        prop = k / n if n else 0.0
        reasons = []
        if k < min_support:
            reasons.append("insufficient_support")
        if prop < epsilon:
            reasons.append("propensity_below_epsilon")
        if var < min_reward_var:
            reasons.append("saturated_reward")
        # leave-one-out: rate if one row removed must stay non-degenerate
        loo_ok = k > 1 and 0 < pos - 1 + 0 and (pos < k or pos - 1 > 0) and not (pos == k or pos == 0)
        actions[a] = {
            "n_rows": k,
            "n_success": int(pos),
            "outcome_rate": _r(rate),
            "reward_variance": _r(var),
            "marginal_propensity": _r(prop),
            "loo_non_degenerate": bool(loo_ok),
            "eligible": not reasons,
            "mask_reasons": reasons,
        }
    eligible = sorted(a for a, r in actions.items() if r["eligible"])
    masked = sorted(a for a, r in actions.items() if not r["eligible"])
    return {
        "schema": SCHEMA,
        "params": {"min_support": min_support, "epsilon": epsilon, "clip": clip, "min_reward_var": min_reward_var},
        "n_rows": n,
        "n_actions": len(actions),
        "logged_value": _r(sum(y for _, y, _ in rows) / n) if n else 0.0,
        "n_strata": ns,
        "saturation": {
            "strata_all_success": sat1,
            "strata_all_failure": sat0,
            "saturated_fraction": _r((sat1 + sat0) / ns) if ns else 0.0,
            "single_action_strata": single_action_strata,
            "single_action_fraction": _r(single_action_strata / ns) if ns else 0.0,
        },
        "propensity": {
            "ess": _r(ess(weights)),
            "ess_fraction": _r(ess(weights) / n) if n else 0.0,
            "n_clipped_weights": clipped,
            "positivity_violations": sorted(
                a for a, r in actions.items() if "insufficient_support" in r["mask_reasons"] or "propensity_below_epsilon" in r["mask_reasons"]
            ),
        },
        "eligible_actions": eligible,
        "masked_actions": masked,
        "actions": actions,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-support", type=int, default=30)
    p.add_argument("--epsilon", type=float, default=0.01)
    a = p.parse_args(argv)
    rec = audit(load_rows(a.db), min_support=a.min_support, epsilon=a.epsilon)
    rec["source_db"] = Path(a.db).name
    Path(a.out).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: rec[k] for k in ("n_rows", "n_actions", "logged_value", "n_strata", "saturation", "propensity")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
