"""HIL-17 judged-arm attribution ladder facade (offline, no network).

Thin, deterministic layer over ``src.trace.attribution``: the spec ladder (rung 3 adjudicates ONLY when
rungs 1 and 2 disagree), a k-sample vote-share ranking with deterministic tie-breaks, a seeded random
baseline, top-1/top-3 accuracy, and a strict Who&When Pro JSON loader that records judge quantisation.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.trace.attribution.aggregate import AggregatorConfig, aggregate_case, parse_steps, vote_share
from src.trace.attribution.case import AttributionCase
from src.trace.attribution.judge import Judge, JudgeSpec, TokenMeter
from src.trace.attribution.ladder import (
    RUNGS, RungResult, rung0_l2, rung1_whole, rung2_bisect, rung3_adjudicate,
)
from src.trace.attribution.metrics import ndcg
from src.trace.attribution.prompts import PromptConfig
from src.trace.attribution.schema import AgentTrajectory
from src.trace.attribution.whowhen_pro import build_case, file_sha256
from src.trace.l2.detectors import DetectorConfig

__all__ = ["RUNGS", "AggregatorConfig", "aggregate_case", "parse_steps", "vote_share", "LadderRun",
           "run_ladder_spec", "rank_by_vote", "random_ranking", "rank_metrics", "load_whowhen_pro_json"]


@dataclass
class LadderRun:
    final_step: int | None
    decided_by: str
    rungs: dict[str, RungResult]
    predictions: dict[str, int | None] = field(default_factory=dict)

    def tokens(self) -> dict[str, dict]:
        return {k: r.tokens.as_dict() for k, r in self.rungs.items()}

    def total_tokens(self) -> TokenMeter:
        m = TokenMeter()
        for r in self.rungs.values():
            m.add(r.tokens)
        return m


def run_ladder_spec(traj: AgentTrajectory, judge: Judge, *, adjudicator: Judge | None = None,
                    prompt: PromptConfig | None = None, detector: DetectorConfig | None = None,
                    reference: str | None = None) -> LadderRun:
    """Rungs 0-2 always run; rung 3 runs only if rungs 1 and 2 both answered with different steps."""
    pc, dc = prompt or PromptConfig(), detector or DetectorConfig()
    rs = {"rung0_l2": rung0_l2(traj, dc),
          "rung1_whole": rung1_whole(traj, judge, pc, reference)}
    rs["rung2_bisect"] = rung2_bisect(traj, judge, pc, reference)
    a, b = rs["rung1_whole"].step, rs["rung2_bisect"].step
    if a is not None and b is not None and a != b:
        rs["rung3_adjudicate"] = rung3_adjudicate(traj, [a, b], adjudicator or judge, pc, reference)
        final, by = rs["rung3_adjudicate"].step, "rung3"
    else:
        rs["rung3_adjudicate"] = RungResult("rung3_adjudicate", ran=False, reason="skipped: no disagreement")
        final = a if a is not None else (b if b is not None else rs["rung0_l2"].step)
        by = "rung1+rung2" if a is not None and a == b else (
            "rung1" if a is not None else "rung2" if b is not None else "rung0" if final is not None else "none")
    return LadderRun(final, by, rs, {k: r.step for k, r in rs.items()})


def rank_by_vote(shares: dict[int, float]) -> list[int]:
    """Vote share descending; ties broken by lower step index (deterministic)."""
    return [s for s, _ in sorted(shares.items(), key=lambda kv: (-kv[1], kv[0]))]


def random_ranking(steps: list[int], seed: int) -> list[int]:
    st = sorted(steps)
    random.Random(seed).shuffle(st)
    return st


def rank_metrics(ranking: list[int], relevance: dict[int, float], k: int = 5) -> dict[str, float | None]:
    scores = {s: float(len(ranking) - i) for i, s in enumerate(ranking)}
    tops = {s for s, r in relevance.items() if r > 0 and r == max(relevance.values())}
    return {"ndcg@5": ndcg(scores, relevance, k, "exp", tie="index"),
            "top1": float(bool(ranking) and ranking[0] in tops),
            "top3": float(any(s in tops for s in ranking[:3]))}


_REQ = ("id", "framework", "trajectory", "ground_truth")


def load_whowhen_pro_json(path: Path | str, *, judge_meta: dict[str, Any] | None = None
                          ) -> tuple[list[AttributionCase], dict]:
    """Strict loader: JSON array or JSONL; every row needs id/framework/trajectory/ground_truth, ids unique.
    ``judge_meta`` (e.g. {"model": ..., "quantised": True, "quant": "Q4_K_M"}) is recorded verbatim."""
    p = Path(path)
    txt = p.read_text(encoding="utf-8")
    try:
        data = json.loads(txt)
        rows = data if isinstance(data, list) else [data]
    except ValueError:
        rows = [json.loads(ln) for ln in txt.splitlines() if ln.strip()]
    if judge_meta is not None:
        if not isinstance(judge_meta.get("quantised"), bool):
            raise ValueError("judge_meta.quantised must be a bool")
    seen: set[str] = set()
    cases: list[AttributionCase] = []
    skipped: dict[str, int] = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {i}: not an object")
        missing = [k for k in _REQ if k not in row]
        if missing:
            raise ValueError(f"row {i}: missing {missing}")
        if row["id"] in seen:
            raise ValueError(f"row {i}: duplicate id {row['id']!r}")
        seen.add(row["id"])
        case, why = build_case(row)
        if case is None:
            skipped[why or "unknown"] = skipped.get(why or "unknown", 0) + 1
        else:
            cases.append(case)
    return cases, {"path": str(p), "sha256": file_sha256(p), "rows": len(rows), "loaded": len(cases),
                   "skipped": skipped, "judge": dict(judge_meta) if judge_meta else None}


_ = JudgeSpec  # re-exported for callers building families
