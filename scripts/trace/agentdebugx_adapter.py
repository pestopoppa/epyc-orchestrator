#!/usr/bin/env python3
"""Orchestrator trace -> AgentDebugX-schema JSONL (pure Python, no network, no Node helper).

Input (JSON array or JSONL), each record one of: an L2 trace dict (``steps``), an AgentDebugX
trajectory dict (``events``; passed through), or a Detect & Attribute record
``{"trace": <L2 trace>, "detections": [...]}``. Output: one trajectory per line plus a summary with the
L2 rule-pack overlap (steps flagged by the rule pack vs. steps named in the record's ``attribution``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.trace.attribution.adapter import from_l2_trace  # noqa: E402
from src.trace.attribution.schema import AgentTrajectory  # noqa: E402
from src.trace.attribution_ladder import rank_metrics  # noqa: E402
from src.trace.l2.detectors import DetectorConfig, detect  # noqa: E402
from src.trace.l2.model import L2Trace  # noqa: E402


def rnd(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, list):
        return [rnd(v) for v in o]
    return o


def read_records(path: Path) -> list[dict]:
    txt = path.read_text(encoding="utf-8")
    try:
        d = json.loads(txt)
        return d if isinstance(d, list) else [d]
    except ValueError:
        return [json.loads(ln) for ln in txt.splitlines() if ln.strip()]


def convert(rec: dict) -> tuple[AgentTrajectory, dict]:
    """-> (trajectory, overlap). overlap compares rule-pack steps with named attribution steps."""
    named = {int(s) for s in (rec.get("attribution") or rec.get("detections") or [])
             if isinstance(s, (int, float)) or str(s).isdigit()} if isinstance(rec, dict) else set()
    if "events" in rec:
        return AgentTrajectory.from_dict(rec), {"rule_steps": [], "named_steps": sorted(named), "jaccard": None}
    body = rec.get("trace", rec)
    t = L2Trace.from_dict(body)
    traj = from_l2_trace(t, goal=body.get("goal"))
    rule = sorted({d.step_idx for d in detect(t, DetectorConfig()) if d.step_idx is not None})
    union = set(rule) | named
    jac = (len(set(rule) & named) / len(union)) if union else None
    top = rank_metrics(rule, {s: 1.0 for s in named}) if named else {}
    return traj, {"rule_steps": rule, "named_steps": sorted(named), "jaccard": jac,
                  "rule_top1": top.get("top1"), "rule_top3": top.get("top3")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dry-run", action="store_true", help="convert and summarise; write nothing")
    a = ap.parse_args(argv)
    trajs, overlaps = [], []
    for rec in read_records(Path(a.input)):
        t, ov = convert(rec)
        trajs.append(t)
        overlaps.append({"trace_id": t.trace_id, **ov})
    js = [j["jaccard"] for j in overlaps if j["jaccard"] is not None]
    summary = rnd({"n": len(trajs), "dry_run": a.dry_run, "overlap": overlaps,
                   "mean_jaccard": sum(js) / len(js) if js else None})
    if not a.dry_run:
        Path(a.output).write_text("".join(json.dumps(rnd(t.to_dict()), sort_keys=True) + "\n" for t in trajs),
                                  encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
