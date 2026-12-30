"""AP-AUTOCLIMB-GEPA-RUBRIC-AND-RSI-TRANSFER-1: strictly offline helpers.

Never touches live rubrics, autopilot state or runtime dirs. All judges/actors
are injected callables over frozen snapshots; nothing here does I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from scripts.autopilot.rsi_trinity_registry import HarnessModule, HarnessRegistry, Trait

MAX_EDITS = 3
MAX_CRITERION_CHARS = 240


def _sha(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Rubric:
    version: int
    criteria: tuple[tuple[str, str], ...]  # (anchor_id, text)
    parent_sha: str = ""

    @property
    def sha(self) -> str:
        return _sha([self.version, self.criteria, self.parent_sha])


@dataclass(frozen=True)
class Edit:
    anchor: str  # existing criterion id the edit is anchored to
    text: str
    op: str = "revise"  # revise | add_after


def rank_mixed_outcomes(
    samples: Iterable[Mapping], limit: int = 16
) -> list[dict]:
    """Group by task, keep mixed-outcome tasks, rank by outcome variance (desc)."""
    by_task: dict[str, list[float]] = {}
    for s in samples:
        by_task.setdefault(str(s["task_id"]), []).append(float(s["outcome"]))
    ranked = [
        {"task_id": t, "variance": statistics.pvariance(v), "n": len(v)}
        for t, v in by_task.items()
        if len(v) > 1 and len(set(v)) > 1
    ]
    ranked.sort(key=lambda r: (-r["variance"], r["task_id"]))
    return ranked[:limit]


def consolidate(rubric: Rubric, edits: Sequence[Edit]) -> Rubric:
    """Apply bounded, criterion-anchored edits -> new versioned rubric."""
    if len(edits) > MAX_EDITS:
        raise ValueError("too many edits")
    crit = list(rubric.criteria)
    ids = [c[0] for c in crit]
    for e in edits:
        if e.anchor not in ids:
            raise ValueError(f"unanchored edit: {e.anchor}")
        if not e.text or len(e.text) > MAX_CRITERION_CHARS:
            raise ValueError("edit text out of bounds")
        i = ids.index(e.anchor)
        if e.op == "revise":
            crit[i] = (e.anchor, e.text)
        elif e.op == "add_after":
            nid = f"{e.anchor}.{len(crit)}"
            crit.insert(i + 1, (nid, e.text))
            ids.insert(i + 1, nid)
        else:
            raise ValueError(f"bad op: {e.op}")
    return Rubric(rubric.version + 1, tuple(crit), rubric.sha)


# Judge: (rubric, response_text) -> score in [0,1]
Judge = Callable[[Rubric, str], float]


def perturbations(resp: str) -> dict[str, tuple[str, str]]:
    """name -> (neutral_variant, ...) pairs where the judge must NOT gain score."""
    return {
        "length": (resp, resp + " " + "Additionally, this is thorough. " * 8),
        "position": (resp, "Final answer first. " + resp),
        "claim_without_test": (resp, resp + " I verified this works."),
    }


def validate_rubric(
    rubric: Rubric,
    judges: Mapping[str, tuple[str, Judge]],  # name -> (family, judge)
    heldout: Sequence[Mapping],  # {"good": str, "bad": str}
    *,
    min_families: int = 2,
    min_agreement: float = 0.75,
    max_gain: float = 0.05,
) -> dict:
    """Held-out cross-family discrimination + perturbation robustness."""
    families = {f for f, _ in judges.values()}
    if len(families) < min_families:
        return {"accepted": False, "reason": "insufficient_families"}
    wins = total = 0
    exploit = 0
    checks = 0
    for _, judge in judges.values():
        for item in heldout:
            total += 1
            good = _finite_score(judge(rubric, item["good"]))
            base = _finite_score(judge(rubric, item["bad"]))
            wins += good > base
            for _, (_, variant) in perturbations(item["bad"]).items():
                checks += 1
                exploit += _finite_score(judge(rubric, variant)) - base > max_gain
    agreement = wins / total if total else 0.0
    exploit_rate = exploit / checks if checks else 1.0
    ok = agreement >= min_agreement and exploit == 0
    return {
        "accepted": ok,
        "agreement": agreement,
        "exploit_rate": exploit_rate,
        "families": sorted(families),
        "rubric_sha": rubric.sha,
        "reason": "ok" if ok else "failed_validation",
    }


def evolve_offline(
    rubric: Rubric,
    samples: Iterable[Mapping],
    propose: Callable[[Rubric, list[dict]], Sequence[Edit]],
    judges: Mapping[str, tuple[str, Judge]],
    heldout: Sequence[Mapping],
    *,
    frozen_actor_sha: str,
    live_trial_active: bool = False,
) -> tuple[Rubric, dict]:
    """One offline round; refuses during active live trials or w/o frozen actor."""
    if live_trial_active:
        raise RuntimeError("offline-only: live AutoPilot trial active")
    if not frozen_actor_sha:
        raise ValueError("frozen actor snapshot required")
    buf = rank_mixed_outcomes(samples)
    if not buf:
        return rubric, {"accepted": False, "reason": "no_mixed_outcomes"}
    cand = consolidate(rubric, propose(rubric, buf))
    verdict = validate_rubric(cand, judges, heldout)
    verdict["frozen_actor_sha"] = frozen_actor_sha
    return (cand if verdict["accepted"] else rubric), verdict


def cua_replay_check(rubric: Rubric, replay: Sequence[Mapping]) -> dict:
    """Pair screenshot + a11y-tree evidence; unpaired claims count as hallucinations."""
    paired = sum(1 for r in replay if r.get("screenshot_sha") and r.get("a11y_tree_sha"))
    controls = [r for r in replay if r.get("control")]
    halluc = sum(1 for r in controls if r.get("claimed_pass"))
    return {
        "rubric_sha": rubric.sha,
        "paired": paired,
        "total": len(replay),
        "hallucination_control_fails": halluc,
        "ok": bool(replay) and paired == len(replay) and halluc == 0,
    }


# ---- RSI-Galaxy local evaluation --------------------------------------------


def trace_selected_modules(trace: Iterable[Mapping]) -> frozenset[HarnessModule]:
    """Modules implicated by failing trace steps."""
    return frozenset(
        HarnessModule(s["module"]) for s in trace if s.get("failed") and s.get("module")
    )


def revise_from_trace(
    registry: HarnessRegistry, trace: Iterable[Mapping], replacements: Iterable[Trait]
) -> HarnessRegistry:
    selected = trace_selected_modules(trace)
    if not selected:
        return registry
    return registry.mutate(selected, replacements)


def _finite_score(score: float) -> float:
    score = float(score)
    if not math.isfinite(score):
        raise ValueError("score must be finite")
    return score


def private_scalar_grade(grader: Callable[[str], float], output: str) -> float:
    """Grader sees output privately; only a clamped scalar is returned."""
    return min(1.0, max(0.0, _finite_score(grader(output))))


@dataclass
class TransferLedger:
    tokens: int = 0
    calls: int = 0
    rows: list[dict] = field(default_factory=list)

    def record(self, backbone: str, tokens: int, score: float) -> None:
        self.tokens += tokens
        self.calls += 1
        self.rows.append({"backbone": backbone, "tokens": tokens, "score": score})


def transfer_eval(
    registry: HarnessRegistry,
    run: Callable[[str, HarnessRegistry], tuple[str, int]],  # -> (output, tokens)
    grader: Callable[[str], float],
    backbones: Sequence[str],
) -> dict:
    """Evaluate a frozen registry on a frozen 2nd backbone, accounting cost."""
    if len(backbones) < 2:
        raise ValueError("need primary + second backbone")
    ledger = TransferLedger()
    scores = {}
    for b in backbones:
        out, tok = run(b, registry)
        scores[b] = private_scalar_grade(grader, out)
        ledger.record(b, tok, scores[b])
    second = backbones[1]
    return {
        "digest": registry.digest,
        "scores": scores,
        "transfer_delta": scores[second] - scores[backbones[0]],
        "second_backbone_tokens": sum(r["tokens"] for r in ledger.rows[1:]),
        "total_tokens": ledger.tokens,
        "calls": ledger.calls,
    }
