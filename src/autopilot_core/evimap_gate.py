"""EviMap probe/gate/credit (AP-EVIMAP-RERUN-GATE-AND-CREDIT-1). Stateless, pure Python.

Offline transcription of the EviMap (MIT, arXiv:2612.48915) evidence rules; shadow only.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

EVIMAP_UPSTREAM_REPO = "EviMap/EviMap"
# w1_evimap_lora_code.md (intake-5180) names the repo and the files to pin
# (verse/evolution/{probes,gates,evimap}.py) but records NO commit hash. The 3ba9f866
# hash in that doc belongs to intake-5182 (a different repo). Never invent one: stays
# None until an operator resolves the immutable SHA online and fills it in.
EVIMAP_UPSTREAM_REF_COMMIT: str | None = "7ce12395a216fe863c8a87e07a9f91167bd4b960"
EVIMAP_PROVENANCE: dict[str, Any] = {
    "repo": EVIMAP_UPSTREAM_REPO,
    "license": "MIT",
    "paper": "arXiv:2612.48915v1",
    "intake": "intake-5180",
    "files": ["verse/evolution/probes.py", "verse/evolution/gates.py", "verse/evolution/evimap.py"],
    "commit": EVIMAP_UPSTREAM_REF_COMMIT,
    "commit_status": "pinned_upstream_head",
}

BUCKETS = ("always_pass", "always_fail", "flaky", "frontier")


def smoothed_pass_rate(passes: int, trials: int) -> float:
    """Jeffreys posterior mean p = (k + 0.5) / (n + 1)."""
    return (passes + 0.5) / (trials + 1.0)


class EviMapHistoryMap:
    """Per-item trials/passes with stability-bucket classification."""

    def __init__(self, *, min_trials: int = 2, flaky_low: float = 0.35, flaky_high: float = 0.65) -> None:
        self.min_trials, self.flaky_low, self.flaky_high = min_trials, flaky_low, flaky_high
        self._h: dict[str, list[int]] = {}

    def record(self, item: str, passed: bool) -> None:
        t = self._h.setdefault(str(item), [0, 0])
        t[0] += 1
        t[1] += 1 if passed else 0

    def counts(self, item: str) -> tuple[int, int]:
        t = self._h.get(str(item), [0, 0])
        return t[0], t[1]

    def pass_rate(self, item: str) -> float:
        n, k = self.counts(item)
        return smoothed_pass_rate(k, n)

    def classify(self, item: str) -> str:
        """always_pass/always_fail need >= min_trials unanimous runs; otherwise mixed history
        is 'flaky' when the smoothed rate is in [flaky_low, flaky_high], else 'frontier'
        (mixed but leaning one way, or too few trials)."""
        n, k = self.counts(item)
        if n >= self.min_trials and k == n:
            return "always_pass"
        if n >= self.min_trials and k == 0:
            return "always_fail"
        p = smoothed_pass_rate(k, n)
        return "flaky" if (n > 0 and self.flaky_low <= p <= self.flaky_high) else "frontier"

    def ranked(self) -> list[str]:
        """Deterministic order: bucket order, then closeness of p to 0.5, then item id."""
        return sorted(self._h, key=lambda i: (BUCKETS.index(self.classify(i)), abs(self.pass_rate(i) - 0.5), i))

    def summary(self) -> dict[str, Any]:
        out = {b: 0 for b in BUCKETS}
        for i in self._h:
            out[self.classify(i)] += 1
        return {"buckets": out, "items": len(self._h)}


def _num(v: Any) -> float:
    return float(v)


def select_and_rerun_top_candidate(
    candidates: Sequence[Mapping[str, Any]],
    parent_baseline: Mapping[str, Any],
    rerun_fn: Callable[[Mapping[str, Any], list[str]], Mapping[str, Any]],
    *,
    accept_qids: Sequence[str] | None = None,
    sigma_factor: float = 0.5,
) -> dict[str, Any]:
    """Rerun ONLY the top candidate (score desc, id asc) on matched prompts vs the frozen parent.

    Each candidate: {"id", "score", "outcomes": {qid: pass}} from the first pass. Gains are in
    success counts. Keep iff rerun gain G2 > 0 and mean(G1, G2) >= sigma_factor * sigma, with
    sigma = sqrt(sum p(1-p)) over parent outcomes (std of the parent success count)."""
    if not candidates:
        return {"decision": "no_candidate", "keep": False, "reruns": 0}
    top = sorted(candidates, key=lambda c: (-_num(c.get("score", 0.0)), str(c.get("id"))))[0]
    first = top.get("outcomes") or {}
    matched = sorted(set(accept_qids if accept_qids is not None else first) & set(parent_baseline) & set(first))
    if not matched:
        return {"decision": "no_matched_prompts", "keep": False, "reruns": 0, "candidate_id": str(top.get("id"))}
    parent = {q: _num(parent_baseline[q]) for q in matched}  # frozen: never re-evaluated
    rerun = rerun_fn(top, list(matched))
    g1 = sum(_num(first[q]) - parent[q] for q in matched)
    g2 = sum(_num(rerun[q]) - parent[q] for q in matched)
    sigma = math.sqrt(sum(smoothed_pass_rate(v, 1) * (1 - smoothed_pass_rate(v, 1)) for v in parent.values()))
    mean_gain = (g1 + g2) / 2.0
    keep = g2 > 0 and mean_gain >= sigma_factor * sigma
    return {
        "decision": "keep" if keep else "reject",
        "keep": keep,
        "candidate_id": str(top.get("id")),
        "reruns": 1,
        "matched_qids": matched,
        "g1": g1,
        "g2": g2,
        "mean_gain": mean_gain,
        "sigma": sigma,
        "threshold": sigma_factor * sigma,
    }


def evaluate_bugfix_credit(
    prior_parent_outcomes: Mapping[str, Sequence[bool]],
    candidate_runs: Sequence[Mapping[str, bool]],
    *,
    min_reversals: int = 2,
    min_prior: int = 2,
) -> dict[str, Any]:
    """Credit an item fail->pass only if it has >= min_prior prior parent outcomes, all fails,
    and >= min_reversals candidate runs that pass it (mixed history never earns credit)."""
    credited, denied = [], {}
    for q in sorted(prior_parent_outcomes):
        prior = [bool(x) for x in prior_parent_outcomes[q]]
        rev = sum(1 for run in candidate_runs if q in run and bool(run[q]))
        if len(prior) < min_prior or any(prior):
            denied[q] = "inconsistent_or_insufficient_prior"
        elif rev < min_reversals:
            denied[q] = f"reversals_{rev}_lt_{min_reversals}"
        else:
            credited.append(q)
    return {"credited": credited, "denied": denied, "min_reversals": min_reversals, "credit": len(credited)}


def shadow_summary(
    history: EviMapHistoryMap,
    candidates: Sequence[Mapping[str, Any]],
    parent_baseline: Mapping[str, Any],
    rerun_fn: Callable[[Mapping[str, Any], list[str]], Mapping[str, Any]],
    prior_parent_outcomes: Mapping[str, Sequence[bool]],
    candidate_runs: Sequence[Mapping[str, bool]],
) -> dict[str, Any]:
    return {
        "provenance": EVIMAP_PROVENANCE,
        "stability": history.summary(),
        "rerun": select_and_rerun_top_candidate(candidates, parent_baseline, rerun_fn),
        "credit": evaluate_bugfix_credit(prior_parent_outcomes, candidate_runs),
    }
