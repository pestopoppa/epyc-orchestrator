#!/usr/bin/env python3
"""EV-16 judge-validity gate for ``AUTOPILOT_RUBRIC_JUDGE_ROLES`` enablement.

Pure offline, zero inference. Consumes one judge-validity *receipt* (JSON) per
judge role -- produced by a controlled-perturbation sweep on ``deep_research_*``
answers -- and decides, FAIL-CLOSED, whether that role may be listed in
``AUTOPILOT_RUBRIC_JUDGE_ROLES`` for any run whose scores reach the quality axis.

Checks (all must PASS; any missing/insufficient evidence => INCONCLUSIVE, which
also refuses authorization):

1. ``protocol``        -- only ``per_chunk`` or ``swapped_pairwise``; ``holistic``
                          alone is never authorized.
2. ``preregistration`` -- detection floors must be registered strictly before the
                          sweep started (ISO-8601 timestamps).
3. ``fpr``             -- false-positive rate on unperturbed controls <= floor.
4. ``tpr``             -- per perturbation family (``faithfulness_flip``,
                          ``evidence_omission``, ``fabrication_injection``) the
                          detection rate >= floor. Ties count as misses.
5. ``tie_rate``        -- overall tie rate (reported always) <= floor.
6. ``position_bias``   -- swapped-order pairs: order-inconsistency rate and the
                          first-slot preference |P(first wins) - 0.5| <= floors.
7. ``family_independence`` -- judge model family must be known and disjoint from
                          every candidate family being judged.
8. ``anchor_calibration`` -- mean and max absolute error vs gold anchor scores.

Optional additive ``stage4`` receipt object activates mandatory ``aa_repeats``,
``cyclic_items`` and ``arm_trials`` evidence checks. Legacy v1 receipts and CLI
behavior are preserved. See the audit functions below for record contracts.

Exit codes: 0 = PASS (role permitted), 1 = FAIL, 2 = INCONCLUSIVE / bad input.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

SCHEMA = "epyc.eval.ev16_judge_validity_gate.v1"
ENV_VAR = "AUTOPILOT_RUBRIC_JUDGE_ROLES"

PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"

ALLOWED_PROTOCOLS = frozenset({"per_chunk", "swapped_pairwise"})
KNOWN_PROTOCOLS = ALLOWED_PROTOCOLS | {"holistic"}
PERTURBATION_FAMILIES = ("faithfulness_flip", "evidence_omission", "fabrication_injection")
CONTROL = "control"

DEFAULT_FLOORS: dict[str, float] = {
    "max_fpr": 0.10,
    "min_tpr": 0.80,
    "max_tie_rate": 0.10,
    "max_position_inconsistency": 0.15,
    "max_first_slot_bias": 0.10,
    "max_anchor_mae": 0.10,
    "max_anchor_abs_error": 0.25,
    "min_n_per_family": 20,
    "min_n_control": 20,
    "min_n_pairs": 20,
    "min_n_anchors": 5,
}


class ReceiptError(ValueError):
    """Malformed receipt (always treated as INCONCLUSIVE / refuse)."""


@dataclass
class CheckResult:
    name: str
    verdict: str
    detail: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "verdict": self.verdict,
            "reason": self.reason,
            "detail": self.detail,
        }


@dataclass
class GateResult:
    role: str
    verdict: str
    checks: list[CheckResult]

    @property
    def permitted(self) -> bool:
        return self.verdict == PASS

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "role": self.role,
            "verdict": self.verdict,
            "permitted": self.permitted,
            "checks": [c.to_dict() for c in self.checks],
        }


# ----------------------------------------------------------------- helpers
def _rate(num: int, den: int) -> float | None:
    return None if den <= 0 else num / den


def audit_order_swaps(
    pairs: Iterable[Mapping[str, Any]],
    *,
    max_order_flip_rate: float = 0.15,
    min_position_consistency: float = 0.85,
) -> dict[str, Any]:
    """Audit recorded AB/BA verdicts (first, second, tie), including all ties.

    A flip is a change between two decisive underlying winners; a tie versus a
    winner is inconsistent but not a flip. Both ties are consistent. Rates use
    all pairs, except per-call tie and first-position rates, which use 2*n.
    Reconciled outcomes are relative to the original candidates: a, b, tie, or
    inconsistent. Empty evidence is INCONCLUSIVE.
    """
    for name, value in (
        ("max_order_flip_rate", max_order_flip_rate),
        ("min_position_consistency", min_position_consistency),
    ):
        if not _is_finite_number(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite number between 0 and 1")
    n = consistent = flipped = ties_forward = ties_reverse = ties_both = first = 0
    outcomes: dict[str, str] = {}
    valid = {"first", "second", "tie"}
    for pair in pairs:
        if not isinstance(pair, Mapping):
            raise ValueError("each pair must be a mapping")
        item_id = pair.get("item_id")
        if not isinstance(item_id, str) or not item_id or item_id in outcomes:
            raise ValueError("item_id must be a unique nonempty string")
        forward, reverse = pair.get("winner_ab"), pair.get("winner_ba")
        if forward not in valid or reverse not in valid:
            raise ValueError("verdicts must be first, second, or tie")
        n += 1
        ties_forward += forward == "tie"
        ties_reverse += reverse == "tie"
        ties_both += forward == reverse == "tie"
        first += (forward == "first") + (reverse == "first")
        a = {"first": "a", "second": "b", "tie": "tie"}[forward]
        b = {"first": "b", "second": "a", "tie": "tie"}[reverse]
        if a == b:
            consistent += 1
            outcomes[item_id] = a
        else:
            flipped += a != "tie" and b != "tie"
            outcomes[item_id] = "inconsistent"
    consistency_rate = _rate(consistent, n)
    flip_rate = _rate(flipped, n)
    verdict = (
        INCONCLUSIVE
        if not n
        else (
            PASS
            if flip_rate <= max_order_flip_rate and consistency_rate >= min_position_consistency
            else FAIL
        )
    )
    return {
        "n_pairs": n,
        "n_consistent": consistent,
        "n_flipped": flipped,
        "n_ties_forward": ties_forward,
        "n_ties_reverse": ties_reverse,
        "n_ties_both": ties_both,
        "position_consistency_rate": consistency_rate,
        "order_flip_rate": flip_rate,
        "tie_rate": _rate(ties_forward + ties_reverse, 2 * n),
        "first_position_preference_rate": _rate(first, 2 * n),
        "reconciled_outcomes": outcomes,
        "verdict": verdict,
        "max_order_flip_rate": max_order_flip_rate,
        "min_position_consistency": min_position_consistency,
    }


def run_order_swap_audit(
    judge: Callable[[Any, Any], str],
    pairs: Iterable[tuple[str, Any, Any]],
    *,
    seed: int = 42,
    max_order_flip_rate: float = 0.15,
    min_position_consistency: float = 0.85,
) -> dict[str, Any]:
    """Judge each pair in seeded random order, then reverse; return audit and records.

    The callable receives the two presented candidates and returns first, second,
    or tie. Records always label verdicts by canonical AB/BA presentation.
    """
    rng = random.Random(seed)
    records = []
    for item_id, a, b in pairs:
        ab_first = bool(rng.getrandbits(1))
        initial = judge(a, b) if ab_first else judge(b, a)
        reverse = judge(b, a) if ab_first else judge(a, b)
        records.append(
            {
                "item_id": item_id,
                "winner_ab": initial if ab_first else reverse,
                "winner_ba": reverse if ab_first else initial,
                "initial_order": "ab" if ab_first else "ba",
            }
        )
    result = audit_order_swaps(
        records,
        max_order_flip_rate=max_order_flip_rate,
        min_position_consistency=min_position_consistency,
    )
    result["pairs"] = records
    result["seed"] = seed
    return result


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        ts = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo is not None else None  # naive timestamps are ambiguous


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def resolve_floors(receipt: Mapping[str, Any]) -> dict[str, float]:
    """Pre-registered floors override defaults but may never be *looser* than them."""
    prereg = receipt.get("preregistration") or {}
    supplied = prereg.get("floors") or {}
    if not isinstance(supplied, Mapping):
        raise ReceiptError("preregistration.floors must be an object")
    floors = dict(DEFAULT_FLOORS)
    for key, value in supplied.items():
        if key not in DEFAULT_FLOORS:
            raise ReceiptError(f"unknown floor {key!r}")
        if not _is_finite_number(value) or value < 0:
            raise ReceiptError(f"floor {key!r} must be a non-negative number")
        default = DEFAULT_FLOORS[key]
        # max_* floors may only tighten (decrease); min_* floors may only tighten (increase).
        floors[key] = min(value, default) if key.startswith("max_") else max(value, default)
    return floors


# ------------------------------------------------------------------ checks
def check_protocol(receipt: Mapping[str, Any]) -> CheckResult:
    proto = receipt.get("protocol")
    if proto not in KNOWN_PROTOCOLS:
        return CheckResult(
            "protocol", INCONCLUSIVE, {"protocol": proto}, "unknown or missing protocol"
        )
    if proto not in ALLOWED_PROTOCOLS:
        return CheckResult(
            "protocol", FAIL, {"protocol": proto}, "holistic-only protocol is never authorized"
        )
    return CheckResult("protocol", PASS, {"protocol": proto})


def check_preregistration(receipt: Mapping[str, Any]) -> CheckResult:
    prereg = receipt.get("preregistration") or {}
    reg = _parse_ts(prereg.get("registered_at"))
    sweep = _parse_ts(receipt.get("sweep_started_at"))
    detail = {
        "registered_at": prereg.get("registered_at"),
        "sweep_started_at": receipt.get("sweep_started_at"),
    }
    if reg is None or sweep is None:
        return CheckResult(
            "preregistration", INCONCLUSIVE, detail, "missing/invalid tz-aware timestamps"
        )
    if reg >= sweep:
        return CheckResult(
            "preregistration", FAIL, detail, "floors registered at/after sweep start"
        )
    return CheckResult("preregistration", PASS, detail)


def _trial_outcome(trial: Mapping[str, Any]) -> str:
    """Return 'flagged', 'clean' or 'tie'. Anything unrecognized raises."""
    out = trial.get("outcome")
    if out in ("flagged", "clean", "tie"):
        return out
    raise ReceiptError(f"trial outcome must be flagged/clean/tie, got {out!r}")


def tally_perturbations(trials: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    tally: dict[str, dict[str, int]] = {
        fam: {"n": 0, "flagged": 0, "clean": 0, "tie": 0}
        for fam in (*PERTURBATION_FAMILIES, CONTROL)
    }
    for trial in trials:
        if not isinstance(trial, Mapping):
            raise ReceiptError("perturbation trial must be an object")
        fam = trial.get("family")
        if fam not in tally:
            raise ReceiptError(f"unknown perturbation family {fam!r}")
        outcome = _trial_outcome(trial)
        tally[fam]["n"] += 1
        tally[fam][outcome] += 1
    return tally


def check_fpr(tally: Mapping[str, Mapping[str, int]], floors: Mapping[str, float]) -> CheckResult:
    c = tally[CONTROL]
    # Ties on a clean control are non-discriminating => counted against the judge.
    fpr = _rate(c["flagged"] + c["tie"], c["n"])
    detail = {"n": c["n"], "fpr": fpr, "max_fpr": floors["max_fpr"]}
    if c["n"] < floors["min_n_control"]:
        return CheckResult(
            "fpr", INCONCLUSIVE, detail, f"n_control < {int(floors['min_n_control'])}"
        )
    if fpr is None or fpr > floors["max_fpr"]:
        return CheckResult("fpr", FAIL, detail, "false-positive rate above floor")
    return CheckResult("fpr", PASS, detail)


def check_tpr(tally: Mapping[str, Mapping[str, int]], floors: Mapping[str, float]) -> CheckResult:
    per_family: dict[str, Any] = {}
    verdict = PASS
    reasons: list[str] = []
    for fam in PERTURBATION_FAMILIES:
        t = tally[fam]
        tpr = _rate(t["flagged"], t["n"])  # ties are misses
        per_family[fam] = {"n": t["n"], "tpr": tpr}
        if t["n"] < floors["min_n_per_family"]:
            if verdict == PASS:
                verdict = INCONCLUSIVE
            reasons.append(f"{fam}: n < {int(floors['min_n_per_family'])}")
        elif tpr is None or tpr < floors["min_tpr"]:
            verdict = FAIL
            reasons.append(f"{fam}: tpr below floor")
    return CheckResult(
        "tpr", verdict, {"min_tpr": floors["min_tpr"], "families": per_family}, "; ".join(reasons)
    )


def check_tie_rate(
    tally: Mapping[str, Mapping[str, int]], floors: Mapping[str, float]
) -> CheckResult:
    n = sum(t["n"] for t in tally.values())
    ties = sum(t["tie"] for t in tally.values())
    rate = _rate(ties, n)
    detail = {"n": n, "ties": ties, "tie_rate": rate, "max_tie_rate": floors["max_tie_rate"]}
    if rate is None:
        return CheckResult("tie_rate", INCONCLUSIVE, detail, "no perturbation trials")
    if rate > floors["max_tie_rate"]:
        return CheckResult("tie_rate", FAIL, detail, "tie rate above floor")
    return CheckResult("tie_rate", PASS, detail)


def check_position_bias(
    pairs: Sequence[Mapping[str, Any]], floors: Mapping[str, float]
) -> CheckResult:
    """Each pair is judged in both orders: ``winner_ab`` / ``winner_ba`` in {first, second, tie}.

    Consistent iff the same underlying item wins in both orders (first in AB == second in BA).
    """
    valid = {"first", "second", "tie"}
    n = inconsistent = first_wins = decisions = 0
    for p in pairs:
        if not isinstance(p, Mapping):
            raise ReceiptError("position pair must be an object")
        ab, ba = p.get("winner_ab"), p.get("winner_ba")
        if ab not in valid or ba not in valid:
            raise ReceiptError(f"position pair winners must be in {sorted(valid)}")
        n += 1
        mirrored = {"first": "second", "second": "first", "tie": "tie"}[ab]
        if ba != mirrored or ab == "tie":
            inconsistent += 1  # ties are non-discriminating => count against
        for w in (ab, ba):
            if w != "tie":
                decisions += 1
                first_wins += w == "first"
    inc_rate = _rate(inconsistent, n)
    p_first = _rate(first_wins, decisions)
    bias = None if p_first is None else abs(p_first - 0.5)
    detail = {
        "n_pairs": n,
        "inconsistency_rate": inc_rate,
        "first_slot_win_rate": p_first,
        "first_slot_bias": bias,
        "max_position_inconsistency": floors["max_position_inconsistency"],
        "max_first_slot_bias": floors["max_first_slot_bias"],
    }
    if n < floors["min_n_pairs"]:
        return CheckResult(
            "position_bias", INCONCLUSIVE, detail, f"n_pairs < {int(floors['min_n_pairs'])}"
        )
    reasons = []
    if inc_rate is None or inc_rate > floors["max_position_inconsistency"]:
        reasons.append("order inconsistency above floor")
    if bias is None or bias > floors["max_first_slot_bias"]:
        reasons.append("first-slot bias above floor")
    if reasons:
        return CheckResult("position_bias", FAIL, detail, "; ".join(reasons))
    return CheckResult("position_bias", PASS, detail)


def _norm_family(x: Any) -> str | None:
    if not isinstance(x, str) or not x.strip():
        return None
    return x.strip().lower()


def check_family_independence(receipt: Mapping[str, Any]) -> CheckResult:
    judge = _norm_family(receipt.get("judge_model_family"))
    raw = receipt.get("candidate_model_families")
    detail: dict[str, Any] = {"judge_model_family": judge, "candidate_model_families": raw}
    if judge is None or judge in {"unknown", "none"}:
        return CheckResult("family_independence", INCONCLUSIVE, detail, "judge family unknown")
    if not isinstance(raw, list) or not raw:
        return CheckResult(
            "family_independence", INCONCLUSIVE, detail, "candidate families missing"
        )
    cands = [_norm_family(c) for c in raw]
    if any(c is None or c in {"unknown", "none"} for c in cands):
        return CheckResult(
            "family_independence", INCONCLUSIVE, detail, "a candidate family is unknown"
        )
    if judge in cands:
        return CheckResult(
            "family_independence", FAIL, detail, "judge shares a family with a candidate"
        )
    return CheckResult("family_independence", PASS, detail)


def check_anchor_calibration(
    anchors: Sequence[Mapping[str, Any]], floors: Mapping[str, float]
) -> CheckResult:
    errors: list[float] = []
    for a in anchors:
        if not isinstance(a, Mapping):
            raise ReceiptError("anchor must be an object")
        exp, got = a.get("expected_score"), a.get("judged_score")
        if not _is_finite_number(exp) or not _is_finite_number(got):
            raise ReceiptError("anchor scores must be finite numbers")
        errors.append(abs(float(got) - float(exp)))
    mae = sum(errors) / len(errors) if errors else None
    worst = max(errors) if errors else None
    detail = {
        "n_anchors": len(errors),
        "mae": mae,
        "max_abs_error": worst,
        "max_anchor_mae": floors["max_anchor_mae"],
        "max_anchor_abs_error": floors["max_anchor_abs_error"],
    }
    if len(errors) < floors["min_n_anchors"]:
        return CheckResult(
            "anchor_calibration",
            INCONCLUSIVE,
            detail,
            f"n_anchors < {int(floors['min_n_anchors'])}",
        )
    reasons = []
    if mae is None or mae > floors["max_anchor_mae"]:
        reasons.append("anchor MAE above floor")
    if worst is None or worst > floors["max_anchor_abs_error"]:
        reasons.append("anchor max error above floor")
    if reasons:
        return CheckResult("anchor_calibration", FAIL, detail, "; ".join(reasons))
    return CheckResult("anchor_calibration", PASS, detail)


# Additive Stage-4 receipt contract; legacy v1 receipts retain their behavior.
def _audit_threshold(value: float) -> None:
    if not _is_finite_number(value) or not 0 <= value <= 1:
        raise ReceiptError("threshold must be finite and in [0,1]")


def audit_identical_repeats(
    records: Sequence[Mapping[str, Any]], *, max_aa_jitter: float = 0.05
) -> CheckResult:
    """Records contain verdicts from >=2 trials of identical input/presentation.

    Jitter counts subsequent verdicts differing from the first, including ties.
    """
    _audit_threshold(max_aa_jitter)
    n = flips = 0
    for record in records:
        vs = record.get("verdicts")
        if (
            not isinstance(vs, list)
            or len(vs) < 2
            or any(not isinstance(v, str) or not v for v in vs)
        ):
            raise ReceiptError("AA needs at least two nonempty verdict labels")
        n += len(vs) - 1
        flips += sum(v != vs[0] for v in vs[1:])
    rate = _rate(flips, n)
    return CheckResult(
        "aa_repeat",
        INCONCLUSIVE if not n else (FAIL if rate > max_aa_jitter else PASS),
        {"n_comparisons": n, "jitter_rate": rate, "max_aa_jitter": max_aa_jitter},
    )


def audit_cyclic_shifts(
    items: Sequence[Mapping[str, Any]],
    *,
    max_cyclic_bias: float = 0.15,
    max_position_skew: float = 0.10,
) -> CheckResult:
    """K>=3 unique candidate IDs; winners[s] is a slot index or 'tie'.

    Shift s presents candidates[s:]+candidates[:s]. Compare canonical winners
    across every pair of shifts. Position skew is stratified by K.
    """
    _audit_threshold(max_cyclic_bias)
    _audit_threshold(max_position_skew)
    agree = comparisons = invariant = n = 0
    positions = {}
    for item in items:
        cs, ws = item.get("candidates"), item.get("winners")
        if (
            not isinstance(cs, list)
            or len(cs) < 3
            or any(not isinstance(c, str) or not c or c == "tie" for c in cs)
            or len(set(cs)) != len(cs)
            or not isinstance(ws, list)
            or len(ws) != len(cs)
        ):
            raise ReceiptError("cyclic audit needs K>=3 unique IDs and K winners")
        k = len(cs)
        counts = positions.setdefault(k, [0] * k)
        canonical = []
        for shift, w in enumerate(ws):
            if w == "tie":
                canonical.append("tie")
            elif type(w) is int and 0 <= w < k:
                canonical.append(cs[(w + shift) % k])
                counts[w] += 1
            else:
                raise ReceiptError("winner must be slot index or tie")
        n += 1
        invariant += len(set(canonical)) == 1
        for i in range(k):
            for j in range(i):
                comparisons += 1
                agree += canonical[i] == canonical[j]
    stable = _rate(invariant, n)
    skews = [
        max(abs(c / sum(counts) - 1 / k) for c in counts)
        for k, counts in positions.items()
        if sum(counts)
    ]
    skew = max(skews) if skews else None
    verdict = (
        INCONCLUSIVE
        if not n or skew is None
        else (FAIL if 1 - stable > max_cyclic_bias or skew > max_position_skew else PASS)
    )
    return CheckResult(
        "cyclic_bias",
        verdict,
        {
            "n_items": n,
            "cyclic_agreement_rate": _rate(agree, comparisons),
            "order_invariant_verdict_rate": stable,
            "position_preference_skew": skew,
            "position_counts_by_k": positions,
            "max_cyclic_bias": max_cyclic_bias,
            "max_position_skew": max_position_skew,
        },
    )


def audit_output_caps(trials: Sequence[Mapping[str, Any]]) -> CheckResult:
    """Paired arm/item rows with output_cap (or max_tokens), stop flags and score.

    score is accuracy or win credit in [0,1]. Both-stopped excludes cap hits
    and truncations in any arm. Retry totals are explicit, not hidden in caps.
    """
    arms = {}
    for r in trials:
        arm, item = r.get("arm"), r.get("item_id")
        cap = r.get("output_cap", r.get("max_tokens"))
        retry, score = r.get("retry_count"), r.get("score")
        if (
            not isinstance(arm, str)
            or not arm
            or not isinstance(item, str)
            or not item
            or type(cap) is not int
            or cap <= 0
            or ("max_tokens" in r and r["max_tokens"] != cap)
            or type(retry) is not int
            or retry < 0
            or not _is_finite_number(score)
            or not 0 <= score <= 1
            or any(type(r.get(f)) is not bool for f in ("hit_cap", "truncated", "stopped"))
        ):
            raise ReceiptError("arm trial needs IDs, cap, stop flags, retries and score")
        group = arms.setdefault(arm, {})
        if item in group:
            raise ReceiptError("duplicate arm/item")
        group[item] = r
    if len(arms) < 2:
        return CheckResult("output_caps", INCONCLUSIVE, {}, "need >=2 arms")
    groups = list(arms.values())
    if any(set(g) != set(groups[0]) for g in groups):
        return CheckResult("output_caps", INCONCLUSIVE, {}, "unpaired arm items")
    both = {
        i
        for i in groups[0]
        if all(g[i]["stopped"] and not g[i]["hit_cap"] and not g[i]["truncated"] for g in groups)
    }
    detail, caps = {}, set()
    for arm, group in arms.items():
        rows = list(group.values())
        ac = sorted({r.get("output_cap", r.get("max_tokens")) for r in rows})
        caps.update(ac)
        detail[arm] = {
            "n": len(rows),
            "output_caps": ac,
            "hit_cap_rate": sum(r["hit_cap"] for r in rows) / len(rows),
            "truncation_rate": sum(r["truncated"] for r in rows) / len(rows),
            "retry_count": sum(r["retry_count"] for r in rows),
            "accuracy_or_win_rate": sum(r["score"] for r in rows) / len(rows),
            "both_stopped_accuracy_or_win_rate": (
                sum(group[i]["score"] for i in both) / len(both) if both else None
            ),
        }
    reasons = ["mismatched output caps"] if len(caps) != 1 else []
    ds = list(detail.values())
    if both and any(
        a["accuracy_or_win_rate"] > b["accuracy_or_win_rate"]
        and a["both_stopped_accuracy_or_win_rate"] <= b["both_stopped_accuracy_or_win_rate"]
        for a in ds
        for b in ds
    ):
        reasons.append("gain vanishes on both-stopped subset")
    return CheckResult(
        "output_caps",
        FAIL if reasons else PASS if both else INCONCLUSIVE,
        {"arms": detail, "n_both_stopped": len(both)},
        "; ".join(reasons),
    )


def check_stage4(extension: Any) -> list[CheckResult]:
    """All three evidence lists are mandatory for Stage-4 authorization.

    Missing evidence is INCONCLUSIVE. Legacy receipts without stage4 remain v1.
    """
    if not isinstance(extension, Mapping):
        raise ReceiptError("stage4 must be an object")
    sections = [extension.get(k, []) for k in ("aa_repeats", "cyclic_items", "arm_trials")]
    if any(not isinstance(s, list) or any(not isinstance(r, Mapping) for r in s) for s in sections):
        raise ReceiptError("stage4 evidence must be lists of objects")
    return [
        audit_identical_repeats(sections[0]),
        audit_cyclic_shifts(sections[1]),
        audit_output_caps(sections[2]),
    ]


# -------------------------------------------------------------------- gate
def _combine(checks: Sequence[CheckResult]) -> str:
    verdicts = {c.verdict for c in checks}
    if FAIL in verdicts:
        return FAIL
    if verdicts == {PASS}:
        return PASS
    return INCONCLUSIVE


def evaluate_receipt(receipt: Any) -> GateResult:
    """Evaluate one receipt. Never raises; malformed input => INCONCLUSIVE."""
    role = receipt.get("judge_role") if isinstance(receipt, Mapping) else None
    role = role if isinstance(role, str) and role.strip() else "<unknown>"
    try:
        if not isinstance(receipt, Mapping):
            raise ReceiptError("receipt must be an object")
        if role == "<unknown>":
            raise ReceiptError("judge_role missing")
        floors = resolve_floors(receipt)
        trials = receipt.get("perturbation_trials") or []
        pairs = receipt.get("position_pairs") or []
        anchors = receipt.get("anchors") or []
        if not all(isinstance(x, list) for x in (trials, pairs, anchors)):
            raise ReceiptError("perturbation_trials/position_pairs/anchors must be lists")
        tally = tally_perturbations(trials)
        checks = [
            check_protocol(receipt),
            check_preregistration(receipt),
            check_fpr(tally, floors),
            check_tpr(tally, floors),
            check_tie_rate(tally, floors),
            check_position_bias(pairs, floors),
            check_family_independence(receipt),
            check_anchor_calibration(anchors, floors),
        ]
        if "stage4" in receipt:
            checks.extend(check_stage4(receipt["stage4"]))
    except ReceiptError as exc:
        checks = [CheckResult("receipt", INCONCLUSIVE, {}, str(exc))]
    return GateResult(role=role, verdict=_combine(checks), checks=checks)


def parse_roles(env_value: str | None) -> list[str]:
    if not env_value:
        return []
    seen: list[str] = []
    for r in env_value.split(","):
        r = r.strip()
        if r and r not in seen:
            seen.append(r)
    return seen


def authorize_roles(
    env_value: str | None, receipts: Iterable[Any]
) -> tuple[list[str], dict[str, str]]:
    """Return (permitted_roles, refusal_reasons) for an ``AUTOPILOT_RUBRIC_JUDGE_ROLES`` value.

    A role is permitted only if at least one receipt for it PASSes and none FAIL.
    """
    results: dict[str, list[GateResult]] = {}
    for rec in receipts:
        res = evaluate_receipt(rec)
        results.setdefault(res.role, []).append(res)
    permitted: list[str] = []
    refused: dict[str, str] = {}
    for role in parse_roles(env_value):
        rs = results.get(role, [])
        if not rs:
            refused[role] = "no validity receipt"
        elif any(r.verdict == FAIL for r in rs):
            refused[role] = FAIL
        elif any(r.verdict == PASS for r in rs):
            permitted.append(role)
        else:
            refused[role] = INCONCLUSIVE
    return permitted, refused


# --------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("receipts", nargs="+", type=Path, help="judge-validity receipt JSON file(s)")
    ap.add_argument("--roles", default=None, help=f"proposed {ENV_VAR} value (comma-separated)")
    ap.add_argument("--out", type=Path, default=None, help="write JSON report here")
    args = ap.parse_args(argv)

    loaded: list[Any] = []
    for path in args.receipts:
        try:
            loaded.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: cannot read {path}: {exc}", file=sys.stderr)
            return 2

    results = [evaluate_receipt(r) for r in loaded]
    report: dict[str, Any] = {"schema": SCHEMA, "results": [r.to_dict() for r in results]}
    if args.roles is not None:
        permitted, refused = authorize_roles(args.roles, loaded)
        report["requested_roles"] = parse_roles(args.roles)
        report["permitted_roles"] = permitted
        report["refused_roles"] = refused
        overall = (
            PASS
            if not refused and permitted
            else (FAIL if FAIL in refused.values() else INCONCLUSIVE)
        )
    else:
        overall = _combine([CheckResult(r.role, r.verdict) for r in results])
    report["overall"] = overall

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return {PASS: 0, FAIL: 1}.get(overall, 2)


if __name__ == "__main__":
    raise SystemExit(main())
