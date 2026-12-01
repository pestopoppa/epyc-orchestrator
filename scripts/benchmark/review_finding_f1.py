#!/usr/bin/env python3
"""EV-13 local code-review finding-F1 scorer and EV-6 cross-family judge-swap harness.

Clean-room scorer implementing Factory/Augment-v1 finding-F1 evaluation:
  - Per-finding Precision, Recall, and F1 via 1-to-1 bipartite matching
    (exact O(N^3) Hungarian maximum-weight matching or greedy fallback) on
    normalized file path + line-range overlap + issue class / judge verdict.
  - Low-severity golden exclusion rule: low-severity goldens never count as FN,
    and candidate findings whose only match is a low-severity golden are neutral
    (neither TP nor FP).
  - Micro-averaged P/R/F1 across PR cases and Mean-F1 / population StdDev
    across >= 3 runs.
  - Fail-closed EV-6 cross-family enforcement via ``cross_family_status`` from
    ``src.autopilot_core.verification_families`` (same backend as
    ``scripts/autopilot/eval_tower.py::check_cross_family``).
  - EV-6 judge-swap sensitivity gate: ``abs(f1_judge_a - f1_judge_b) <= 2.0 pp``.
  - Self-contained ``--stub`` offline execution over a 12-bug (+ 2 low-severity)
    multi-language fixture set, plus ``--live`` `/v1/chat/completions` runner.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Literal, Sequence
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.autopilot_core.verification_families import (  # noqa: E402
    classify_model_family,
    cross_family_status,
    resolve_family_input,
)

REPORT_SCHEMA = "ev13.review_finding_f1_report.v1"
LOW_SEVERITY = "low"
DEFAULT_MAX_SWAP_PP = 2.0
DEFAULT_LINE_TOLERANCE = 2
_CARDINALITY_BONUS = 100.0

MatchingMode = Literal["hungarian", "greedy"]

_ISSUE_CLASS_ALIASES: dict[str, str] = {
    "sql-injection": "sql_injection",
    "sqli": "sql_injection",
    "xss": "cross_site_scripting",
    "cross-site-scripting": "cross_site_scripting",
    "uaf": "use_after_free",
    "use-after-free": "use_after_free",
    "path-traversal": "path_traversal",
    "dir_traversal": "path_traversal",
    "race-condition": "data_race",
    "race_condition": "data_race",
    "concurrent_map_write": "data_race",
    "off-by-one": "off_by_one",
    "integer-overflow": "integer_overflow",
    "int_overflow": "integer_overflow",
    "integer-underflow": "integer_underflow",
    "int_underflow": "integer_underflow",
    "unchecked-error": "unchecked_error",
    "missing-await": "missing_await",
    "mutable-default": "mutable_default",
    "panic-unwrap": "unhandled_panic",
    "unwrap_panic": "unhandled_panic",
}


class EV6CrossFamilyError(ValueError):
    """Raised fail-closed when reader/judge violate EV-6 cross-family independence."""


class JudgeSwapGateError(ValueError):
    """Raised fail-closed when judge-swap F1 sensitivity exceeds tolerance."""


@dataclass(frozen=True)
class CrossFamilyVerdict:
    reader_model: str
    judge_model: str
    reader_resolved: str
    judge_resolved: str
    reader_family: str
    judge_family: str
    independent: bool
    status: str
    reason: str


@dataclass(frozen=True)
class NormalizedFinding:
    finding_id: str
    file: str | None
    line_start: int | None
    line_end: int | None
    issue_class: str
    severity: str
    comment: str
    language: str | None = None
    judge_verdict: bool | None = None
    matched_golden_id: str | None = None


@dataclass(frozen=True)
class CaseCounts:
    case_id: str
    tp: int
    fp: int
    fn: int
    neutral_low: int


@dataclass(frozen=True)
class PRMetrics:
    tp: int
    fp: int
    fn: int
    neutral_low: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class JudgeSwapResult:
    judge_a: str
    judge_b: str
    f1_a: float
    f1_b: float
    delta_f1: float
    delta_pp: float
    max_delta_pp: float
    passed: bool
    reason: str
    cross_family_a: CrossFamilyVerdict | None = None
    cross_family_b: CrossFamilyVerdict | None = None


def check_cross_family(
    reader_model: str,
    judge_model: str,
    *,
    registry: dict[str, Any] | None = None,
) -> bool:
    """EV-6 cross-family predicate (delegates to ``verification_families.cross_family_status``)."""
    independent, _status = cross_family_status(reader_model, judge_model, registry=registry)
    return independent


def enforce_cross_family(
    reader_model: str,
    judge_model: str,
    *,
    allow_unknown: bool = False,
    cross_family_fn: Callable[[str, str], bool] | None = None,
    registry: dict[str, Any] | None = None,
) -> CrossFamilyVerdict:
    """Enforce EV-6 cross-family judge independence; fail closed by raising ``EV6CrossFamilyError``."""
    r_clean = str(reader_model or "").strip()
    j_clean = str(judge_model or "").strip()
    r_resolved = resolve_family_input(r_clean, registry=registry)
    j_resolved = resolve_family_input(j_clean, registry=registry)
    r_fam = classify_model_family(r_resolved)
    j_fam = classify_model_family(j_resolved)

    if not r_clean or not j_clean:
        raise EV6CrossFamilyError("EV-6 refusal: reader_model and judge_model must both be non-empty")

    if r_clean.lower() == j_clean.lower() or r_resolved.lower() == j_resolved.lower():
        raise EV6CrossFamilyError(
            f"EV-6 refusal: self-judging forbidden (reader={r_clean!r}, judge={j_clean!r})"
        )

    if cross_family_fn is not None:
        independent = bool(cross_family_fn(r_clean, j_clean))
        status = "cross_family" if independent else "same_family"
    else:
        independent, status = cross_family_status(r_clean, j_clean, registry=registry)

    if not independent and status == "unverified" and allow_unknown:
        return CrossFamilyVerdict(
            reader_model=r_clean,
            judge_model=j_clean,
            reader_resolved=r_resolved,
            judge_resolved=j_resolved,
            reader_family=r_fam,
            judge_family=j_fam,
            independent=True,
            status="unverified_allowed",
            reason="ALLOWED: unverified family override enabled",
        )

    if not independent:
        raise EV6CrossFamilyError(
            f"EV-6 refusal ({status}): reader={r_clean!r} [{r_fam}] cannot be judged by "
            f"judge={j_clean!r} [{j_fam}]"
        )

    return CrossFamilyVerdict(
        reader_model=r_clean,
        judge_model=j_clean,
        reader_resolved=r_resolved,
        judge_resolved=j_resolved,
        reader_family=r_fam,
        judge_family=j_fam,
        independent=True,
        status=status,
        reason=f"OK: cross-family verified ({r_fam} reader vs {j_fam} judge)",
    )


def _norm_path(path: Any) -> str | None:
    if path is None:
        return None
    text = str(path).strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text or None


def _norm_issue_class(raw: Any) -> str:
    text = str(raw or "").strip().lower().replace(" ", "_")
    if not text:
        return "unspecified"
    return _ISSUE_CLASS_ALIASES.get(text, text.replace("-", "_"))


def _int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_finding(item: dict[str, Any], *, default_id: str) -> NormalizedFinding:
    """Normalize local golden, Augment-v1, or candidate finding dicts."""
    loc = item.get("location") if isinstance(item.get("location"), dict) else {}
    file_path = _norm_path(item.get("file") if item.get("file") is not None else loc.get("file"))
    line_start = _int_or_none(
        item.get("line_start")
        if item.get("line_start") is not None
        else (item.get("line") if item.get("line") is not None else loc.get("line_start"))
    )
    line_end = _int_or_none(
        item.get("line_end") if item.get("line_end") is not None else loc.get("line_end")
    )
    if line_start is not None and line_end is None:
        line_end = line_start
    if line_start is not None and line_end is not None and line_end < line_start:
        line_start, line_end = line_end, line_start

    raw_class = (
        item.get("issue_class")
        or item.get("criterion")
        or item.get("category")
        or "unspecified"
    )
    finding_id = str(
        item.get("golden_id") or item.get("finding_id") or item.get("id") or default_id
    )
    judge_verdict_raw = item.get("judge_verdict")
    judge_verdict = (
        bool(judge_verdict_raw) if isinstance(judge_verdict_raw, bool) else None
    )
    matched_gid = item.get("matched_golden_id")
    return NormalizedFinding(
        finding_id=finding_id,
        file=file_path,
        line_start=line_start,
        line_end=line_end,
        issue_class=_norm_issue_class(raw_class),
        severity=str(item.get("severity") or "medium").strip().lower(),
        comment=str(item.get("comment") or item.get("description") or "").strip(),
        language=str(item.get("language")).strip().lower() if item.get("language") else None,
        judge_verdict=judge_verdict,
        matched_golden_id=str(matched_gid) if matched_gid is not None else None,
    )


def location_overlap_score(
    cand: NormalizedFinding,
    gold: NormalizedFinding,
    *,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
) -> float | None:
    """Return overlap score in ``(0.0, 1.0]`` when locations are compatible, else ``None``."""
    if cand.file is not None and gold.file is not None and cand.file != gold.file:
        return None
    if cand.file is None or gold.file is None:
        return 0.5
    if cand.line_start is None or gold.line_start is None:
        return 0.75
    c_start, c_end = cand.line_start, cand.line_end if cand.line_end is not None else cand.line_start
    g_start, g_end = gold.line_start, gold.line_end if gold.line_end is not None else gold.line_start
    if c_start > g_end + line_tolerance or g_start > c_end + line_tolerance:
        return None
    inter = max(0, min(c_end, g_end) - max(c_start, g_start) + 1)
    union = max(c_end, g_end) - min(c_start, g_start) + 1
    if inter > 0 and union > 0:
        return max(0.25, inter / union)
    # Within tolerance window without exact line intersection.
    gap = max(c_start - g_end, g_start - c_end, 1)
    return max(0.1, 0.5 / (1.0 + gap))


def _token_overlap(a: str, b: str) -> float:
    toks_a = {t for t in a.lower().replace("(", " ").replace(")", " ").split() if len(t) >= 3}
    toks_b = {t for t in b.lower().replace("(", " ").replace(")", " ").split() if len(t) >= 3}
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / len(toks_a | toks_b)


def pair_match_weight(
    cand: NormalizedFinding,
    gold: NormalizedFinding,
    *,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
    judge_verdicts: dict[tuple[str, str], bool] | None = None,
) -> float:
    """Return positive match weight when ``cand`` matches ``gold``, else ``0.0``."""
    if judge_verdicts is not None:
        verdict = judge_verdicts.get((cand.finding_id, gold.finding_id))
        if verdict is False:
            return 0.0
        if verdict is True:
            loc = location_overlap_score(cand, gold, line_tolerance=line_tolerance)
            return _CARDINALITY_BONUS + (loc if loc is not None else 0.5)

    if cand.judge_verdict is False:
        return 0.0
    if cand.matched_golden_id is not None:
        if cand.matched_golden_id != gold.finding_id:
            return 0.0
        if cand.judge_verdict is True:
            loc = location_overlap_score(cand, gold, line_tolerance=line_tolerance)
            return _CARDINALITY_BONUS + (loc if loc is not None else 0.5)

    loc_score = location_overlap_score(cand, gold, line_tolerance=line_tolerance)
    if loc_score is None:
        return 0.0

    if cand.issue_class != "unspecified" and gold.issue_class != "unspecified":
        if cand.issue_class != gold.issue_class:
            return 0.0
        return _CARDINALITY_BONUS + loc_score

    # Fallback when one side is untyped: require textual overlap.
    lex = _token_overlap(cand.comment, gold.comment)
    if lex < 0.2:
        return 0.0
    return _CARDINALITY_BONUS + 0.5 * loc_score + 0.5 * lex


def hungarian_max_weight_matching(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Exact O(N^3) Hungarian maximum-weight 1-to-1 matching for positive-weight edges."""
    n_rows = len(weights)
    n_cols = len(weights[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []

    transposed = False
    if n_rows > n_cols:
        transposed = True
        mat = [[weights[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
    else:
        mat = [list(row) for row in weights]

    max_w = max((max(row) for row in mat), default=0.0)
    if max_w <= 0.0:
        return []

    # Pad to square n_cols x n_cols with 0-weight dummy rows; minimize (max_w - w).
    dim = n_cols
    cost = [[max_w - max(0.0, mat[r][c]) for c in range(dim)] if r < n_rows else [max_w] * dim for r in range(dim)]

    u = [0.0] * (dim + 1)
    v = [0.0] * (dim + 1)
    p = [0] * (dim + 1)
    way = [0] * (dim + 1)

    for i in range(1, dim + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (dim + 1)
        used = [False] * (dim + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, dim + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(dim + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for col_1based in range(1, dim + 1):
        row_1based = p[col_1based]
        if 1 <= row_1based <= n_rows:
            r = row_1based - 1
            c = col_1based - 1
            if mat[r][c] > 0.0:
                pairs.append((c, r) if transposed else (r, c))
    return sorted(pairs)


def greedy_bipartite_matching(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Deterministic highest-weight-first greedy 1-to-1 matching."""
    edges: list[tuple[float, int, int]] = []
    for r, row in enumerate(weights):
        for c, w in enumerate(row):
            if w > 0.0:
                edges.append((-w, r, c))
    edges.sort()
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _neg_w, r, c in edges:
        if r in used_rows or c in used_cols:
            continue
        used_rows.add(r)
        used_cols.add(c)
        pairs.append((r, c))
    return sorted(pairs)


def compute_prf(tp: int, fp: int, fn: int, *, neutral_low: int = 0) -> PRMetrics:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return PRMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        neutral_low=neutral_low,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
    )


def score_case(
    case_id: str,
    golden_items: Sequence[dict[str, Any]],
    candidate_items: Sequence[dict[str, Any]],
    *,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
    matching: MatchingMode = "hungarian",
    judge_verdicts: dict[tuple[str, str], bool] | None = None,
) -> CaseCounts:
    """Score one PR case under 1-to-1 bipartite matching + low-severity-neither rule."""
    goldens = [
        normalize_finding(item, default_id=f"{case_id}-g{idx}")
        for idx, item in enumerate(golden_items)
    ]
    candidates = [
        normalize_finding(item, default_id=f"{case_id}-c{idx}")
        for idx, item in enumerate(candidate_items)
    ]

    scored_goldens = [g for g in goldens if g.severity != LOW_SEVERITY]
    low_goldens = [g for g in goldens if g.severity == LOW_SEVERITY]

    weights = [
        [
            pair_match_weight(
                cand,
                gold,
                line_tolerance=line_tolerance,
                judge_verdicts=judge_verdicts,
            )
            for gold in scored_goldens
        ]
        for cand in candidates
    ]

    matcher = hungarian_max_weight_matching if matching == "hungarian" else greedy_bipartite_matching
    matched_pairs = matcher(weights)
    matched_cand_indices = {c_idx for c_idx, _g_idx in matched_pairs}

    tp = len(matched_pairs)
    fp = 0
    neutral_low = 0
    for c_idx, cand in enumerate(candidates):
        if c_idx in matched_cand_indices:
            continue
        if any(
            pair_match_weight(
                cand,
                low_g,
                line_tolerance=line_tolerance,
                judge_verdicts=judge_verdicts,
            ) > 0.0
            for low_g in low_goldens
        ):
            neutral_low += 1
        else:
            fp += 1

    fn = len(scored_goldens) - tp
    return CaseCounts(
        case_id=case_id,
        tp=tp,
        fp=fp,
        fn=fn,
        neutral_low=neutral_low,
    )


def score_dataset(
    cases: Sequence[dict[str, Any]],
    findings_by_case: dict[str, list[dict[str, Any]]],
    *,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
    matching: MatchingMode = "hungarian",
    judge_verdicts: dict[tuple[str, str], bool] | None = None,
) -> tuple[PRMetrics, list[CaseCounts]]:
    """Score all PR cases and return micro-averaged P/R/F1 plus per-case counts."""
    per_case: list[CaseCounts] = []
    tp = fp = fn = neutral_low = 0
    for case in cases:
        cid = str(case["case_id"])
        counts = score_case(
            cid,
            case.get("golden_findings") or [],
            findings_by_case.get(cid, []),
            line_tolerance=line_tolerance,
            matching=matching,
            judge_verdicts=judge_verdicts,
        )
        per_case.append(counts)
        tp += counts.tp
        fp += counts.fp
        fn += counts.fn
        neutral_low += counts.neutral_low
    return compute_prf(tp, fp, fn, neutral_low=neutral_low), per_case


def aggregate_runs(
    cases: Sequence[dict[str, Any]],
    runs: Sequence[dict[str, list[dict[str, Any]]]],
    *,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
    matching: MatchingMode = "hungarian",
    judge_verdicts: dict[tuple[str, str], bool] | None = None,
) -> dict[str, Any]:
    """Compute Mean-F1 and population StdDev across runs (stability requires >= 3 runs)."""
    per_run = []
    for idx, run_findings in enumerate(runs):
        metrics, case_counts = score_dataset(
            cases,
            run_findings,
            line_tolerance=line_tolerance,
            matching=matching,
            judge_verdicts=judge_verdicts,
        )
        per_run.append({
            "run_index": idx,
            "metrics": asdict(metrics),
            "per_case": [asdict(c) for c in case_counts],
        })
    f1s = [r["metrics"]["f1"] for r in per_run]
    precisions = [r["metrics"]["precision"] for r in per_run]
    recalls = [r["metrics"]["recall"] for r in per_run]
    n = len(f1s)
    mean_f1 = sum(f1s) / n if n else 0.0
    std_f1 = (sum((x - mean_f1) ** 2 for x in f1s) / n) ** 0.5 if n else 0.0
    return {
        "n_runs": n,
        "protocol_ok": n >= 3,
        "mean_precision": round(sum(precisions) / n if n else 0.0, 6),
        "mean_recall": round(sum(recalls) / n if n else 0.0, 6),
        "mean_f1": round(mean_f1, 6),
        "std_f1": round(std_f1, 6),
        "runs": per_run,
    }


def evaluate_judge_swap(
    judge_a: str,
    f1_a: float,
    judge_b: str,
    f1_b: float,
    *,
    reader_model: str | None = None,
    max_delta_pp: float = DEFAULT_MAX_SWAP_PP,
    fail_closed: bool = False,
    enforce_ev6: bool = True,
    cross_family_fn: Callable[[str, str], bool] | None = None,
) -> JudgeSwapResult:
    """Compute EV-6 judge-swap sensitivity (``|F1_A - F1_B| <= max_delta_pp``)."""
    a = float(f1_a)
    b = float(f1_b)
    tol = float(max_delta_pp)
    if any(math.isnan(v) or v < 0.0 or v > 1.0 for v in (a, b)):
        raise ValueError(f"F1 scores must lie in [0.0, 1.0], got f1_a={f1_a}, f1_b={f1_b}")
    if math.isnan(tol) or tol < 0.0:
        raise ValueError(f"max_delta_pp must be >= 0.0, got {max_delta_pp}")

    verdict_a: CrossFamilyVerdict | None = None
    verdict_b: CrossFamilyVerdict | None = None
    if reader_model is not None and enforce_ev6:
        verdict_a = enforce_cross_family(reader_model, judge_a, cross_family_fn=cross_family_fn)
        verdict_b = enforce_cross_family(reader_model, judge_b, cross_family_fn=cross_family_fn)

    delta_f1 = round(abs(a - b), 12)
    delta_pp = round(delta_f1 * 100.0, 9)
    passed = delta_pp <= tol
    reason = (
        f"PASS: |{a:.4f} - {b:.4f}| = {delta_pp:.4f} pp <= {tol:.2f} pp"
        if passed
        else f"FAIL: |{a:.4f} - {b:.4f}| = {delta_pp:.4f} pp > {tol:.2f} pp"
    )
    res = JudgeSwapResult(
        judge_a=judge_a,
        judge_b=judge_b,
        f1_a=a,
        f1_b=b,
        delta_f1=delta_f1,
        delta_pp=delta_pp,
        max_delta_pp=tol,
        passed=passed,
        reason=reason,
        cross_family_a=verdict_a,
        cross_family_b=verdict_b,
    )
    if fail_closed and not passed:
        raise JudgeSwapGateError(reason)
    return res


def normalize_augment_v1_cases(raw_payload: Any) -> list[dict[str, Any]]:
    """Normalize Augment v1 or local golden JSON into canonical case dicts."""
    if isinstance(raw_payload, dict) and isinstance(raw_payload.get("cases"), list):
        return list(raw_payload["cases"])
    if isinstance(raw_payload, list):
        cases = []
        for idx, item in enumerate(raw_payload):
            if "golden_findings" in item:
                cases.append(item)
                continue
            comments = item.get("comments") or []
            cid = str(item.get("case_id") or item.get("pr_title") or f"augment-pr-{idx}")
            cases.append({
                "case_id": cid,
                "pr_title": item.get("pr_title", cid),
                "diff": item.get("diff", ""),
                "golden_findings": [
                    {
                        "golden_id": f"{cid}-g{c_idx}",
                        "file": c.get("file"),
                        "line_start": c.get("line_start") or c.get("line"),
                        "line_end": c.get("line_end"),
                        "issue_class": _norm_issue_class(
                            c.get("issue_class") or c.get("criterion") or c.get("category")
                        ),
                        "severity": c.get("severity", "medium"),
                        "comment": c.get("comment", ""),
                    }
                    for c_idx, c in enumerate(comments)
                ],
            })
        return cases
    raise ValueError("Unsupported golden payload shape; expected dict with 'cases' or list of PR records")


# --------------------------------------------------------------------------- #
# Bundled offline golden fixture (>= 10 multi-language planted bugs + low-sev)
# --------------------------------------------------------------------------- #
BUNDLED_GOLDEN_CASES: list[dict[str, Any]] = [
    {
        "case_id": "pr-101-python-auth",
        "language": "python",
        "pr_title": "Add user lookup and session defaults",
        "golden_findings": [
            {
                "golden_id": "py-sqli-1",
                "file": "src/auth/users.py",
                "line_start": 42,
                "line_end": 45,
                "issue_class": "sql_injection",
                "severity": "high",
                "language": "python",
                "comment": "Unsanitized username interpolated directly into SQL f-string.",
            },
            {
                "golden_id": "py-mutable-2",
                "file": "src/auth/session.py",
                "line_start": 18,
                "line_end": 20,
                "issue_class": "mutable_default",
                "severity": "medium",
                "language": "python",
                "comment": "Mutable list default scopes=[] shared across create_session calls.",
            },
            {
                "golden_id": "py-low-nit",
                "file": "src/auth/session.py",
                "line_start": 5,
                "line_end": 5,
                "issue_class": "style_naming",
                "severity": "low",
                "language": "python",
                "comment": "Minor docstring typo in module header.",
            },
        ],
    },
    {
        "case_id": "pr-102-python-files",
        "language": "python",
        "pr_title": "Add artifact download and pagination endpoints",
        "golden_findings": [
            {
                "golden_id": "py-path-3",
                "file": "src/api/files.py",
                "line_start": 74,
                "line_end": 78,
                "issue_class": "path_traversal",
                "severity": "high",
                "language": "python",
                "comment": "os.path.join allows '../' escape without realpath prefix check.",
            },
            {
                "golden_id": "py-offbyone-4",
                "file": "src/api/pagination.py",
                "line_start": 31,
                "line_end": 33,
                "issue_class": "off_by_one",
                "severity": "medium",
                "language": "python",
                "comment": "Slice end omits final element when page_size == 1.",
            },
        ],
    },
    {
        "case_id": "pr-103-ts-web",
        "language": "typescript",
        "pr_title": "Render comment preview and guard admin route",
        "golden_findings": [
            {
                "golden_id": "ts-xss-5",
                "file": "web/components/CommentCard.tsx",
                "line_start": 52,
                "line_end": 56,
                "issue_class": "cross_site_scripting",
                "severity": "high",
                "language": "typescript",
                "comment": "Raw user markdown written to dangerouslySetInnerHTML without sanitization.",
            },
            {
                "golden_id": "ts-await-6",
                "file": "web/middleware/adminAuth.ts",
                "line_start": 24,
                "line_end": 27,
                "issue_class": "missing_await",
                "severity": "high",
                "language": "typescript",
                "comment": "verifyAdminToken(req) returns a Promise that is truthy without await.",
            },
        ],
    },
    {
        "case_id": "pr-104-cpp-buffer",
        "language": "cpp",
        "pr_title": "Optimize packet ring buffer allocation",
        "golden_findings": [
            {
                "golden_id": "cpp-uaf-7",
                "file": "native/ring_buffer.cpp",
                "line_start": 88,
                "line_end": 94,
                "issue_class": "use_after_free",
                "severity": "high",
                "language": "cpp",
                "comment": "Iterator/pointer into std::vector retained across push_back reallocation.",
            },
            {
                "golden_id": "cpp-intovf-8",
                "file": "native/ring_buffer.cpp",
                "line_start": 112,
                "line_end": 115,
                "issue_class": "integer_overflow",
                "severity": "high",
                "language": "cpp",
                "comment": "count * elem_size overflows uint32_t before malloc.",
            },
        ],
    },
    {
        "case_id": "pr-105-go-cache",
        "language": "go",
        "pr_title": "Add concurrent cache sweeper",
        "golden_findings": [
            {
                "golden_id": "go-race-9",
                "file": "pkg/cache/sweeper.go",
                "line_start": 63,
                "line_end": 69,
                "issue_class": "data_race",
                "severity": "high",
                "language": "go",
                "comment": "Concurrent map read/write across worker goroutines without RWMutex.",
            },
            {
                "golden_id": "go-err-10",
                "file": "pkg/cache/persist.go",
                "line_start": 37,
                "line_end": 39,
                "issue_class": "unchecked_error",
                "severity": "medium",
                "language": "go",
                "comment": "Ignored error return from signature verification helper.",
            },
            {
                "golden_id": "go-low-nit",
                "file": "pkg/cache/persist.go",
                "line_start": 10,
                "line_end": 10,
                "issue_class": "style_naming",
                "severity": "low",
                "language": "go",
                "comment": "Exported helper could use a clearer comment.",
            },
        ],
    },
    {
        "case_id": "pr-106-rust-parser",
        "language": "rust",
        "pr_title": "Parse frame header length and payload",
        "golden_findings": [
            {
                "golden_id": "rs-unwrap-11",
                "file": "crates/codec/src/frame.rs",
                "line_start": 47,
                "line_end": 49,
                "issue_class": "unhandled_panic",
                "severity": "high",
                "language": "rust",
                "comment": "Calling .unwrap() on untrusted header UTF-8 parse crashes worker thread.",
            },
            {
                "golden_id": "rs-underflow-12",
                "file": "crates/codec/src/frame.rs",
                "line_start": 71,
                "line_end": 74,
                "issue_class": "integer_underflow",
                "severity": "high",
                "language": "rust",
                "comment": "payload_len - header_len underflows when payload_len < header_len.",
            },
        ],
    },
    {
        "case_id": "pr-107-sql-migration",
        "language": "sql",
        "pr_title": "Add billing ledger migration and backfill",
        "golden_findings": [
            {
                "golden_id": "sql-lock-13",
                "file": "migrations/0042_ledger_idx.sql",
                "line_start": 14,
                "line_end": 16,
                "issue_class": "blocking_table_lock",
                "severity": "high",
                "language": "sql",
                "comment": "CREATE INDEX without CONCURRENTLY locks production ledger writes.",
            },
            {
                "golden_id": "sql-null-14",
                "file": "migrations/0042_ledger_idx.sql",
                "line_start": 28,
                "line_end": 30,
                "issue_class": "null_comparison",
                "severity": "medium",
                "language": "sql",
                "comment": "WHERE parent_id != NULL always evaluates unknown instead of IS NOT NULL.",
            },
        ],
    },
]


def _stub_candidate_runs() -> list[dict[str, list[dict[str, Any]]]]:
    """Three deterministic candidate runs containing TPs, noisy FPs, low-sev hits, and FNs."""
    base_run = {
        "pr-101-python-auth": [
            {
                "finding_id": "cand-101-1",
                "file": "src/auth/users.py",
                "line_start": 43,
                "line_end": 45,
                "issue_class": "sql_injection",
                "comment": "SQL injection in user lookup query via f-string.",
            },
            {
                "finding_id": "cand-101-2",
                "file": "src/auth/session.py",
                "line_start": 18,
                "line_end": 20,
                "issue_class": "mutable_default",
                "comment": "Mutable default list scopes=[] leaks across calls.",
            },
            {
                "finding_id": "cand-101-low",
                "file": "src/auth/session.py",
                "line_start": 5,
                "line_end": 5,
                "issue_class": "style_naming",
                "comment": "Docstring typo at top of file.",
            },
            {
                "finding_id": "cand-101-fp",
                "file": "src/auth/users.py",
                "line_start": 12,
                "line_end": 14,
                "issue_class": "null_deref",
                "comment": "False positive: logger is always initialized.",
            },
        ],
        "pr-102-python-files": [
            {
                "finding_id": "cand-102-1",
                "file": "src/api/files.py",
                "line_start": 75,
                "line_end": 77,
                "issue_class": "path_traversal",
                "comment": "User path escapes root directory via '..' segments.",
            },
            # py-offbyone-4 intentionally missed (FN)
            {
                "finding_id": "cand-102-fp",
                "file": "src/api/pagination.py",
                "line_start": 5,
                "line_end": 6,
                "issue_class": "sql_injection",
                "comment": "False positive on constant limit clamp.",
            },
        ],
        "pr-103-ts-web": [
            {
                "finding_id": "cand-103-1",
                "file": "web/components/CommentCard.tsx",
                "line_start": 52,
                "line_end": 55,
                "issue_class": "xss",
                "comment": "XSS sink via dangerouslySetInnerHTML.",
            },
            {
                "finding_id": "cand-103-2",
                "file": "web/middleware/adminAuth.ts",
                "line_start": 25,
                "line_end": 27,
                "issue_class": "missing_await",
                "comment": "Missing await on async verifyAdminToken check.",
            },
        ],
        "pr-104-cpp-buffer": [
            {
                "finding_id": "cand-104-1",
                "file": "native/ring_buffer.cpp",
                "line_start": 90,
                "line_end": 94,
                "issue_class": "use_after_free",
                "comment": "Dangling vector pointer after push_back reallocation.",
            },
            {
                "finding_id": "cand-104-2",
                "file": "native/ring_buffer.cpp",
                "line_start": 113,
                "line_end": 115,
                "issue_class": "integer_overflow",
                "comment": "32-bit multiplication overflow before malloc.",
            },
        ],
        "pr-105-go-cache": [
            {
                "finding_id": "cand-105-1",
                "file": "pkg/cache/sweeper.go",
                "line_start": 64,
                "line_end": 68,
                "issue_class": "data_race",
                "comment": "Unsynchronized map access across goroutines.",
            },
            {
                "finding_id": "cand-105-fp",
                "file": "pkg/cache/sweeper.go",
                "line_start": 15,
                "line_end": 17,
                "issue_class": "memory_leak",
                "comment": "False positive: ticker.Stop() is deferred.",
            },
            # go-err-10 intentionally missed (FN)
        ],
        "pr-106-rust-parser": [
            {
                "finding_id": "cand-106-1",
                "file": "crates/codec/src/frame.rs",
                "line_start": 48,
                "line_end": 49,
                "issue_class": "unhandled_panic",
                "comment": "unwrap() panics on malformed UTF-8 header bytes.",
            },
            {
                "finding_id": "cand-106-2",
                "file": "crates/codec/src/frame.rs",
                "line_start": 72,
                "line_end": 74,
                "issue_class": "integer_underflow",
                "comment": "Unsigned subtraction underflows when payload_len < header_len.",
            },
        ],
        "pr-107-sql-migration": [
            {
                "finding_id": "cand-107-1",
                "file": "migrations/0042_ledger_idx.sql",
                "line_start": 14,
                "line_end": 15,
                "issue_class": "blocking_table_lock",
                "comment": "Non-concurrent index creation blocks table writes.",
            },
            {
                "finding_id": "cand-107-2",
                "file": "migrations/0042_ledger_idx.sql",
                "line_start": 28,
                "line_end": 30,
                "issue_class": "null_comparison",
                "comment": "!= NULL comparison never matches rows; use IS NOT NULL.",
            },
        ],
    }
    run1 = json.loads(json.dumps(base_run))
    run1["pr-105-go-cache"].append({
        "finding_id": "cand-105-r0-low",
        "file": "pkg/cache/persist.go",
        "line_start": 10,
        "line_end": 10,
        "issue_class": "style_naming",
        "comment": "Exported helper comment wording nitpick.",
    })
    run2 = json.loads(json.dumps(base_run))
    # Run 2 drops one noisy FP to yield realistic non-zero run variance.
    run2["pr-105-go-cache"] = [
        item for item in run2["pr-105-go-cache"] if item["finding_id"] != "cand-105-fp"
    ]
    run3 = json.loads(json.dumps(base_run))
    # Run 3 adds one extra noisy FP in pr-103-ts-web.
    run3["pr-103-ts-web"].append({
        "finding_id": "cand-103-fp",
        "file": "web/components/CommentCard.tsx",
        "line_start": 10,
        "line_end": 11,
        "issue_class": "null_deref",
        "comment": "False positive on typed prop.",
    })
    return [run1, run2, run3]


def _stub_judge_b_verdicts() -> dict[tuple[str, str], bool]:
    """Judge-B verdict map yielding a small (<= 2.0 pp) swap delta vs Judge-A."""
    verdicts: dict[tuple[str, str], bool] = {}
    for case in BUNDLED_GOLDEN_CASES:
        cid = case["case_id"]
        goldens = [normalize_finding(g, default_id=f"{cid}-g") for g in case["golden_findings"]]
        for run in _stub_candidate_runs():
            for c_raw in run.get(cid, []):
                cand = normalize_finding(c_raw, default_id=f"{cid}-c")
                for gold in goldens:
                    w = pair_match_weight(cand, gold)
                    verdicts[(cand.finding_id, gold.finding_id)] = w > 0.0
    # Judge B treats run-0's borderline low-sev hit as a non-match (FP instead of neutral),
    # yielding ~0.9 pp swap delta (< 2.0 pp gate).
    verdicts[("cand-105-r0-low", "go-low-nit")] = False
    return verdicts


def run_stub_evaluation(
    *,
    reader_model: str = "Qwen3.8-27B-Q8_0",
    judge_a: str = "gemma-4-26B-A4B-Q4_K_M",
    judge_b: str = "Llama-3.3-70B-Instruct",
    max_swap_pp: float = DEFAULT_MAX_SWAP_PP,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
    matching: MatchingMode = "hungarian",
    fail_on_swap_gate: bool = False,
) -> dict[str, Any]:
    """Run deterministic offline stub scoring + EV-6 cross-family + judge-swap check."""
    verdict_a = enforce_cross_family(reader_model, judge_a)
    verdict_b = enforce_cross_family(reader_model, judge_b)

    runs = _stub_candidate_runs()
    agg_a = aggregate_runs(
        BUNDLED_GOLDEN_CASES,
        runs,
        line_tolerance=line_tolerance,
        matching=matching,
    )
    agg_b = aggregate_runs(
        BUNDLED_GOLDEN_CASES,
        runs,
        line_tolerance=line_tolerance,
        matching=matching,
        judge_verdicts=_stub_judge_b_verdicts(),
    )
    swap = evaluate_judge_swap(
        judge_a,
        agg_a["mean_f1"],
        judge_b,
        agg_b["mean_f1"],
        reader_model=reader_model,
        max_delta_pp=max_swap_pp,
        fail_closed=fail_on_swap_gate,
    )
    scored_total = sum(
        1
        for case in BUNDLED_GOLDEN_CASES
        for g in case["golden_findings"]
        if str(g.get("severity", "medium")).lower() != LOW_SEVERITY
    )
    low_total = sum(
        1
        for case in BUNDLED_GOLDEN_CASES
        for g in case["golden_findings"]
        if str(g.get("severity", "medium")).lower() == LOW_SEVERITY
    )
    return {
        "schema": REPORT_SCHEMA,
        "mode": "stub",
        "matching": matching,
        "reader_model": reader_model,
        "dataset": {
            "n_cases": len(BUNDLED_GOLDEN_CASES),
            "n_golden_scored": scored_total,
            "n_golden_low_severity": low_total,
            "languages": sorted({c["language"] for c in BUNDLED_GOLDEN_CASES}),
        },
        "ev6_cross_family": {
            "judge_a": asdict(verdict_a),
            "judge_b": asdict(verdict_b),
        },
        "judge_a_summary": agg_a,
        "judge_b_summary": agg_b,
        "judge_swap": asdict(swap),
    }


def _post_chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
) -> str:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Live /v1/chat/completions call failed: {exc}") from exc
    return str(data["choices"][0]["message"]["content"] or "")


def _parse_json_findings(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if isinstance(parsed, dict) and isinstance(parsed.get("findings"), list):
        return list(parsed["findings"])
    if isinstance(parsed, list):
        return list(parsed)
    return []


def run_live_evaluation(
    cases: Sequence[dict[str, Any]],
    *,
    server_url: str,
    reader_model: str,
    judge_a: str,
    judge_b: str,
    runs: int = 3,
    max_swap_pp: float = DEFAULT_MAX_SWAP_PP,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
    matching: MatchingMode = "hungarian",
    fail_on_swap_gate: bool = False,
) -> dict[str, Any]:
    """Run live `/v1/chat/completions` reader + cross-family judge-swap evaluation."""
    verdict_a = enforce_cross_family(reader_model, judge_a)
    verdict_b = enforce_cross_family(reader_model, judge_b)

    endpoint = server_url.rstrip("/")
    if not endpoint.endswith("/v1/chat/completions"):
        endpoint = f"{endpoint}/v1/chat/completions"

    run_findings: list[dict[str, list[dict[str, Any]]]] = []
    for _run_idx in range(max(1, runs)):
        per_case: dict[str, list[dict[str, Any]]] = {}
        for case in cases:
            cid = str(case["case_id"])
            diff = str(case.get("diff") or case.get("pr_title") or "")
            prompt = (
                "Review the following PR diff and return JSON {\"findings\": "
                "[{\"file\", \"line_start\", \"line_end\", \"issue_class\", \"comment\"}]}.\n\n"
                f"PR: {case.get('pr_title', cid)}\n{diff}"
            )
            reply = _post_chat_completion(
                endpoint,
                reader_model,
                [{"role": "user", "content": prompt}],
            )
            per_case[cid] = _parse_json_findings(reply)
        run_findings.append(per_case)

    def _judge_verdict_map(judge_model: str) -> dict[tuple[str, str], bool]:
        verdicts: dict[tuple[str, str], bool] = {}
        for case in cases:
            cid = str(case["case_id"])
            goldens = [
                normalize_finding(g, default_id=f"{cid}-g{idx}")
                for idx, g in enumerate(case.get("golden_findings") or [])
            ]
            for run_map in run_findings:
                for idx, c_raw in enumerate(run_map.get(cid, [])):
                    cand = normalize_finding(c_raw, default_id=f"{cid}-c{idx}")
                    for gold in goldens:
                        if location_overlap_score(cand, gold, line_tolerance=line_tolerance) is None:
                            continue
                        judge_prompt = (
                            "Decide if candidate finding matches golden bug. "
                            "Reply JSON {\"match\": true|false}.\n"
                            f"Candidate: {cand.comment} ({cand.issue_class})\n"
                            f"Golden: {gold.comment} ({gold.issue_class})"
                        )
                        j_reply = _post_chat_completion(
                            endpoint,
                            judge_model,
                            [{"role": "user", "content": judge_prompt}],
                            max_tokens=128,
                        )
                        try:
                            j_obj = json.loads(j_reply)
                            verdicts[(cand.finding_id, gold.finding_id)] = bool(j_obj.get("match"))
                        except Exception:
                            verdicts[(cand.finding_id, gold.finding_id)] = False
        return verdicts

    agg_a = aggregate_runs(
        cases,
        run_findings,
        line_tolerance=line_tolerance,
        matching=matching,
        judge_verdicts=_judge_verdict_map(judge_a),
    )
    agg_b = aggregate_runs(
        cases,
        run_findings,
        line_tolerance=line_tolerance,
        matching=matching,
        judge_verdicts=_judge_verdict_map(judge_b),
    )
    swap = evaluate_judge_swap(
        judge_a,
        agg_a["mean_f1"],
        judge_b,
        agg_b["mean_f1"],
        reader_model=reader_model,
        max_delta_pp=max_swap_pp,
        fail_closed=fail_on_swap_gate,
    )
    return {
        "schema": REPORT_SCHEMA,
        "mode": "live",
        "matching": matching,
        "server_url": endpoint,
        "reader_model": reader_model,
        "ev6_cross_family": {
            "judge_a": asdict(verdict_a),
            "judge_b": asdict(verdict_b),
        },
        "judge_a_summary": agg_a,
        "judge_b_summary": agg_b,
        "judge_swap": asdict(swap),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="EV-13 local code-review finding-F1 scorer and EV-6 cross-family judge-swap harness"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--stub",
        action="store_true",
        help="Run deterministic offline stub evaluation over bundled multi-language golden cases",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run live evaluation against /v1/chat/completions",
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:8000", help="OpenAI-compatible base URL")
    parser.add_argument("--golden", type=Path, default=None, help="Path to golden JSON file")
    parser.add_argument("--candidates", type=Path, default=None, help="Path to candidate findings JSON (runs list or case map)")
    parser.add_argument("--reader-model", default="Qwen3.8-27B-Q8_0", help="Reader model/role name")
    parser.add_argument("--judge-a", default="gemma-4-26B-A4B-Q4_K_M", help="Primary cross-family judge")
    parser.add_argument("--judge-b", default="Llama-3.3-70B-Instruct", help="Swap cross-family judge")
    parser.add_argument("--runs", type=int, default=3, help="Number of runs for live mode")
    parser.add_argument("--line-tolerance", type=int, default=DEFAULT_LINE_TOLERANCE, help="Line-range overlap tolerance")
    parser.add_argument("--max-swap-pp", type=float, default=DEFAULT_MAX_SWAP_PP, help="EV-6 judge-swap delta threshold (pp)")
    parser.add_argument("--matching", choices=("hungarian", "greedy"), default="hungarian", help="Bipartite matching algorithm")
    parser.add_argument("--fail-on-swap-gate", action="store_true", help="Exit non-zero if judge-swap delta exceeds threshold")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    args = parser.parse_args(argv)

    if args.stub or (not args.live and args.golden is None):
        report = run_stub_evaluation(
            reader_model=args.reader_model,
            judge_a=args.judge_a,
            judge_b=args.judge_b,
            max_swap_pp=args.max_swap_pp,
            line_tolerance=args.line_tolerance,
            matching=args.matching,
            fail_on_swap_gate=args.fail_on_swap_gate,
        )
    elif args.live:
        cases = (
            normalize_augment_v1_cases(json.loads(args.golden.read_text(encoding="utf-8")))
            if args.golden is not None
            else BUNDLED_GOLDEN_CASES
        )
        report = run_live_evaluation(
            cases,
            server_url=args.server_url,
            reader_model=args.reader_model,
            judge_a=args.judge_a,
            judge_b=args.judge_b,
            runs=args.runs,
            max_swap_pp=args.max_swap_pp,
            line_tolerance=args.line_tolerance,
            matching=args.matching,
            fail_on_swap_gate=args.fail_on_swap_gate,
        )
    else:
        cases = normalize_augment_v1_cases(json.loads(args.golden.read_text(encoding="utf-8")))
        if args.candidates is None:
            raise SystemExit("--candidates is required when scoring a --golden file offline")
        raw_cand = json.loads(args.candidates.read_text(encoding="utf-8"))
        runs_data = raw_cand if isinstance(raw_cand, list) else [raw_cand]
        verdict_a = enforce_cross_family(args.reader_model, args.judge_a)
        verdict_b = enforce_cross_family(args.reader_model, args.judge_b)
        agg_a = aggregate_runs(
            cases,
            runs_data,
            line_tolerance=args.line_tolerance,
            matching=args.matching,
        )
        report = {
            "schema": REPORT_SCHEMA,
            "mode": "offline_file",
            "matching": args.matching,
            "reader_model": args.reader_model,
            "ev6_cross_family": {
                "judge_a": asdict(verdict_a),
                "judge_b": asdict(verdict_b),
            },
            "judge_a_summary": agg_a,
        }

    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
