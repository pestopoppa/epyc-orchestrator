#!/usr/bin/env python3
"""EV-10b surrogate-verifier scorer for leak-constrained tasks (CoEvoSkills pattern).

Where a task has no exposable ground truth, a candidate output is scored against a
suite of *blind surrogate invariants* authored by an independent, cross-family
verifier session. The invariants never see (and must never encode) the gold answer.

Guarantees:

1. **Blindness** — ``sanitize_task`` strips oracle fields before anything reaches the
   verifier; ``detect_invariant_leaks`` rejects any invariant whose parameters embed
   the gold answer (a leaking invariant is dropped, never scored).
2. **Cross-family guard (EV-6)** — the caller injects ``check_cross_family`` (e.g.
   ``eval_tower.check_cross_family``). Missing/raising/False => FAIL CLOSED: no score.
3. **Opaque projection** — ``project_for_author`` exposes only an opaque correctness
   bit to the artifact-author path; per-invariant detail stays on the verifier side.
4. **Oracle authority** — when a gold oracle verdict exists it is the authoritative
   final score; the surrogate is dense feedback only, conflicts are recorded.
5. **Calibration** — ``calibration_report`` correlates surrogate proxy reward against
   oracle correctness on tasks that *do* have gold (point-biserial / Spearman /
   agreement / precision) and refuses to certify a surrogate below pre-set floors.

Pure stdlib, zero inference, zero network.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

SCHEMA_VERSION = "ev10b.surrogate_verifier_scorer.v1"
CALIBRATION_SCHEMA_VERSION = "ev10b.surrogate_calibration.v1"

ORACLE_EXACT_KEYS = frozenset(
    {
        "answer",
        "gold",
        "gold_answer",
        "expected",
        "expected_answer",
        "expected_output",
        "reference",
        "reference_answer",
        "ground_truth",
        "solution",
        "target",
        "label",
        "oracle",
        "oracle_verdict",
        "correct_answer",
    }
)
ORACLE_PREFIXES = ("gold_", "oracle_", "expected_", "reference_", "ground_truth", "answer_")

DEFAULT_PASS_THRESHOLD = 1.0
MIN_LEAK_TOKEN_LEN = 3

STATUS_SCORED = "scored"
STATUS_CROSS_FAMILY_REJECTED = "cross_family_rejected"
STATUS_NO_INVARIANTS = "no_invariants"

VERDICT_CALIBRATED = "CALIBRATED"
VERDICT_MISCALIBRATED = "MISCALIBRATED"
VERDICT_INSUFFICIENT = "INSUFFICIENT_DATA"

CrossFamilyCheck = Callable[[str, str], bool]


class InvariantSpecError(ValueError):
    """Raised when an invariant spec is malformed."""


# --------------------------------------------------------------------------- blindness


def _is_oracle_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in ORACLE_EXACT_KEYS or any(lowered.startswith(p) for p in ORACLE_PREFIXES)


def sanitize_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively strip ground-truth oracle fields before exposing a task to a verifier."""

    def _clean(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): _clean(v) for k, v in value.items() if not _is_oracle_key(str(k))}
        if isinstance(value, list):
            return [_clean(v) for v in value]
        return value

    return _clean(dict(task))


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _flatten_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, float)):
        yield repr(value)
    elif isinstance(value, Mapping):
        for k, v in value.items():
            yield str(k)
            yield from _flatten_strings(v)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            yield from _flatten_strings(v)


def _string_params(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from _string_params(v)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            yield from _string_params(v)


def _gold_tokens(gold: Any) -> list[str]:
    tokens: list[str] = []
    for s in _flatten_strings(gold):
        norm = _normalize(s)
        if len(norm) >= MIN_LEAK_TOKEN_LEN:
            tokens.append(norm)
    return tokens


def _gold_numbers(gold: Any) -> list[float]:
    out: list[float] = []
    if isinstance(gold, bool):
        return out
    if isinstance(gold, (int, float)) and math.isfinite(float(gold)):
        return [float(gold)]
    for s in _flatten_strings(gold):
        try:
            out.append(float(str(s).strip().replace(",", "")))
        except ValueError:
            continue
    return out


def invariant_leaks_gold(spec: Mapping[str, Any], gold: Any) -> bool:
    """True when an invariant's parameters embed the gold answer.

    * any gold string (normalized, len >= 3) appearing as a substring of a parameter;
    * a short gold string (len 1-2) appearing as a whole word in a parameter;
    * a ``numeric_range`` pinned to the gold value (``min == max == gold``).
    """
    if gold is None:
        return False
    params = {k: v for k, v in spec.items() if k not in {"id", "kind", "weight", "description"}}
    long_tokens = _gold_tokens(gold)
    short_tokens = [
        _normalize(s)
        for s in _flatten_strings(gold)
        if 0 < len(_normalize(s)) < MIN_LEAK_TOKEN_LEN
    ]
    # Only real string parameters are scanned; numeric bounds are handled below so a
    # structural bound (e.g. ``line_count_between min=1``) is not mistaken for gold=1.
    for s in _string_params(params):
        norm = _normalize(s)
        if any(tok in norm for tok in long_tokens):
            return True
        if any(re.search(rf"(?<![\w.]){re.escape(tok)}(?![\w.])", norm) for tok in short_tokens):
            return True
    if spec.get("kind") == "numeric_range":
        lo, hi = spec.get("min"), spec.get("max")
        try:
            pinned = lo is not None and hi is not None and float(lo) == float(hi)
        except (TypeError, ValueError):
            pinned = False
        if pinned and any(
            math.isclose(float(lo), g, rel_tol=0.0, abs_tol=1e-9) for g in _gold_numbers(gold)
        ):
            return True
    return False


def detect_invariant_leaks(
    invariants: Sequence[Mapping[str, Any]], gold: Any
) -> tuple[list[Mapping[str, Any]], list[str]]:
    """Split invariants into (clean, leaked_ids)."""
    clean: list[Mapping[str, Any]] = []
    leaked: list[str] = []
    for i, spec in enumerate(invariants):
        if invariant_leaks_gold(spec, gold):
            leaked.append(str(spec.get("id", f"inv{i}")))
        else:
            clean.append(spec)
    return clean, leaked


# --------------------------------------------------------------------------- invariants

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _last_number(text: str) -> float | None:
    found = _NUM_RE.findall(text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def _try_json(text: str) -> tuple[bool, Any]:
    stripped = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.S)
    if fence:
        stripped = fence.group(1)
    try:
        return True, json.loads(stripped)
    except (ValueError, TypeError):
        return False, None


def _require(spec: Mapping[str, Any], key: str) -> Any:
    if key not in spec:
        raise InvariantSpecError(f"invariant kind={spec.get('kind')!r} requires {key!r}")
    return spec[key]


def _flags(spec: Mapping[str, Any]) -> int:
    return re.I if spec.get("ignore_case", False) else 0


def _check_regex_match(out: str, spec: Mapping[str, Any]) -> bool:
    return re.search(str(_require(spec, "pattern")), out, _flags(spec)) is not None


def _check_regex_absent(out: str, spec: Mapping[str, Any]) -> bool:
    return re.search(str(_require(spec, "pattern")), out, _flags(spec)) is None


def _check_contains_all(out: str, spec: Mapping[str, Any]) -> bool:
    terms = _require(spec, "terms")
    hay = out.lower() if spec.get("ignore_case", True) else out
    return all((t.lower() if spec.get("ignore_case", True) else t) in hay for t in terms)


def _check_contains_none(out: str, spec: Mapping[str, Any]) -> bool:
    terms = _require(spec, "terms")
    hay = out.lower() if spec.get("ignore_case", True) else out
    return not any((t.lower() if spec.get("ignore_case", True) else t) in hay for t in terms)


def _check_length_between(out: str, spec: Mapping[str, Any]) -> bool:
    n = len(out.strip())
    lo = spec.get("min", 0)
    hi = spec.get("max")
    return n >= lo and (hi is None or n <= hi)


def _check_line_count_between(out: str, spec: Mapping[str, Any]) -> bool:
    n = len([ln for ln in out.splitlines() if ln.strip()])
    lo = spec.get("min", 0)
    hi = spec.get("max")
    return n >= lo and (hi is None or n <= hi)


def _check_json_parseable(out: str, spec: Mapping[str, Any]) -> bool:
    return _try_json(out)[0]


def _check_json_keys(out: str, spec: Mapping[str, Any]) -> bool:
    ok, obj = _try_json(out)
    if not ok or not isinstance(obj, dict):
        return False
    return all(k in obj for k in _require(spec, "keys"))


def _check_numeric_range(out: str, spec: Mapping[str, Any]) -> bool:
    value = _last_number(out)
    if value is None:
        return False
    lo, hi = spec.get("min"), spec.get("max")
    if lo is None and hi is None:
        raise InvariantSpecError("numeric_range requires 'min' and/or 'max'")
    return (lo is None or value >= float(lo)) and (hi is None or value <= float(hi))


def _check_numeric_present(out: str, spec: Mapping[str, Any]) -> bool:
    return _last_number(out) is not None


def _check_nonempty(out: str, spec: Mapping[str, Any]) -> bool:
    return bool(out.strip())


INVARIANT_CHECKS: dict[str, Callable[[str, Mapping[str, Any]], bool]] = {
    "regex_match": _check_regex_match,
    "regex_absent": _check_regex_absent,
    "contains_all": _check_contains_all,
    "contains_none": _check_contains_none,
    "length_between": _check_length_between,
    "line_count_between": _check_line_count_between,
    "json_parseable": _check_json_parseable,
    "json_keys": _check_json_keys,
    "numeric_range": _check_numeric_range,
    "numeric_present": _check_numeric_present,
    "nonempty": _check_nonempty,
}


@dataclass(frozen=True)
class InvariantOutcome:
    invariant_id: str
    kind: str
    passed: bool
    weight: float
    error: str | None = None


def evaluate_invariant(output: str, spec: Mapping[str, Any], index: int = 0) -> InvariantOutcome:
    """Evaluate a single invariant. Malformed specs / regex errors count as a FAIL (error set)."""
    inv_id = str(spec.get("id", f"inv{index}"))
    kind = str(spec.get("kind", ""))
    weight = spec.get("weight", 1.0)
    try:
        weight_f = float(weight)
    except (TypeError, ValueError):
        weight_f = -1.0
    if not math.isfinite(weight_f) or weight_f < 0:
        return InvariantOutcome(inv_id, kind, False, 0.0, "invalid_weight")
    fn = INVARIANT_CHECKS.get(kind)
    if fn is None:
        return InvariantOutcome(inv_id, kind, False, weight_f, f"unknown_kind:{kind}")
    try:
        return InvariantOutcome(inv_id, kind, bool(fn(str(output), spec)), weight_f)
    except (InvariantSpecError, re.error, TypeError, ValueError) as exc:
        return InvariantOutcome(inv_id, kind, False, weight_f, f"{type(exc).__name__}:{exc}")


# --------------------------------------------------------------------------- scoring


@dataclass
class SurrogateScore:
    task_id: str
    status: str
    proxy_reward: float | None = None
    surrogate_pass: bool | None = None
    oracle_correct: bool | None = None
    final_correct: bool | None = None
    authority: str = "none"
    oracle_conflict: bool = False
    n_invariants: int = 0
    n_passed: int = 0
    leaked_invariant_ids: list[str] = field(default_factory=list)
    outcomes: list[InvariantOutcome] = field(default_factory=list)
    cross_family_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema_version"] = SCHEMA_VERSION
        return d


def _cross_family_ok(
    check: CrossFamilyCheck | None, generator: str | None, verifier: str | None
) -> tuple[bool, str]:
    if check is None:
        return False, "no_cross_family_check_injected"
    if not generator or not verifier:
        return False, "missing_model_identity"
    try:
        ok = bool(check(str(generator), str(verifier)))
    except Exception as exc:  # noqa: BLE001 - fail closed on any checker failure
        return False, f"check_raised:{type(exc).__name__}"
    return (True, "cross_family") if ok else (False, "same_or_unknown_family")


def score_candidate(
    output: str,
    invariants: Sequence[Mapping[str, Any]],
    *,
    task_id: str = "",
    generator_model: str | None = None,
    verifier_model: str | None = None,
    check_cross_family: CrossFamilyCheck | None = None,
    gold: Any = None,
    oracle_correct: bool | None = None,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> SurrogateScore:
    """Score one candidate output against blind surrogate invariants.

    ``gold`` is used ONLY for leak screening of the invariant suite (never for scoring);
    ``oracle_correct`` (if known) is the authoritative arbiter for ``final_correct``.
    """
    if not 0.0 <= pass_threshold <= 1.0:
        raise ValueError("pass_threshold must be within [0, 1]")
    ok, reason = _cross_family_ok(check_cross_family, generator_model, verifier_model)
    result = SurrogateScore(task_id=str(task_id), status=STATUS_SCORED, cross_family_reason=reason)
    result.oracle_correct = oracle_correct
    if not ok:
        result.status = STATUS_CROSS_FAMILY_REJECTED
        if oracle_correct is not None:
            result.final_correct = oracle_correct
            result.authority = "oracle"
        return result

    clean, leaked = detect_invariant_leaks(list(invariants), gold)
    result.leaked_invariant_ids = leaked
    outcomes = [evaluate_invariant(output, spec, i) for i, spec in enumerate(clean)]
    result.outcomes = outcomes
    result.n_invariants = len(outcomes)
    result.n_passed = sum(1 for o in outcomes if o.passed)
    total_w = sum(o.weight for o in outcomes)
    if not outcomes or total_w <= 0:
        result.status = STATUS_NO_INVARIANTS
    else:
        result.proxy_reward = sum(o.weight for o in outcomes if o.passed) / total_w
        result.surrogate_pass = result.proxy_reward >= pass_threshold - 1e-12

    if oracle_correct is not None:
        result.final_correct = bool(oracle_correct)
        result.authority = "oracle"
        result.oracle_conflict = (
            result.surrogate_pass is not None and result.surrogate_pass != bool(oracle_correct)
        )
    elif result.surrogate_pass is not None:
        result.final_correct = result.surrogate_pass
        result.authority = "surrogate"
    return result


def project_for_author(score: SurrogateScore) -> dict[str, Any]:
    """Opaque projection for the artifact-author path: a single correctness bit, nothing else.

    No proxy reward, no invariant ids/kinds/patterns, no oracle fields — so the author
    cannot overfit to (or reverse-engineer) the surrogate suite or the gold answer.
    """
    return {"task_id": score.task_id, "correct": score.final_correct}


def dense_feedback(score: SurrogateScore) -> dict[str, Any]:
    """Verifier-side dense feedback (proxy reward + per-invariant pass bits by id)."""
    return {
        "task_id": score.task_id,
        "status": score.status,
        "proxy_reward": score.proxy_reward,
        "invariants": {o.invariant_id: o.passed for o in score.outcomes},
    }


# --------------------------------------------------------------------------- calibration


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def _ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson(_ranks(xs), _ranks(ys))


@dataclass
class CalibrationReport:
    n: int
    n_skipped: int
    point_biserial: float | None
    spearman: float | None
    agreement: float | None
    precision: float | None
    recall: float | None
    verdict: str
    reasons: list[str]
    thresholds: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema_version"] = CALIBRATION_SCHEMA_VERSION
        return d


def calibration_report(
    scores: Iterable[SurrogateScore],
    *,
    min_n: int = 10,
    min_correlation: float = 0.5,
    min_precision: float = 0.8,
) -> CalibrationReport:
    """Correlate surrogate proxy reward with oracle correctness on gold-bearing tasks.

    Precision (surrogate-pass ⇒ oracle-correct) is gated separately: CoEvoSkills'
    failure mode is a surrogate that passes wrong answers, which correlation alone hides.
    """
    xs: list[float] = []
    ys: list[float] = []
    bits: list[tuple[bool, bool]] = []
    skipped = 0
    for s in scores:
        if s.status != STATUS_SCORED or s.proxy_reward is None or s.oracle_correct is None:
            skipped += 1
            continue
        xs.append(float(s.proxy_reward))
        ys.append(1.0 if s.oracle_correct else 0.0)
        bits.append((bool(s.surrogate_pass), bool(s.oracle_correct)))
    n = len(xs)
    thresholds = {
        "min_n": float(min_n),
        "min_correlation": float(min_correlation),
        "min_precision": float(min_precision),
    }
    r = pearson(xs, ys)
    rho = spearman(xs, ys)
    agreement = (sum(1 for p, o in bits if p == o) / n) if n else None
    tp = sum(1 for p, o in bits if p and o)
    fp = sum(1 for p, o in bits if p and not o)
    fn = sum(1 for p, o in bits if not p and o)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None

    reasons: list[str] = []
    if n < min_n:
        reasons.append(f"n={n}<min_n={min_n}")
    if r is None:
        reasons.append("correlation_undefined(constant_series)")
    if reasons:
        verdict = VERDICT_INSUFFICIENT
    else:
        if r is not None and r < min_correlation:
            reasons.append(f"point_biserial={r:.4f}<{min_correlation}")
        if precision is None:
            reasons.append("precision_undefined(no_surrogate_passes)")
        elif precision < min_precision:
            reasons.append(f"precision={precision:.4f}<{min_precision}")
        verdict = VERDICT_MISCALIBRATED if reasons else VERDICT_CALIBRATED
    return CalibrationReport(
        n=n,
        n_skipped=skipped,
        point_biserial=r,
        spearman=rho,
        agreement=agreement,
        precision=precision,
        recall=recall,
        verdict=verdict,
        reasons=reasons,
        thresholds=thresholds,
    )


# --------------------------------------------------------------------------- batch / CLI


def _distinct_prefix_check(generator: str, verifier: str) -> bool:
    """Fixture-only fallback: families = lowercase prefix before the first '-'/'_'/digit."""

    def fam(name: str) -> str:
        m = re.match(r"[a-zA-Z]+", name.strip().split("/")[-1])
        return m.group(0).lower() if m else ""

    fg, fv = fam(generator), fam(verifier)
    return bool(fg) and bool(fv) and fg != fv


def score_batch(
    tasks: Sequence[Mapping[str, Any]],
    *,
    check_cross_family: CrossFamilyCheck | None,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    calibration_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a batch of task records and attach a calibration report.

    Each record: ``task_id``, ``output``, ``invariants``, ``generator_model``,
    ``verifier_model``, optional ``gold`` (leak screen) / ``oracle_correct``.
    """
    scores: list[SurrogateScore] = []
    for i, t in enumerate(tasks):
        scores.append(
            score_candidate(
                str(t.get("output", "")),
                list(t.get("invariants", [])),
                task_id=str(t.get("task_id", f"task{i}")),
                generator_model=t.get("generator_model"),
                verifier_model=t.get("verifier_model"),
                check_cross_family=check_cross_family,
                gold=t.get("gold"),
                oracle_correct=t.get("oracle_correct"),
                pass_threshold=pass_threshold,
            )
        )
    cal = calibration_report(scores, **dict(calibration_kwargs or {}))
    return {
        "schema_version": SCHEMA_VERSION,
        "n_tasks": len(scores),
        "status_counts": {
            st: sum(1 for s in scores if s.status == st)
            for st in (STATUS_SCORED, STATUS_CROSS_FAMILY_REJECTED, STATUS_NO_INVARIANTS)
        },
        "n_oracle_conflicts": sum(1 for s in scores if s.oracle_conflict),
        "n_leaked_invariants": sum(len(s.leaked_invariant_ids) for s in scores),
        "author_view": [project_for_author(s) for s in scores],
        "verifier_view": [dense_feedback(s) for s in scores],
        "calibration": cal.to_dict(),
    }


def _self_test() -> int:
    tasks = []
    for i in range(12):
        good = i % 2 == 0
        tasks.append(
            {
                "task_id": f"t{i}",
                "output": '{"answer": 42, "reason": "ok"}' if good else "no idea",
                "invariants": [
                    {"id": "json", "kind": "json_parseable"},
                    {"id": "keys", "kind": "json_keys", "keys": ["answer", "reason"]},
                ],
                "generator_model": "qwen3-27b",
                "verifier_model": "gemma-4-26b",
                "gold": "42",
                "oracle_correct": good,
            }
        )
    report = score_batch(tasks, check_cross_family=_distinct_prefix_check)
    ok = report["calibration"]["verdict"] == VERDICT_CALIBRATED and all(
        set(v) == {"task_id", "correct"} for v in report["author_view"]
    )
    print(json.dumps({"self_test": "PASS" if ok else "FAIL"}))
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixture", help="JSON file: list of task records (or {'tasks': [...]})")
    ap.add_argument("--pass-threshold", type=float, default=DEFAULT_PASS_THRESHOLD)
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--min-correlation", type=float, default=0.5)
    ap.add_argument("--min-precision", type=float, default=0.8)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if not args.fixture:
        ap.error("--fixture or --self-test required")
    with open(args.fixture, encoding="utf-8") as fh:
        data = json.load(fh)
    tasks = data.get("tasks", []) if isinstance(data, dict) else data
    report = score_batch(
        tasks,
        check_cross_family=_distinct_prefix_check,
        pass_threshold=args.pass_threshold,
        calibration_kwargs={
            "min_n": args.min_n,
            "min_correlation": args.min_correlation,
            "min_precision": args.min_precision,
        },
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
