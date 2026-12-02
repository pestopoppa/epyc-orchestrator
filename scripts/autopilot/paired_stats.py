#!/usr/bin/env python3
"""Paired per-question statistics for AutoPilot eval journals.

This is intentionally useful before the ledger writer lands: current journals
will report zero vector-bearing trials, while synthetic/unit fixtures can test
the replay math. Once EvalTower journals ``eval_details.question_results``, the
same CLI provides the W2 replay gate for the sequential-verdict workstream.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.autopilot_core.measurement_guards import decision_question_outcomes
from src.autopilot_core.journal_reconstruction import fold_supersession_events
from src.autopilot_core.typed_outcome import (
    DEFAULT_ALPHA as _TYPED_DEFAULT_ALPHA,
    SuiteDigestMismatchError,
    TypedAttempt,
    descriptive_stratified_regression_report,
)
from scripts.autopilot.journal_shards import journal_shards

DEFAULT_JOURNAL_DIR = Path(__file__).resolve().parents[2] / "orchestration"
log = logging.getLogger("autopilot.paired_stats")


@dataclass(frozen=True)
class QuestionOutcome:
    qid: str
    suite: str
    correct: bool
    trial_id: int


@dataclass(frozen=True)
class McNemarResult:
    trial_a: str
    trial_b: str
    shared_qids: int
    a_correct_b_wrong: int
    a_wrong_b_correct: int
    same_correct: int
    same_wrong: int
    p_value_two_sided: float
    odds_ratio_b_over_a: float
    accuracy_a: float
    accuracy_b: float
    delta_b_minus_a: float


def iter_journal_rows(path: Path | str) -> Iterable[dict[str, Any]]:
    """Yield JSONL rows from one file or every autopilot_journal*.jsonl in a dir."""
    p = Path(path)
    # JRN-6/7: numeric, gap-tolerant shard order (was lexicographic glob).
    files = [p] if p.is_file() else journal_shards(p)
    rows: list[dict[str, Any]] = []
    for file_path in files:
        with file_path.open() as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON in {file_path}:{line_no}: {exc}") from exc
    folded_rows, _ = fold_supersession_events(rows)
    yield from (row for row in folded_rows if row.get("trial_id") is not None)


def extract_question_outcomes(row: dict[str, Any]) -> list[QuestionOutcome]:
    """Extract per-question vectors from a journal row, if present.

    Planned W1 location is ``eval_details.question_results``. This reader also
    accepts ``eval_details.details.question_results`` and a top-level
    ``question_results`` key so early experiments do not need a schema fork.
    """
    trial_id = int(row.get("trial_id", -1))
    eval_details = row.get("eval_details") or {}
    raw_results = (
        eval_details.get("question_results")
        or (eval_details.get("details") or {}).get("question_results")
        or row.get("question_results")
        or []
    )
    row_details = eval_details if isinstance(eval_details, Mapping) else None
    raw_results, _excluded = decision_question_outcomes(raw_results, row_details=row_details)
    outcomes: list[QuestionOutcome] = []
    for item in raw_results:
        qid = str(item.get("qid") or item.get("question_id") or "").strip()
        if not qid:
            continue
        suite = str(item.get("suite") or "").strip()
        outcomes.append(
            QuestionOutcome(
                qid=qid,
                suite=suite,
                correct=bool(item.get("correct")),
                trial_id=trial_id,
            )
        )
    return outcomes


def row_fingerprint(row: dict[str, Any]) -> str:
    """Stable config fingerprint for grouping replay candidates."""
    eval_details = row.get("eval_details") or {}
    explicit = (
        eval_details.get("config_fingerprint")
        or (row.get("config_snapshot") or {}).get("config_fingerprint")
        or row.get("config_fingerprint")
    )
    if explicit:
        return str(explicit)

    snapshot = row.get("config_snapshot") or {}
    payload = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), default=str)
    return "sha1:" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def trial_vectors_with_duplicates(
    rows: Iterable[dict[str, Any]],
) -> tuple[dict[int, dict[str, QuestionOutcome]], dict[int, dict[str, int]]]:
    """Return ``(vectors, duplicate_qids_by_trial)`` for vector-bearing rows (QID-3).

    Duplicate qids within a trial are counted explicitly in
    ``duplicate_qids_by_trial[trial_id][qid]`` (number of extra occurrences
    beyond the first) and logged instead of silently collapsing last-write-wins.
    """
    vectors: dict[int, dict[str, QuestionOutcome]] = {}
    duplicates: dict[int, dict[str, int]] = {}
    for row in rows:
        outcomes = extract_question_outcomes(row)
        if not outcomes:
            continue
        tid = int(row["trial_id"])
        vec: dict[str, QuestionOutcome] = {}
        dup_counts: dict[str, int] = {}
        for outcome in outcomes:
            if outcome.qid in vec:
                dup_counts[outcome.qid] = dup_counts.get(outcome.qid, 0) + 1
            vec[outcome.qid] = outcome
        if dup_counts:
            duplicates[tid] = dup_counts
            log.warning(
                "QID-3: trial %d had %d duplicate qid occurrence(s) across %d qid(s): %s",
                tid,
                sum(dup_counts.values()),
                len(dup_counts),
                sorted(dup_counts)[:5],
            )
        vectors[tid] = vec
    return vectors, duplicates


def trial_vectors(rows: Iterable[dict[str, Any]]) -> dict[int, dict[str, QuestionOutcome]]:
    """Return trial_id -> qid -> outcome for vector-bearing rows."""
    vectors, _duplicates = trial_vectors_with_duplicates(rows)
    return vectors


def mcnemar_from_vectors(
    vector_a: dict[str, QuestionOutcome],
    vector_b: dict[str, QuestionOutcome],
    label_a: str = "a",
    label_b: str = "b",
) -> McNemarResult:
    shared = sorted(set(vector_a) & set(vector_b))
    same_correct = same_wrong = a_correct_b_wrong = a_wrong_b_correct = 0
    for qid in shared:
        a = vector_a[qid].correct
        b = vector_b[qid].correct
        if a and b:
            same_correct += 1
        elif not a and not b:
            same_wrong += 1
        elif a and not b:
            a_correct_b_wrong += 1
        else:
            a_wrong_b_correct += 1

    n = len(shared)
    acc_a = (same_correct + a_correct_b_wrong) / n if n else 0.0
    acc_b = (same_correct + a_wrong_b_correct) / n if n else 0.0
    b_disc = a_correct_b_wrong
    c_disc = a_wrong_b_correct
    return McNemarResult(
        trial_a=label_a,
        trial_b=label_b,
        shared_qids=n,
        a_correct_b_wrong=b_disc,
        a_wrong_b_correct=c_disc,
        same_correct=same_correct,
        same_wrong=same_wrong,
        p_value_two_sided=_exact_two_sided_binomial_p(b_disc, c_disc),
        odds_ratio_b_over_a=round((c_disc + 0.5) / (b_disc + 0.5), 6),
        accuracy_a=round(acc_a, 6),
        accuracy_b=round(acc_b, 6),
        delta_b_minus_a=round(acc_b - acc_a, 6),
    )


def _exact_two_sided_binomial_p(b: int, c: int) -> float:
    """Exact sign-test p-value over discordant McNemar pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 8)


# --------------------------------------------------------------------------- #
# McNemar VERDICT surface (ADDITIVE — promotes the raw discordant counts into an
# explicit, gating-ready A/B verdict). This is the decision-capable surface named
# by the P-PAIRED measurement protocol: downstream consumers read {verdict, ...}
# instead of eyeballing a_correct_b_wrong / a_wrong_b_correct.
# --------------------------------------------------------------------------- #

# Discordant-pair count at/below which the EXACT two-sided binomial sign test is
# used; ABOVE it the continuity-corrected NORMAL approximation is used.
#
# Rationale (documented threshold): the normal approximation to the exact
# binomial sign test only becomes trustworthy once enough discordant pairs
# accumulate. Standard McNemar guidance (Fleiss, *Statistical Methods for Rates
# and Proportions*) is that the chi-square/normal approximation is adequate when
# the number of discordant pairs ``b + c >= 25``; below that the exact binomial
# is preferred. The exact path is also O(n^2) in time at large n (Python bigint
# division is exact and does not overflow, but ~7 s at n=10k), so the closed-form
# normal above the threshold is motivated by accuracy and cost. Switch point:
# n_discordant
# <= 25 -> exact_binomial, > 25 -> normal_approx.
MCNEMAR_EXACT_MAX_DISCORDANT = 25


def _normal_two_sided_mcnemar(b: int, c: int) -> tuple[float, float]:
    """Continuity-corrected normal approximation of McNemar's two-sided test.

    Returns ``(p_value, z_signed)``. The statistic uses Edwards' continuity
    correction ``(|b - c| - 1)`` and ``z_signed`` is signed so ``z > 0`` means
    arm B accumulated more discordant wins (``c > b``) and ``z < 0`` means arm A
    did. The two-sided p is ``erfc(|z| / sqrt(2))`` (== the McNemar chi-square_1
    upper tail).
    """
    n = b + c
    if n == 0:
        return 1.0, 0.0
    corrected = max(0.0, abs(b - c) - 1.0)
    z_mag = corrected / math.sqrt(n)
    p = math.erfc(z_mag / math.sqrt(2.0))
    z_signed = math.copysign(z_mag, c - b) if z_mag > 0 else 0.0
    return round(min(1.0, p), 8), round(z_signed, 6)


def mcnemar_verdict(
    b: int,
    c: int,
    *,
    alpha: float = 0.05,
    exact_max_discordant: int = MCNEMAR_EXACT_MAX_DISCORDANT,
) -> dict[str, Any]:
    """Promote a McNemar discordant-pair count into an explicit A/B verdict.

    ``b`` = ``a_correct_b_wrong`` (arm A wins the flip); ``c`` =
    ``a_wrong_b_correct`` (arm B wins the flip) — matching
    :class:`McNemarResult`. Uses the exact two-sided binomial sign test when the
    discordant total ``b + c`` is at/below ``exact_max_discordant`` and the
    continuity-corrected normal approximation above it (see
    :data:`MCNEMAR_EXACT_MAX_DISCORDANT` for the threshold rationale).

    Returns a JSON-serializable dict:
      * ``verdict``       — ``"indistinguishable"`` | ``"a_better"`` | ``"b_better"``
      * ``method``        — always ``"mcnemar"``
      * ``approximation`` — ``"exact_binomial"`` | ``"normal_approx"``
      * ``n_discordant``  — ``b + c``
      * ``p_value``       — two-sided p under the chosen method
      * ``z``             — signed continuity-corrected z (normal branch) else ``None``
      * ``alpha`` / ``exact_max_discordant`` — the decision parameters used

    Verdict rule: ``indistinguishable`` unless ``p_value < alpha`` AND the
    discordant counts are unequal; then ``b_better`` when ``c > b`` (arm B won
    more flips) else ``a_better``. Pure/deterministic — no inference, no I/O.
    """
    n_discordant = b + c
    if n_discordant <= exact_max_discordant:
        approximation = "exact_binomial"
        p_value = _exact_two_sided_binomial_p(b, c)
        z: float | None = None
    else:
        approximation = "normal_approx"
        p_value, z = _normal_two_sided_mcnemar(b, c)

    if p_value < alpha and b != c:
        verdict = "b_better" if c > b else "a_better"
    else:
        verdict = "indistinguishable"

    return {
        "verdict": verdict,
        "method": "mcnemar",
        "approximation": approximation,
        "n_discordant": n_discordant,
        "p_value": p_value,
        "z": z,
        "alpha": alpha,
        "exact_max_discordant": exact_max_discordant,
    }


# --------------------------------------------------------------------------- #
# Rerun arm (AEI-RERUN-ARM-OD; measurement/protocols/quality-eval.md P-AB-1 and
# P-PAIRED "Rerun arm"). R is a second execution of baseline arm A under the
# identical configuration. flip_rate = (f_AR + f_RA) / n_AR over tasks scored in
# both A and R, with a 95% Wilson interval. A verdict whose |delta| = |b-c|/n is
# at or below the flip rate is gated as "indistinguishable" / within_rerun_noise.
# A pair with no R is refused for decision use (RerunArmMissingError), exactly
# as a mismatched pair is (PairedComparisonMismatchError); raw stats remain.
# --------------------------------------------------------------------------- #
class RerunArmMissingError(ValueError):
    """Raised when a comparison for decision use has no rerun arm R (the
    protocol refuses it exactly as it refuses a mismatched pair)."""


_WILSON_Z_95 = 1.959963984540054


def wilson_interval(k: int, n: int, *, z: float = _WILSON_Z_95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (``(0.0, 1.0)`` if n=0)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)


def rerun_flip_rate(
    vector_a: dict[str, QuestionOutcome],
    vector_r: dict[str, QuestionOutcome],
) -> dict[str, Any]:
    """A-versus-R flip rate: McNemar discordants of A against R over n_AR.

    Tasks absent from either vector (infra/scoring-failed) are excluded and
    counted in ``excluded_a_only`` / ``excluded_r_only``.
    """
    res = mcnemar_from_vectors(vector_a, vector_r, "a", "r")
    f_ar = res.a_correct_b_wrong
    f_ra = res.a_wrong_b_correct
    n_ar = res.shared_qids
    lo, hi = wilson_interval(f_ar + f_ra, n_ar)
    return {
        "f_ar": f_ar,
        "f_ra": f_ra,
        "n_ar": n_ar,
        "flip_rate": (f_ar + f_ra) / n_ar if n_ar else 0.0,
        "wilson95_low": lo,
        "wilson95_high": hi,
        "excluded_a_only": len(set(vector_a) - set(vector_r)),
        "excluded_r_only": len(set(vector_r) - set(vector_a)),
    }


def apply_rerun_noise_rule(
    verdict: dict[str, Any],
    *,
    b: int,
    c: int,
    n_pairs: int,
    rerun: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Attach the rerun flip rate to ``verdict`` and apply the no-claim rule.

    ``rerun`` is the dict from :func:`rerun_flip_rate`. With ``rerun=None`` this
    raises :class:`RerunArmMissingError` (a pair with no R is refused for
    decision use exactly as a mismatched pair is; there is no opt-out, and the
    raw counts stay available from :func:`mcnemar_from_vectors` /
    :func:`mcnemar_verdict`). Otherwise adds ``rerun``,
    ``abs_delta`` (|b-c|/n), ``discordant_rate`` ((b+c)/n) and, when
    ``verdict`` is a_better/b_better with ``abs_delta <= flip_rate``, downgrades
    it to ``indistinguishable`` with ``reason='within_rerun_noise'`` (the
    p-value stays; the prior verdict is kept in ``verdict_before_rerun``).
    """
    if rerun is None:
        raise RerunArmMissingError(
            "refusing paired comparison for decision use: no rerun arm R "
            "(observation only; P-AB-1 / P-PAIRED rerun arm)"
        )
    out = dict(verdict)
    abs_delta = abs(b - c) / n_pairs if n_pairs else 0.0
    out["rerun"] = dict(rerun)
    out["abs_delta"] = abs_delta
    out["discordant_rate"] = (b + c) / n_pairs if n_pairs else 0.0
    if out["verdict"] in ("a_better", "b_better") and abs_delta <= rerun["flip_rate"]:
        out["verdict_before_rerun"] = out["verdict"]
        out["verdict"] = "indistinguishable"
        out["reason"] = "within_rerun_noise"
    return out


def verdict_from_result(
    result: McNemarResult,
    *,
    alpha: float = 0.05,
    exact_max_discordant: int = MCNEMAR_EXACT_MAX_DISCORDANT,
    rerun: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convenience: derive :func:`mcnemar_verdict` straight from a McNemarResult.

    Raises :class:`RerunArmMissingError` when ``rerun`` is None (no R: refused
    for decision use, like a mismatched pair).

    ``result.a_correct_b_wrong`` is ``b`` and ``result.a_wrong_b_correct`` is
    ``c``, so the verdict's ``a_better`` / ``b_better`` direction matches the
    result's ``trial_a`` / ``trial_b`` labelling.
    """
    verdict = mcnemar_verdict(
        result.a_correct_b_wrong,
        result.a_wrong_b_correct,
        alpha=alpha,
        exact_max_discordant=exact_max_discordant,
    )
    return apply_rerun_noise_rule(
        verdict,
        b=result.a_correct_b_wrong,
        c=result.a_wrong_b_correct,
        n_pairs=result.shared_qids,
        rerun=rerun,
    )


# --------------------------------------------------------------------------- #
# Paired-comparison input gate (ADDITIVE — does not touch mcnemar_from_vectors)
#
# A paired McNemar test is only valid when both arms were scored on the SAME
# question set under the SAME evaluation profile. This gate encodes the
# intake-802 discipline (research/deep-dives/
# 2026-07-11-paired-significance-eval-methodology.md, "Guardrails": "Gate on
# dataset_sha256 + test_profile equality before comparing ... the source refuses
# to compare mismatched inputs"). Call it before pairing two arms into
# ``mcnemar_from_vectors`` / ``compare_fingerprints`` when their provenance is
# known.
# --------------------------------------------------------------------------- #
class PairedComparisonMismatchError(ValueError):
    """Raised when two paired-comparison arms disagree on dataset identity or
    test profile (or lack that identity), so a McNemar comparison between them
    would be statistically invalid."""


@dataclass(frozen=True)
class ComparisonProfile:
    """Identity of one arm of a paired comparison.

    ``dataset_sha256`` pins the exact scored question set; ``test_profile`` pins
    the evaluation conditions (scoring method, sampling/seed policy, prompt
    template, decode params, ...). Two arms may be paired ONLY when both fields
    match — see :func:`require_matched_comparison`.
    """

    dataset_sha256: str
    test_profile: str


def _coerce_profile(value: "ComparisonProfile | Mapping[str, Any]") -> ComparisonProfile:
    if isinstance(value, ComparisonProfile):
        profile = value
    else:
        try:
            profile = ComparisonProfile(
                dataset_sha256=str(value["dataset_sha256"]),
                test_profile=str(value["test_profile"]),
            )
        except (KeyError, TypeError) as exc:
            raise PairedComparisonMismatchError(
                f"comparison arm is missing dataset_sha256/test_profile: {value!r}"
            ) from exc
    if not profile.dataset_sha256.strip() or not profile.test_profile.strip():
        raise PairedComparisonMismatchError(
            f"comparison arm has empty dataset_sha256/test_profile: {profile!r}"
        )
    return profile


def require_matched_comparison(
    arm_a: "ComparisonProfile | Mapping[str, Any]",
    arm_b: "ComparisonProfile | Mapping[str, Any]",
) -> ComparisonProfile:
    """Refuse to run a paired comparison across mismatched (or unidentified) arms.

    Accepts either :class:`ComparisonProfile` instances or mappings carrying
    ``dataset_sha256`` and ``test_profile`` keys. On success returns the shared
    profile; otherwise raises :class:`PairedComparisonMismatchError`. Empty or
    missing identity on either arm is itself a refusal — two arms with no dataset
    hash must not be silently treated as comparable.
    """
    a = _coerce_profile(arm_a)
    b = _coerce_profile(arm_b)
    mismatches: list[str] = []
    if a.dataset_sha256 != b.dataset_sha256:
        mismatches.append(f"dataset_sha256 {a.dataset_sha256!r} != {b.dataset_sha256!r}")
    if a.test_profile != b.test_profile:
        mismatches.append(f"test_profile {a.test_profile!r} != {b.test_profile!r}")
    if mismatches:
        raise PairedComparisonMismatchError(
            "refusing to compare mismatched paired arms: " + "; ".join(mismatches)
        )
    return a


def majority_vector(rows: list[dict[str, Any]]) -> dict[str, QuestionOutcome]:
    """Collapse repeated trials into per-qid majority outcomes.

    Ties are dropped rather than forced, because a tied item has no majority
    evidence for either side.
    """
    votes: dict[str, list[QuestionOutcome]] = defaultdict(list)
    for row in rows:
        for outcome in extract_question_outcomes(row):
            votes[outcome.qid].append(outcome)

    out: dict[str, QuestionOutcome] = {}
    for qid, outcomes in votes.items():
        counts = Counter(o.correct for o in outcomes)
        if counts[True] == counts[False]:
            continue
        winner = counts[True] > counts[False]
        exemplar = outcomes[-1]
        out[qid] = QuestionOutcome(
            qid=qid,
            suite=exemplar.suite,
            correct=winner,
            trial_id=exemplar.trial_id,
        )
    return out


def group_rows_by_fingerprint(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if extract_question_outcomes(row):
            grouped[row_fingerprint(row)].append(row)
    return dict(grouped)


def compare_fingerprints(
    rows: list[dict[str, Any]],
    candidate_fingerprint: str,
    baseline_fingerprint: str,
) -> dict[str, Any]:
    grouped = group_rows_by_fingerprint(rows)
    candidate_rows = grouped.get(candidate_fingerprint, [])
    baseline_rows = grouped.get(baseline_fingerprint, [])
    candidate = majority_vector(candidate_rows)
    baseline = majority_vector(baseline_rows)
    result = mcnemar_from_vectors(
        baseline,
        candidate,
        label_a=f"baseline:{baseline_fingerprint}",
        label_b=f"candidate:{candidate_fingerprint}",
    )
    return {
        **asdict(result),
        "candidate_trials": [row["trial_id"] for row in candidate_rows],
        "baseline_trials": [row["trial_id"] for row in baseline_rows],
        "candidate_vector_qids": len(candidate),
        "baseline_vector_qids": len(baseline),
    }


def summarize(path: Path | str) -> dict[str, Any]:
    rows = list(iter_journal_rows(path))
    vectors = trial_vectors(rows)
    grouped = group_rows_by_fingerprint(rows)
    return {
        "rows": len(rows),
        "vector_trials": len(vectors),
        "vector_trial_ids": sorted(vectors),
        "fingerprints_with_vectors": {
            fingerprint: [row["trial_id"] for row in group]
            for fingerprint, group in sorted(grouped.items())
        },
    }


# --------------------------------------------------------------------------- #
# EV-TYPED-OUTCOME (intake-2791) additive descriptive stratified report bridge
#
# Preserves errored attempts separately from failed attempts (excluding them
# from pass-rate denominators and counting them by error class) and produces a
# descriptive-only / futility-only stratified exact one-sided regression report
# plus per-task Fisher lost/gained calls without altering any formal gate.
# --------------------------------------------------------------------------- #


def extract_typed_attempts(row: Mapping[str, Any]) -> list[TypedAttempt]:
    """Extract typed attempts (``passed`` / ``failed`` / ``errored``) from a journal row."""
    eval_details = row.get("eval_details") or {}
    raw_results = (
        eval_details.get("question_results")
        or (eval_details.get("details") or {}).get("question_results")
        or row.get("question_results")
        or []
    )
    attempts: list[TypedAttempt] = []
    for idx, item in enumerate(raw_results):
        if not isinstance(item, Mapping):
            continue
        qid = str(
            item.get("qid") or item.get("question_id") or item.get("task_id") or ""
        ).strip()
        if not qid:
            continue
        attempts.append(TypedAttempt.from_eval_row(item, attempt_index=idx))
    return attempts


def extract_row_suite_digest(row: Mapping[str, Any]) -> str | None:
    """Read the canonical SHA-256 ``suite_digest`` stamped on a journal row, if present."""
    eval_details = row.get("eval_details") or {}
    details = eval_details.get("details") or {}
    for candidate in (
        eval_details.get("suite_digest"),
        details.get("suite_digest"),
        row.get("suite_digest"),
    ):
        text = str(candidate or "").strip()
        if text:
            return text
    return None


def descriptive_regression_from_rows(
    baseline_rows: Iterable[Mapping[str, Any]],
    candidate_rows: Iterable[Mapping[str, Any]],
    *,
    alpha: float = _TYPED_DEFAULT_ALPHA,
    stratify_by: str = "task",
    strict_digest: bool = False,
) -> dict[str, Any]:
    """Run the descriptive-only stratified exact regression report on journal rows.

    Explicitly ``decision_authority="descriptive_only"`` and
    ``gate_class="futility_only"`` (pending OP-ABSEQ / OP-PQP / OP-ALPHAWIN).
    Never alters McNemar / rerun-arm / SafetyGate formal accept/reject logic.
    """
    b_rows = list(baseline_rows)
    c_rows = list(candidate_rows)
    b_attempts: list[TypedAttempt] = []
    c_attempts: list[TypedAttempt] = []
    b_digests: list[str] = []
    c_digests: list[str] = []

    for row in b_rows:
        b_attempts.extend(extract_typed_attempts(row))
        dig = extract_row_suite_digest(row)
        if dig:
            b_digests.append(dig)
    for row in c_rows:
        c_attempts.extend(extract_typed_attempts(row))
        dig = extract_row_suite_digest(row)
        if dig:
            c_digests.append(dig)

    b_unique = sorted(set(b_digests))
    c_unique = sorted(set(c_digests))
    if strict_digest and (len(b_unique) > 1 or len(c_unique) > 1):
        raise SuiteDigestMismatchError(
            "multiple distinct suite_digests within an arm: "
            f"baseline={b_unique}, candidate={c_unique}"
        )
    report = descriptive_stratified_regression_report(
        b_attempts,
        c_attempts,
        alpha=alpha,
        stratify_by=stratify_by,  # type: ignore[arg-type]
        strict_digest=strict_digest,
        baseline_suite_digest=b_unique[0] if b_unique else None,
        candidate_suite_digest=c_unique[0] if c_unique else None,
    )
    if len(b_unique) > 1:
        report["warnings"].append(
            f"baseline rows carried {len(b_unique)} distinct suite_digests: {b_unique[:3]}"
        )
    if len(c_unique) > 1:
        report["warnings"].append(
            f"candidate rows carried {len(c_unique)} distinct suite_digests: {c_unique[:3]}"
        )
    return report


def _cmd_summary(args: argparse.Namespace) -> int:
    print(json.dumps(summarize(args.journal), indent=2, sort_keys=True))
    return 0


def _cmd_mcnemar(args: argparse.Namespace) -> int:
    vectors = trial_vectors(iter_journal_rows(args.journal))
    try:
        a = vectors[args.trial_a]
        b = vectors[args.trial_b]
    except KeyError as exc:
        raise SystemExit(f"trial has no question_results vector: {exc}") from exc
    result = mcnemar_from_vectors(a, b, str(args.trial_a), str(args.trial_b))
    payload = asdict(result)
    if getattr(args, "rerun_trial", None) is None:
        # No R: raw McNemar stats only (observation); refused for decision use.
        print(json.dumps(payload, indent=2, sort_keys=True))
        try:
            verdict_from_result(result)
        except RerunArmMissingError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    try:
        r = vectors[args.rerun_trial]
    except KeyError as exc:
        raise SystemExit(f"rerun trial has no question_results vector: {exc}") from exc
    payload["verdict"] = verdict_from_result(result, rerun=rerun_flip_rate(a, r))
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_config_vs_baseline(args: argparse.Namespace) -> int:
    rows = list(iter_journal_rows(args.journal))
    result = compare_fingerprints(
        rows,
        candidate_fingerprint=args.candidate_fingerprint,
        baseline_fingerprint=args.baseline_fingerprint,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paired per-question AutoPilot statistics")
    p.add_argument("--journal", default=str(DEFAULT_JOURNAL_DIR), help="journal dir or JSONL file")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("summary", help="show vector-bearing trial availability")
    ps.set_defaults(func=_cmd_summary)

    pm = sub.add_parser("mcnemar", help="compare two vector-bearing trials")
    pm.add_argument("trial_a", type=int)
    pm.add_argument("trial_b", type=int)
    pm.add_argument(
        "--rerun-trial",
        type=int,
        default=None,
        help="trial id of rerun arm R (same config as trial_a); adds verdict + flip rate",
    )
    pm.set_defaults(func=_cmd_mcnemar)

    pc = sub.add_parser("config-vs-baseline", help="compare majority vectors by fingerprint")
    pc.add_argument("candidate_fingerprint")
    pc.add_argument("baseline_fingerprint")
    pc.set_defaults(func=_cmd_config_vs_baseline)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
