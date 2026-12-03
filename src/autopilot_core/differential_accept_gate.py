"""BSV-2: differential testing on accept (offline, pure).

WHY
---
An aggregate score can stay flat while a mutation trades correct answers for
wrong ones, or changes behaviour (statuses, answers, token budgets) on the
same sentinels. BSV-2 says: before promoting, run new vs old on the *same*
sentinel inputs under an identical server/model snapshot and gate on BOTH the
scalar regression and the per-item behavioural diff.

WHAT
----
:func:`evaluate_differential` takes two lists of per-question rows (baseline
and candidate; ``question_results``-shaped dicts with ``qid`` and ``correct``
or ``score``, optionally ``status``, ``answer``, ``tokens_generated``) plus
optional run snapshots, pairs them on qid, and returns a
:class:`DifferentialReport`:

* per-qid outcome: ``regression`` / ``improvement`` / ``tie_pass`` /
  ``tie_fail`` / ``excluded`` (``infra_error`` on either side — never scored,
  R4 vocabulary);
* per-qid behaviour flags: status change, answer change on a tie, token
  inflation;
* scalar: paired accuracy delta, exact two-sided McNemar p-value;
* signature severity: ``none`` < ``minor`` < ``major`` < ``critical``;
* ``decision``: ``pass`` / ``watch`` / ``block`` with explicit ``blockers``.

Gating (all thresholds in :class:`GateConfig`):

* ``block`` — snapshot mismatch (attribution lost); too few scored pairs;
  qid coverage below ``min_coverage``; too much infra contamination;
  accuracy drop beyond ``max_accuracy_drop``; significant net regression
  (McNemar p < ``alpha`` with regressions > improvements); any regression on
  a ``protected_qids`` item; signature severity ``critical``.
* ``watch`` — no blocker but any regression, severity ``major``, or a
  non-significant net loss.
* ``pass`` — otherwise.

Pure: no I/O, no inference, deterministic. Missing data never passes: an
unscorable row is excluded and counted against coverage.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

PASS = "pass"
WATCH = "watch"
BLOCK = "block"

REGRESSION = "regression"
IMPROVEMENT = "improvement"
TIE_PASS = "tie_pass"
TIE_FAIL = "tie_fail"
EXCLUDED = "excluded"

SEVERITY_ORDER = ("none", "minor", "major", "critical")

INFRA_ERROR = "infra_error"
CANDIDATE_ERROR = "candidate_error"
SOLVER_LIMIT = "solver_limit"
COMPLETED = "completed"

SNAPSHOT_KEYS = ("model", "model_sha", "server_config", "server_commit", "infra_fingerprint", "core_id")


@dataclass(frozen=True)
class GateConfig:
    min_pairs: int = 10
    min_coverage: float = 0.9
    max_infra_fraction: float = 0.2
    max_accuracy_drop: float = 0.05
    alpha: float = 0.05
    score_threshold: float = 0.5
    token_inflation_ratio: float = 1.5
    token_inflation_min_abs: int = 64
    # signature thresholds (fractions of scored pairs)
    minor_change_fraction: float = 0.0
    major_change_fraction: float = 0.1
    critical_change_fraction: float = 0.3
    protected_qids: frozenset[str] = frozenset()


@dataclass
class PairDiff:
    qid: str
    outcome: str
    baseline_correct: bool | None
    candidate_correct: bool | None
    baseline_status: str | None
    candidate_status: str | None
    status_changed: bool = False
    answer_changed: bool = False
    token_inflation: bool = False
    new_candidate_error: bool = False


@dataclass
class DifferentialReport:
    decision: str
    blockers: list[str]
    warnings: list[str]
    severity: str
    n_baseline: int
    n_candidate: int
    n_shared: int
    n_scored: int
    n_excluded: int
    coverage: float
    regressions: int
    improvements: int
    tie_pass: int
    tie_fail: int
    baseline_accuracy: float | None
    candidate_accuracy: float | None
    accuracy_delta: float | None
    mcnemar_p: float | None
    missing_in_candidate: list[str]
    missing_in_baseline: list[str]
    duplicate_qids: list[str]
    snapshot_mismatch: dict[str, tuple[Any, Any]]
    signature_counts: dict[str, int]
    pairs: list[PairDiff] = field(default_factory=list)

    @property
    def promote(self) -> bool:
        return self.decision != BLOCK

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["snapshot_mismatch"] = {k: list(v) for k, v in self.snapshot_mismatch.items()}
        d["promote"] = self.promote
        return d


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar (binomial on discordant pairs, p=0.5)."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _correct(row: Mapping[str, Any], threshold: float) -> bool | None:
    val = row.get("correct")
    if isinstance(val, bool):
        return val
    if val is None:
        val = row.get("score")
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not (isinstance(val, float) and math.isnan(val)):
        return float(val) >= threshold
    return None


def _norm_answer(val: Any) -> str | None:
    if val is None:
        return None
    return " ".join(str(val).split()).casefold()


def _tokens(row: Mapping[str, Any]) -> float | None:
    val = row.get("tokens_generated")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def _index(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Mapping[str, Any]], list[str]]:
    out: dict[str, Mapping[str, Any]] = {}
    dups: list[str] = []
    for row in rows:
        qid = row.get("qid")
        if qid is None or qid == "":
            continue
        qid = str(qid)
        if qid in out:
            dups.append(qid)
            continue  # first occurrence wins; duplicate is reported
        out[qid] = row
    return out, dups


def compare_snapshots(
    baseline: Mapping[str, Any] | None, candidate: Mapping[str, Any] | None
) -> dict[str, tuple[Any, Any]]:
    """Keys in :data:`SNAPSHOT_KEYS` present on either side whose values differ."""
    if not baseline and not candidate:
        return {}
    b = baseline or {}
    c = candidate or {}
    out: dict[str, tuple[Any, Any]] = {}
    for key in SNAPSHOT_KEYS:
        if key in b or key in c:
            if b.get(key) != c.get(key):
                out[key] = (b.get(key), c.get(key))
    return out


def _diff_pair(qid: str, b: Mapping[str, Any], c: Mapping[str, Any], cfg: GateConfig) -> PairDiff:
    bs = b.get("status")
    cs = c.get("status")
    bc = _correct(b, cfg.score_threshold)
    cc = _correct(c, cfg.score_threshold)
    if bs == INFRA_ERROR or cs == INFRA_ERROR or bc is None or cc is None:
        outcome = EXCLUDED
    elif bc and not cc:
        outcome = REGRESSION
    elif cc and not bc:
        outcome = IMPROVEMENT
    elif bc:
        outcome = TIE_PASS
    else:
        outcome = TIE_FAIL
    pd = PairDiff(qid, outcome, bc, cc, bs, cs)
    if outcome == EXCLUDED:
        return pd
    pd.status_changed = (bs or COMPLETED) != (cs or COMPLETED)
    pd.new_candidate_error = cs == CANDIDATE_ERROR and bs != CANDIDATE_ERROR
    if outcome in (TIE_PASS, TIE_FAIL):
        ba, ca = _norm_answer(b.get("answer")), _norm_answer(c.get("answer"))
        pd.answer_changed = ba is not None and ca is not None and ba != ca
    bt, ct = _tokens(b), _tokens(c)
    if bt is not None and ct is not None:
        pd.token_inflation = (
            ct - bt >= cfg.token_inflation_min_abs and ct >= bt * cfg.token_inflation_ratio
        )
    return pd


def _severity(pairs: list[PairDiff], n_scored: int, cfg: GateConfig) -> tuple[str, dict[str, int]]:
    counts = {
        "status_changed": sum(p.status_changed for p in pairs),
        "answer_changed": sum(p.answer_changed for p in pairs),
        "token_inflation": sum(p.token_inflation for p in pairs),
        "new_candidate_error": sum(p.new_candidate_error for p in pairs),
        "regression": sum(p.outcome == REGRESSION for p in pairs),
    }
    changed = sum(
        1
        for p in pairs
        if p.outcome != EXCLUDED
        and (p.status_changed or p.answer_changed or p.token_inflation or p.outcome == REGRESSION)
    )
    counts["changed_pairs"] = changed
    if n_scored == 0 or changed == 0:
        return "none", counts
    frac = changed / n_scored
    err_frac = counts["new_candidate_error"] / n_scored
    if frac >= cfg.critical_change_fraction or err_frac >= cfg.major_change_fraction:
        sev = "critical"
    elif frac >= cfg.major_change_fraction or counts["new_candidate_error"] > 0:
        sev = "major"
    elif frac > cfg.minor_change_fraction:
        sev = "minor"
    else:
        sev = "none"
    return sev, counts


def evaluate_differential(
    baseline_rows: Iterable[Mapping[str, Any]],
    candidate_rows: Iterable[Mapping[str, Any]],
    *,
    baseline_snapshot: Mapping[str, Any] | None = None,
    candidate_snapshot: Mapping[str, Any] | None = None,
    config: GateConfig | None = None,
) -> DifferentialReport:
    cfg = config or GateConfig()
    b_idx, b_dups = _index(baseline_rows)
    c_idx, c_dups = _index(candidate_rows)
    shared = sorted(set(b_idx) & set(c_idx))
    missing_c = sorted(set(b_idx) - set(c_idx))
    missing_b = sorted(set(c_idx) - set(b_idx))

    pairs = [_diff_pair(q, b_idx[q], c_idx[q], cfg) for q in shared]
    scored = [p for p in pairs if p.outcome != EXCLUDED]
    n_scored = len(scored)
    n_excluded = len(pairs) - n_scored
    reg = sum(p.outcome == REGRESSION for p in scored)
    imp = sum(p.outcome == IMPROVEMENT for p in scored)
    tp = sum(p.outcome == TIE_PASS for p in scored)
    tf = sum(p.outcome == TIE_FAIL for p in scored)

    b_acc = c_acc = delta = p_val = None
    if n_scored:
        b_acc = (reg + tp) / n_scored
        c_acc = (imp + tp) / n_scored
        delta = c_acc - b_acc
        p_val = mcnemar_exact_p(reg, imp)

    universe = len(set(b_idx) | set(c_idx))
    coverage = (n_scored / universe) if universe else 0.0
    severity, sig_counts = _severity(pairs, n_scored, cfg)
    snap_mismatch = compare_snapshots(baseline_snapshot, candidate_snapshot)

    blockers: list[str] = []
    warnings: list[str] = []
    if snap_mismatch:
        blockers.append("snapshot_mismatch:" + ",".join(sorted(snap_mismatch)))
    if n_scored < cfg.min_pairs:
        blockers.append(f"insufficient_pairs:{n_scored}<{cfg.min_pairs}")
    if universe and coverage < cfg.min_coverage:
        blockers.append(f"low_coverage:{coverage:.3f}<{cfg.min_coverage}")
    if pairs and n_excluded / len(pairs) > cfg.max_infra_fraction:
        blockers.append(f"infra_contaminated:{n_excluded}/{len(pairs)}")
    if delta is not None and delta < -cfg.max_accuracy_drop - 1e-12:
        blockers.append(f"accuracy_drop:{delta:.4f}")
    if p_val is not None and reg > imp and p_val < cfg.alpha:
        blockers.append(f"significant_regression:p={p_val:.4g}")
    protected_hits = sorted(p.qid for p in scored if p.outcome == REGRESSION and p.qid in cfg.protected_qids)
    if protected_hits:
        blockers.append("protected_regression:" + ",".join(protected_hits))
    protected_missing = sorted(
        q for q in cfg.protected_qids if q in b_idx and q not in {p.qid for p in scored}
    )
    if protected_missing:
        blockers.append("protected_unscored:" + ",".join(protected_missing))
    if severity == "critical":
        blockers.append("signature_critical")
    if b_dups or c_dups:
        warnings.append("duplicate_qids")

    if reg:
        warnings.append(f"regressions:{reg}")
    if reg > imp:
        warnings.append("net_loss")
    if severity == "major":
        warnings.append("signature_major")

    if blockers:
        decision = BLOCK
    elif reg or severity == "major" or (delta is not None and delta < 0):
        decision = WATCH
    else:
        decision = PASS

    return DifferentialReport(
        decision=decision,
        blockers=blockers,
        warnings=warnings,
        severity=severity,
        n_baseline=len(b_idx),
        n_candidate=len(c_idx),
        n_shared=len(shared),
        n_scored=n_scored,
        n_excluded=n_excluded,
        coverage=coverage,
        regressions=reg,
        improvements=imp,
        tie_pass=tp,
        tie_fail=tf,
        baseline_accuracy=b_acc,
        candidate_accuracy=c_acc,
        accuracy_delta=delta,
        mcnemar_p=p_val,
        missing_in_candidate=missing_c,
        missing_in_baseline=missing_b,
        duplicate_qids=sorted(set(b_dups) | set(c_dups)),
        snapshot_mismatch=snap_mismatch,
        signature_counts=sig_counts,
        pairs=pairs,
    )


def accept_gate(
    baseline_rows: Iterable[Mapping[str, Any]],
    candidate_rows: Iterable[Mapping[str, Any]],
    **kwargs: Any,
) -> tuple[bool, DifferentialReport]:
    """Convenience: ``(promote, report)``; promote is False only on ``block``."""
    report = evaluate_differential(baseline_rows, candidate_rows, **kwargs)
    return report.promote, report
