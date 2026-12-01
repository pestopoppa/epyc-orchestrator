"""Hand-computed fixture & integration tests for EV-TYPED-OUTCOME (intake-2791).

Covers all three EV-TYPED-OUTCOME components with analytical / hand-computed
fixtures and additive wiring checks (zero inference, pure deterministic):

1. Typed outcome taxonomy (``passed``, ``failed``, ``errored``) with structured
   error classes; errored attempts excluded from pass-rate denominators and
   counted per class (never silently folded into ``failed``).
2. Deterministic canonical SHA-256 ``suite_digest`` over sorted task definitions
   attached to run records, plus mismatch warning & strict refusal guard.
3. Exact one-sided per-task Fisher test (``lost`` / ``gained`` / ``unchanged``)
   and exact stratified one-sided hypergeometric convolution test across matched
   tasks/suites, explicitly marked ``decision_authority="descriptive_only"`` and
   ``gate_class="futility_only"`` pending ``OP-ABSEQ`` / ``OP-PQP`` / ``OP-ALPHAWIN``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT, REPO_ROOT / "scripts" / "autopilot", REPO_ROOT / "scripts" / "benchmark"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from scripts.autopilot import eval_tower, paired_stats  # noqa: E402
from src.autopilot_core.measurement_guards import (  # noqa: E402
    DISPOSITION_INFRA_FAILED,
    DISPOSITION_SCORED,
    DISPOSITION_SCORING_FAILED,
    DISPOSITION_TASK_FAILED,
    INFRA_FAILURE_REASONS,
    INFRA_PROVENANCE_CLASSES,
)
from src.autopilot_core.typed_outcome import (  # noqa: E402
    DECISION_AUTHORITY,
    ERROR_CLASSES,
    GATE_CLASS,
    OUTCOME_ERRORED,
    OUTCOME_FAILED,
    OUTCOME_PASSED,
    PENDING_OPERATOR_DECISIONS,
    REPORT_SCHEMA,
    SUITE_DIGEST_SCHEMA,
    SuiteDigestMismatchError,
    TypedAttempt,
    build_run_record,
    canonical_json,
    check_suite_digest_match,
    classify_attempt_outcome,
    classify_error_class,
    classify_task_fisher,
    descriptive_stratified_regression_report,
    format_suite_ref,
    format_typed_outcome_summary,
    normalize_outcome,
    parse_suite_ref,
    stamp_run_record_suite_digest,
    suite_definition_sha256,
    suite_task_digests,
    summarize_attempts,
    task_definition_sha256,
)
from src.llm_primitives.stat_tests import (  # noqa: E402
    exact_prob_le_alpha,
    fisher_exact_one_sided,
    fisher_minimum_p_floor,
    hypergeometric_pmf_weights,
    stratified_exact_one_sided,
)


def _attempts(
    task_id: str,
    *,
    suite: str = "s",
    passed: int = 0,
    failed: int = 0,
    errored_classes: tuple[str, ...] = (),
) -> list[TypedAttempt]:
    rows: list[TypedAttempt] = []
    idx = 0
    for _ in range(passed):
        rows.append(TypedAttempt(task_id=task_id, suite=suite, outcome="passed", attempt_index=idx))
        idx += 1
    for _ in range(failed):
        rows.append(TypedAttempt(task_id=task_id, suite=suite, outcome="failed", attempt_index=idx))
        idx += 1
    for err_cls in errored_classes:
        rows.append(
            TypedAttempt(
                task_id=task_id,
                suite=suite,
                outcome="errored",
                error_class=err_cls,
                attempt_index=idx,
            )
        )
        idx += 1
    return rows


# --------------------------------------------------------------------------- #
# 1. Errored outcome class & pass-rate exclusion (hand-computed fixtures)
# --------------------------------------------------------------------------- #


def test_errored_attempts_excluded_from_pass_rate_and_counted_by_class() -> None:
    """Fixture 1a: 6 passed, 2 failed, 2 errored (timeout, infra) -> pass_rate = 6/8 = 0.75."""
    rows = (
        _attempts("t1", suite="math", passed=3, failed=1, errored_classes=("timeout",))
        + _attempts("t2", suite="math", passed=3, failed=1, errored_classes=("infra",))
    )
    summary = summarize_attempts(rows)

    assert summary.n_total == 10
    assert summary.n_scored == 8
    assert summary.n_passed == 6
    assert summary.n_failed == 2
    assert summary.n_errored == 2
    assert summary.errored_excluded_from_pass_rate is True
    # Errored excluded: 6/8 = 0.75 (NOT 6/10 = 0.60 if errored were folded into failed).
    assert summary.pass_rate == pytest.approx(6 / 8, abs=1e-12)
    assert summary.pass_rate != pytest.approx(6 / 10, abs=1e-6)
    assert summary.macro_pass_rate == pytest.approx(0.75, abs=1e-12)
    assert summary.error_rate == pytest.approx(2 / 10, abs=1e-12)
    assert summary.error_class_counts == {"infra": 1, "timeout": 1}
    assert summary.error_bucket_counts == {"infrastructure": 1, "timeout": 1}
    assert sum(summary.error_class_counts.values()) == summary.n_errored

    rendered = format_typed_outcome_summary(summary)
    assert "75.00%" in rendered
    assert "6/8 scored" in rendered
    assert "infra=1" in rendered
    assert "timeout=1" in rendered


def test_micro_vs_macro_pass_rate_with_all_errored_task() -> None:
    """Fixture 1b: task with only errored attempts excluded from macro denominator."""
    rows = (
        _attempts("tA", suite="code", passed=2, failed=0, errored_classes=("timeout",))
        + _attempts("tB", suite="code", passed=1, failed=3)
        + _attempts("tC", suite="code", errored_classes=("sandbox_error", "parse_error"))
    )
    summary = summarize_attempts(rows)

    assert summary.n_total == 9
    assert summary.n_scored == 6
    assert summary.n_passed == 3
    assert summary.n_failed == 3
    assert summary.n_errored == 3
    assert summary.pass_rate == pytest.approx(3 / 6, abs=1e-12)  # micro: 0.5
    assert summary.macro_pass_rate == pytest.approx((1.0 + 0.25) / 2.0, abs=1e-12)  # 0.625
    assert summary.tasks_total == 3
    assert summary.tasks_scored == 2
    assert summary.tasks_all_errored == 1
    assert summary.per_task["code/tC"].pass_rate is None
    assert summary.error_class_counts == {"parse_error": 1, "sandbox_error": 1, "timeout": 1}


def test_all_errored_run_has_none_pass_rate_not_zero() -> None:
    """Fixture 1c: all attempts errored -> pass_rate is None (never silently 0.0)."""
    rows = _attempts("t1", errored_classes=("infra", "infra", "verifier"))
    summary = summarize_attempts(rows)

    assert summary.n_total == 3
    assert summary.n_scored == 0
    assert summary.n_errored == 3
    assert summary.pass_rate is None
    assert summary.macro_pass_rate is None
    assert summary.error_rate == pytest.approx(1.0, abs=1e-12)
    assert summary.error_class_counts == {"infra": 2, "verifier": 1}
    assert "undefined (0 scored)" in format_typed_outcome_summary(summary)


def test_outcome_aliases_and_etr1_measurement_guard_alignment() -> None:
    """Fixture 1d: pass/fail/error aliases, ETR-1 task_failed, and 100% infra reason coverage."""
    assert normalize_outcome("pass") == OUTCOME_PASSED
    assert normalize_outcome("fail") == OUTCOME_FAILED
    assert normalize_outcome("error") == OUTCOME_ERRORED
    with pytest.raises(ValueError):
        normalize_outcome("maybe")

    # ETR-1: task_failed stays quality-admissible (failed, in denominator);
    # infra_failed and scoring_failed are errored (excluded from denominator).
    assert classify_attempt_outcome(
        correct=False, disposition=DISPOSITION_TASK_FAILED, error="candidate_crash"
    ) == (OUTCOME_FAILED, None)
    assert classify_attempt_outcome(
        correct=False, disposition=DISPOSITION_INFRA_FAILED, infra_reason="read_timeout", error=True
    ) == (OUTCOME_ERRORED, "timeout")
    assert classify_attempt_outcome(
        correct=False,
        disposition=DISPOSITION_SCORING_FAILED,
        error="scoring_unavailable: bad oracle",
    ) == (OUTCOME_ERRORED, "verifier")
    assert classify_attempt_outcome(
        correct=False,
        disposition=DISPOSITION_SCORING_FAILED,
        error="parse_error: invalid json",
    ) == (OUTCOME_ERRORED, "parse_error")
    # Legacy unstamped row with error=True is errored (never folded into fail).
    assert classify_attempt_outcome(
        correct=False,
        disposition=None,
        error=True,
        error_detail="[ERROR: contention gate denied: timeout after 90.1s]",
    ) == (OUTCOME_ERRORED, "timeout")
    assert classify_attempt_outcome(correct=True, disposition=DISPOSITION_SCORED) == (
        OUTCOME_PASSED,
        None,
    )

    # Every structural token in measurement_guards maps to a specific non-unknown ErrorClass.
    for reason in INFRA_FAILURE_REASONS:
        mapped = classify_error_class(infra_reason=reason)
        assert mapped in ERROR_CLASSES
        assert mapped != "unknown_error", f"INFRA_FAILURE_REASON {reason!r} unmapped"
    for prov_cls in INFRA_PROVENANCE_CLASSES:
        mapped = classify_error_class(failure_provenance={"class": prov_cls})
        assert mapped in ERROR_CLASSES
        assert mapped != "unknown_error", f"INFRA_PROVENANCE_CLASS {prov_cls!r} unmapped"

    # Errored TypedAttempt without explicit error_class defaults to unknown_error.
    att = TypedAttempt(task_id="q1", outcome="error")
    assert att.outcome == OUTCOME_ERRORED
    assert att.error_class == "unknown_error"
    assert att.is_scored is False


# --------------------------------------------------------------------------- #
# 2. SHA-256 suite digest stability, sensitivity, and mismatch guard
# --------------------------------------------------------------------------- #


def test_suite_digest_matches_hand_computed_sha256_and_is_order_invariant() -> None:
    """Fixture 2a/2b: exact hand-computed SHA-256, stable across task & key permutations."""
    t1 = {
        "id": "q1",
        "suite": "math",
        "prompt": "Compute 2 + 2.",
        "expected": "4",
        "scoring_method": "exact_match",
        "scoring_config": {"normalize": True, "strip": True},
    }
    t2 = {
        "id": "q2",
        "suite": "math",
        "prompt": "Compute 3 * 5.",
        "expected": "15",
        "scoring_method": "exact_match",
        "scoring_config": {"strip": True, "normalize": True},
    }
    source = {"dataset": "mini-math", "commit": "abc1234"}

    # Hand-compute exact SHA-256 independently from the canonical JSON spec.
    expected_entries = [
        {"digest": task_definition_sha256(t1), "suite": "math", "task_id": "q1"},
        {"digest": task_definition_sha256(t2), "suite": "math", "task_id": "q2"},
    ]
    hand_payload = (
        SUITE_DIGEST_SCHEMA
        + "\0"
        + canonical_json(
            {
                "source": source,
                "suite_name": "mini-math",
                "tasks": expected_entries,
                "verifier_config": {},
            }
        )
    )
    hand_digest = hashlib.sha256(hand_payload.encode("utf-8")).hexdigest()

    d_forward = suite_definition_sha256([t1, t2], suite_name="mini-math", source=source)
    d_reversed = suite_definition_sha256([t2, t1], suite_name="mini-math", source=source)
    # Ephemeral _eval_batch_id in scoring_config must not perturb suite digest.
    t1_with_batch = {
        **t1,
        "scoring_config": {**t1["scoring_config"], "_eval_batch_id": "ephemeral-uuid-1"},
    }
    d_with_batch = suite_definition_sha256(
        [t1_with_batch, t2], suite_name="mini-math", source=source
    )

    assert len(d_forward) == 64
    assert d_forward == hand_digest
    assert d_forward == d_reversed
    assert d_forward == d_with_batch


def test_suite_digest_sensitivity_and_mismatch_guard() -> None:
    """Fixture 2c/2d/2e: sensitive to any definition mutation + mismatch warning/strict error."""
    base_tasks = [
        {
            "task_id": "q1",
            "suite": "math",
            "prompt": "What is 6 * 7?",
            "expected": "42",
            "scoring_method": "exact_match",
            "verifier_config": {"tolerance": 0},
        },
        {
            "task_id": "q2",
            "suite": "math",
            "prompt": "What is 8 * 9?",
            "expected": "72",
            "scoring_method": "exact_match",
            "verifier_config": {"tolerance": 0},
        },
    ]
    base_digest = suite_definition_sha256(base_tasks, suite_name="arith", source={"rev": "v1"})

    # Mutating prompt, expected, verifier_config, task_id, or source changes digest.
    assert suite_definition_sha256(
        [{**base_tasks[0], "prompt": "What is 6 * 7?!"}, base_tasks[1]],
        suite_name="arith",
        source={"rev": "v1"},
    ) != base_digest
    assert suite_definition_sha256(
        [{**base_tasks[0], "expected": "43"}, base_tasks[1]],
        suite_name="arith",
        source={"rev": "v1"},
    ) != base_digest
    assert suite_definition_sha256(
        [{**base_tasks[0], "verifier_config": {"tolerance": 1}}, base_tasks[1]],
        suite_name="arith",
        source={"rev": "v1"},
    ) != base_digest
    assert suite_definition_sha256(
        base_tasks[:1], suite_name="arith", source={"rev": "v1"}
    ) != base_digest
    assert suite_definition_sha256(
        base_tasks, suite_name="arith", source={"rev": "v2"}
    ) != base_digest

    # NAME@DIGEST formatting & parsing.
    ref_full = format_suite_ref("arith", base_digest)
    ref_short = format_suite_ref("arith", base_digest, short=True)
    assert parse_suite_ref(ref_full) == ("arith", base_digest)
    assert parse_suite_ref(ref_short) == ("arith", base_digest[:12])
    assert parse_suite_ref("arith") == ("arith", None)
    with pytest.raises(ValueError):
        parse_suite_ref("arith@nothex")

    # Run record stamping & suite_task_digests stability across two reads.
    stamped = stamp_run_record_suite_digest({"run_id": "r1"}, base_tasks, suite_name="arith")
    assert stamped["suite_digest"] == suite_definition_sha256(base_tasks, suite_name="arith")
    assert stamped["suite_ref"] == f"arith@{stamped['suite_digest']}"
    assert stamped["task_digests"] == suite_task_digests(list(reversed(base_tasks)))
    assert sorted(stamped["task_digests"]) == ["math/q1", "math/q2"]

    with pytest.raises(ValueError, match="duplicate task identity"):
        suite_definition_sha256([base_tasks[0], base_tasks[0]], strict_unique_ids=True)

    # Mismatch guard: warning in non-strict mode, raises in strict mode.
    other_digest = "b" * 64
    ok = check_suite_digest_match(base_digest, base_digest, strict=True)
    assert ok["matched"] is True and ok["status"] == "matched" and ok["warning"] is None

    warn = check_suite_digest_match(base_digest, other_digest, strict=False)
    assert warn["matched"] is False and warn["status"] == "mismatch"
    assert "mismatch" in (warn["warning"] or "")
    with pytest.raises(SuiteDigestMismatchError):
        check_suite_digest_match(base_digest, other_digest, strict=True)

    miss = check_suite_digest_match(base_digest, None, strict=False)
    assert miss["matched"] is False and miss["status"] == "missing_candidate"
    with pytest.raises(SuiteDigestMismatchError):
        check_suite_digest_match(None, None, strict=True)


# --------------------------------------------------------------------------- #
# 3. Per-task one-sided Fisher exact test (hand-computed fixtures)
# --------------------------------------------------------------------------- #


def test_per_task_fisher_hand_computed_boundaries_and_error_exclusion() -> None:
    """Fixture 3a-3i: exact rational Fisher tails vs analytical fractions."""
    # 3a: 3/3 -> 0/3: C(3,0)*C(3,3)/C(6,3) = 1/20 = 0.05 <= 0.05 -> lost.
    r_3_0 = classify_task_fisher(3, 3, 0, 3, alpha=0.05)
    assert r_3_0["call"] == "lost"
    assert r_3_0["direction"] == "down"
    assert r_3_0["p_worse_exact"] == [1, 20]
    assert r_3_0["p_worse"] == pytest.approx(1 / 20, abs=1e-15)
    assert r_3_0["p_better_exact"] == [1, 1]
    assert r_3_0["p_floor"] == pytest.approx(1 / 20, abs=1e-15)
    assert r_3_0["powered_at_alpha"] is True

    # 3b: 0/3 -> 3/3: exact mirror -> gained.
    r_0_3 = classify_task_fisher(0, 3, 3, 3, alpha=0.05)
    assert r_0_3["call"] == "gained"
    assert r_0_3["direction"] == "up"
    assert r_0_3["p_better_exact"] == [1, 20]
    assert r_0_3["p_worse_exact"] == [1, 1]

    # 3c: 3/3 -> 1/3: C(4,1)*C(2,2)/C(6,3) = 4/20 = 1/5 = 0.20 -> unchanged (down).
    r_3_1 = classify_task_fisher(3, 3, 1, 3, alpha=0.05)
    assert r_3_1["call"] == "unchanged"
    assert r_3_1["direction"] == "down"
    assert r_3_1["p_worse_exact"] == [1, 5]
    assert r_3_1["p_worse"] == pytest.approx(0.20, abs=1e-15)

    # 3d: 2/3 -> 0/3: C(2,0)*C(4,3)/C(6,3) = 4/20 = 1/5 = 0.20 -> unchanged (down).
    r_2_0 = classify_task_fisher(2, 3, 0, 3, alpha=0.05)
    assert r_2_0["call"] == "unchanged"
    assert r_2_0["p_worse_exact"] == [1, 5]

    # 3e: 3/3 -> 0/6 (nanoeval revision test): C(3,0)*C(6,6)/C(9,6) = 1/84.
    r_3_06 = classify_task_fisher(3, 3, 0, 6, alpha=0.05)
    assert r_3_06["call"] == "lost"
    assert r_3_06["p_worse_exact"] == [1, 84]
    assert r_3_06["p_worse"] == pytest.approx(1 / 84, abs=1e-15)

    # 3f: 1/1 -> 0/1: p_worse = 1/2 = 0.50, floor = 0.50 -> underpowered, unchanged.
    r_1_0 = classify_task_fisher(1, 1, 0, 1, alpha=0.05)
    assert r_1_0["call"] == "unchanged"
    assert r_1_0["p_worse_exact"] == [1, 2]
    assert r_1_0["p_floor"] == pytest.approx(0.5, abs=1e-15)
    assert r_1_0["powered_at_alpha"] is False

    # 3i: Stricter alpha=0.01: 3/3->0/3 (1/20) and 4/4->0/4 (1/70) unchanged; 5/5->0/5 (1/252) lost.
    assert classify_task_fisher(3, 3, 0, 3, alpha=0.01)["call"] == "unchanged"
    assert classify_task_fisher(4, 4, 0, 4, alpha=0.01)["call"] == "unchanged"
    r_5_0 = classify_task_fisher(5, 5, 0, 5, alpha=0.01)
    assert r_5_0["call"] == "lost"
    assert r_5_0["p_worse_exact"] == [1, 252]

    # Exact boundary check at alpha=0.01 (binary float 0.01 is 0.009999999999999998...):
    assert exact_prob_le_alpha(0.01, 0.01, (1, 100)) is True
    assert fisher_minimum_p_floor(0, 3) == 1.0
    assert fisher_exact_one_sided(0, 0, 2, 3)["p_worse"] == 1.0


def test_per_task_fisher_excludes_errored_attempts_from_2x2_table() -> None:
    """Fixture 3g/3h: errored attempts excluded from Fisher 2x2 table; all-errored -> unscored."""
    digest = "a" * 64
    base_rows = _attempts("t1", suite="s", passed=4) + _attempts("t2", suite="s", passed=3)
    cand_rows = _attempts(
        "t1", suite="s", passed=0, failed=4, errored_classes=("timeout", "infra")
    ) + _attempts("t2", suite="s", errored_classes=("verifier", "verifier", "verifier"))

    report = descriptive_stratified_regression_report(
        base_rows,
        cand_rows,
        alpha=0.05,
        baseline_suite_digest=digest,
        candidate_suite_digest=digest,
    )

    # t1 scored table is 4/4 vs 0/4 (NOT 0/6!): exact p_worse = 1 / C(8,4) = 1/70.
    t1 = report["per_task"]["s/t1"]
    assert t1["call"] == "lost"
    assert t1["baseline_scored"] == 4
    assert t1["candidate_scored"] == 4
    assert t1["candidate_errored"] == 2
    assert t1["candidate_error_classes"] == {"infra": 1, "timeout": 1}
    assert t1["p_worse_exact"] == [1, 70]
    assert t1["p_worse"] == pytest.approx(1 / 70, abs=1e-15)

    # t2 has 0 scored attempts on candidate -> unscored and excluded from stratified test.
    t2 = report["per_task"]["s/t2"]
    assert t2["call"] == "unscored"
    assert report["unscored_tasks"] == ["s/t2"]
    assert report["stratified_test"]["strata_used"] == 1


# --------------------------------------------------------------------------- #
# 4. Stratified exact one-sided test (hand-computed analytical fixtures)
# --------------------------------------------------------------------------- #


def test_stratified_exact_single_lost_task_not_overall_regression() -> None:
    """Fixture 4a (intake-2791 signature): Task A 3/3->0/3 (lost, p=0.05) + Task B 2/3->2/3.

    Exact hypergeometric PMFs:
      Task A (N=6, P=3, n1=3): support [0..3], weights [1, 9, 9, 1] / 20, obs=0
      Task B (N=6, P=4, n1=3): support [1..3], weights [4, 12, 4] / 20, obs=2
    Exact convolution S = X_A + X_B over [1..6] (denom 400):
      S=1: 4, S=2: 48, S=3: 148, S=4: 148, S=5: 48, S=6: 4
    Observed s_obs = 0 + 2 = 2, E[S] = 1.5 + 2.0 = 3.5:
      p_worse  = (4 + 48) / 400 = 52/400 = 13/100 = 0.13 > 0.05
      p_better = (48 + 148 + 148 + 48 + 4) / 400 = 396/400 = 99/100 = 0.99
    """
    x_min_a, w_a, d_a = hypergeometric_pmf_weights(3, 3, 0, 3)
    assert (x_min_a, w_a, d_a) == (0, [1, 9, 9, 1], 20)
    x_min_b, w_b, d_b = hypergeometric_pmf_weights(2, 3, 2, 3)
    assert (x_min_b, w_b, d_b) == (1, [4, 12, 4], 20)

    digest = "c" * 64
    base = _attempts("tA", suite="s", passed=3) + _attempts("tB", suite="s", passed=2, failed=1)
    cand = _attempts("tA", suite="s", failed=3) + _attempts("tB", suite="s", passed=2, failed=1)

    report = descriptive_stratified_regression_report(
        base,
        cand,
        alpha=0.05,
        baseline_suite_digest=digest,
        candidate_suite_digest=digest,
    )
    st = report["stratified_test"]
    assert report["lost_tasks"] == ["s/tA"]
    assert report["unchanged_tasks"] == ["s/tB"]
    assert report["gained_tasks"] == []
    assert st["exact_arithmetic"] is True
    assert st["support_min"] == 1
    assert st["support_max"] == 6
    assert st["observed_candidate_passed"] == 2
    assert st["expected_candidate_passed"] == pytest.approx(3.5, abs=1e-12)
    assert st["p_worse_exact"] == [13, 100]
    assert st["p_better_exact"] == [99, 100]
    assert st["p_worse"] == pytest.approx(0.13, abs=1e-15)
    assert st["p_better"] == pytest.approx(0.99, abs=1e-15)
    # Single lost task does NOT by itself trigger overall regression!
    assert report["descriptive_signal"] == "none"
    assert st["descriptive_signal"] == "none"

    # Degenerate unanimous task invariance (Fixture 4e): adding unanimous tasks
    # leaves exact tail probabilities bit-identical.
    unanimous = (
        _attempts("u1", suite="s", passed=3)
        + _attempts("u2", suite="s", failed=3)
        + _attempts("u3", suite="s", passed=5)
    )
    report_with_unanimous = descriptive_stratified_regression_report(
        base + unanimous,
        cand + unanimous,
        alpha=0.05,
        baseline_suite_digest=digest,
        candidate_suite_digest=digest,
    )
    assert report_with_unanimous["stratified_test"]["p_worse_exact"] == [13, 100]
    assert report_with_unanimous["stratified_test"]["p_better_exact"] == [99, 100]
    assert report_with_unanimous["stratified_test"]["strata_used"] == 5
    assert report_with_unanimous["stratified_test"]["strata_informative"] == 2

    # Float convolution fallback parity (Fixture 4g): matches exact rational to 1e-12.
    flt = stratified_exact_one_sided([(3, 3, 0, 3), (2, 3, 2, 3)], max_exact_ops=1)
    assert flt["exact_arithmetic"] is False
    assert flt["p_worse_exact"] is None
    assert flt["p_worse"] == pytest.approx(0.13, abs=1e-12)
    assert flt["p_better"] == pytest.approx(0.99, abs=1e-12)


def test_stratified_exact_multi_task_regression_and_improvement() -> None:
    """Fixture 4b & 4c: 3 tasks all 3/3->0/3 (p=1/8000) and 0/3->3/3 (p=1/8000)."""
    digest = "d" * 64
    all_pass = (
        _attempts("t1", passed=3) + _attempts("t2", passed=3) + _attempts("t3", passed=3)
    )
    all_fail = (
        _attempts("t1", failed=3) + _attempts("t2", failed=3) + _attempts("t3", failed=3)
    )

    reg = descriptive_stratified_regression_report(
        all_pass,
        all_fail,
        alpha=0.05,
        baseline_suite_digest=digest,
        candidate_suite_digest=digest,
    )
    assert reg["descriptive_signal"] == "regression"
    assert reg["stratified_test"]["p_worse_exact"] == [1, 8000]
    assert reg["stratified_test"]["p_worse"] == pytest.approx(1 / 8000, abs=1e-15)
    assert reg["stratified_test"]["p_better_exact"] == [1, 1]
    assert reg["lost_tasks"] == ["s/t1", "s/t2", "s/t3"]

    imp = descriptive_stratified_regression_report(
        all_fail,
        all_pass,
        alpha=0.05,
        baseline_suite_digest=digest,
        candidate_suite_digest=digest,
    )
    assert imp["descriptive_signal"] == "improvement"
    assert imp["stratified_test"]["p_better_exact"] == [1, 8000]
    assert imp["stratified_test"]["p_better"] == pytest.approx(1 / 8000, abs=1e-15)
    assert imp["stratified_test"]["p_worse_exact"] == [1, 1]
    assert imp["gained_tasks"] == ["s/t1", "s/t2", "s/t3"]


def test_stratified_exact_matches_one_sided_mcnemar_for_single_attempt_tasks() -> None:
    """Fixture 4d: for n0=n1=1 per task, stratified hypergeometric == exact one-sided McNemar."""
    # Case 1: 4 concordant passes + 8 baseline-win/candidate-loss -> p_worse = 1/2^8 = 1/256.
    strata_8_0 = [(1, 1, 1, 1)] * 4 + [(1, 1, 0, 1)] * 8
    res = stratified_exact_one_sided(strata_8_0)
    assert res["strata_used"] == 12
    assert res["strata_informative"] == 8
    assert res["p_worse_exact"] == [1, 256] or res["p_worse_exact"] == (1, 256)
    assert res["p_worse"] == pytest.approx(1 / 256, abs=1e-15)
    assert res["p_worse"] == pytest.approx(
        paired_stats._exact_two_sided_binomial_p(8, 0) / 2.0, abs=1e-8
    )

    # Case 2: b=7 (A right/B wrong), c=1 (A wrong/B right) -> p_worse = (C(8,0)+C(8,1))/256 = 9/256.
    strata_7_1 = [(1, 1, 0, 1)] * 7 + [(0, 1, 1, 1)] * 1 + [(0, 1, 0, 1)] * 3
    res2 = stratified_exact_one_sided(strata_7_1)
    assert res2["p_worse_exact"] == (9, 256)
    assert res2["p_worse"] == pytest.approx(9 / 256, abs=1e-15)
    assert res2["p_better_exact"] == (255, 256)


def test_suite_stratification_and_changed_task_digest_exclusion() -> None:
    """Fixture 4f & 4h: suite-level stratification + task-digest drift exclusion."""
    # Suite 1 pooled: base 4/5, cand 1/5 -> N=10, P=5, n1=5, denom=252
    #   x in [0..5], weights = [C(5,x)*C(5,5-x)] = [1, 25, 100, 100, 25, 1]
    # Suite 2 pooled: base 3/4, cand 3/4 -> N=8, P=6, n1=4, denom=70
    #   x in [2..4], weights = [C(6,x)*C(2,4-x)] = [15, 40, 15]
    # Observed s_obs = 1 + 3 = 4.
    # Convolution tail S <= 4 (offset 0+2 = 2):
    #   S=2: 1*15 = 15
    #   S=3: 1*40 + 25*15 = 415
    #   S=4: 1*15 + 25*40 + 100*15 = 2515
    # Sum = 2945 / (252 * 70) = 2945 / 17640 = 589 / 3528.
    expected_frac = Fraction(15 + 415 + 2515, 252 * 70)
    assert (expected_frac.numerator, expected_frac.denominator) == (589, 3528)

    digest = "e" * 64
    base = _attempts("q1", suite="math", passed=4, failed=1) + _attempts(
        "q1", suite="code", passed=3, failed=1
    )
    cand = _attempts("q1", suite="math", passed=1, failed=4) + _attempts(
        "q1", suite="code", passed=3, failed=1
    )
    report = descriptive_stratified_regression_report(
        base,
        cand,
        alpha=0.05,
        stratify_by="suite",
        baseline_suite_digest=digest,
        candidate_suite_digest=digest,
    )
    assert report["stratify_by"] == "suite"
    assert report["stratified_test"]["strata_used"] == 2
    assert report["stratified_test"]["p_worse_exact"] == [589, 3528]
    assert report["stratified_test"]["p_worse"] == pytest.approx(589 / 3528, abs=1e-15)

    # Task-digest change exclusion (Fixture 4h): code/q1 changed -> excluded.
    rep_changed = descriptive_stratified_regression_report(
        base,
        cand,
        alpha=0.05,
        baseline_suite_digest=digest,
        candidate_suite_digest=digest,
        baseline_task_digests={"math/q1": "1" * 64, "code/q1": "2" * 64},
        candidate_task_digests={"math/q1": "1" * 64, "code/q1": "9" * 64},
    )
    assert rep_changed["changed_tasks"] == ["code/q1"]
    assert rep_changed["per_task"]["code/q1"]["call"] == "changed"
    assert rep_changed["stratified_test"]["strata_used"] == 1
    assert any("differing task digests" in w for w in rep_changed["warnings"])


# --------------------------------------------------------------------------- #
# 5. Descriptive-only / futility-only metadata & gate non-interference
# --------------------------------------------------------------------------- #


def test_report_governance_metadata_and_json_roundtrip() -> None:
    """Fixture 5: explicit descriptive_only / futility_only metadata citing pending OPs."""
    tasks = [
        {"id": "q1", "suite": "math", "prompt": "1+1", "expected": "2"},
        {"id": "q2", "suite": "math", "prompt": "2+2", "expected": "4"},
    ]
    base_rec = build_run_record(
        run_id="base-1",
        suite_name="mini",
        tasks=tasks,
        attempts=_attempts("q1", suite="math", passed=3) + _attempts("q2", suite="math", passed=3),
    )
    cand_rec = build_run_record(
        run_id="cand-1",
        suite_name="mini",
        tasks=tasks,
        attempts=_attempts("q1", suite="math", failed=3) + _attempts("q2", suite="math", failed=3),
    )

    report = descriptive_stratified_regression_report(base_rec, cand_rec, alpha=0.05)

    assert report["schema"] == REPORT_SCHEMA
    assert report["decision_authority"] == DECISION_AUTHORITY == "descriptive_only"
    assert report["gate_class"] == GATE_CLASS == "futility_only"
    assert report["formal_gate_eligible"] is False
    assert report["pending_operator_decisions"] == list(PENDING_OPERATOR_DECISIONS)
    for op_id in ("OP-ABSEQ", "OP-PQP", "OP-ALPHAWIN"):
        assert op_id in report["pending_operator_decisions"]
        assert op_id in report["governance_note"]
    assert report["suite_digest_check"]["matched"] is True
    assert report["warnings"] == []
    # Strictly JSON serializable round-trip (both RunRecord and report).
    assert json.loads(json.dumps(base_rec.to_dict())) == base_rec.to_dict()
    assert json.loads(json.dumps(report)) == report

    # One-sided tasks (only_baseline / only_candidate) are surfaced cleanly and excluded from strata.
    asym = descriptive_stratified_regression_report(
        _attempts("q1", suite="math", passed=3) + _attempts("q_only_b", suite="math", passed=2),
        _attempts("q1", suite="math", failed=3) + _attempts("q_only_c", suite="math", passed=2),
        baseline_suite_digest=base_rec.suite_digest,
        candidate_suite_digest=base_rec.suite_digest,
    )
    assert asym["only_baseline_tasks"] == ["math/q_only_b"]
    assert asym["only_candidate_tasks"] == ["math/q_only_c"]
    assert asym["stratified_test"]["strata_used"] == 1
    assert asym["stratified_test"]["p_worse_exact"] == [1, 20]

    # Existing formal gates (paired_stats.mcnemar_verdict + eval_tower.screen_paired_arms)
    # remain completely unaltered.
    v = paired_stats.mcnemar_verdict(0, 8)
    assert v["verdict"] == "b_better"
    assert v["p_value"] == pytest.approx(2.0 / 256.0, abs=1e-8)
    profile = {"dataset_sha256": "deadbeef", "test_profile": "v1"}
    arm_a = {f"q{i}": (i <= 4) for i in range(1, 13)}
    arm_b = {f"q{i}": True for i in range(1, 13)}
    screen = eval_tower.screen_paired_arms(
        [
            {"label": "A", "outcomes": arm_a, "rerun_outcomes": dict(arm_a), "profile": profile},
            {"label": "B", "outcomes": arm_b, "rerun_outcomes": dict(arm_b), "profile": profile},
        ]
    )
    assert screen["pairs"][0]["verdict"]["verdict"] == "b_better"
    assert screen["pairs"][0]["mcnemar_p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-8)


# --------------------------------------------------------------------------- #
# 6. Additive wiring into eval_tower & paired_stats
# --------------------------------------------------------------------------- #


def test_eval_tower_wiring_stamps_suite_digest_and_typed_outcomes() -> None:
    """Verify additive eval_tower._stamp_eval_instrument, _aggregate, and report bridge."""
    q1 = {
        "id": "q1",
        "suite": "math",
        "prompt": "2+2",
        "expected": "4",
        "scoring_method": "exact_match",
    }
    q2 = {
        "id": "q2",
        "suite": "math",
        "prompt": "3+3",
        "expected": "6",
        "scoring_method": "exact_match",
    }
    q3 = {
        "id": "q3",
        "suite": "math",
        "prompt": "4+4",
        "expected": "8",
        "scoring_method": "exact_match",
    }

    tower = eval_tower.EvalTower.__new__(eval_tower.EvalTower)
    base_qrs = [
        eval_tower.QuestionResult(
            question_id="q1", qid="q1", suite="math", prompt="2+2", expected="4",
            answer="4", correct=True, disposition=DISPOSITION_SCORED,
        ),
        eval_tower.QuestionResult(
            question_id="q2", qid="q2", suite="math", prompt="3+3", expected="6",
            answer="6", correct=True, disposition=DISPOSITION_SCORED,
        ),
        eval_tower.QuestionResult(
            question_id="q3", qid="q3", suite="math", prompt="4+4", expected="8",
            answer="", correct=False, error="read_timeout",
            disposition=DISPOSITION_INFRA_FAILED, infra_reason="read_timeout",
        ),
    ]
    cand_qrs = [
        eval_tower.QuestionResult(
            question_id="q1", qid="q1", suite="math", prompt="2+2", expected="4",
            answer="5", correct=False, disposition=DISPOSITION_SCORED,
        ),
        eval_tower.QuestionResult(
            question_id="q2", qid="q2", suite="math", prompt="3+3", expected="6",
            answer="", correct=False, error="agent_crash",
            disposition=DISPOSITION_TASK_FAILED,
        ),
        eval_tower.QuestionResult(
            question_id="q3", qid="q3", suite="math", prompt="4+4", expected="8",
            answer="bad", correct=False, error="scoring_unavailable: no oracle",
            disposition=DISPOSITION_SCORING_FAILED,
        ),
    ]

    base_res = tower._aggregate(base_qrs, tier=1)
    cand_res = tower._aggregate(cand_qrs, tier=1)

    # Stamp with different question ordering: dataset_sha256 differs (order-sensitive),
    # while suite_digest MATCHES (order-independent canonical SHA-256).
    eval_tower._stamp_eval_instrument(
        base_res, questions=[q1, q2, q3], core_id="t1-smoke", test_profile={"mode": "test"},
        register_identity=False,
    )
    eval_tower._stamp_eval_instrument(
        cand_res, questions=[q3, q1, q2], core_id="t1-smoke", test_profile={"mode": "test"},
        register_identity=False,
    )

    assert base_res.details["dataset_sha256"] != cand_res.details["dataset_sha256"]
    assert base_res.details["suite_digest"] == cand_res.details["suite_digest"]
    assert base_res.details["suite_digest"] == suite_definition_sha256(
        [q1, q2, q3], suite_name="t1-smoke"
    )

    # Typed outcome rollups match ETR-1 and exclude infra/scoring errors from pass rate.
    base_to = base_res.details["typed_outcomes"]
    assert base_to["n_passed"] == 2
    assert base_to["n_failed"] == 0
    assert base_to["n_errored"] == 1
    assert base_to["n_scored"] == 2
    assert base_to["pass_rate"] == pytest.approx(1.0, abs=1e-12)
    assert base_to["error_class_counts"] == {"timeout": 1}

    cand_to = cand_res.details["typed_outcomes"]
    assert cand_to["n_passed"] == 0
    assert cand_to["n_failed"] == 2  # scored wrong + task_failed (ETR-1)
    assert cand_to["n_errored"] == 1  # scoring_failed excluded
    assert cand_to["n_scored"] == 2
    assert cand_to["pass_rate"] == pytest.approx(0.0, abs=1e-12)
    assert cand_to["error_class_counts"] == {"verifier": 1}

    # Descriptive stratified bridge over the two EvalResults.
    report = eval_tower.descriptive_typed_regression_from_eval_results(base_res, cand_res)
    assert report["decision_authority"] == "descriptive_only"
    assert report["gate_class"] == "futility_only"
    assert report["suite_digest_check"]["matched"] is True
    # q1 (1/1->0/1) and q2 (1/1->0/1) matched; q3 unscored on both arms.
    assert report["stratified_test"]["strata_used"] == 2
    assert report["stratified_test"]["p_worse_exact"] == [1, 4]  # (1/2)^2 = 1/4 = 0.25
    assert report["unscored_tasks"] == ["math/q3"]

    # Mutated suite digest triggers warning (or SuiteDigestMismatchError when strict).
    cand_res.details["suite_digest"] = "f" * 64
    warn_rep = eval_tower.descriptive_typed_regression_from_eval_results(base_res, cand_res)
    assert warn_rep["suite_digest_check"]["status"] == "mismatch"
    assert warn_rep["warnings"]
    with pytest.raises(SuiteDigestMismatchError):
        eval_tower.descriptive_typed_regression_from_eval_results(
            base_res, cand_res, strict_digest=True
        )


def test_paired_stats_descriptive_regression_from_journal_rows() -> None:
    """Verify additive paired_stats.extract_typed_attempts and descriptive_regression_from_rows."""
    digest = suite_definition_sha256(
        [
            {"id": "q1", "suite": "s", "prompt": "p1", "expected": "e1"},
            {"id": "q2", "suite": "s", "prompt": "p2", "expected": "e2"},
        ],
        suite_name="s",
    )

    def _journal_row(tid: int, qrs: list[dict], *, suite_digest: str | None = digest) -> dict:
        details: dict = {}
        if suite_digest is not None:
            details["suite_digest"] = suite_digest
        return {
            "trial_id": tid,
            "eval_details": {
                "question_results": qrs,
                "details": details,
            },
        }

    # 3 baseline repeats + 3 candidate repeats reproducing Fixture 4a (3/3->0/3, 2/3->2/3),
    # plus a legacy error=True row (no disposition) that must be excluded as errored!
    base_rows = [
        _journal_row(1, [{"qid": "q1", "suite": "s", "correct": True}, {"qid": "q2", "suite": "s", "correct": True}]),
        _journal_row(2, [{"qid": "q1", "suite": "s", "correct": True}, {"qid": "q2", "suite": "s", "correct": True}]),
        _journal_row(3, [{"qid": "q1", "suite": "s", "correct": True}, {"qid": "q2", "suite": "s", "correct": False}]),
    ]
    cand_rows = [
        _journal_row(
            4,
            [
                {"qid": "q1", "suite": "s", "correct": False},
                {"qid": "q2", "suite": "s", "correct": True},
                {
                    "qid": "q1",
                    "suite": "s",
                    "correct": False,
                    "error": True,
                    "error_detail": "'>=' not supported between instances of 'int' and 'NoneType'",
                },
            ],
        ),
        _journal_row(5, [{"qid": "q1", "suite": "s", "correct": False}, {"qid": "q2", "suite": "s", "correct": True}]),
        _journal_row(6, [{"qid": "q1", "suite": "s", "correct": False}, {"qid": "q2", "suite": "s", "correct": False}]),
    ]

    extracted = paired_stats.extract_typed_attempts(cand_rows[0])
    assert [a.outcome for a in extracted] == ["failed", "passed", "errored"]
    assert extracted[2].error_class == "internal"

    report = paired_stats.descriptive_regression_from_rows(base_rows, cand_rows, alpha=0.05)
    assert report["decision_authority"] == "descriptive_only"
    assert report["gate_class"] == "futility_only"
    assert report["suite_digest_check"]["matched"] is True
    assert report["candidate_summary"]["n_errored"] == 1
    assert report["candidate_summary"]["error_class_counts"] == {"internal": 1}
    # Errored attempt excluded -> exact Fixture 4a numbers (13/100, 99/100, lost=[s/q1], signal=none).
    assert report["lost_tasks"] == ["s/q1"]
    assert report["stratified_test"]["p_worse_exact"] == [13, 100]
    assert report["stratified_test"]["p_better_exact"] == [99, 100]
    assert report["descriptive_signal"] == "none"

    # Mixed digests within an arm emit a warning (and raise when strict_digest=True).
    mixed = [base_rows[0], _journal_row(9, [{"qid": "q1", "suite": "s", "correct": True}], suite_digest="0" * 64)]
    rep_mixed = paired_stats.descriptive_regression_from_rows(mixed, cand_rows)
    assert any("distinct suite_digests" in w for w in rep_mixed["warnings"])
    with pytest.raises(SuiteDigestMismatchError):
        paired_stats.descriptive_regression_from_rows(mixed, cand_rows, strict_digest=True)
