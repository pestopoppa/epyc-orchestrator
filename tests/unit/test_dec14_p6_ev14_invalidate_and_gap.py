"""Dec-14 P6: resolution uncertainty, invalid runs, and sealed transfer audits."""

import math

import pytest

from safety_gate import (
    EvalResult,
    SafetyGate,
    audit_champion_transfer,
    compute_adaptation_test_gap,
    resolution_band_decision,
)


def result(**kwargs):
    return EvalResult(tier=1, quality=2.5, speed=99, cost=0.1, reliability=1.0, **kwargs)


def gate(tmp_path):
    instance = SafetyGate(baseline_path=tmp_path / "absent.yaml")
    instance.baseline.frontdoor_speed = 1
    return instance


@pytest.mark.parametrize(
    "delta,decision,passed,retry",
    [
        (0.2, "PASS", True, False),
        (0.01, "INCONCLUSIVE_BAND", False, True),
        (-0.2, "FAIL", False, False),
        (0.05, "INCONCLUSIVE_BAND", False, True),
        (-0.05, "INCONCLUSIVE_BAND", False, True),
    ],
)
def test_band_branches(tmp_path, delta, decision, passed, retry):
    g = gate(tmp_path)
    verdict = g.check(
        result(details={"resolution_band": {"delta": delta, "resolution_band": 0.05}})
    )
    assert verdict.resolution_band_decision == decision
    assert verdict.passed is passed
    assert verdict.retry_not_revert is retry
    assert g.consecutive_failures == (1 if decision == "FAIL" else 0)


@pytest.mark.parametrize(
    "details,extra",
    [
        ({"infra_failed": True}, {}),
        ({"corrupted_run": True}, {}),
        ({"missing_fraction": 0.3}, {}),
        ({"missing_fraction": math.nan}, {}),
        ({}, {"infra_failed_count": 1}),
        ({}, {"scoring_failed_count": 1}),
        ({"resolution_band": {"delta": math.nan, "resolution_band": 0.05}}, {}),
        ({"resolution_band": {"invalidate_threshold": 1.1}}, {}),
    ],
)
def test_invalid_runs_never_count_as_accept_reject_or_rollback(tmp_path, details, extra):
    g = gate(tmp_path)
    for _ in range(4):
        r = result(details=details, **extra)
        verdict = g.check(r)
        assert verdict.search_evo_verdict == "INVALIDATE"
        assert not verdict.passed
        assert verdict.retry_not_revert
        assert g.check(r) is verdict
    assert g.consecutive_failures == 0
    assert not g.should_rollback()


@pytest.mark.parametrize("reliability", [0.7, math.nan, math.inf, -1.0])
def test_reliability_invalidates(tmp_path, reliability):
    r = result()
    r.reliability = reliability
    verdict = gate(tmp_path).check(r)
    assert verdict.search_evo_verdict == "INVALIDATE"
    assert verdict.retry_not_revert


def test_invalid_takes_precedence_over_band_pass(tmp_path):
    r = result(
        details={"infra_failed": True, "resolution_band": {"delta": 1, "resolution_band": 0.05}}
    )
    verdict = gate(tmp_path).check(r)
    assert verdict.search_evo_verdict == "INVALIDATE"
    assert verdict.resolution_band_decision is None


def test_no_evidence_preserves_legacy_pass(tmp_path):
    verdict = gate(tmp_path).check(result())
    assert verdict.passed
    assert verdict.resolution_band_decision is None
    assert verdict.search_evo_verdict == "ACCEPT"


@pytest.mark.parametrize(
    "sealed,flag,gap", [(0.8, False, 0), (0.55, True, 0.25), (0.6, False, 0.2)]
)
def test_transfer(sealed, flag, gap):
    audit = compute_adaptation_test_gap(0.8, sealed, 0.6, 0.6)
    assert audit["overfit_flagged"] is flag
    assert audit["transfer_gap"] == pytest.approx(gap)
    assert audit["sealed_delta"] == pytest.approx(sealed - 0.6)


def test_no_adaptation_win_is_not_overfit_win():
    assert not compute_adaptation_test_gap(0.5, 0.4, 0.6, 0.6)["overfit_flagged"]


def test_audit_filters_champions_and_preserves_identity():
    row = dict(
        experiment="E23",
        accepted=True,
        config_id="winner",
        adaptation_score=0.9,
        sealed_test_score=0.5,
        baseline_adaptation_score=0.6,
        baseline_sealed_test_score=0.6,
    )
    audits = audit_champion_transfer(
        [row, {**row, "accepted": False}, {**row, "experiment": "E24"}]
    )
    assert len(audits) == 1
    assert audits[0]["config_id"] == "winner"
    assert audits[0]["overfit_flagged"]
    assert "overfit_flagged" not in row


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_nonfinite_transfer_rejected(value):
    with pytest.raises(ValueError):
        compute_adaptation_test_gap(value, 0.8, 0.6, 0.6)


@pytest.mark.parametrize("delta,band", [(math.nan, 0.1), (0.2, -1), (0.2, math.inf)])
def test_invalid_band_rejected(delta, band):
    with pytest.raises(ValueError):
        resolution_band_decision(delta, band)


@pytest.mark.parametrize(
    "details",
    [
        {"resolution_band": "corrupt"},
        {"resolution_band": {"invalidate_threshold": None}},
        {"missing_fraction": "unknown"},
    ],
)
def test_malformed_integrity_evidence_invalidates(tmp_path, details):
    assert gate(tmp_path).check(result(details=details)).search_evo_verdict == "INVALIDATE"


def test_missingness_boundary_is_not_invalid(tmp_path):
    verdict = gate(tmp_path).check(result(details={"missing_fraction": 0.2}))
    assert verdict.passed
    assert not verdict.invalidated


def test_configurable_negative_transfer_threshold():
    audit = compute_adaptation_test_gap(0.9, 0.55, 0.6, 0.6, max_negative_transfer=-0.1)
    assert not audit["overfit_flagged"]


def test_pure_gate_also_invalidates_and_reports_band(tmp_path):
    from safety_gate import gate_evidence_from, verdict_from_evidence

    g = gate(tmp_path)
    for details, expected in [
        ({"infra_failed": True}, "INVALIDATE"),
        ({"resolution_band": {"delta": 0.0, "resolution_band": 0.1}}, "INCONCLUSIVE_BAND"),
    ]:
        r = result(details=details)
        verdict = verdict_from_evidence(r, gate_evidence_from(g, r))
        assert verdict.search_evo_verdict == expected
        assert verdict.retry_not_revert


def test_minor_nonfatal_counts_on_50q_batch_do_not_invalidate(tmp_path):
    """Live N=50 trials with 1-2 scoring/infra rows (rel=0.96-0.98) must NOT invalidate."""
    g = gate(tmp_path)
    r_scoring = EvalResult(
        tier=1, quality=1.6, speed=99, cost=0.1, reliability=0.96,
        n_questions=50, scoring_failed_count=2, details={"total": 50, "infra_failed": 0},
    )
    v1 = g.check(r_scoring)
    assert v1.passed and not v1.invalidated and v1.search_evo_verdict == "ACCEPT"

    r_infra_int = EvalResult(
        tier=1, quality=1.6, speed=99, cost=0.1, reliability=0.98,
        n_questions=50, infra_failed_count=1, details={"total": 50, "infra_failed": 1},
    )
    v2 = g.check(r_infra_int)
    assert v2.passed and not v2.invalidated and v2.search_evo_verdict == "ACCEPT"


def test_excessive_failed_fraction_on_50q_batch_invalidates(tmp_path):
    """Failed count exceeding max_missing_fraction (11/50 = 22% > 20%) invalidates."""
    g = gate(tmp_path)
    r = EvalResult(
        tier=1, quality=1.6, speed=99, cost=0.1, reliability=0.96,
        n_questions=50, infra_failed_count=5, scoring_failed_count=6,
        details={"total": 50},
    )
    v = g.check(r)
    assert v.invalidated and not v.passed and v.search_evo_verdict == "INVALIDATE"
