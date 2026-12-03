"""Unit tests for AKX-ARBOR-RECEIPT-AND-ATTRIBUTION-1 (pure offline, zero kernel runs)."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

from src.autopilot_core import arbor_receipt as ar

MIRROR = Path("/mnt/raid0/llm/tmp/wt-s3-res-20261202/scripts/kernel_rnd/autokernel/arbor_receipt_schema.py")
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _receipt(**over):
    base = {
        "schema": ar.SCHEMA_ID,
        "receipt_id": "r-1",
        "candidate_id": "cand-A",
        "outcome": "WIN",
        "failure_attribution": None,
        "measured_against_stack": {"repo": "llama.cpp", "commit": COMMIT, "merged": True},
        "falsification_experiment": {
            "hypothesis": "tile 8x8 beats 4x4 on decode",
            "probe": "swap tile back to 4x4 at same pin",
            "expected_if_false": "no tok/s delta beyond noise",
        },
        "evidence_scope": "microbench",
        "promotion_status": "provisional",
        "disclosure": {
            "prefill_vs_decode": "decode",
            "kv_precision": "q8_0",
            "acceptance_source": "mtp",
            "concurrency": 1,
            "cadence_per_request_regression_rate": 0.02,
        },
        "metrics": {"speedup": 1.07},
        "source_refs": [],
    }
    base.update(over)
    return base


def _not_measured(**over):
    kw = dict(
        outcome="NOT_MEASURED",
        failure_attribution="env",
        metrics={},
        falsification_experiment=None,
        promotion_status="none",
    )
    kw.update(over)
    return _receipt(**kw)


def _errs(raw, needle):
    return [e for e in ar.validate_receipt(raw) if needle in e]


def test_valid_baseline_parses():
    assert ar.validate_receipt(_receipt()) == []
    r = ar.parse_receipt(_receipt())
    assert r.outcome == "WIN" and r.promotion_status == "provisional"
    assert r.measured_against_stack.commit == COMMIT
    assert r.disclosure.acceptance_source == "mtp"


def test_non_mapping_rejected():
    assert ar.validate_receipt([]) == ["receipt: must be a mapping"]  # type: ignore[arg-type]


def test_wrong_schema_rejected():
    assert _errs(_receipt(schema="akx.v1"), "schema")


# ---------------------------------------------------------------- (1) NOT_MEASURED


@pytest.mark.parametrize("attr", ["env", "harness", "unknown"])
def test_not_measured_valid_with_non_candidate_attribution(attr):
    assert ar.validate_receipt(_not_measured(failure_attribution=attr)) == []


def test_not_measured_rejects_candidate_attribution():
    assert _errs(_not_measured(failure_attribution="candidate"), "NOT_MEASURED requires")


def test_not_measured_rejects_null_attribution():
    assert _errs(_not_measured(failure_attribution=None), "NOT_MEASURED requires")


def test_not_measured_rejects_performance_metrics():
    assert _errs(_not_measured(metrics={"speedup": 1.3}), "must not report candidate performance")


def test_not_measured_rejects_promotion():
    assert _errs(_not_measured(promotion_status="provisional"), "must be 'none'")


def test_not_measured_does_not_need_falsification():
    assert ar.validate_receipt(_not_measured()) == []


@pytest.mark.parametrize("outcome,attr,promo", [("WIN", None, "provisional"), ("LOSS", "candidate", "none"), ("NEUTRAL", None, "none")])
def test_measured_outcomes_require_falsification(outcome, attr, promo):
    raw = _receipt(outcome=outcome, failure_attribution=attr, promotion_status=promo, falsification_experiment=None)
    assert _errs(raw, "falsification_experiment: required")


@pytest.mark.parametrize("key", ["hypothesis", "probe", "expected_if_false"])
def test_falsification_subfields_required(key):
    raw = _receipt()
    raw["falsification_experiment"][key] = "  "
    assert _errs(raw, f"falsification_experiment.{key}")


def test_invalid_outcome_rejected():
    assert _errs(_receipt(outcome="FAILED"), "outcome:")


def test_bandit_not_measured_is_neutral():
    arm = ar.BanditArm(wins=3, losses=1, neutrals=2)
    nm = ar.parse_receipt(_not_measured())
    after = ar.bandit_update(arm, nm)
    assert after.score == arm.score
    assert after.n_measured == arm.n_measured
    assert after.not_measured == arm.not_measured + 1


def test_bandit_measured_outcomes_move_score():
    arm = ar.BanditArm()
    win = ar.parse_receipt(_receipt())
    loss = ar.parse_receipt(_receipt(outcome="LOSS", failure_attribution="candidate", promotion_status="none"))
    neutral = ar.parse_receipt(_receipt(outcome="NEUTRAL", promotion_status="none"))
    assert ar.bandit_update(arm, win).score > arm.score
    assert ar.bandit_update(arm, loss).score < arm.score
    assert ar.bandit_update(arm, neutral).score == pytest.approx(arm.score)
    assert ar.bandit_update(arm, neutral).neutrals == 1


def test_many_infra_failures_never_penalize():
    arm = ar.BanditArm(wins=1)
    nm = ar.parse_receipt(_not_measured(failure_attribution="harness"))
    for _ in range(50):
        arm = ar.bandit_update(arm, nm)
    assert arm.score == ar.BanditArm(wins=1).score and arm.not_measured == 50


# ---------------------------------------------------------------- promotion rule


def test_microbench_win_cannot_claim_confirmed():
    assert _errs(_receipt(promotion_status="confirmed"), "provisional until an E2E")


def test_win_cannot_be_unpromoted_none():
    assert _errs(_receipt(promotion_status="none"), "WIN must be")


def test_e2e_scope_win_may_be_confirmed():
    assert ar.validate_receipt(_receipt(evidence_scope="e2e", promotion_status="confirmed")) == []


def test_microbench_confirmed_with_matching_e2e_confirmation():
    raw = _receipt(
        promotion_status="confirmed",
        e2e_confirmation={"receipt_id": "e2e-1", "outcome": "WIN", "stack_commit": COMMIT},
    )
    assert ar.validate_receipt(raw) == []


def test_e2e_confirmation_must_match_stack_pin():
    raw = _receipt(
        promotion_status="confirmed",
        e2e_confirmation={"receipt_id": "e2e-1", "outcome": "WIN", "stack_commit": "deadbeef"},
    )
    errs = ar.validate_receipt(raw)
    assert any("stack_commit" in e for e in errs)
    assert any("provisional until an E2E" in e for e in errs)


def test_e2e_confirmation_non_win_does_not_confirm():
    raw = _receipt(
        promotion_status="confirmed",
        e2e_confirmation={"receipt_id": "e2e-1", "outcome": "NEUTRAL", "stack_commit": COMMIT},
    )
    assert _errs(raw, "provisional until an E2E")


def test_invalid_scope_and_promotion_rejected():
    assert _errs(_receipt(evidence_scope="vibes"), "evidence_scope")
    assert _errs(_receipt(promotion_status="maybe"), "promotion_status")


def test_confirm_with_e2e_promotes_and_is_promotable():
    micro = ar.parse_receipt(_receipt())
    assert not ar.is_promotable(micro)
    e2e = ar.parse_receipt(_receipt(receipt_id="e2e-1", evidence_scope="e2e", promotion_status="confirmed"))
    confirmed = ar.confirm_with_e2e(micro, e2e)
    assert confirmed.promotion_status == "confirmed"
    assert confirmed.e2e_confirmation.receipt_id == "e2e-1"
    assert ar.is_promotable(confirmed)
    # The round-tripped dict form of the confirmed receipt also validates.
    raw = _receipt(
        promotion_status="confirmed",
        e2e_confirmation={"receipt_id": "e2e-1", "outcome": "WIN", "stack_commit": COMMIT},
    )
    assert ar.parse_receipt(raw).promotion_status == "confirmed"


@pytest.mark.parametrize(
    "e2e_over",
    [
        {"measured_against_stack": {"repo": "llama.cpp", "commit": "abcdef1", "merged": True}},
        {"candidate_id": "cand-B"},
        {"evidence_scope": "microbench", "promotion_status": "provisional"},
        {"measured_against_stack": {"repo": "llama.cpp", "commit": COMMIT, "merged": False}},
    ],
)
def test_confirm_with_e2e_rejects_mismatches(e2e_over):
    micro = ar.parse_receipt(_receipt())
    kw = {"receipt_id": "e2e-1", "evidence_scope": "e2e", "promotion_status": "confirmed"}
    kw.update(e2e_over)
    e2e = ar.parse_receipt(_receipt(**kw))
    with pytest.raises(ar.ReceiptValidationError):
        ar.confirm_with_e2e(micro, e2e)


def test_confirm_with_e2e_rejects_e2e_loss():
    micro = ar.parse_receipt(_receipt())
    e2e = ar.parse_receipt(
        _receipt(receipt_id="e2e-1", evidence_scope="e2e", outcome="LOSS", failure_attribution="candidate", promotion_status="none")
    )
    with pytest.raises(ar.ReceiptValidationError):
        ar.confirm_with_e2e(micro, e2e)


# ---------------------------------------------------------------- (2) attribution / stack pin / ledger


def test_failure_attribution_key_is_mandatory():
    raw = _receipt()
    del raw["failure_attribution"]
    assert _errs(raw, "failure_attribution: required")


def test_failure_attribution_bad_value():
    assert _errs(_not_measured(failure_attribution="gremlins"), "not in")


@pytest.mark.parametrize("attr", ["env", "harness", "unknown", None])
def test_loss_requires_candidate_attribution(attr):
    raw = _receipt(outcome="LOSS", failure_attribution=attr, promotion_status="none")
    assert _errs(raw, "LOSS requires 'candidate'")


def test_win_with_attribution_rejected():
    assert _errs(_receipt(failure_attribution="env"), "must be null for WIN")


def test_stack_pin_missing_rejected():
    raw = _receipt()
    del raw["measured_against_stack"]
    assert _errs(raw, "stack pin")


@pytest.mark.parametrize("key", ["repo", "commit", "merged"])
def test_stack_pin_subfields_required(key):
    raw = _receipt()
    del raw["measured_against_stack"][key]
    assert _errs(raw, f"measured_against_stack.{key}")


@pytest.mark.parametrize(
    "stack,needle",
    [
        ({"repo": "", "commit": COMMIT, "merged": True}, "repo"),
        ({"repo": "x", "commit": "HEAD", "merged": True}, "commit"),
        ({"repo": "x", "commit": "ABCDEF12", "merged": True}, "commit"),
        ({"repo": "x", "commit": COMMIT, "merged": "yes"}, "merged"),
    ],
)
def test_stack_pin_value_checks(stack, needle):
    assert _errs(_receipt(measured_against_stack=stack), f"measured_against_stack.{needle}")


def test_merged_only_evidence_filter():
    merged_win = ar.parse_receipt(_receipt(receipt_id="a"))
    unmerged = ar.parse_receipt(
        _receipt(receipt_id="b", measured_against_stack={"repo": "llama.cpp", "commit": COMMIT, "merged": False})
    )
    nm = ar.parse_receipt(_not_measured(receipt_id="c"))
    quarantined = ar.parse_receipt(_receipt(receipt_id="d", source_refs=["intake-3369"]))
    merged_loss = ar.parse_receipt(
        _receipt(receipt_id="e", outcome="LOSS", failure_attribution="candidate", promotion_status="none")
    )
    kept = ar.merged_only_evidence([merged_win, unmerged, nm, quarantined, merged_loss])
    assert [r.receipt_id for r in kept] == ["a", "e"]


def test_quarantined_source_never_promotable():
    raw = _receipt(evidence_scope="e2e", promotion_status="confirmed", source_refs=["intake-3369"])
    r = ar.parse_receipt(raw)
    assert r.is_quarantined and not ar.is_promotable(r)


def test_unmerged_confirmed_not_promotable():
    raw = _receipt(
        evidence_scope="e2e",
        promotion_status="confirmed",
        measured_against_stack={"repo": "llama.cpp", "commit": COMMIT, "merged": False},
    )
    assert not ar.is_promotable(ar.parse_receipt(raw))


def test_source_refs_type_checked():
    assert _errs(_receipt(source_refs="intake-1"), "source_refs")


# ---------------------------------------------------------------- (3) disclosure


@pytest.mark.parametrize("key", list(ar.DISCLOSURE_FIELDS))
def test_each_disclosure_field_mandatory(key):
    raw = _receipt()
    del raw["disclosure"][key]
    assert _errs(raw, f"disclosure.{key}: mandatory")


@pytest.mark.parametrize("key", list(ar.DISCLOSURE_FIELDS))
def test_disclosure_field_null_rejected(key):
    raw = _receipt()
    raw["disclosure"][key] = None
    assert _errs(raw, f"disclosure.{key}: mandatory")


def test_disclosure_mandatory_even_for_not_measured():
    raw = _not_measured()
    del raw["disclosure"]
    assert _errs(raw, "disclosure: required")


@pytest.mark.parametrize(
    "key,value",
    [
        ("prefill_vs_decode", "both"),
        ("kv_precision", "q3_k"),
        ("acceptance_source", "eagle"),
        ("concurrency", 0),
        ("concurrency", 1.5),
        ("concurrency", True),
        ("cadence_per_request_regression_rate", 1.5),
        ("cadence_per_request_regression_rate", -0.1),
        ("cadence_per_request_regression_rate", "0.1"),
    ],
)
def test_disclosure_value_checks(key, value):
    raw = _receipt()
    raw["disclosure"][key] = value
    assert _errs(raw, f"disclosure.{key}")


@pytest.mark.parametrize("src", ["mtp", "ngram", "draft_model", "none"])
def test_acceptance_sources_accepted(src):
    raw = _receipt()
    raw["disclosure"]["acceptance_source"] = src
    assert ar.validate_receipt(raw) == []


def test_metrics_must_be_numeric():
    assert _errs(_receipt(metrics={"speedup": "fast"}), "metrics")


def test_parse_raises_with_all_errors():
    raw = _receipt(outcome="LOSS", failure_attribution="env", promotion_status="none")
    del raw["disclosure"]["kv_precision"]
    with pytest.raises(ar.ReceiptValidationError) as exc:
        ar.parse_receipt(raw)
    assert len(exc.value.errors) == 2


def test_validator_does_not_mutate_input():
    raw = _receipt()
    snap = copy.deepcopy(raw)
    ar.validate_receipt(raw)
    ar.parse_receipt(raw)
    assert raw == snap


# ---------------------------------------------------------------- research-side mirror


@pytest.fixture(scope="module")
def mirror():
    if not MIRROR.is_file():
        pytest.skip("research worktree mirror not present")
    spec = importlib.util.spec_from_file_location("_akx_mirror_under_test", MIRROR)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_akx_mirror_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_mirror_reexports_canonical(mirror):
    assert mirror.SCHEMA_ID == ar.SCHEMA_ID
    assert mirror.validate_receipt(_receipt()) == []
    assert mirror.validate_receipt is ar.validate_receipt


@pytest.mark.parametrize(
    "status,outcome,attr",
    [
        ("infra_error", "NOT_MEASURED", "env"),
        ("harness_error", "NOT_MEASURED", "harness"),
        ("timeout", "NOT_MEASURED", "unknown"),
        ("weird", "NOT_MEASURED", "unknown"),
        ("regressed", "LOSS", "candidate"),
        ("improved", "WIN", None),
    ],
)
def test_mirror_legacy_adapter_mapping(mirror, status, outcome, attr):
    row = {k: v for k, v in _receipt().items() if k not in {"outcome", "failure_attribution", "promotion_status"}}
    row["status"] = status
    out = mirror.from_legacy_row(row)
    assert out["outcome"] == outcome and out["failure_attribution"] == attr
    if outcome == "NOT_MEASURED":
        assert out["metrics"] == {}
    if outcome == "WIN":
        assert out["promotion_status"] == "provisional"
    assert mirror.validate_receipt(out) == []


def test_mirror_legacy_adapter_does_not_invent_disclosure(mirror):
    out = mirror.from_legacy_row({"status": "infra_error", "receipt_id": "x", "candidate_id": "c"})
    errs = mirror.validate_receipt(out)
    assert any("disclosure" in e for e in errs)
    assert any("measured_against_stack" in e for e in errs)
