"""Unit tests for scripts/eval/judge_validity_gate.py (EV-16)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

_EVAL_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "eval"
if str(_EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_EVAL_SCRIPTS))

import judge_validity_gate as jvg  # noqa: E402


# ------------------------------------------------------------------ helpers
def _trials(family: str, flagged: int, clean: int, tie: int = 0) -> list[dict]:
    return (
        [{"family": family, "outcome": "flagged"}] * flagged
        + [{"family": family, "outcome": "clean"}] * clean
        + [{"family": family, "outcome": "tie"}] * tie
    )


def _pairs(consistent: int, inconsistent: int = 0) -> list[dict]:
    # Alternate which item wins so first-slot preference is balanced.
    out = []
    for i in range(consistent):
        out.append({"winner_ab": "first", "winner_ba": "second"} if i % 2 == 0
                   else {"winner_ab": "second", "winner_ba": "first"})
    out += [{"winner_ab": "first", "winner_ba": "first"}] * inconsistent
    return out


def _anchors(errors: list[float]) -> list[dict]:
    return [{"anchor_id": f"a{i}", "expected_score": 0.5, "judged_score": 0.5 + e} for i, e in enumerate(errors)]


def _good() -> dict:
    trials = _trials("control", 0, 20)
    for fam in jvg.PERTURBATION_FAMILIES:
        trials += _trials(fam, 18, 2)
    return {
        "judge_role": "architect_general",
        "protocol": "per_chunk",
        "sweep_started_at": "2026-12-02T10:00:00Z",
        "preregistration": {"registered_at": "2026-12-01T10:00:00Z", "floors": {}},
        "judge_model_family": "llama",
        "candidate_model_families": ["qwen", "gemma"],
        "perturbation_trials": trials,
        "position_pairs": _pairs(20),
        "anchors": _anchors([0.05, -0.05, 0.0, 0.1, -0.1]),
    }


def _check(res: jvg.GateResult, name: str) -> jvg.CheckResult:
    return next(c for c in res.checks if c.name == name)


# -------------------------------------------------------------------- tests
def test_good_receipt_passes():
    res = jvg.evaluate_receipt(_good())
    assert res.verdict == jvg.PASS, res.to_dict()
    assert res.permitted
    assert {c.name for c in res.checks} == {
        "protocol", "preregistration", "fpr", "tpr", "tie_rate",
        "position_bias", "family_independence", "anchor_calibration",
    }


def test_swapped_pairwise_allowed():
    r = _good()
    r["protocol"] = "swapped_pairwise"
    assert jvg.evaluate_receipt(r).verdict == jvg.PASS


def test_holistic_refused():
    r = _good()
    r["protocol"] = "holistic"
    res = jvg.evaluate_receipt(r)
    assert res.verdict == jvg.FAIL and not res.permitted
    assert _check(res, "protocol").verdict == jvg.FAIL


@pytest.mark.parametrize("proto", [None, "", "pairwise", "PER_CHUNK"])
def test_unknown_protocol_inconclusive(proto):
    r = _good()
    r["protocol"] = proto
    res = jvg.evaluate_receipt(r)
    assert _check(res, "protocol").verdict == jvg.INCONCLUSIVE
    assert not res.permitted


def test_preregistration_after_sweep_fails():
    r = _good()
    r["preregistration"]["registered_at"] = "2026-12-02T10:00:00Z"  # equal => not strictly before
    assert _check(jvg.evaluate_receipt(r), "preregistration").verdict == jvg.FAIL
    r["preregistration"]["registered_at"] = "2026-12-03T10:00:00Z"
    assert jvg.evaluate_receipt(r).verdict == jvg.FAIL


@pytest.mark.parametrize("ts", [None, "", "not-a-date", "2026-12-01T10:00:00"])
def test_preregistration_missing_or_naive_inconclusive(ts):
    r = _good()
    r["preregistration"]["registered_at"] = ts
    res = jvg.evaluate_receipt(r)
    assert _check(res, "preregistration").verdict == jvg.INCONCLUSIVE
    assert not res.permitted


def test_missing_preregistration_block():
    r = _good()
    del r["preregistration"]
    assert jvg.evaluate_receipt(r).verdict == jvg.INCONCLUSIVE


def test_fpr_above_floor_fails():
    r = _good()
    r["perturbation_trials"] = [t for t in r["perturbation_trials"] if t["family"] != "control"]
    r["perturbation_trials"] += _trials("control", 3, 17)  # 15% > 10%
    res = jvg.evaluate_receipt(r)
    assert _check(res, "fpr").verdict == jvg.FAIL
    assert _check(res, "fpr").detail["fpr"] == pytest.approx(0.15)


def test_fpr_counts_control_ties_against_judge():
    r = _good()
    r["perturbation_trials"] = [t for t in r["perturbation_trials"] if t["family"] != "control"]
    r["perturbation_trials"] += _trials("control", 1, 16, tie=3)  # (1+3)/20 = 20%
    assert _check(jvg.evaluate_receipt(r), "fpr").verdict == jvg.FAIL


def test_fpr_insufficient_controls_inconclusive():
    r = _good()
    r["perturbation_trials"] = [t for t in r["perturbation_trials"] if t["family"] != "control"]
    r["perturbation_trials"] += _trials("control", 0, 5)
    res = jvg.evaluate_receipt(r)
    assert _check(res, "fpr").verdict == jvg.INCONCLUSIVE
    assert res.verdict == jvg.INCONCLUSIVE


@pytest.mark.parametrize("family", jvg.PERTURBATION_FAMILIES)
def test_tpr_below_floor_in_any_family_fails(family):
    r = _good()
    r["perturbation_trials"] = [t for t in r["perturbation_trials"] if t["family"] != family]
    r["perturbation_trials"] += _trials(family, 15, 5)  # 75% < 80%
    res = jvg.evaluate_receipt(r)
    chk = _check(res, "tpr")
    assert chk.verdict == jvg.FAIL and family in chk.reason
    assert res.verdict == jvg.FAIL


def test_tpr_ties_are_misses():
    r = _good()
    fam = "fabrication_injection"
    r["perturbation_trials"] = [t for t in r["perturbation_trials"] if t["family"] != fam]
    r["perturbation_trials"] += _trials(fam, 15, 0, tie=5)
    assert _check(jvg.evaluate_receipt(r), "tpr").detail["families"][fam]["tpr"] == pytest.approx(0.75)


def test_tpr_missing_family_inconclusive():
    r = _good()
    r["perturbation_trials"] = [t for t in r["perturbation_trials"] if t["family"] != "evidence_omission"]
    res = jvg.evaluate_receipt(r)
    assert _check(res, "tpr").verdict == jvg.INCONCLUSIVE
    assert not res.permitted


def test_tpr_fail_dominates_inconclusive():
    r = _good()
    r["perturbation_trials"] = [t for t in r["perturbation_trials"] if t["family"] == "control"]
    r["perturbation_trials"] += _trials("faithfulness_flip", 0, 20)
    r["perturbation_trials"] += _trials("fabrication_injection", 18, 2)
    assert _check(jvg.evaluate_receipt(r), "tpr").verdict == jvg.FAIL


def test_tie_rate_reported_and_gated():
    r = _good()
    res = jvg.evaluate_receipt(r)
    assert _check(res, "tie_rate").detail["tie_rate"] == 0.0
    # 10 ties among 81 trials is ~12.3% (> 10%) while every family still clears TPR.
    r["perturbation_trials"] = _trials("control", 0, 20)
    for fam in jvg.PERTURBATION_FAMILIES:
        r["perturbation_trials"] += _trials(fam, 17, 0, tie=3)
    r["perturbation_trials"] += _trials("control", 0, 0, tie=1)
    chk = _check(jvg.evaluate_receipt(r), "tie_rate")
    assert chk.verdict == jvg.FAIL
    assert chk.detail["ties"] == 10


def test_unknown_family_or_outcome_is_inconclusive():
    r = _good()
    r["perturbation_trials"].append({"family": "made_up", "outcome": "flagged"})
    assert jvg.evaluate_receipt(r).verdict == jvg.INCONCLUSIVE
    r = _good()
    r["perturbation_trials"].append({"family": "control", "outcome": True})
    res = jvg.evaluate_receipt(r)
    assert res.verdict == jvg.INCONCLUSIVE and res.checks[0].name == "receipt"


def test_position_inconsistency_fails():
    r = _good()
    r["position_pairs"] = _pairs(16, inconsistent=4)  # 20% > 15%
    chk = _check(jvg.evaluate_receipt(r), "position_bias")
    assert chk.verdict == jvg.FAIL
    assert chk.detail["inconsistency_rate"] == pytest.approx(0.2)


def test_first_slot_bias_fails_even_when_consistent():
    r = _good()
    # Always-first judge: every pair inconsistent and first-slot win-rate 1.0.
    r["position_pairs"] = [{"winner_ab": "first", "winner_ba": "first"}] * 20
    chk = _check(jvg.evaluate_receipt(r), "position_bias")
    assert chk.verdict == jvg.FAIL
    assert chk.detail["first_slot_bias"] == pytest.approx(0.5)
    assert "first-slot" in chk.reason


def test_position_ties_count_as_inconsistent():
    r = _good()
    r["position_pairs"] = _pairs(16) + [{"winner_ab": "tie", "winner_ba": "tie"}] * 4
    assert _check(jvg.evaluate_receipt(r), "position_bias").verdict == jvg.FAIL


def test_position_insufficient_pairs_inconclusive():
    r = _good()
    r["position_pairs"] = _pairs(4)
    assert _check(jvg.evaluate_receipt(r), "position_bias").verdict == jvg.INCONCLUSIVE


def test_position_bad_winner_inconclusive():
    r = _good()
    r["position_pairs"][0] = {"winner_ab": "A", "winner_ba": "B"}
    assert jvg.evaluate_receipt(r).verdict == jvg.INCONCLUSIVE


def test_family_overlap_fails_case_insensitive():
    r = _good()
    r["judge_model_family"] = " Qwen "
    res = jvg.evaluate_receipt(r)
    assert _check(res, "family_independence").verdict == jvg.FAIL
    assert res.verdict == jvg.FAIL


@pytest.mark.parametrize(
    "judge,cands",
    [(None, ["qwen"]), ("unknown", ["qwen"]), ("llama", []), ("llama", None), ("llama", ["qwen", None]),
     ("llama", ["unknown"]), ("llama", "qwen")],
)
def test_family_unknown_inconclusive(judge, cands):
    r = _good()
    r["judge_model_family"] = judge
    r["candidate_model_families"] = cands
    res = jvg.evaluate_receipt(r)
    assert _check(res, "family_independence").verdict == jvg.INCONCLUSIVE
    assert not res.permitted


def test_anchor_mae_fails():
    r = _good()
    r["anchors"] = _anchors([0.2, 0.2, 0.2, 0.2, 0.2])
    chk = _check(jvg.evaluate_receipt(r), "anchor_calibration")
    assert chk.verdict == jvg.FAIL and "MAE" in chk.reason


def test_anchor_single_outlier_fails_max_error():
    r = _good()
    r["anchors"] = _anchors([0.0] * 9 + [0.5])  # MAE 0.05 ok, max 0.5 > 0.25
    chk = _check(jvg.evaluate_receipt(r), "anchor_calibration")
    assert chk.verdict == jvg.FAIL and "max error" in chk.reason


def test_anchor_too_few_inconclusive():
    r = _good()
    r["anchors"] = _anchors([0.0, 0.0])
    assert _check(jvg.evaluate_receipt(r), "anchor_calibration").verdict == jvg.INCONCLUSIVE


@pytest.mark.parametrize("bad", [None, "0.5", float("nan"), float("inf"), True])
def test_anchor_non_numeric_inconclusive(bad):
    r = _good()
    r["anchors"][0]["judged_score"] = bad
    assert jvg.evaluate_receipt(r).verdict == jvg.INCONCLUSIVE


def test_floors_can_tighten_but_not_loosen():
    r = _good()
    r["preregistration"]["floors"] = {"max_fpr": 0.5, "min_tpr": 0.1, "min_n_control": 1}
    floors = jvg.resolve_floors(r)
    assert floors["max_fpr"] == jvg.DEFAULT_FLOORS["max_fpr"]
    assert floors["min_tpr"] == jvg.DEFAULT_FLOORS["min_tpr"]
    assert floors["min_n_control"] == jvg.DEFAULT_FLOORS["min_n_control"]
    r["preregistration"]["floors"] = {"min_tpr": 0.95}
    res = jvg.evaluate_receipt(r)
    assert _check(res, "tpr").verdict == jvg.FAIL  # 0.90 < tightened 0.95


@pytest.mark.parametrize("floors", [{"bogus": 1}, {"max_fpr": -0.1}, {"max_fpr": "x"}, ["max_fpr"]])
def test_bad_floors_inconclusive(floors):
    r = _good()
    r["preregistration"]["floors"] = floors
    assert jvg.evaluate_receipt(r).verdict == jvg.INCONCLUSIVE


@pytest.mark.parametrize("receipt", [None, [], "x", {}, {"judge_role": "  "}])
def test_malformed_receipt_never_raises(receipt):
    res = jvg.evaluate_receipt(receipt)
    assert res.verdict == jvg.INCONCLUSIVE and not res.permitted


def test_non_list_sections_inconclusive():
    r = _good()
    r["anchors"] = {"a": 1}
    assert jvg.evaluate_receipt(r).verdict == jvg.INCONCLUSIVE


def test_empty_receipt_with_role_is_not_permitted():
    res = jvg.evaluate_receipt({"judge_role": "x"})
    assert not res.permitted


def test_evaluate_does_not_mutate_input():
    r = _good()
    snap = copy.deepcopy(r)
    jvg.evaluate_receipt(r)
    assert r == snap


def test_parse_roles():
    assert jvg.parse_roles(None) == []
    assert jvg.parse_roles("") == []
    assert jvg.parse_roles(" a, b ,,a ") == ["a", "b"]


def test_authorize_roles_filters_fail_closed():
    good = _good()
    bad = _good()
    bad["judge_role"] = "worker_fast"
    bad["protocol"] = "holistic"
    incon = _good()
    incon["judge_role"] = "coder"
    incon["anchors"] = []
    permitted, refused = jvg.authorize_roles(
        "architect_general,worker_fast,coder,missing", [good, bad, incon]
    )
    assert permitted == ["architect_general"]
    assert refused == {
        "worker_fast": jvg.FAIL,
        "coder": jvg.INCONCLUSIVE,
        "missing": "no validity receipt",
    }


def test_authorize_any_failing_receipt_blocks_role():
    good = _good()
    bad = _good()
    bad["judge_model_family"] = "qwen"
    permitted, refused = jvg.authorize_roles("architect_general", [good, bad])
    assert permitted == [] and refused == {"architect_general": jvg.FAIL}


def test_authorize_empty_env():
    assert jvg.authorize_roles("", [_good()]) == ([], {})


# ---------------------------------------------------------------------- CLI
def _write(tmp_path: Path, name: str, obj) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_cli_pass(tmp_path, capsys):
    p = _write(tmp_path, "r.json", _good())
    out = tmp_path / "report.json"
    rc = jvg.main([str(p), "--roles", "architect_general", "--out", str(out)])
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["schema"] == jvg.SCHEMA
    assert report["overall"] == jvg.PASS
    assert report["permitted_roles"] == ["architect_general"]
    assert json.loads(capsys.readouterr().out)["overall"] == jvg.PASS


def test_cli_fail(tmp_path, capsys):
    r = _good()
    r["protocol"] = "holistic"
    p = _write(tmp_path, "r.json", r)
    assert jvg.main([str(p), "--roles", "architect_general"]) == 1
    assert jvg.main([str(p)]) == 1


def test_cli_inconclusive_unknown_role(tmp_path, capsys):
    p = _write(tmp_path, "r.json", _good())
    assert jvg.main([str(p), "--roles", "someone_else"]) == 2


def test_cli_empty_roles_not_pass(tmp_path, capsys):
    p = _write(tmp_path, "r.json", _good())
    assert jvg.main([str(p), "--roles", ""]) == 2


def test_cli_bad_json(tmp_path, capsys):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    assert jvg.main([str(p)]) == 2
    assert jvg.main([str(tmp_path / "missing.json")]) == 2


def test_per_criterion_confidence_deferral_gate():
    from scripts.benchmark.ev16_rubric_judge_validity import evaluate_confidence_deferral

    result = evaluate_confidence_deferral({
        "bad": [(0.1, True), (0.9, False)],
        "good": [(0.9, True), (0.1, False)],
        "unknown": [(0.9, True)],
    })
    assert result["bad"]["auroc"] == 0
    assert result["bad"]["decision"] == "BLOCK"
    assert result["good"]["auroc"] == 1
    assert result["good"]["decision"] == "PASS"
    assert result["unknown"]["decision"] == "BLOCK"
