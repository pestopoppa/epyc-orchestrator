"""TD-18: calibration receipt upgrade (pure, zero inference)."""

import math

import pytest

from src.typed_decisions import calibration_receipt as cr


def _calibrated(n=400, seed=1):
    import random

    rng = random.Random(seed)
    conf = [rng.choice([0.1, 0.3, 0.5, 0.7, 0.9]) for _ in range(n)]
    y = [1.0 if rng.random() < c else 0.0 for c in conf]
    return conf, y


def test_noise_floor_is_positive_and_reproducible():
    conf, _ = _calibrated()
    a = cr.ece_noise_floor(conf, n_resamples=100, seed=3)
    b = cr.ece_noise_floor(conf, n_resamples=100, seed=3)
    assert a == b and 0 < a["mean"] < a["p95"] < 0.2


def test_selective_ties_are_taken_whole_not_in_input_order():
    # one tie group, 50% errors: coverage at 10% budget must be 0, not 0.5
    out = cr.selective_prediction([0.9, 0.9, 0.9, 0.9], [1, 0, 1, 0], error_budget=0.1)
    assert out["coverage_at_budget"] == 0.0
    assert out["n_tie_groups"] == 1
    sep = cr.selective_prediction([0.9, 0.8, 0.7, 0.6], [1, 1, 0, 0], error_budget=0.0)
    assert sep["coverage_at_budget"] == 0.5
    assert sep["aurc"] < out["aurc"]


def test_endpoints_and_empty():
    e = cr.endpoint_rates([0.0, 1.0, 1.0, 0.5])
    assert (e["exact_0"], e["exact_1"], e["exact_1_rate"]) == (1, 2, 0.5)
    assert cr.selective_prediction([], [])["aurc"] is None
    assert cr.nll([], []) is None


def test_floor_changes_nll_for_exact_endpoint_wrong_prediction():
    lo = cr.nll([1.0], [0.0], floor=1e-12)
    hi = cr.nll([1.0], [0.0], floor=1e-3)
    assert lo > hi > 0


def test_temperature_recovers_overconfidence_and_flags_bound():
    conf = [0.99] * 50 + [0.01] * 50
    y = [1.0] * 25 + [0.0] * 25 + [0.0] * 25 + [1.0] * 25  # no signal at all
    fit = cr.fit_temperature(conf, y, floor=1e-6, clamp=1e-3)
    assert fit["T"] > 5
    only = cr.fit_temperature([0.9] * 20, [1.0] * 20)  # sharpening is unbounded
    assert only["on_bound"] is True


def test_clustered_bootstrap_resamples_clusters():
    conf, y = _calibrated(200)
    clusters = [i // 20 for i in range(200)]
    out = cr.clustered_bootstrap_ece(conf, y, clusters, n_boot=100, seed=2)
    # ECE is upward-biased under resampling, so the point need not sit inside the percentile CI.
    assert out["n_clusters"] == 10 and out["ci95"][0] <= out["ci95"][1]


def test_paired_diff_zero_for_identical_arms():
    conf, y = _calibrated(100)
    out = cr.paired_clustered_bootstrap_diff(conf, conf, y, list(range(100)), n_boot=50)
    assert out["diff"] == 0 and out["ci_excludes_zero"] is False
    with pytest.raises(ValueError):
        cr.paired_clustered_bootstrap_diff(conf, conf[:-1], y, list(range(100)))


def test_oof_folds_are_group_disjoint_and_report_pin():
    conf, y = _calibrated(120)
    groups = [i // 6 for i in range(120)]
    out = cr.temperature_oof(conf, y, groups, k=4, seed=1)
    assert out["k"] == 4 and out["oof"]["nll_calibrated"] is not None
    rows = [
        {"kind": "choice", "confidence": c, "correct": bool(o), "cluster": g}
        for c, o, g in zip(conf, y, groups)
    ]
    rows.append({"kind": "score", "confidence": 0.5, "correct": None})
    rec = cr.build_receipt_upgrade(rows, model_pin={"gguf_sha256": "abc"}, n_boot=20)
    assert list(rec["per_kind"]) == ["choice"] and rec["model_pin"] == {"gguf_sha256": "abc"}
    assert cr.build_receipt_upgrade(rows, model_pin=None, n_boot=5)["model_pin_missing"] is True
    assert math.isfinite(rec["per_kind"]["choice"]["selective"]["aurc"])


# ── 2026-09-25 receipt amendment ──────────────────────────────────────────

import copy
import hashlib


def _rows(n=40):
    conf, y = _calibrated(n, seed=7)
    return [
        {
            "kind": "choice",
            "confidence": c,
            "correct": bool(o),
            "cluster": i // 4,
            "question_id": f"q{i}",
            "value": "a" if o else "b",
        }
        for i, (c, o) in enumerate(zip(conf, y))
    ]


_PROV = {
    "requested_alias": "frontdoor",
    "resolved_model_build": {"model": "m-1", "binary": "b123"},
    "revisions": {"model_revision": "r1", "head_revision": "h1", "base_revision": "b1"},
    "question_policy_version": {"question_version": "q2", "policy_version": "p3"},
    "state": {"s": 1},
    "candidate": {"c": 2},
    "effective_config": {"temperature": 0.0, "nested": {"k": 1}},
    "region": "eu-1",
    "concurrency": 4,
    "rate_headers": {"x-ratelimit-remaining": "99"},
    "price_snapshot": {"usd_per_mtok": 1.5},
}


def _build(rows=None, **kw):
    return cr.build_receipt_upgrade(
        rows or _rows(),
        model_pin={"gguf_sha256": "abc"},
        n_boot=20,
        provenance=_PROV,
        adapter={"cfg": "x"},
        per_row_audit=[
            {
                "row_id": "q0",
                "raw_timing_ms": 12.5,
                "typed_failure_cause": "parse",
                "fallback_attribution": "retry",
            }
        ],
        **kw,
    )


def test_base_receipt_unchanged_without_amendment_args():
    rec = cr.build_receipt_upgrade(_rows(), model_pin=None, n_boot=5)
    assert "report_digest" not in rec and "per_row_audit" not in rec


def test_amendment_fields_and_digest_stable():
    rec = _build()
    assert rec["requested_alias"] == "frontdoor"
    assert rec["revisions"] == _PROV["revisions"]
    assert rec["question_policy_version"] == {"question_version": "q2", "policy_version": "p3"}
    assert rec["fingerprints"]["state_fingerprint"] == cr.canonical_sha256({"s": 1})
    assert rec["fingerprints"]["candidate_fingerprint"] == cr.canonical_sha256({"c": 2})
    assert rec["adapter_hash"] == cr.canonical_sha256({"cfg": "x"})
    for k in (
        "resolved_model_build",
        "effective_config",
        "region",
        "concurrency",
        "rate_headers",
        "price_snapshot",
    ):
        assert rec[k] == _PROV[k]
    audit = {a["row_id"]: a for a in rec["per_row_audit"]}
    assert set(audit["q0"]) == set(cr.AUDIT_KEYS) and audit["q0"]["fallback_attribution"] == "retry"
    assert audit["q1"]["prediction"] in ("a", "b") and len(audit) == 40
    assert rec["raw_timing_samples"] == [12.5] and rec["typed_failure_counts"] == {"parse": 1}
    assert rec["report_digest"] == cr.compute_report_digest(rec) == _build()["report_digest"]
    assert cr.verify_report_digest(rec)


def test_adapter_hash_from_file_and_callable(tmp_path):
    f = tmp_path / "ad.py"
    f.write_text("x = 1\n")
    assert cr.compute_adapter_hash(f) == hashlib.sha256(b"x = 1\n").hexdigest()
    assert len(cr.compute_adapter_hash(_rows)) == 64 and cr.compute_adapter_hash(None) is None
    rec = cr.build_receipt_upgrade(_rows(), model_pin=None, n_boot=5, adapter=str(f))
    assert rec["adapter_hash"] == hashlib.sha256(b"x = 1\n").hexdigest()


def test_reconstruct_passes_on_intact_receipt_and_after_json_roundtrip():
    import json

    rows = _rows()
    rec = _build(rows)
    out = cr.reconstruct_deterministic_branch(rec, rows)
    assert (
        out["ok"] and out["diffs"] == [] and out["reconstructed_digest"] == out["expected_digest"]
    )
    assert cr.reconstruct_deterministic_branch(json.loads(json.dumps(rec)), rows)["ok"]
    bad = cr.reconstruct_deterministic_branch(rec, rows[:-1])
    assert not bad["ok"] and bad["diffs"]


@pytest.mark.parametrize(
    "path,mutate",
    [
        ("model_pin.gguf_sha256", lambda r: r["model_pin"].update(gguf_sha256="zzz")),
        ("adapter_hash", lambda r: r.update(adapter_hash="0" * 64)),
        ("effective_config.nested.k", lambda r: r["effective_config"]["nested"].update(k=2)),
        (
            "fingerprints.candidate_fingerprint",
            lambda r: r["fingerprints"].update(candidate_fingerprint="f" * 64),
        ),
        ("revisions.head_revision", lambda r: r["revisions"].update(head_revision="h2")),
        ("region", lambda r: r.update(region="us-2")),
        ("concurrency", lambda r: r.update(concurrency=8)),
        ("per_row_audit[q1].prediction", lambda r: r["per_row_audit"][1].update(prediction="zzz")),
        (
            "per_row_audit[q0].fallback_attribution",
            lambda r: r["per_row_audit"][0].update(fallback_attribution="x"),
        ),
        (
            "per_row_audit[q0].typed_failure_cause",
            lambda r: r["per_row_audit"][0].update(typed_failure_cause="y"),
        ),
    ],
)
def test_drift_mutations_detected_with_exact_path(path, mutate):
    base = _build()
    assert cr.detect_drift_mutations(base, copy.deepcopy(base)) == {
        "drift_detected": False,
        "mutations": [],
    }
    cand = copy.deepcopy(base)
    mutate(cand)
    cand["report_digest"] = cr.compute_report_digest(cand)  # a re-signed deliberate mutation
    out = cr.detect_drift_mutations(base, cand)
    assert out["drift_detected"] and path in [m["path"] for m in out["mutations"]]


def test_report_digest_tampering_detected():
    base = _build()
    cand = copy.deepcopy(base)
    cand["report_digest"] = "0" * 64
    out = cr.detect_drift_mutations(base, cand)
    assert out["drift_detected"] and out["mutations"][0]["path"] == "report_digest"
    assert not cr.verify_report_digest(cand)
    cand2 = copy.deepcopy(base)
    cand2["region"] = "elsewhere"  # content changed, stale digest kept
    paths = [m["path"] for m in cr.detect_drift_mutations(base, cand2)["mutations"]]
    assert "region" in paths and "report_digest" in paths


# ── run_calibration_study integration ─────────────────────────────────────


def _study(tmp_path, primitives=None, **extra):
    from tests.unit import test_typed_decisions_measure as tm
    from src.typed_decisions.measure import run_calibration_study

    prim = primitives or tm._FakePrimitives(lambda prompt, **kwargs: tm._calibration_response())
    return run_calibration_study(
        prim,
        state=tm.STATE,
        questions=tm.CALIBRATION_QUESTIONS,
        labels=tm.CALIBRATION_LABELS,
        role=tm.ROLE,
        receipt_path=tmp_path / f"c{len(extra)}.json",
        **extra,
    )


def test_run_calibration_study_passthrough_and_backcompat(tmp_path):
    assert "upgrade" not in _study(tmp_path)["results"]
    plain = _study(tmp_path, receipt_upgrade=True, model_pin={"gguf_sha256": "x"})["results"][
        "upgrade"
    ]
    assert "report_digest" not in plain
    up = _study(
        tmp_path,
        provenance={"requested_alias": "fd", "region": "r"},
        adapter={"a": 1},
        model_pin={"gguf_sha256": "x"},
    )["results"]["upgrade"]
    assert up["requested_alias"] == "fd" and up["region"] == "r" and cr.verify_report_digest(up)
    assert up["adapter_hash"] == cr.canonical_sha256({"a": 1})
    assert {a["row_id"] for a in up["per_row_audit"]} and up["model_pin"] == {"gguf_sha256": "x"}


def test_run_calibration_study_resolves_pin_from_runner_metadata(tmp_path):
    from tests.unit import test_typed_decisions_measure as tm

    prim = tm._FakePrimitives(lambda prompt, **kwargs: tm._calibration_response())
    prim.resolved_model_pin = {"gguf_sha256": "resolved"}
    prim.resolved_model_build = "llama-b999"
    up = _study(tmp_path, primitives=prim, per_row_audit=[])["results"]["upgrade"]
    assert up["model_pin"] == {"gguf_sha256": "resolved"} and up["model_pin_missing"] is False
    assert up["resolved_model_build"] == "llama-b999"
