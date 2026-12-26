"""Coverage for proportional solo sampling, weighted receipts, and dashboard refs."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.api.routes import dashboard_autopilot as dashboard

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

import run_solo_model_battery as battery  # noqa: E402
from build_stratified_solo_manifest import build_manifest  # noqa: E402


@pytest.fixture
def draw():
    return [
        {
            "qid": str(i),
            "prompt": str(i),
            "domain_group": "code" if i < 7 else "general_other",
            "empirical_difficulty_band": "hard_both" if i < 7 else None,
        }
        for i in range(10)
    ]


@pytest.fixture
def manifest(draw):
    return build_manifest(
        {
            "meta": {"t1_trial_id": 1929, "t1_rotation": 89, "t4_split": "all"},
            "tiers": {str(tier): {"questions": draw} for tier in range(1, 5)},
        }
    )


def test_hamilton_manifest(draw, manifest):
    tier = manifest["tiers"]["1"]
    assert tier == manifest["tiers"]["4"]
    assert (tier["full_n"], tier["subset_n"], tier["fraction"]) == (10, 4, 0.4)
    assert tier["stratum_population_counts"] == {"code/hard_both": 7, "general_other": 3}
    assert tier["stratum_sample_counts"] == {"code/hard_both": 3, "general_other": 1}
    assert tier["full_dataset_content_sha256"] == battery.dataset_content_sha256(draw)
    battery._validate_subset(tier)


def test_dry_run_uses_manifest_cohort_and_order(monkeypatch, tmp_path, capsys, draw, manifest):
    path = tmp_path / "manifest.json"
    payload = json.dumps(manifest).encode()
    path.write_bytes(payload)

    def evaluate(self, tier, **kwargs):
        assert kwargs["t1_rotation_index"] == 89
        assert kwargs["trial_id"] == 1929
        return self._eval_batch(draw, None, label=f"T{tier}")

    monkeypatch.setattr(battery.EvalTower, "evaluate", evaluate)
    monkeypatch.setattr(battery, "_git", lambda *_: "")
    monkeypatch.delenv("AUTOPILOT_T1_CORE_ID", raising=False)
    assert battery.main(["--dry-run", "--tiers", "1", "--subset-manifest", str(path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["meta"]["subset_fraction_label"] == "1/3"
    row = receipt["tiers"]["1"]
    assert row["n_questions"] == 4
    assert row["sampling"]["manifest_sha256"] == hashlib.sha256(payload).hexdigest()
    draw_by_qid = {q["qid"]: q for q in draw}
    selected = [draw_by_qid[qid] for qid in manifest["tiers"]["1"]["selected_qids"]]
    assert row["dataset_content_sha256"] == battery.dataset_content_sha256(selected)


def test_live_subset_receipt(monkeypatch, tmp_path, draw, manifest):
    path = tmp_path / "manifest.json"
    output = tmp_path / "receipt.json"
    path.write_text(json.dumps(manifest))
    spec = manifest["tiers"]["2"]

    def dispatch(self, questions, client, **kwargs):
        assert [q["qid"] for q in questions] == spec["selected_qids"]
        return [
            {
                "qid": q["qid"],
                "correct": index < 3,
                "latency_ms": 1000 if index < 3 else 3000,
                "role_history": ["worker_fast"],
                "route": "worker_fast",
            }
            for index, q in enumerate(questions)
        ]

    def evaluate(self, tier, **kwargs):
        assert kwargs["force_role"] == "worker_fast"
        assert kwargs["allow_delegation"] is False
        rows = self._eval_batch(draw, None, label=f"T{tier}")
        return SimpleNamespace(
            question_results=rows,
            details={
                "correct": 3,
                "task_rate_qph": 2400,
                "goodput_qph": 1800,
                "question_sidecar_persistence": {"archive_complete": True},
            },
            quality=2.25,
            quality_measured=True,
            quality_unmeasured_reason="",
            n_questions=4,
            reliability=1.0,
            auroc=None,
            eval_wall_s=6.0,
            core_id=None,
        )

    monkeypatch.setattr(battery.EvalTower, "evaluate", evaluate)
    monkeypatch.setattr(battery.EvalTower, "_eval_batch", dispatch)
    monkeypatch.setattr(battery, "_git", lambda *_: "")
    assert (
        battery.main(
            [
                "--role",
                "worker_fast",
                "--tiers",
                "2",
                "--subset-manifest",
                str(path),
                "--output",
                str(output),
                "--sidecar-dir",
                str(tmp_path / "sidecars"),
            ]
        )
        == 0
    )
    row = json.loads(output.read_text())["tiers"]["2"]
    assert row["n_questions"] == 4
    assert row["raw_subset_quality"] == 2.25
    assert row["raw_subset_pass_rate"] == 0.75
    assert row["raw_subset_task_rate_qph"] == 2400
    assert row["raw_subset_goodput_qph"] == 1800
    assert row["quality"] == pytest.approx(2.1)
    assert row["ci95"]["quality"] == pytest.approx([2.1, 2.1])
    assert (
        row["dataset"]["full_batch_dataset_content_sha256"] == spec["full_dataset_content_sha256"]
    )


def test_missing_qid_refuses_dispatch(draw, manifest):
    tower = battery._SubsetEvalTower(url="http://localhost", manifest=manifest, dry_run=True)
    missing = manifest["tiers"]["4"]["selected_qids"][0]
    with pytest.raises(ValueError, match=f"manifest qids missing from draw: {missing}"):
        tower._eval_batch([q for q in draw if q["qid"] != missing], None, label="T4:all")


def test_post_stratified_estimates_and_bootstrap(manifest):
    tier = manifest["tiers"]["2"]
    rows = [
        {"qid": qid, "correct": index < 3, "latency_ms": 1000 if index < 3 else 3000}
        for index, qid in enumerate(tier["selected_qids"])
    ]
    rate = 2400
    estimates = battery._post_stratified_metrics(tier, rows, rate)
    assert estimates["quality"] == pytest.approx(2.1)
    assert estimates["pass_rate"] == pytest.approx(0.7)
    assert estimates["task_rate_qph"] == pytest.approx(2250)
    assert estimates["goodput_qph"] == pytest.approx(1575)
    assert estimates["ci95"]["quality"] == pytest.approx([2.1, 2.1])
    rows[0].update(correct=False, error=True, disposition="infra_failed")
    estimates = battery._post_stratified_metrics(tier, rows, rate)
    assert estimates["quality"] == pytest.approx(3 * 14 / 23)
    assert estimates["ci95"]["quality"][0] < estimates["quality"]
    assert estimates["ci95"]["quality"][1] > estimates["quality"]
    assert estimates == battery._post_stratified_metrics(tier, list(reversed(rows)), rate)


def test_dashboard_stratified_anchor_and_overlay(tmp_path):
    full = {"quality": 1.5, "task_rate_qph": 60}
    subset = {
        **full,
        "n_questions": 34,
        "ci95": {"quality": [1.2, 1.8]},
        "sampling": {"mode": "stratified_subset", "full_n": 100},
    }
    refs = dashboard._solo_tier_refs("1", subset)
    anchor = next(ref for ref in refs if ref["id"] == "qwen4")
    assert anchor["label"] == "Qwen4-35B (1/3 strat. measured)"
    assert "stratified_subset" not in dashboard._solo_tier_refs("1", full)[2]
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps({"meta": {}, "tiers": {"1": subset}}))
    dashboard._overlay_solo_refs({"by_tier": {"1": refs}}, [path], "ds41f", "measured solo")
    ds41f = refs[0]
    assert ds41f["label"] == "DS41F-1214 (1/3 strat. measured)"
    for ref in (anchor, ds41f):
        assert ref["stratified_subset"] is True
        assert ref["ci95"] == subset["ci95"]
        assert ref["full_n"] == 100
        assert "stratified subset" in ref["basis"]
