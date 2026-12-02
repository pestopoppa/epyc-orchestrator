"""HARNESS-ULTRATERM-QUARANTINE-1: fail-closed data admission tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis import ultraterm_quarantine_audit as audit  # noqa: E402
from scripts.autopilot import export_rlvr_environment as exporter  # noqa: E402
from scripts.autopilot.species import distillation_pool_capture as capture  # noqa: E402
from src.autopilot_core import data_admission_guard as guard  # noqa: E402

BAD_ROWS = [
    {"pool": "coding_baseline", "source_license_spdx": "MIT"},
    {"config": " Coding_Baseline ", "source_license_spdx": "MIT"},
    {"usage": "quarantine_only", "source_license_spdx": "MIT"},
    {"quarantine_only": "yes", "source_license_spdx": "MIT"},
    {"training_admissible": False, "source_license_spdx": "MIT"},
    {"training_admissible": "no", "source_license_spdx": "MIT"},
    {"pool": "other"},
    {"pool": "other", "source_license_spdx": ""},
    {"pool": "other", "source_license_spdx": "  "},
    {"pool": "other", "source_license_spdx": "Unknown"},
    {"pool": "other", "source_license_spdx": None},
]


@pytest.mark.parametrize("row", BAD_ROWS)
def test_planted_rows_rejected_top_level_and_nested(row):
    assert not guard.check_training_row_admission(row).admitted
    assert not guard.check_training_row_admission({"metadata": row}).admitted
    assert not guard.check_training_row_admission({"provenance": row}).admitted


def test_reasons():
    v = guard.check_training_row_admission(
        {"metadata": {"pool": "coding_baseline", "usage": "quarantine_only",
                      "training_admissible": "false"}}
    )
    assert set(v.reasons) == {
        "blocked_pool:coding_baseline",
        "quarantine_only",
        "training_admissible_false",
        "missing_source_license_spdx",
    }


@pytest.mark.parametrize("spdx", ["Apache-2.0", "MIT"])
def test_clean_rows_admitted(spdx):
    assert guard.check_training_row_admission({"id": "x", "source_license_spdx": spdx}).admitted
    assert guard.check_training_row_admission(
        {"metadata": {"source_license_spdx": spdx}}
    ).admitted


def test_require_admissible_fail_closed():
    clean = {"action_type": "escalation", "q_value": 0.5}
    assert guard.require_admissible_training_rows([clean]) == [clean]
    with pytest.raises(guard.DataAdmissionError, match=r"\[1\]"):
        guard.require_admissible_training_rows([clean, {"pool": "coding_baseline"}])
    # external provenance without SPDX is rejected, local rows are not
    with pytest.raises(guard.DataAdmissionError):
        guard.require_admissible_training_rows([{"dataset_name": "x"}])
    with pytest.raises(guard.DataAdmissionError):
        guard.require_admissible_training_rows([clean], require_spdx_always=True)
    assert guard.has_external_dataset_provenance({"task_id": "TaskSmith-abc"})
    assert not guard.has_external_dataset_provenance(clean)


def test_filter():
    ok, bad = guard.filter_admissible_training_rows(
        [{"source_license_spdx": "MIT"}, {"usage": "quarantine_only"}]
    )
    assert len(ok) == 1 and len(bad) == 1 and not bad[0].admitted


def test_inference_adapter():
    meta = {"name": "Inkling-2-Mini-pi-adapted", "license_spdx": "Apache-2.0"}
    assert guard.check_inference_adapter_admission(meta).admitted
    assert guard.check_inference_adapter_admission({**meta, "mode": "inference_only"}).admitted
    for mode in ("training", "distillation", "rlvr"):
        assert not guard.check_inference_adapter_admission({**meta, "mode": mode}).admitted
    assert not guard.check_inference_adapter_admission(
        {"license_spdx": "proprietary"}
    ).admitted


def _eval_record(**extra):
    return {
        "trial_id": "t1",
        "quality": 0.5,
        "question_results": [{"qid": "q1", "suite": "general", "correct": True}],
        **extra,
    }


def test_export_rejects_planted_and_keeps_local():
    rows, summary = exporter.export_environment_rows([_eval_record()])
    assert summary["rows"] == 1 and len(rows) == 1
    for planted in (
        _eval_record(pool="coding_baseline"),
        _eval_record(usage="quarantine_only"),
        _eval_record(dataset_name="d"),
        {"eval_result": _eval_record(training_admissible=False)},
        {"eval_result": _eval_record(metadata={"source_license_spdx": "unknown",
                                               "pool": "x"})},
    ):
        with pytest.raises(exporter.RLVREnvironmentExportError, match="data admission rejected"):
            exporter.export_environment_rows([_eval_record(), planted])
    ok_rows, _ = exporter.export_environment_rows([_eval_record(source_license_spdx="MIT")])
    assert len(ok_rows) == 1


def _mem(i, metadata=None):
    m = SimpleNamespace(id=f"m{i}", action_type="routing", q_value=0.9, outcome="success",
                        model_id="x", context={})
    if metadata is not None:
        m.metadata = metadata
    return m


def _capture(tmp_path, memories, projected):
    src = tmp_path / "src.py"
    src.write_text("x=1\n")
    store = SimpleNamespace(sqlite_path=tmp_path / "db.sqlite", storage_dir=tmp_path)
    return capture.write_capture(
        repo_root=tmp_path, output_dir=tmp_path / "out", source_path=src,
        loaded_function=lambda: None, store=store, memories=memories,
        teacher_requested="mock", teacher_declared_model_id=None, max_trajectories=5,
        min_q_value=0.0, query_vector=None, projected_records=projected,
        legacy_m25_pool={"total": len(memories), "min_q_value": 0.0,
                         "by_outcome": {"success": len(memories)}},
    )


def test_capture_rejects_before_disk(tmp_path):
    cases = [
        ([_mem(1, {"pool": "coding_baseline"})], [{}]),
        ([_mem(1, {"usage": "quarantine_only"})], [{}]),
        ([_mem(1, {"dataset_name": "d"})], [{}]),
        ([_mem(1)], [{"escalations": [], "training_admissible": False}]),
        ([_mem(1)], [{"escalations": [], "metadata": {"source_license_spdx": "n/a",
                                                      "pool": "z"}}]),
    ]
    for mems, proj in cases:
        with pytest.raises(guard.DataAdmissionError):
            _capture(tmp_path, mems, proj)
    assert not (tmp_path / "out").exists()


def test_capture_accepts_local(tmp_path):
    result = _capture(tmp_path, [_mem(1)], [{"escalations": []}])
    assert Path(result["path"]).exists()


def _fixtures(tmp_path):
    ids = [f"swe-{i}" for i in range(522)]
    ids += [f"tasksmith-{i:02d}" for i in range(9, 0, -1)]
    ids += [f"cedar-{i}" for i in range(500)] + [f"openfga-{i}" for i in range(400)]
    (tmp_path / "pi.txt").write_text("\n".join(ids) + "\n")
    (tmp_path / "ut.txt").write_text(
        "coding_baseline: 871 training_admissible=false usage=quarantine_only\n"
        "coding_additions: 14\ncyber_authorization: 1000\nknowledge_work: 502\n"
        "business_automation: 210\n"
    )
    (tmp_path / "ha.txt").write_text("tasksmith_gap_v1 usage: quarantine_only verified: false\n")
    (tmp_path / "lic.txt").write_text("No blanket license; per-row source_license_spdx.\n")
    (tmp_path / "ink.txt").write_text("531 coding: 363 SWE-smith Py, 159 SWE-smith Go, 9 Tasksmith\n")
    return [
        "--ultraterm-card", str(tmp_path / "ut.txt"),
        "--harness-adapters-card", str(tmp_path / "ha.txt"),
        "--pi-adapted-tasks", str(tmp_path / "pi.txt"),
        "--licenses-md", str(tmp_path / "lic.txt"),
        "--inkling-card", str(tmp_path / "ink.txt"),
        "--output", str(tmp_path / "report.json"),
    ]


def test_audit_fixture(tmp_path):
    assert audit.main(_fixtures(tmp_path)) == 0
    rep = json.loads((tmp_path / "report.json").read_text())
    pi = rep["pi_adapted_tasks"]
    assert pi["total_unique_ids"] == 1431
    assert pi["swe_style_count"] == 522
    assert pi["breakdown"]["tasksmith"] == 9
    assert pi["tasksmith_ids"] == sorted(f"tasksmith-{i:02d}" for i in range(1, 10))
    pools = rep["ultraterminal_card_pools"]["pool_counts"]
    assert pools["coding_baseline"] == 871 and pools["coding_additions"] == 14
    assert pools["cyber_authorization"] == 1000
    rec = rep["reconciliation"]
    assert rec["swe_overlap_verdict"] == "CONFIRMED_QUARANTINED_POOL_ORIGIN"
    assert rec["tasksmith_overlap_verdict"] == "AMBIGUOUS_REQUIRES_ROW_MANIFEST"
    assert rec["license_policy"]["inference_only_apache_2_0_adapter"] == "PERMITTED"


def test_artifact_admission_prefilter_blocks_quarantined_and_missing_spdx():
    from src.autopilot_core.artifact_admission_prefilter import (
        CandidateArtifact,
        validate_candidate,
    )

    clean_local = CandidateArtifact(
        artifact_id="art-local-1",
        kind="skill",
        content="run tests cleanly",
        originating_task_id="local-task-1",
        pre_artifact_baseline_rate=0.5,
        metadata={"author": "autopilot"},
    )
    assert validate_candidate(clean_local) is None

    clean_external = CandidateArtifact(
        artifact_id="art-ext-ok",
        kind="skill",
        content="run tests cleanly",
        originating_task_id="cedar-123",
        pre_artifact_baseline_rate=0.5,
        metadata={
            "pool": "cyber_authorization",
            "training_admissible": True,
            "source_license_spdx": "Apache-2.0",
        },
    )
    assert validate_candidate(clean_external) is None

    quarantined = CandidateArtifact(
        artifact_id="art-ext-bad",
        kind="skill",
        content="run tests cleanly",
        originating_task_id="tasksmith-2e594e91712a",
        pre_artifact_baseline_rate=0.5,
        metadata={
            "pool": "coding_baseline",
            "usage": "quarantine_only",
            "training_admissible": False,
        },
    )
    err = validate_candidate(quarantined)
    assert err is not None and err.startswith("data_admission_quarantined:")
    assert "blocked_pool:coding_baseline" in err
    assert "quarantine_only" in err
    assert "training_admissible_false" in err
    assert "missing_source_license_spdx" in err


def test_learning_exclusions_blocks_quarantined_and_unlicensed_dataset_rows():
    from types import SimpleNamespace

    from src.autopilot_core.learning_exclusions import classify_learning_exclusion

    verdict = SimpleNamespace(passed=True, categories=[])
    local_eval = SimpleNamespace(details={"suite": "math"})
    assert classify_learning_exclusion(verdict, local_eval) == ("", "", "")

    admissible_ext = SimpleNamespace(
        details={
            "pool": "knowledge_work",
            "training_admissible": True,
            "source_license_spdx": "MIT",
        }
    )
    assert classify_learning_exclusion(verdict, admissible_ext) == ("", "", "")

    quarantined_eval = SimpleNamespace(
        details={
            "pool": "coding_baseline",
            "usage": "quarantine_only",
            "training_admissible": False,
        }
    )
    by, reason, override = classify_learning_exclusion(verdict, quarantined_eval)
    assert by == "data_admission_quarantine"
    assert override == "data_admission_quarantine"
    assert "coding_baseline" in reason and "missing_source_license_spdx" in reason
