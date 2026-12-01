"""Unit tests for LRC-1 (TD-39) non-inference routing policy, projection, and retrain gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.routing.lrc1_routing_policy import (
    BASELINE_HELD_OUT_ACCURACY,
    CANONICAL_PHYSICAL_MODEL_IDS,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_FEATURE_DIM,
    DEFAULT_MIN_ERA_TIMESTAMP_UTC,
    DISTILLATION_PARTITION,
    DISTILLATION_SOURCE_TAG,
    DISTILLATION_WRITE_PATH,
    Lrc1FreezeGateState,
    Lrc1MlpConfig,
    Lrc1ProjectionConfig,
    aggregate_memories_by_qid_and_label,
    build_deterministic_heldout_split,
    build_engineered_features,
    build_epd3_embedding_text,
    build_training_dataset,
    check_payload_hygiene,
    compute_distilled_q_value,
    evaluate_distilled_retrain_vs_baseline,
    evaluate_lrc1_distillation_gate,
    is_m21_smoke_record,
    load_role_to_model_map,
    main,
    project_journal_records,
    project_trial_to_routing_memories,
    run_self_test,
    sanitize_hygiene_payload,
    validate_distillation_isolation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_trial(
    trial_id: int = 1503,
    *,
    timestamp: str = "2026-08-09T14:25:18Z",
    outcome_status: str = "ok",
    bug_corrupted_by: str = "",
    quality: float = 0.85,
    reliability: float = 1.0,
    pareto_status: str = "frontier",
    question_results: list[dict] | None = None,
    extra_fields: dict | None = None,
) -> dict:
    trial = {
        "trial_id": trial_id,
        "timestamp": timestamp,
        "species": "config_explore",
        "action_type": "seed_batch",
        "tier": 1,
        "quality": quality,
        "speed": 1.0,
        "cost": 1.0,
        "reliability": reliability,
        "pareto_status": pareto_status,
        "outcome_status": outcome_status,
        "bug_corrupted_by": bug_corrupted_by,
        "eval_details": {
            "question_results": (
                question_results
                if question_results is not None
                else [
                    {
                        "qid": f"qid_{trial_id}_0",
                        "question_id": f"coding_{trial_id}_0",
                        "suite": "coding",
                        "route": "coder_escalation",
                        "correct": True,
                        "scoring_method": "unit_test",
                    }
                ]
            )
        },
    }
    if extra_fields:
        trial.update(extra_fields)
    return trial


def _cluster_emb(cls_idx: int, rng: np.random.Generator, noise: float = 0.06) -> np.ndarray:
    vec = rng.normal(0.0, noise, size=DEFAULT_EMBEDDING_DIM).astype(np.float32)
    stride = DEFAULT_EMBEDDING_DIM // 4
    start = (cls_idx % 4) * stride
    vec[start : start + stride] += 1.0
    return (vec / max(float(np.linalg.norm(vec)), 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Freeze & Era Readiness Gate (Fail-Closed)
# ---------------------------------------------------------------------------


def test_freeze_gate_defaults_fail_closed() -> None:
    decision = evaluate_lrc1_distillation_gate()
    assert decision.allowed is False
    assert decision.status == "FROZEN_BLOCKED"
    assert decision.dry_run_only is False
    assert "frozen_td39:autopilot_not_trained_on_swapped_stack" in decision.blockers
    assert "frozen_td39:ufh13_not_reopened" in decision.blockers
    assert "era_not_ratified" in decision.blockers
    assert "eg2_reembed_not_completed" in decision.blockers


@pytest.mark.parametrize(
    ("overrides", "expected_blocker"),
    [
        ({"autopilot_trained_on_swapped_stack": False}, "frozen_td39:autopilot_not_trained_on_swapped_stack"),
        ({"ufh13_reopened": False}, "frozen_td39:ufh13_not_reopened"),
        ({"era_ratified": False}, "era_not_ratified"),
        ({"era_fence_id": "  "}, "era_not_ratified"),
        ({"min_timestamp_utc": "2026-07-22T23:59:59Z"}, "era_cutoff_invalid_or_pre_e18"),
        ({"min_timestamp_utc": "not-a-timestamp"}, "era_cutoff_invalid_or_pre_e18"),
        ({"eg2_reembed_completed": False}, "eg2_reembed_not_completed"),
        ({"embedder_id": "bge-large-en-v1.5"}, "embedder_not_eg2_256"),
        ({"embedding_dim": 1024}, "embedder_not_eg2_256"),
        ({"target_stream": "live_writeback"}, "forbidden_live_writeback_stream:live_writeback"),
    ],
)
def test_freeze_gate_fails_closed_on_each_missing_precondition(
    overrides: dict, expected_blocker: str
) -> None:
    base = dict(
        autopilot_trained_on_swapped_stack=True,
        ufh13_reopened=True,
        era_ratified=True,
        era_fence_id="E22-cpu-membw-ddr5-5600-20261129",
        min_timestamp_utc=DEFAULT_MIN_ERA_TIMESTAMP_UTC,
        eg2_reembed_completed=True,
        embedder_id="embeddinggemma2@256",
        embedding_dim=256,
        target_stream=DISTILLATION_PARTITION,
    )
    base.update(overrides)
    decision = evaluate_lrc1_distillation_gate(Lrc1FreezeGateState(**base))
    assert decision.allowed is False
    assert decision.status == "FROZEN_BLOCKED"
    assert expected_blocker in decision.blockers


def test_freeze_gate_dry_run_only_and_full_ready() -> None:
    dry = evaluate_lrc1_distillation_gate(Lrc1FreezeGateState(allow_offline_dry_run=True))
    assert dry.allowed is False
    assert dry.dry_run_only is True
    assert dry.status == "FROZEN_DRY_RUN_ONLY"

    ready = evaluate_lrc1_distillation_gate(
        Lrc1FreezeGateState(
            autopilot_trained_on_swapped_stack=True,
            ufh13_reopened=True,
            era_ratified=True,
            eg2_reembed_completed=True,
        )
    )
    assert ready.allowed is True
    assert ready.status == "READY"
    assert ready.blockers == ()


# ---------------------------------------------------------------------------
# 2. M-21 Smoke Filtering, EPD-3 Canonical Text & Live Write-Back Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "record",
    [
        {"request_source": "smoke"},
        {"request_source": "PROBE"},
        {"extra": {"request_source": "health"}},
        {"context": {"source": "smoke"}},
        {"is_smoke": True},
        {"objective": "What is 17 * 3?"},
        {"prompt": "[SMOKE] check server"},
    ],
)
def test_m21_smoke_detection_positive_controls(record: dict) -> None:
    flagged, reason = is_m21_smoke_record(record)
    assert flagged is True
    assert reason is not None


def test_m21_smoke_detection_negative_control() -> None:
    flagged, reason = is_m21_smoke_record(
        {"request_source": "autopilot", "objective": "Implement binary search in Python"}
    )
    assert flagged is False
    assert reason is None


@pytest.mark.parametrize(
    "stream",
    ["", "   ", "live_writeback", "interactive", "chat_live", "repl_live", "episodic_live"],
)
def test_distillation_isolation_rejects_live_streams(stream: str) -> None:
    verdict = validate_distillation_isolation(target_stream=stream)
    assert verdict.isolated is False
    assert verdict.violations


def test_distillation_isolation_checks_provenance_and_epd3_text() -> None:
    good_record = {
        "embedding_text": build_epd3_embedding_text("code", "Fix parser edge case"),
        "provenance": {
            "source": DISTILLATION_SOURCE_TAG,
            "write_path": DISTILLATION_WRITE_PATH,
            "separate_from_live_writeback": True,
        },
    }
    assert "priority:" not in good_record["embedding_text"]
    assert validate_distillation_isolation(
        target_stream=DISTILLATION_PARTITION, record=good_record
    ).isolated is True

    bad_priority = dict(good_record)
    bad_priority["embedding_text"] = "type:code | objective:Fix | priority:high"
    res = validate_distillation_isolation(target_stream=DISTILLATION_PARTITION, record=bad_priority)
    assert res.isolated is False
    assert "epd3_legacy_segment_leak_in_embedding_text" in res.violations

    bad_prov = dict(good_record)
    bad_prov["provenance"] = {"source": "interactive", "write_path": "live", "separate_from_live_writeback": False}
    res2 = validate_distillation_isolation(target_stream=DISTILLATION_PARTITION, record=bad_prov)
    assert res2.isolated is False
    assert len(res2.violations) == 3


# ---------------------------------------------------------------------------
# 3. Projection, Descriptor Mapping & Q-Value Monotonicity
# ---------------------------------------------------------------------------


def test_load_role_to_model_map_matches_repo_descriptors() -> None:
    descriptors_path = REPO_ROOT / "orchestration" / "model_descriptors.yaml"
    mapping = load_role_to_model_map(descriptors_path)
    assert mapping["frontdoor"] == "qwen3.6-35b-a3b-mtp-q8_0"
    assert mapping["coder_escalation"] == "qwen3.8-27b-q8_0"
    assert mapping["architect_general"] == "qwen3.8-flash-next-ud-iq4_xs"
    assert mapping["worker_vision"] == "qwen3-vl-30b-a3b-q4_k_m"
    assert set(mapping.values()).issubset(CANONICAL_PHYSICAL_MODEL_IDS)


def test_q_value_monotonicity_and_epd1_invariant() -> None:
    # Correct always > 0.5, incorrect always < 0.5
    q_fail_high = compute_distilled_q_value(
        correct=False, trial_quality=1.0, trial_reliability=1.0, pareto_status="frontier"
    )
    q_pass_low = compute_distilled_q_value(
        correct=True, trial_quality=0.0, trial_reliability=0.0, pareto_status="dominated"
    )
    q_pass_mid = compute_distilled_q_value(
        correct=True, trial_quality=0.5, trial_reliability=0.5, pareto_status="candidate"
    )
    q_pass_high = compute_distilled_q_value(
        correct=True, trial_quality=1.0, trial_reliability=1.0, pareto_status="frontier"
    )
    assert 0.0 <= q_fail_high < 0.5 < q_pass_low <= q_pass_mid <= q_pass_high <= 1.0
    assert compute_distilled_q_value(correct=True, trial_quality=float("nan")) > 0.5


def test_projection_era_boundary_and_rejections() -> None:
    # Exact boundary: 2026-07-22T23:59:59Z rejected, 2026-07-23T00:00:00Z accepted
    pre = _make_trial(1, timestamp="2026-07-22T23:59:59Z")
    boundary = _make_trial(2, timestamp="2026-07-23T00:00:00Z")
    corrupted = _make_trial(3, bug_corrupted_by="exogenous_operator_reload")
    skipped = _make_trial(4, outcome_status="skipped")
    event_row = {"event_type": "baseline_promotion", "timestamp": "2026-08-01T00:00:00Z"}
    smoke_trial = _make_trial(5, extra_fields={"request_source": "smoke"})
    mixed_q = _make_trial(
        6,
        question_results=[
            {"qid": "ok_q", "suite": "coding", "route": "coder_escalation", "correct": True},
            {"qid": "bad_route", "suite": "coding", "route": "unknown", "correct": True},
            {"qid": "bad_bool", "suite": "coding", "route": "frontdoor", "correct": "yes"},
            {"qid": "q_smoke", "suite": "coding", "route": "frontdoor", "correct": True, "request_source": "health"},
            {"qid": "ok_q", "suite": "coding", "route": "coder_escalation", "correct": True},
            {"qid": "fail_q", "suite": "chat", "route": "frontdoor", "correct": False},
        ],
    )

    batch = project_journal_records(
        [mixed_q, smoke_trial, event_row, skipped, corrupted, boundary, pre]
    )
    assert batch.trials_seen == 7
    assert batch.trials_accepted == 2
    assert batch.trials_rejected == 5
    assert batch.questions_projected == 3
    assert batch.questions_projected + batch.questions_rejected == batch.questions_seen
    assert batch.rejection_counts["pre_era_cutoff"] == 1
    assert batch.rejection_counts["bug_corrupted"] == 1
    assert batch.rejection_counts["outcome_status_skipped"] == 1
    assert batch.rejection_counts["non_trial_event"] == 1
    assert batch.rejection_counts["m21_smoke_filtered"] == 2
    assert batch.rejection_counts["missing_chosen_role"] == 1
    assert batch.rejection_counts["missing_or_nonbool_outcome"] == 1
    assert batch.rejection_counts["duplicate_trial_qid_label"] == 1
    assert batch.outcome_counts == {"failure": 1, "success": 2}

    # Determinism under reversed trial input order
    batch_rev = project_journal_records(
        list(reversed([mixed_q, smoke_trial, event_row, skipped, corrupted, boundary, pre]))
    )
    assert [m.to_dict() for m in batch.memories] == [m.to_dict() for m in batch_rev.memories]
    assert batch.output_digest_sha256 == batch_rev.output_digest_sha256


def test_projection_refuses_live_writeback_stream_and_supports_role_mode() -> None:
    trial = _make_trial(10)
    with pytest.raises(PermissionError, match="forbidden_live_writeback_stream"):
        project_trial_to_routing_memories(
            trial, config=Lrc1ProjectionConfig(target_stream="live_writeback")
        )

    mems, rej = project_trial_to_routing_memories(
        trial, config=Lrc1ProjectionConfig(label_mode="role")
    )
    assert rej == {}
    assert len(mems) == 1
    assert mems[0].target_label == "coder_escalation"
    assert mems[0].physical_model_id == "qwen3.8-27b-q8_0"

    agg = aggregate_memories_by_qid_and_label(
        mems + project_trial_to_routing_memories(_make_trial(11, question_results=[
            {"qid": "qid_10_0", "suite": "coding", "route": "coder_escalation", "correct": False}
        ]), config=Lrc1ProjectionConfig(label_mode="role"))[0]
    )
    assert len(agg) == 1
    assert agg[0]["total"] == 2
    assert agg[0]["successes"] == 1
    assert agg[0]["empirical_success_rate"] == 0.5


# ---------------------------------------------------------------------------
# 4. Feature Builder, Leak-Free Held-Out Split & Baseline Retrain Gate
# ---------------------------------------------------------------------------


def test_feature_builder_and_leak_free_qid_grouped_split() -> None:
    eng = build_engineered_features("coding", context_length=1024, has_images=True)
    assert eng.shape == (7,)
    assert eng[0] == 1.0
    assert math.isclose(float(eng[5]), math.log1p(1024) / 12.0, rel_tol=1e-5)
    assert eng[6] == 1.0

    # Create repeated qids across trials to verify group_by_qid prevents leakage
    rng = np.random.default_rng(7)
    trials = []
    emb_map: dict[str, np.ndarray] = {}
    roles = ["worker_vision", "frontdoor", "coder_escalation", "architect_general"]
    for t_idx in range(2):
        qr = []
        for q_num in range(12):
            cls_idx = q_num % 4
            qid = f"shared_q_{q_num}"
            qr.append({"qid": qid, "suite": "general", "route": roles[cls_idx], "correct": True})
            emb_map[qid] = _cluster_emb(cls_idx, rng)
        trials.append(_make_trial(200 + t_idx, question_results=qr))

    batch = project_journal_records(trials)
    # Also inject one bad-dim and one non-finite embedding to confirm filtering
    bad_map = dict(emb_map)
    bad_map[batch.memories[0].memory_id] = np.zeros(128, dtype=np.float32)
    bad_map[batch.memories[1].memory_id] = np.full(DEFAULT_EMBEDDING_DIM, np.nan, dtype=np.float32)

    X, y, q_weights, qids, label_map, stats = build_training_dataset(batch.memories, bad_map)
    assert X.shape == (len(batch.memories) - 2, DEFAULT_FEATURE_DIM)
    assert stats["bad_embedding_dim"] == 1
    assert stats["nonfinite_embedding"] == 1
    assert len(label_map) == 4

    tr_idx, ho_idx = build_deterministic_heldout_split(
        y, qids=qids, heldout_fraction=0.25, seed=42, group_by_qid=True
    )
    assert len(set(tr_idx) & set(ho_idx)) == 0
    assert set(qids[i] for i in tr_idx).isdisjoint(set(qids[i] for i in ho_idx))
    tr2, ho2 = build_deterministic_heldout_split(
        y, qids=qids, heldout_fraction=0.25, seed=42, group_by_qid=True
    )
    assert np.array_equal(tr_idx, tr2)
    assert np.array_equal(ho_idx, ho2)


def test_retrain_gate_positive_negative_and_determinism() -> None:
    rng = np.random.default_rng(123)
    n_per_class = 25
    n_classes = 4
    X_rows = []
    y_rows = []
    qids = []
    for c in range(n_classes):
        for j in range(n_per_class):
            emb = _cluster_emb(c, rng, noise=0.07)
            eng = build_engineered_features("general")
            X_rows.append(np.concatenate([emb, eng]))
            y_rows.append(c)
            qids.append(f"q_{c}_{j}")

    X = np.vstack(X_rows).astype(np.float32)
    y = np.asarray(y_rows, dtype=np.int64)
    q_weights = np.full(len(y), 0.9, dtype=np.float32)
    label_map = {
        0: "qwen3-vl-30b-a3b-q4_k_m",
        1: "qwen3.6-35b-a3b-mtp-q8_0",
        2: "qwen3.8-27b-q8_0",
        3: "qwen3.8-flash-next-ud-iq4_xs",
    }
    tr_idx, ho_idx = build_deterministic_heldout_split(
        y, qids=qids, heldout_fraction=0.20, seed=123, group_by_qid=True
    )
    cfg = Lrc1MlpConfig(
        input_dim=DEFAULT_FEATURE_DIM,
        hidden1=64,
        hidden2=32,
        epochs=60,
        lr=0.1,
        patience=15,
        batch_size=16,
        seed=123,
    )

    # Weak baseline (corrupted labels on small slice)
    base_idx = tr_idx[:8]
    y_base_bad = (y[base_idx] + 1) % n_classes
    v1 = evaluate_distilled_retrain_vs_baseline(
        X_distilled_train=X[tr_idx],
        y_distilled_train=y[tr_idx],
        q_distilled_train=q_weights[tr_idx],
        X_heldout=X[ho_idx],
        y_heldout=y[ho_idx],
        label_map=label_map,
        X_baseline_train=X[base_idx],
        y_baseline_train=y_base_bad,
        q_baseline_train=q_weights[base_idx],
        config=cfg,
    )
    assert v1.passed is True
    assert v1.status == "BEATS_BASELINE"
    assert v1.distilled_accuracy > BASELINE_HELD_OUT_ACCURACY
    assert v1.beats_measured_baseline is True

    # Determinism check
    v2 = evaluate_distilled_retrain_vs_baseline(
        X_distilled_train=X[tr_idx],
        y_distilled_train=y[tr_idx],
        q_distilled_train=q_weights[tr_idx],
        X_heldout=X[ho_idx],
        y_heldout=y[ho_idx],
        label_map=label_map,
        X_baseline_train=X[base_idx],
        y_baseline_train=y_base_bad,
        q_baseline_train=q_weights[base_idx],
        config=cfg,
    )
    assert v1.distilled_arm.weights_sha256 == v2.distilled_arm.weights_sha256
    assert v1.distilled_accuracy == v2.distilled_accuracy

    # Negative control 1: distilled accuracy fails 81.0% reference when trained on shuffled labels
    y_shuffled = rng.permutation(y[tr_idx])
    v_bad = evaluate_distilled_retrain_vs_baseline(
        X_distilled_train=X[tr_idx],
        y_distilled_train=y_shuffled,
        q_distilled_train=q_weights[tr_idx],
        X_heldout=X[ho_idx],
        y_heldout=y[ho_idx],
        label_map=label_map,
        config=cfg,
    )
    assert v_bad.passed is False
    assert v_bad.status == "FAIL_BELOW_BASELINE"
    assert v_bad.beats_reference_baseline is False

    # Negative control 2: exact tie against measured 1.0 baseline fails strict improvement gate
    v_tie = evaluate_distilled_retrain_vs_baseline(
        X_distilled_train=X[tr_idx],
        y_distilled_train=y[tr_idx],
        q_distilled_train=q_weights[tr_idx],
        X_heldout=X[ho_idx],
        y_heldout=y[ho_idx],
        label_map=label_map,
        X_baseline_train=X[tr_idx],
        y_baseline_train=y[tr_idx],
        q_baseline_train=q_weights[tr_idx],
        config=cfg,
    )
    assert v_tie.passed is False
    assert v_tie.beats_measured_baseline is False

    # Negative control 3: insufficient heldout sample count fails closed
    v_small = evaluate_distilled_retrain_vs_baseline(
        X_distilled_train=X[tr_idx],
        y_distilled_train=y[tr_idx],
        q_distilled_train=q_weights[tr_idx],
        X_heldout=X[ho_idx[:5]],
        y_heldout=y[ho_idx[:5]],
        label_map=label_map,
        config=cfg,
        min_heldout_samples=10,
    )
    assert v_small.passed is False
    assert any(b.startswith("insufficient_heldout_samples:") for b in v_small.blockers)


# ---------------------------------------------------------------------------
# 5. Hygiene & CLI Self-Test / Audit
# ---------------------------------------------------------------------------


def test_hygiene_checker_catches_forbidden_tokens_and_rounds() -> None:
    dirty = {
        "path": "/tmp/bad_file.json",
        "epoch_ms": 1764618000123,
        "text": "tag [belief: clm_123] leaked",
        "precision": 0.123456789,
    }
    violations = check_payload_hygiene(dirty)
    assert len(violations) == 4

    clean = sanitize_hygiene_payload({"val": 0.123456789, "ok": "artifact_ok"})
    assert clean["val"] == 0.123457
    assert check_payload_hygiene(clean) == []


def test_cli_self_test_and_audit_journal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    result = run_self_test()
    assert result["self_test_passed"] is True
    assert check_payload_hygiene(result) == []

    rc = main(["--self-test"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["self_test_passed"] is True
    assert check_payload_hygiene(out) == []

    journal_path = tmp_path / "mini_journal.jsonl"
    trial = _make_trial(1503)
    journal_path.write_text(json.dumps(trial) + "\n", encoding="utf-8")
    rc_audit = main(["--audit-journal", str(journal_path)])
    assert rc_audit == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["gate"]["status"] == "FROZEN_DRY_RUN_ONLY"
    assert audit_out["projection"]["questions_projected"] == 1
    assert check_payload_hygiene(audit_out) == []

    rc_missing = main(["--audit-journal", str(tmp_path / "missing.jsonl")])
    assert rc_missing == 2
