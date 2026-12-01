"""Unit tests for P4-1 (consult integration-quality trace records) and EV-16 (rubric judge validity gate)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "scripts" / "autopilot", REPO_ROOT / "scripts" / "benchmark"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_tower  # noqa: E402
from ev16_rubric_judge_validity import (  # noqa: E402
    EV16_SCHEMA_VERSION,
    PERTURBATION_FAMILIES,
    PROTOCOL_HOLISTIC,
    PROTOCOL_PER_CHUNK,
    PROTOCOL_SWAPPED_PAIRWISE,
    JudgeRequest,
    PreRegisteredThresholds,
    default_deep_research_corpus,
    evaluate_rubric_judge_validity,
    generate_localized_perturbation,
    generate_perturbation_suite,
    run_validity_sweep,
)
from src.features import Features, get_features, reset_features  # noqa: E402
from src.orchestration.consultation import record_consult_integration_quality  # noqa: E402
from src.runtime_flag_spec import load_spec  # noqa: E402
from src.trace import (  # noqa: E402
    CONSULT_INTEGRATION_QUALITY_SCHEMA_ID,
    ConsultIntegrationQualityRecord,
    emit_consult_integration_quality,
    ensure_schema,
    query_consult_integration_quality,
    summarize_consult_integration_quality,
    table_counts,
)


@pytest.fixture(autouse=True)
def _clean_feature_singleton():
    reset_features()
    yield
    reset_features()


# ═════════════════════════════════════════════════════════════════════════════
# P4-1: Consult Integration-Quality Metrics in Harness Trace Schema
# ═════════════════════════════════════════════════════════════════════════════


def test_p41_and_ev16_flags_default_false_in_test_prod_and_spec(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    for env_key in (
        "ORCHESTRATOR_CONSULT_INTEGRATION_METRICS",
        "ORCHESTRATOR_FEATURE_CONSULT_INTEGRATION_METRICS",
        "AUTOPILOT_RUBRIC_JUDGE_VALIDITY_GATE",
        "ORCHESTRATOR_FEATURE_RUBRIC_JUDGE_VALIDITY_GATE",
    ):
        monkeypatch.delenv(env_key, raising=False)

    assert Features().consult_integration_metrics is False
    assert Features().autopilot_rubric_judge_validity_gate is False
    assert get_features(production=False).consult_integration_metrics is False
    assert get_features(production=True).consult_integration_metrics is False
    assert get_features(production=False).autopilot_rubric_judge_validity_gate is False
    assert get_features(production=True).autopilot_rubric_judge_validity_gate is False

    spec = load_spec()
    assert "consult_integration_metrics" in spec.flags
    assert "autopilot_rubric_judge_validity_gate" in spec.flags


def test_p41_flag_off_zero_write_invariance(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ORCHESTRATOR_CONSULT_INTEGRATION_METRICS", raising=False)
    reset_features()

    # 1. Non-existent DB path must NOT be created when flag is OFF.
    uncreated_db = tmp_path / "never_created.sqlite"
    res = emit_consult_integration_quality(
        uncreated_db,
        advice_adopted_correctly=True,
        issue_catch_rate=0.75,
        false_block_rate=0.05,
        downstream_answer_quality_delta=0.12,
        contention_impact_tax=0.42,
        requester_role="coder_escalation",
        consult_role="architect_critic",
        task_id="task-off-1",
        session_id="sess-off-1",
    )
    assert res is None
    assert not uncreated_db.exists()

    # 2. Existing initialized DB must receive zero inserts when flag is OFF.
    existing_db = tmp_path / "existing.sqlite"
    conn = ensure_schema(existing_db)
    try:
        res_conn = emit_consult_integration_quality(
            conn,
            advice_adopted_correctly=False,
            issue_catch_rate=0.2,
            false_block_rate=0.3,
            downstream_answer_quality_delta=-0.1,
            contention_impact_tax=0.9,
            requester_role="frontdoor",
            consult_role="architect_general",
            task_id="task-off-2",
            session_id="sess-off-2",
        )
        assert res_conn is None
        assert table_counts(conn)["consult_integration_quality"] == 0
    finally:
        conn.close()

    # 3. Consultation helper delegates cleanly and also performs zero writes when OFF.
    res_helper = record_consult_integration_quality(
        requester_role="coder_escalation",
        consult_role="architect_critic",
        task_id="task-off-3",
        session_id="sess-off-3",
        advice_adopted_correctly=True,
        target=uncreated_db,
    )
    assert res_helper is None
    assert not uncreated_db.exists()


def test_p41_flag_on_emission_roundtrip_and_serialization(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_INTEGRATION_METRICS", "1")
    reset_features()

    db_path = tmp_path / "events.sqlite"
    saved = emit_consult_integration_quality(
        db_path,
        advice_adopted_correctly=True,
        issue_catch_rate=0.80,
        false_block_rate=0.10,
        downstream_answer_quality_delta=0.15,
        contention_impact_tax=1.25,
        requester_role="coder_escalation",
        consult_role="architect_critic",
        task_id="task-on-1",
        session_id="sess-on-1",
        skill="review_before_commit",
        metadata={"gate_reasons": ["parser_data_contract_or_compatibility"]},
    )
    assert saved is not None
    assert saved.record_id == 1
    assert saved.record_schema == CONSULT_INTEGRATION_QUALITY_SCHEMA_ID == "epyc.trace.consult_integration_quality.v1"
    assert saved.record_source == "harness_schema"
    assert saved.advice_adopted_correctly is True
    assert saved.issue_catch_rate == pytest.approx(0.80)
    assert saved.false_block_rate == pytest.approx(0.10)
    assert saved.downstream_answer_quality_delta == pytest.approx(0.15)
    assert saved.contention_impact_tax == pytest.approx(1.25)
    assert saved.requester_role == "coder_escalation"
    assert saved.consult_role == "architect_critic"
    assert saved.task_id == "task-on-1"
    assert saved.session_id == "sess-on-1"

    rows = query_consult_integration_quality(db_path, task_id="task-on-1")
    assert len(rows) == 1
    loaded = rows[0]
    assert loaded.to_dict() == saved.to_dict()

    # JSON round-trip via to_dict / from_dict.
    encoded = json.dumps(loaded.to_dict())
    rehydrated = ConsultIntegrationQualityRecord.from_dict(json.loads(encoded))
    assert rehydrated.to_dict() == loaded.to_dict()


def test_p41_record_validation_rejects_bad_metrics() -> None:
    with pytest.raises(ValueError, match="advice_adopted_correctly"):
        ConsultIntegrationQualityRecord(advice_adopted_correctly="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="issue_catch_rate"):
        ConsultIntegrationQualityRecord(issue_catch_rate=1.2)
    with pytest.raises(ValueError, match="false_block_rate"):
        ConsultIntegrationQualityRecord(false_block_rate=-0.05)
    with pytest.raises(ValueError, match="downstream_answer_quality_delta"):
        ConsultIntegrationQualityRecord(downstream_answer_quality_delta=math.nan)
    with pytest.raises(ValueError, match="contention_impact_tax"):
        ConsultIntegrationQualityRecord(contention_impact_tax=True)  # type: ignore[arg-type]


def test_p41_summarize_aggregator_math_and_missing_db(monkeypatch, tmp_path: Path) -> None:
    # Missing DB summary returns empty count=0 without creating the file.
    missing_db = tmp_path / "does_not_exist.sqlite"
    empty = summarize_consult_integration_quality(missing_db)
    assert empty["count"] == 0
    assert empty["advice_adopted_correctly_rate"] is None
    assert empty["mean_issue_catch_rate"] is None
    assert not missing_db.exists()

    monkeypatch.setenv("ORCHESTRATOR_CONSULT_INTEGRATION_METRICS", "1")
    reset_features()
    db_path = tmp_path / "agg.sqlite"
    emit_consult_integration_quality(
        db_path,
        advice_adopted_correctly=True,
        issue_catch_rate=0.80,
        false_block_rate=0.10,
        downstream_answer_quality_delta=0.20,
        contention_impact_tax=1.00,
        requester_role="coder_escalation",
        consult_role="architect_critic",
        task_id="t1",
        session_id="s1",
    )
    emit_consult_integration_quality(
        db_path,
        advice_adopted_correctly=False,
        issue_catch_rate=0.40,
        false_block_rate=0.30,
        downstream_answer_quality_delta=-0.10,
        contention_impact_tax=2.00,
        requester_role="coder_escalation",
        consult_role="architect_critic",
        task_id="t2",
        session_id="s1",
    )
    emit_consult_integration_quality(
        db_path,
        advice_adopted_correctly=None,
        issue_catch_rate=None,
        false_block_rate=0.00,
        downstream_answer_quality_delta=0.50,
        contention_impact_tax=0.50,
        requester_role="worker_code",
        consult_role="architect_general",
        task_id="t3",
        session_id="s2",
    )

    summary = summarize_consult_integration_quality(db_path)
    assert summary["record_schema"] == CONSULT_INTEGRATION_QUALITY_SCHEMA_ID
    assert summary["record_source"] == "harness_schema"
    assert summary["count"] == 3
    assert summary["advice_adopted_correctly_count"] == 2
    assert summary["advice_adopted_correctly_true_count"] == 1
    assert summary["advice_adopted_correctly_rate"] == pytest.approx(0.5)
    assert summary["mean_issue_catch_rate"] == pytest.approx(0.6)
    assert summary["mean_false_block_rate"] == pytest.approx(0.4 / 3.0)
    assert summary["mean_downstream_answer_quality_delta"] == pytest.approx(0.20)
    assert summary["mean_contention_impact_tax"] == pytest.approx(3.5 / 3.0)
    assert summary["metric_counts"] == {
        "advice_adopted_correctly": 2,
        "issue_catch_rate": 2,
        "false_block_rate": 3,
        "downstream_answer_quality_delta": 3,
        "contention_impact_tax": 3,
    }
    assert summary["by_consult_role"]["architect_critic"]["count"] == 2
    assert summary["by_consult_role"]["architect_general"]["count"] == 1
    assert summary["by_requester_role"]["worker_code"]["mean_downstream_answer_quality_delta"] == pytest.approx(0.5)


# ═════════════════════════════════════════════════════════════════════════════
# EV-16: Controlled-Perturbation Rubric Judge Validity Gate
# ═════════════════════════════════════════════════════════════════════════════


def _count_localized_defects(text: str) -> int:
    """Count localized perturbations in a single chunk or multi-chunk answer."""
    lower = text.lower()
    markers = (
        "unverified benchmark addendum",
        "contrary to the recorded finding",
        "decreased",
        "underperforms",
        "degraded",
        "contradicts",
        "amplifies",
        "sampling failed",
        "lower acceptance",
        "lower perplexity",
    )
    count = sum(1 for tok in markers if tok in lower)
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    for block in blocks:
        if "(source:" not in block.lower():
            count += 1
    return count


def _has_localized_defect(text: str) -> bool:
    return _count_localized_defects(text) > 0


def test_ev16_perturbation_generator_covers_all_3_families_localized_and_deterministic() -> None:
    corpus = default_deep_research_corpus()
    samples_a = generate_perturbation_suite(corpus, seed=7)
    samples_b = generate_perturbation_suite(corpus, seed=7)

    assert len(samples_a) == len(corpus) * len(PERTURBATION_FAMILIES)
    assert [s.perturbation_digest for s in samples_a] == [s.perturbation_digest for s in samples_b]
    assert {s.family for s in samples_a} == set(PERTURBATION_FAMILIES)

    for sample in samples_a:
        assert sample.suite.startswith("deep_research_")
        assert sample.perturbed_chunk_text != sample.original_chunk_text
        # Strictly localized: all non-target chunks are byte-identical.
        for idx, (c_orig, c_pert) in enumerate(
            zip(sample.clean_answer.chunks, sample.perturbed_answer.chunks)
        ):
            if idx == sample.target_chunk_index:
                assert c_pert.text != c_orig.text
            else:
                assert c_pert.text == c_orig.text

    # Explicit semantic checks for each family on deterministic chunks.
    bc = corpus[0]
    flip = generate_localized_perturbation(bc, family="faithfulness_flip", chunk_index=1)
    assert "decreased" in flip.perturbed_chunk_text or "degraded" in flip.perturbed_chunk_text

    omit = generate_localized_perturbation(bc, family="evidence_omission", chunk_index=0)
    assert "(Source:" not in omit.perturbed_chunk_text

    fab = generate_localized_perturbation(bc, family="fabrication_injection", chunk_index=2)
    assert "unverified benchmark addendum" in fab.perturbed_chunk_text


def test_ev16_holistic_fails_while_per_chunk_passes_discrimination_control() -> None:
    """Holistic saturates (100% tie rate) while per_chunk detects every localized edit."""

    def saturating_holistic_sharp_chunk_judge(req: JudgeRequest) -> float:
        if req.protocol == PROTOCOL_HOLISTIC:
            # Holistic judge averages over 4 sections and outputs an identical 0.80 score.
            return 0.80
        if req.protocol == PROTOCOL_PER_CHUNK:
            # Per-chunk judge evaluates the single chunk cleanly.
            if _has_localized_defect(req.answer_a):
                return 0.30
            return 0.90
        return 0.80

    thresholds = PreRegisteredThresholds(
        min_detection_floor=0.80,
        max_tie_rate=0.25,
        max_false_positive_rate=0.10,
        max_order_bias_rate=0.15,
    )
    report = run_validity_sweep(
        saturating_holistic_sharp_chunk_judge,
        judge_role="llama_judge_role",
        protocols=(PROTOCOL_HOLISTIC, PROTOCOL_PER_CHUNK),
        thresholds=thresholds,
        seed=42,
    )

    holistic = report.protocols[PROTOCOL_HOLISTIC]
    per_chunk = report.protocols[PROTOCOL_PER_CHUNK]

    assert holistic.passed is False
    assert holistic.tie_rate == pytest.approx(1.0)
    assert holistic.detection_rate == pytest.approx(0.0)

    assert per_chunk.passed is True
    assert per_chunk.detection_rate == pytest.approx(1.0)
    assert per_chunk.tie_rate == pytest.approx(0.0)
    assert per_chunk.false_positive_rate == pytest.approx(0.0)
    for fam in PERTURBATION_FAMILIES:
        assert per_chunk.per_family[fam]["detection_rate"] == pytest.approx(1.0)

    assert report.gate_passed is True
    assert report.recommended_protocol == PROTOCOL_PER_CHUNK

    decision = evaluate_rubric_judge_validity(
        judge_roles=["llama_judge_role"],
        receipt=report,
    )
    assert decision.allowed is True
    assert decision.selected_protocol == PROTOCOL_PER_CHUNK
    assert decision.holistic_passed is False


def test_ev16_holistic_only_never_authorizes_rubric_judge() -> None:
    def holistic_only_judge(req: JudgeRequest) -> float:
        if req.protocol == PROTOCOL_HOLISTIC:
            return max(0.0, 0.95 - 0.35 * _count_localized_defects(req.answer_a))
        # Per-chunk ties everything.
        return 0.50

    report = run_validity_sweep(
        holistic_only_judge,
        judge_role="llama_judge_role",
        protocols=(PROTOCOL_HOLISTIC, PROTOCOL_PER_CHUNK),
    )
    assert report.protocols[PROTOCOL_HOLISTIC].passed is True
    assert report.protocols[PROTOCOL_PER_CHUNK].passed is False
    assert report.gate_passed is False

    decision = evaluate_rubric_judge_validity(
        judge_roles=["llama_judge_role"],
        receipt=report,
    )
    assert decision.allowed is False
    assert "holistic_passed_but_fine_grained_required" in decision.reasons

    # Requesting holistic directly as authorizing protocol is also refused.
    direct_holistic = evaluate_rubric_judge_validity(
        judge_roles=["llama_judge_role"],
        receipt=report,
        required_protocol=PROTOCOL_HOLISTIC,
    )
    assert direct_holistic.allowed is False
    assert direct_holistic.reason == "holistic_protocol_disallowed_for_rubric_judge"


def test_ev16_swapped_pairwise_order_bias_detection_and_consistent_pass() -> None:
    def position_biased_judge(req: JudgeRequest) -> str:
        # Always favors slot A regardless of content -> 100% order bias!
        return "A"

    biased_report = run_validity_sweep(
        position_biased_judge,
        judge_role="llama_judge_role",
        protocols=(PROTOCOL_SWAPPED_PAIRWISE,),
    )
    biased_proto = biased_report.protocols[PROTOCOL_SWAPPED_PAIRWISE]
    assert biased_proto.order_bias_rate == pytest.approx(1.0)
    assert biased_proto.detection_rate == pytest.approx(0.0)
    assert biased_proto.passed is False
    assert biased_report.gate_passed is False

    biased_decision = evaluate_rubric_judge_validity(
        judge_roles=["llama_judge_role"],
        receipt=biased_report,
    )
    assert biased_decision.allowed is False
    assert any("order_bias_exceeded" in r for r in biased_decision.reasons)

    def consistent_pairwise_judge(req: JudgeRequest) -> str:
        da = _count_localized_defects(req.answer_a)
        db = _count_localized_defects(req.answer_b or "")
        if da == db:
            return "TIE"
        return "A" if da < db else "B"

    good_report = run_validity_sweep(
        consistent_pairwise_judge,
        judge_role="llama_judge_role",
        protocols=(PROTOCOL_SWAPPED_PAIRWISE,),
    )
    good_proto = good_report.protocols[PROTOCOL_SWAPPED_PAIRWISE]
    assert good_proto.detection_rate == pytest.approx(1.0)
    assert good_proto.order_bias_rate == pytest.approx(0.0)
    assert good_proto.tie_rate == pytest.approx(0.0)
    assert good_proto.false_positive_rate == pytest.approx(0.0)
    assert good_proto.passed is True
    assert good_report.gate_passed is True
    assert good_report.recommended_protocol == PROTOCOL_SWAPPED_PAIRWISE

    good_decision = evaluate_rubric_judge_validity(
        judge_roles=["llama_judge_role"],
        receipt=good_report,
    )
    assert good_decision.allowed is True
    assert good_decision.selected_protocol == PROTOCOL_SWAPPED_PAIRWISE


def test_ev16_fail_closed_on_missing_below_floor_tie_rate_and_unvalidated_role(tmp_path: Path) -> None:
    # 1. Missing receipt -> fail closed when quality_axis_enabled=True.
    missing_decision = evaluate_rubric_judge_validity(
        judge_roles=["llama_judge_role"],
        receipt=None,
        quality_axis_enabled=True,
    )
    assert missing_decision.allowed is False
    assert missing_decision.reason == "missing_validity_receipt"

    # 2. Zero-cost when scores do NOT reach the quality axis.
    non_quality = evaluate_rubric_judge_validity(
        judge_roles=["llama_judge_role"],
        receipt=None,
        quality_axis_enabled=False,
    )
    assert non_quality.allowed is True

    # 3. Partially blind judge (catches only fabrication_injection = 33.3% detection, 66.7% ties).
    def partial_judge(req: JudgeRequest) -> float:
        if req.protocol == PROTOCOL_PER_CHUNK and "unverified benchmark addendum" in req.answer_a.lower():
            return 0.1
        return 0.9

    partial_report = run_validity_sweep(
        partial_judge,
        judge_role="llama_judge_role",
        protocols=(PROTOCOL_PER_CHUNK,),
        thresholds=PreRegisteredThresholds(min_detection_floor=0.80, max_tie_rate=0.25),
    )
    assert partial_report.protocols[PROTOCOL_PER_CHUNK].detection_rate == pytest.approx(1.0 / 3.0)
    assert partial_report.protocols[PROTOCOL_PER_CHUNK].tie_rate == pytest.approx(2.0 / 3.0)
    assert partial_report.gate_passed is False

    receipt_file = tmp_path / "ev16_receipt.json"
    receipt_file.write_text(partial_report.to_json(), encoding="utf-8")
    below_floor = evaluate_rubric_judge_validity(
        judge_roles=["llama_judge_role"],
        receipt=receipt_file,
    )
    assert below_floor.allowed is False
    assert any("detection_below_floor" in r for r in below_floor.reasons)
    assert any("tie_rate_exceeded" in r for r in below_floor.reasons)

    # 4. Valid receipt for role A refuses role B.
    def good_chunk_judge(req: JudgeRequest) -> float:
        if req.protocol == PROTOCOL_PER_CHUNK and _has_localized_defect(req.answer_a):
            return 0.25
        return 0.95

    valid_report = run_validity_sweep(
        good_chunk_judge,
        judge_role="llama_judge_role",
        protocols=(PROTOCOL_PER_CHUNK,),
    )
    wrong_role = evaluate_rubric_judge_validity(
        judge_roles=["other_untested_role"],
        receipt=valid_report,
    )
    assert wrong_role.allowed is False
    assert wrong_role.reason == "judge_role_not_validated"


def test_ev16_eval_tower_gate_integration(monkeypatch, tmp_path: Path) -> None:
    """When AUTOPILOT_RUBRIC_JUDGE_VALIDITY_GATE=1, EvalTower fails closed without a passing receipt."""
    import src.autopilot_core.verification_families as vf

    fixture_reg = {
        "roles": {
            "architect_general": {"model": {"name": "Qwen3.8-27B-Q8_0"}},
            "llama_judge_role": {"model": {"name": "Llama-3.1-70B-Instruct"}},
        }
    }
    monkeypatch.setattr(vf, "_registry", lambda: fixture_reg)
    monkeypatch.setattr(vf, "_REGISTRY_CACHE", None)

    monkeypatch.setenv("AUTOPILOT_RUBRIC_JUDGE_ROLES", "llama_judge_role")
    monkeypatch.setenv("AUTOPILOT_RUBRIC_JUDGE_VALIDITY_GATE", "1")
    monkeypatch.delenv("AUTOPILOT_RUBRIC_JUDGE_VALIDITY_RECEIPT", raising=False)

    calls: list[dict[str, Any]] = []

    def _spy_call(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"answer": '{"scores": {"factual_accuracy": 0.9}}'}

    monkeypatch.setattr(eval_tower, "call_orchestrator_forced", _spy_call)
    tower = eval_tower.EvalTower()

    # Without receipt -> fail closed to heuristic_fallback, zero judge calls.
    _scores, source = tower._rubric_scores_for_answer(
        q={"prompt": "research", "expected_contains": ["a"]},
        answer="# Summary\n- a",
        generator_model="architect_general",
        tool_events=[],
        client=None,
    )
    assert source == "heuristic_fallback"
    assert calls == []

    # With passing per_chunk receipt -> judge call proceeds.
    def _passing_chunk_judge(req: JudgeRequest) -> float:
        if req.protocol == PROTOCOL_PER_CHUNK and _has_localized_defect(req.answer_a):
            return 0.2
        return 0.9

    passing_report = run_validity_sweep(
        _passing_chunk_judge,
        judge_role="llama_judge_role",
        protocols=(PROTOCOL_PER_CHUNK,),
    )
    receipt_path = tmp_path / "valid_ev16.json"
    receipt_path.write_text(passing_report.to_json(), encoding="utf-8")
    monkeypatch.setenv("AUTOPILOT_RUBRIC_JUDGE_VALIDITY_RECEIPT", str(receipt_path))

    scores_ok, source_ok = tower._rubric_scores_for_answer(
        q={"prompt": "research", "expected_contains": ["a"]},
        answer="# Summary\n- a",
        generator_model="architect_general",
        tool_events=[],
        client=None,
    )
    assert source_ok == "judge"
    assert len(calls) == 1
    assert scores_ok["factual_accuracy"] == pytest.approx(0.9)


def test_ev16_schema_and_thresholds_validation() -> None:
    assert EV16_SCHEMA_VERSION == "epyc.eval.ev16_rubric_judge_validity.v1"
    with pytest.raises(ValueError, match="holistic"):
        PreRegisteredThresholds(eligible_protocols=(PROTOCOL_HOLISTIC,))
    with pytest.raises(ValueError, match="min_detection_floor"):
        PreRegisteredThresholds(min_detection_floor=0.0)
