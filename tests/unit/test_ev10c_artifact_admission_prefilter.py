"""Unit tests for EV-10c single-artifact admission prefilter (CORE pattern, intake-888)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from orchestration.repl_memory.distillation.pipeline import DistillationPipeline
from orchestration.repl_memory.distillation.teachers import MockTeacher
from orchestration.repl_memory.skill_bank import SkillBank
from scripts.autopilot.skill_efficacy import (
    PrefilterGatedEfficacyResult,
    prefilter_and_gate_ev10a,
)
from src.autopilot_core.artifact_admission_prefilter import (
    AUTHORITATIVE_GATE,
    DEFAULT_PAIRED_SUITE_ROLLOUTS,
    EV10C_AUDIT_SCHEMA,
    CandidateArtifact,
    IsolatedPrefilterContext,
    PrefilterAdmissionTicket,
    PrefilterBatchSummary,
    PrefilterDecision,
    PrefilterRolloutResult,
    SingleArtifactAdmissionPrefilter,
    audit_record_to_decision,
    build_isolated_context,
    read_audit_log,
)


def _make_candidate(
    *,
    artifact_id: str = "art-001",
    kind: Any = "skill",
    content: str = "Verify edge cases before returning code.",
    originating_task_id: str = "task-fail-42",
    pre_artifact_baseline_rate: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> CandidateArtifact:
    return CandidateArtifact(
        artifact_id=artifact_id,
        kind=kind,
        content=content,
        originating_task_id=originating_task_id,
        pre_artifact_baseline_rate=pre_artifact_baseline_rate,
        metadata={} if metadata is None else metadata,
    )


def _sequence_runner(outcomes: list[bool], *, score: float | None = None):
    idx = 0

    def _run(ctx: IsolatedPrefilterContext) -> PrefilterRolloutResult:
        nonlocal idx
        passed = outcomes[idx]
        idx += 1
        return PrefilterRolloutResult(
            task_id=ctx.task_id,
            artifact_id=ctx.artifact_id,
            passed=passed,
            score=(1.0 if passed else 0.0) if score is None else score,
            elapsed_ms=12.5,
            error=None,
        )

    return _run


# ── Strict improvement & handoff boundary ───────────────────────────────────


@pytest.mark.parametrize("kind", ["skill", "insight", "prompt_fragment"])
def test_strict_improvement_zero_to_one_admitted_to_ev10a(kind):
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=1)
    candidate = _make_candidate(kind=kind, pre_artifact_baseline_rate=0.0)
    decision = prefilter.evaluate(candidate, _sequence_runner([True]))

    assert isinstance(decision, PrefilterDecision)
    assert decision.artifact_id == "art-001"
    assert decision.admitted_to_ev10a is True
    assert decision.candidate_success_rate == pytest.approx(1.0)
    assert decision.baseline_success_rate == pytest.approx(0.0)
    assert decision.delta == pytest.approx(1.0)
    assert decision.rollouts_executed == 1
    assert decision.isolated_context_enforced is True
    assert decision.authoritative_gate == AUTHORITATIVE_GATE == "EV-10a"

    ticket = decision.to_ev10a_ticket(candidate)
    assert isinstance(ticket, PrefilterAdmissionTicket)
    assert ticket.authoritative_gate == "EV-10a"
    assert ticket.deployment_approved is False
    assert ticket.requires_ev10a_paired_gate is True


def test_strict_improvement_noisy_multi_rollout_quarter_to_three_quarters():
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=4)
    candidate = _make_candidate(
        artifact_id="art-noisy",
        kind="insight",
        pre_artifact_baseline_rate=0.25,
    )
    decision = prefilter.evaluate(candidate, _sequence_runner([True, False, True, True]))

    assert decision.admitted_to_ev10a is True
    assert decision.candidate_success_rate == pytest.approx(0.75)
    assert decision.baseline_success_rate == pytest.approx(0.25)
    assert decision.delta == pytest.approx(0.50)
    assert decision.rollouts_executed == 4
    assert decision.authoritative_gate == "EV-10a"


# ── Ties and regressions fail closed ────────────────────────────────────────


@pytest.mark.parametrize(
    ("baseline", "outcomes", "expected_tag"),
    [
        (0.0, [False], "no_improvement_tie"),
        (0.5, [True, False], "no_improvement_tie"),
        (1.0, [True], "no_improvement_tie"),
        (0.5, [False, False], "regression"),
        (0.75, [True, False, True, False], "regression"),
    ],
)
def test_ties_and_regressions_rejected_fail_closed(baseline, outcomes, expected_tag):
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=len(outcomes))
    candidate = _make_candidate(pre_artifact_baseline_rate=baseline)
    decision = prefilter.evaluate(candidate, _sequence_runner(outcomes))

    assert decision.admitted_to_ev10a is False
    assert expected_tag in decision.reason
    assert decision.delta <= 0.0
    assert decision.rollouts_executed == len(outcomes)
    assert decision.authoritative_gate == "EV-10a"
    assert decision.to_ev10a_ticket(candidate) is None


def test_min_delta_threshold_rejects_insufficient_gain():
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=4, min_delta=0.30)
    candidate = _make_candidate(pre_artifact_baseline_rate=0.25)
    # 2/4 = 0.50 -> delta = +0.25 <= 0.30
    decision = prefilter.evaluate(candidate, _sequence_runner([True, False, True, False]))

    assert decision.admitted_to_ev10a is False
    assert "below_min_delta" in decision.reason


# ── Single-artifact context isolation ───────────────────────────────────────


def test_single_artifact_context_isolation_strips_cobundled_and_unrelated_tasks():
    observed_contexts: list[IsolatedPrefilterContext] = []

    def _inspecting_runner(ctx: IsolatedPrefilterContext) -> PrefilterRolloutResult:
        observed_contexts.append(ctx)
        return PrefilterRolloutResult(
            task_id=ctx.task_id,
            artifact_id=ctx.artifact_id,
            passed=True,
            score=1.0,
            elapsed_ms=5.0,
            error=None,
        )

    candidate = _make_candidate(
        artifact_id="art-solo",
        kind="prompt_fragment",
        content="Only include this prompt fragment.",
        originating_task_id="task-orig-99",
        pre_artifact_baseline_rate=0.0,
        metadata={
            "source": "prompt_forge",
            "co_bundled_artifacts": ["art-sneaky-1", "art-sneaky-2"],
            "stacked_artifacts": [{"id": "stacked"}],
            "skills": ["other-skill"],
            "unrelated_tasks": ["task-other-1", "task-other-2"],
            "eval_suites": ["math", "coder"],
        },
    )
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=1)
    decision = prefilter.evaluate(
        candidate,
        _inspecting_runner,
        extra_artifacts=["extra-bundled-artifact"],
        extra_tasks=["unrelated-task-77"],
    )

    assert decision.admitted_to_ev10a is True
    assert decision.isolated_context_enforced is True
    assert len(observed_contexts) == 1
    ctx = observed_contexts[0]
    assert ctx.artifacts == (("art-solo", "prompt_fragment", "Only include this prompt fragment."),)
    assert len(ctx.artifacts) == 1
    assert ctx.task_id == "task-orig-99"
    assert ctx.allowed_task_ids == ("task-orig-99",)
    assert ctx.sanitized_metadata == {"source": "prompt_forge"}
    assert set(ctx.stripped_extraneous_keys) == {
        "co_bundled_artifacts",
        "eval_suites",
        "extra_artifacts_arg",
        "extra_tasks_arg",
        "skills",
        "stacked_artifacts",
        "unrelated_tasks",
    }


def test_strict_reject_cobundled_metadata_blocks_at_zero_rollouts():
    called = 0

    def _runner(ctx: IsolatedPrefilterContext) -> PrefilterRolloutResult:
        nonlocal called
        called += 1
        return PrefilterRolloutResult(ctx.task_id, ctx.artifact_id, True, 1.0, 1.0)

    candidate = _make_candidate(metadata={"co_bundled_artifacts": ["other"]})
    prefilter = SingleArtifactAdmissionPrefilter(reject_if_extraneous_bundled=True)
    decision = prefilter.evaluate(candidate, _runner)

    assert called == 0
    assert decision.admitted_to_ev10a is False
    assert decision.rollouts_executed == 0
    assert "rejected_cobundled_artifacts" in decision.reason


def test_runner_task_or_artifact_mismatch_fails_closed():
    candidate = _make_candidate(artifact_id="art-1", originating_task_id="task-1")
    prefilter = SingleArtifactAdmissionPrefilter()

    wrong_task = prefilter.evaluate(
        candidate,
        lambda ctx: PrefilterRolloutResult("unrelated-task", ctx.artifact_id, True, 1.0, 2.0),
    )
    assert wrong_task.admitted_to_ev10a is False
    assert "rollout_task_mismatch" in wrong_task.reason

    wrong_artifact = prefilter.evaluate(
        candidate,
        lambda ctx: PrefilterRolloutResult(ctx.task_id, "other-artifact", True, 1.0, 2.0),
    )
    assert wrong_artifact.admitted_to_ev10a is False
    assert "rollout_artifact_mismatch" in wrong_artifact.reason


# ── Malformed inputs and rollout errors fail closed ─────────────────────────


@pytest.mark.parametrize(
    ("kwargs", "expected_reason"),
    [
        ({"artifact_id": "   "}, "missing_artifact_id"),
        ({"kind": "unknown_kind"}, "invalid_artifact_kind"),
        ({"content": "  \n "}, "empty_artifact_content"),
        ({"originating_task_id": ""}, "missing_originating_task_id"),
        ({"pre_artifact_baseline_rate": float("nan")}, "nonfinite_baseline_rate"),
        ({"pre_artifact_baseline_rate": float("inf")}, "nonfinite_baseline_rate"),
        ({"pre_artifact_baseline_rate": -0.1}, "out_of_range_baseline_rate"),
        ({"pre_artifact_baseline_rate": 1.2}, "out_of_range_baseline_rate"),
        ({"pre_artifact_baseline_rate": True}, "nonfinite_baseline_rate"),
        ({"metadata": ["not", "a", "mapping"]}, "invalid_metadata_type"),
    ],
)
def test_malformed_candidates_rejected_without_running_rollouts(kwargs, expected_reason):
    calls = 0

    def _runner(ctx: IsolatedPrefilterContext) -> PrefilterRolloutResult:
        nonlocal calls
        calls += 1
        return PrefilterRolloutResult(ctx.task_id, ctx.artifact_id, True, 1.0, 1.0)

    candidate = _make_candidate(**kwargs)
    prefilter = SingleArtifactAdmissionPrefilter()
    decision = prefilter.evaluate(candidate, _runner)

    assert calls == 0
    assert decision.rollouts_executed == 0
    assert decision.admitted_to_ev10a is False
    assert expected_reason in decision.reason
    with pytest.raises(ValueError):
        build_isolated_context(candidate)


def test_rollout_exception_or_error_field_or_nan_score_fails_closed():
    candidate = _make_candidate(pre_artifact_baseline_rate=0.0)
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=2)

    def _raising_runner(ctx: IsolatedPrefilterContext) -> PrefilterRolloutResult:
        raise RuntimeError("sandbox crashed")

    exc_dec = prefilter.evaluate(candidate, _raising_runner)
    assert exc_dec.admitted_to_ev10a is False
    assert "rollout_exception:RuntimeError:sandbox crashed" in exc_dec.reason
    assert exc_dec.rollouts_executed == 1

    # Even if passed=True, non-empty error must fail closed.
    err_dec = prefilter.evaluate(
        candidate,
        lambda ctx: PrefilterRolloutResult(ctx.task_id, ctx.artifact_id, True, 1.0, 4.0, error="verifier_timeout"),
    )
    assert err_dec.admitted_to_ev10a is False
    assert "rollout_error:verifier_timeout" in err_dec.reason

    # NaN score must fail closed.
    nan_score_dec = prefilter.evaluate(
        candidate,
        lambda ctx: PrefilterRolloutResult(ctx.task_id, ctx.artifact_id, True, float("nan"), 4.0),
    )
    assert nan_score_dec.admitted_to_ev10a is False
    assert "nonfinite_rollout_score" in nan_score_dec.reason

    # Wrong return type must fail closed.
    bad_type_dec = prefilter.evaluate(candidate, lambda ctx: {"passed": True})  # type: ignore[arg-type,return-value]
    assert bad_type_dec.admitted_to_ev10a is False
    assert "invalid_rollout_result_type" in bad_type_dec.reason


def test_invalid_n_rollouts_fails_closed():
    candidate = _make_candidate()
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=0)
    dec = prefilter.evaluate(candidate, _sequence_runner([True]))
    assert dec.admitted_to_ev10a is False
    assert "invalid_n_rollouts" in dec.reason


# ── Batch SkillsBench junk-rejection simulation ─────────────────────────────


def test_batch_skillsbench_junk_rejection_and_savings_telemetry():
    # 20 candidates: 15 net-negative / neutral junk + 5 genuine improvements.
    candidates: list[CandidateArtifact] = []
    expected_pass: dict[str, bool] = {}

    for i in range(15):
        aid = f"junk-{i:02d}"
        baseline = 0.0 if i < 10 else 0.5
        candidates.append(
            _make_candidate(
                artifact_id=aid,
                kind=("skill", "insight", "prompt_fragment")[i % 3],
                originating_task_id=f"fail-task-{i:02d}",
                pre_artifact_baseline_rate=baseline,
            )
        )
        expected_pass[aid] = False  # tie (0.0 -> 0.0) or regression (0.5 -> 0.0)

    for i in range(5):
        aid = f"good-{i:02d}"
        candidates.append(
            _make_candidate(
                artifact_id=aid,
                kind="skill",
                originating_task_id=f"fail-task-good-{i:02d}",
                pre_artifact_baseline_rate=0.0,
            )
        )
        expected_pass[aid] = True  # 0.0 -> 1.0

    def _batch_runner(ctx: IsolatedPrefilterContext) -> PrefilterRolloutResult:
        passed = expected_pass[ctx.artifact_id]
        return PrefilterRolloutResult(
            task_id=ctx.task_id,
            artifact_id=ctx.artifact_id,
            passed=passed,
            score=1.0 if passed else 0.0,
            elapsed_ms=10.0,
        )

    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=1)
    summary = prefilter.evaluate_batch(candidates, _batch_runner)

    assert isinstance(summary, PrefilterBatchSummary)
    assert summary.total_candidates == 20
    assert summary.admitted == 5
    assert summary.rejected == 15
    assert summary.rejection_rate == pytest.approx(0.75)
    assert summary.rollouts_executed == 20
    assert summary.paired_suite_rollouts_per_candidate == DEFAULT_PAIRED_SUITE_ROLLOUTS
    assert summary.full_suite_rollouts_avoided == 15 * DEFAULT_PAIRED_SUITE_ROLLOUTS
    assert summary.net_rollouts_saved == (15 * DEFAULT_PAIRED_SUITE_ROLLOUTS) - 20
    assert len(summary.admitted_artifact_ids) == 5
    assert len(summary.rejected_artifact_ids) == 15
    assert summary.authoritative_gate == "EV-10a"


# ── JSONL audit log schema round-trip ───────────────────────────────────────


def test_audit_log_jsonl_schema_round_trip(tmp_path: Path):
    audit_path = tmp_path / "ev10c_audit.jsonl"
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=1, audit_log_path=audit_path)

    c_admit = _make_candidate(
        artifact_id="art-admit",
        kind="skill",
        originating_task_id="task-a",
        pre_artifact_baseline_rate=0.0,
        metadata={"co_bundled_artifacts": ["junk"]},
    )
    c_tie = _make_candidate(
        artifact_id="art-tie",
        kind="insight",
        originating_task_id="task-b",
        pre_artifact_baseline_rate=0.0,
    )
    c_nan = _make_candidate(
        artifact_id="art-nan",
        kind="prompt_fragment",
        originating_task_id="task-c",
        pre_artifact_baseline_rate=float("nan"),
    )

    d1 = prefilter.evaluate(c_admit, _sequence_runner([True]))
    d2 = prefilter.evaluate(c_tie, _sequence_runner([False]))
    d3 = prefilter.evaluate(c_nan, _sequence_runner([True]))

    raw_lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 3
    for line in raw_lines:
        # Strict JSON (no NaN/Infinity literals).
        parsed = json.loads(line)
        assert parsed["schema"] == EV10C_AUDIT_SCHEMA

    records = read_audit_log(audit_path)
    assert len(records) == 3
    assert records[0]["stripped_extraneous_keys"] == ["co_bundled_artifacts"]
    assert len(records[0]["content_sha256"]) == 64
    assert records[0]["rollout_results"][0]["passed"] is True

    rt1 = audit_record_to_decision(records[0])
    rt2 = audit_record_to_decision(records[1])
    rt3 = audit_record_to_decision(records[2])

    assert rt1 == d1
    assert rt2 == d2
    assert rt3.artifact_id == d3.artifact_id
    assert rt3.admitted_to_ev10a is False
    assert math.isnan(rt3.baseline_success_rate)
    assert math.isnan(rt3.delta)


# ── Integration hooks (skill_efficacy EV-10a bridge + DistillationPipeline) ─


def test_skill_efficacy_ev10c_to_ev10a_bridge():
    c_junk = _make_candidate(artifact_id="junk", pre_artifact_baseline_rate=0.0)
    ev10c_rejected = prefilter_and_gate_ev10a(
        c_junk,
        _sequence_runner([False]),
        without_artifact={"math": 0.5, "coder": 0.5},
        with_artifact={"math": 0.9, "coder": 0.9},
    )
    assert isinstance(ev10c_rejected, PrefilterGatedEfficacyResult)
    assert ev10c_rejected.accepted is False
    assert ev10c_rejected.ev10a_skipped is True
    assert ev10c_rejected.ev10a_verdict is None

    # Passing EV-10c WITHOUT EV-10a suite results stays non-authoritative (awaiting_ev10a=True).
    c_good = _make_candidate(artifact_id="good", pre_artifact_baseline_rate=0.0)
    awaiting = prefilter_and_gate_ev10a(c_good, _sequence_runner([True]))
    assert awaiting.prefilter_decision.admitted_to_ev10a is True
    assert awaiting.accepted is False
    assert awaiting.awaiting_ev10a is True
    assert awaiting.ev10a_verdict is None

    # Passing EV-10c can STILL be rejected by EV-10a per-suite negative-delta guard!
    ev10a_rejected = prefilter_and_gate_ev10a(
        c_good,
        _sequence_runner([True]),
        without_artifact={"math": 0.4, "web": 0.6},
        with_artifact={"math": 0.9, "web": 0.1},
    )
    assert ev10a_rejected.prefilter_decision.admitted_to_ev10a is True
    assert ev10a_rejected.ev10a_skipped is False
    assert ev10a_rejected.ev10a_verdict is not None
    assert ev10a_rejected.ev10a_verdict.accept is False
    assert ev10a_rejected.accepted is False

    # Passing both EV-10c and EV-10a accepts cleanly.
    both_pass = prefilter_and_gate_ev10a(
        c_good,
        _sequence_runner([True]),
        without_artifact={"math": 0.5, "web": 0.5},
        with_artifact={"math": 0.7, "web": 0.6},
    )
    assert both_pass.accepted is True
    assert both_pass.ev10a_verdict is not None
    assert both_pass.ev10a_verdict.accept is True


def test_distillation_pipeline_optional_prefilter_hook(tmp_path: Path):
    bank = SkillBank(db_path=tmp_path / "skills.db", faiss_path=tmp_path, embedding_dim=128)
    teacher_resp = json.dumps(
        [
            {
                "title": "Good Skill",
                "skill_type": "failure_lesson",
                "principle": "Check inputs before dividing.",
                "when_to_apply": "arithmetic tasks",
                "task_types": ["math"],
                "source_outcome": "failure",
            },
            {
                "title": "Junk Skill",
                "skill_type": "failure_lesson",
                "principle": "Always guess randomly.",
                "when_to_apply": "arithmetic tasks",
                "task_types": ["math"],
                "source_outcome": "failure",
            },
        ]
    )
    prefilter = SingleArtifactAdmissionPrefilter(n_rollouts=1)

    def _distill_prefilter(skill):
        cand = CandidateArtifact(
            artifact_id=skill.id,
            kind="skill",
            content=skill.principle,
            originating_task_id=skill.source_trajectory_ids[0] if skill.source_trajectory_ids else "",
            pre_artifact_baseline_rate=0.0,
        )
        return prefilter.evaluate(
            cand,
            lambda ctx: PrefilterRolloutResult(
                task_id=ctx.task_id,
                artifact_id=ctx.artifact_id,
                passed=("Check inputs" in ctx.artifact_content),
                score=1.0 if "Check inputs" in ctx.artifact_content else 0.0,
                elapsed_ms=3.0,
            ),
        )

    pipeline = DistillationPipeline(
        teacher=MockTeacher(responses=[teacher_resp]),
        skill_bank=bank,
        admission_prefilter=_distill_prefilter,
    )
    report = asyncio.run(
        pipeline.run([{"task_id": "orig-fail-1", "task_type": "math", "outcome": "failure"}])
    )

    assert report.skills_proposed == 2
    assert report.skills_stored == 1
    assert report.skills_rejected == 1
    stored = bank.get_skills(skill_type="failure_lesson")
    assert len(stored) == 1
    assert stored[0].title == "Good Skill"
