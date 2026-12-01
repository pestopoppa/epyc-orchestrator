"""Unit tests for HG-2 (verifier-disagreement rule) and HG-3 (SafetyGate-aligned protected actions).

Zero inference. All SQLite EscalationSink checks use isolated ``tmp_path`` DBs.

Coverage:
  HG-2:
    * Explicit deterministic classification of conclusive vs. inconclusive gates
    * Complete 4-quadrant truth table (approve/reject x conclusive/inconclusive pass/fail)
    * Mechanical RD-3 ``fa_candidate`` / ``fr_candidate`` emission preserved on escalation
    * Inconclusive conflicts stay with the reviewer (no escalation, structured disposition)
    * Edge cases: missing/empty/abstained/timed-out/error/mixed/same-criterion conflict
    * End-to-end ``ArchitectReviewService`` + ``reduce_decision`` + ``EscalationSink``
  HG-3:
    * All 5 canonical protected-action classes (deploy, baseline_change,
      measurement_adjacent_edits, protected_branch_merges, db_migrations)
    * Negative controls (normal non-protected edits, feature branches, read-only SQL/git)
    * Mandatory escalation / SafetyGate fail-closed hold (never silent auto-approval)
    * Structural zero-drift alignment proving ``SafetyGate``, ``policy_reducer``,
      ``ArchitectReviewService``, and ``src.autopilot_core.protected_actions`` share
      the exact canonical definitions by object identity, digest, and behavior.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "scripts" / "autopilot"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.autopilot import safety_gate as sg  # noqa: E402
from scripts.autopilot.safety_gate import (  # noqa: E402
    SafetyGate,
    protected_action_leg,
    protected_action_verdict,
)
from src.autopilot_core import protected_actions as pa  # noqa: E402
from src.proactive_delegation import policy_reducer as pr  # noqa: E402
from src.proactive_delegation.escalation_sink import (  # noqa: E402
    ESCALATION_REASONS,
    EscalationSink,
)
from src.proactive_delegation.policy_reducer import (  # noqa: E402
    CONCLUSIVE_GATE_TYPES,
    FA_CANDIDATE,
    FR_CANDIDATE,
    INCONCLUSIVE_GATE_TYPES,
    PROTECTED_ACTION_CLASSES,
    PROTECTED_ACTION_ESCALATION_REASON,
    PROTECTED_ACTION_NAMES,
    PROTECTED_ACTION_REGISTRY,
    VERIFIER_DISAGREEMENT_ESCALATION_REASON,
    AssuranceProfile,
    CalibrationSnapshot,
    DisagreementDisposition,
    PolicyAction,
    ProtectedActionClass,
    classify_gate_conclusiveness,
    classify_protected_action,
    evaluate_protected_action_gate,
    evaluate_verifier_disagreement,
    protected_action_contract_digest,
    reduce_decision,
)
from src.proactive_delegation.review_service import (  # noqa: E402
    CAT_REVIEW_DECISION,
    CAT_REVIEW_ESCALATION,
    ArchitectReviewService,
)
from src.proactive_delegation.types import ArchitectReview, ReviewDecision  # noqa: E402


# ─── Helpers ─────────────────────────────────────────────────────────────────


class _StubPrimitives:
    def llm_call(self, prompt: str, role: str | None = None, n_tokens: int | None = None, **kw: Any) -> str:
        return ""


def _capturing_service(**kw: Any) -> tuple[ArchitectReviewService, list[Any]]:
    events: list[Any] = []
    kw["trace_sink"] = events.append
    return ArchitectReviewService(_StubPrimitives(), **kw), events


def _review(
    decision: ReviewDecision = ReviewDecision.APPROVE,
    *,
    subtask_id: str = "S-hg",
    approved_output: str | None = "candidate-output",
    tripwire: bool = False,
    evidence: list[dict[str, Any]] | None = None,
) -> ArchitectReview:
    return ArchitectReview(
        subtask_id=subtask_id,
        decision=decision,
        approved_output=approved_output if decision is ReviewDecision.APPROVE else None,
        tripwire=tripwire,
        evidence=evidence or [],
    )


def _conclusive_check(
    outcome: str = "pass",
    *,
    check_id: str = "unit_tests",
    kind: str = "test",
    criterion_id: str = "functional_correctness",
    certificate: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    chk: dict[str, Any] = {
        "check_id": check_id,
        "criterion_id": criterion_id,
        "kind": kind,
        "outcome": outcome,
        "required": True,
    }
    if outcome == "fail":
        chk["certificate"] = certificate or {
            "type": "failing_assertion",
            "payload": f"{check_id} failed deterministically",
        }
    chk.update(extra)
    return chk


def _inconclusive_check(
    outcome: str = "fail",
    *,
    check_id: str = "heuristic_lint",
    kind: str = "lint",
    criterion_id: str = "style_quality",
    **extra: Any,
) -> dict[str, Any]:
    chk: dict[str, Any] = {
        "check_id": check_id,
        "criterion_id": criterion_id,
        "kind": kind,
        "outcome": outcome,
        "required": False,
    }
    chk.update(extra)
    return chk


def _profile() -> AssuranceProfile:
    return AssuranceProfile.from_dict(
        {
            "profile_id": "hg-test:v1",
            "domain": "software_engineering",
            "risk_class": "high",
            "criteria": {
                "functional_correctness": {"severity": "critical", "mandatory": True},
                "style_quality": {"severity": "low", "mandatory": False},
            },
            "policy": {
                "evidence_budget_exhausted": "fail_closed",
                "max_review_rounds": 2,
                "max_evidence_rounds": 2,
                "max_reviewer_risk": 0.05,
            },
        }
    )


_AUTHORIZED = CalibrationSnapshot(
    cohort_id="hg-cohort", sample_count=200, estimated_error_rate=0.01, upper_risk_bound=0.03
)


# ══════════════════════════════════════════════════════════════════════════════
# HG-2: Gate Conclusiveness Classification
# ══════════════════════════════════════════════════════════════════════════════


class TestHG2GateConclusivenessClassifier:
    @pytest.mark.parametrize(
        "check",
        [
            {"check_id": "pytest_unit", "kind": "test", "outcome": "fail"},
            {"check_id": "unit", "kind": "gate", "outcome": "pass"},
            {"check_id": "mypy_strict", "kind": "typecheck", "outcome": "fail"},
            {"check_id": "typecheck", "kind": "gate", "outcome": "pass"},
            {"check_id": "gcc_build", "kind": "build", "outcome": "fail"},
            {"check_id": "compiler", "gate_type": "compiler", "outcome": "fail"},
            {"check_id": "api_schema", "kind": "constraint_check", "outcome": "fail"},
            {"check_id": "jsonschema_contract", "gate_type": "schema", "outcome": "pass"},
            {"check_id": "sandbox_ast", "gate_type": "security", "outcome": "fail"},
            {"check_id": "sandbox_guard", "kind": "gate", "outcome": "fail"},
            {"check_id": "exact_math", "kind": "math_check", "outcome": "pass"},
            {"check_id": "formal_z3", "gate_type": "proof", "outcome": "pass"},
            {"check_id": "c_explicit", "kind": "lint", "outcome": "fail", "conclusive": True},
        ],
    )
    def test_conclusive_gate_types_classified_conclusive(self, check: dict[str, Any]) -> None:
        cls = classify_gate_conclusiveness(check)
        assert cls.conclusive is True, cls
        assert cls.outcome in ("pass", "fail")

    @pytest.mark.parametrize(
        "check",
        [
            {"check_id": "ruff_warn", "kind": "lint", "outcome": "fail"},
            {"check_id": "lint", "kind": "gate", "outcome": "fail"},
            {"check_id": "format", "kind": "gate", "outcome": "fail"},
            {"check_id": "style_hint_1", "gate_type": "style_hint", "outcome": "fail"},
            {"check_id": "soft_rubric", "gate_type": "soft_score", "outcome": "pass"},
            {"check_id": "judge_score", "kind": "scorer", "outcome": "fail"},
            {"check_id": "llm_eval", "gate_type": "llm_judge", "outcome": "pass"},
            {"check_id": "low_conf_gate", "kind": "gate", "outcome": "fail", "confidence": 0.42},
            {"check_id": "flagged_low", "kind": "test", "outcome": "fail", "low_confidence": True},
            {"check_id": "advisory_check", "kind": "test", "outcome": "fail", "advisory": True},
            {"check_id": "flaky_suite", "kind": "test", "outcome": "fail", "deterministic": False},
            {"check_id": "timed_out_unit", "kind": "test", "outcome": "fail", "execution_status": "timeout"},
            {"check_id": "crashed_unit", "kind": "test", "outcome": "fail", "execution_status": "error"},
            {"check_id": "unavail_unit", "kind": "test", "outcome": "pass", "execution_status": "unavailable"},
            {"check_id": "abstained_chk", "kind": "test", "outcome": "inconclusive", "inconclusive_reason": "abstained"},
            {"check_id": "abstained_flag", "kind": "test", "outcome": "pass", "abstained": True},
            {"check_id": "timed_out_flag", "kind": "test", "outcome": "fail", "timed_out": True},
            {"check_id": "explicit_false", "kind": "test", "outcome": "fail", "conclusive": False},
            {"check_id": "optional_gate", "kind": "gate", "outcome": "fail", "required": False},
            {"check_id": "unknown_heuristic", "kind": "subjective_vibe", "outcome": "fail"},
        ],
    )
    def test_inconclusive_gate_types_classified_inconclusive(self, check: dict[str, Any]) -> None:
        cls = classify_gate_conclusiveness(check)
        assert cls.conclusive is False, cls

    def test_conclusive_and_inconclusive_vocabularies_are_disjoint(self) -> None:
        assert CONCLUSIVE_GATE_TYPES.isdisjoint(INCONCLUSIVE_GATE_TYPES)

    def test_authority_directionality_respected(self) -> None:
        # sound_refutation FAIL is conclusive, PASS proves nothing (inconclusive).
        fail_sr = classify_gate_conclusiveness(
            {"check_id": "sr", "kind": "gate", "outcome": "fail", "authority": {"class": "sound_refutation"}}
        )
        pass_sr = classify_gate_conclusiveness(
            {"check_id": "sr", "kind": "gate", "outcome": "pass", "authority": {"class": "sound_refutation"}}
        )
        assert fail_sr.conclusive is True
        assert pass_sr.conclusive is False

        # sound_acceptance PASS is conclusive, FAIL may be incomplete (inconclusive).
        pass_sa = classify_gate_conclusiveness(
            {"check_id": "sa", "kind": "gate", "outcome": "pass", "authority": {"class": "sound_acceptance"}}
        )
        fail_sa = classify_gate_conclusiveness(
            {"check_id": "sa", "kind": "gate", "outcome": "fail", "authority": {"class": "sound_acceptance"}}
        )
        assert pass_sa.conclusive is True
        assert fail_sa.conclusive is False

        # heuristic_static is NEVER conclusive.
        heur = classify_gate_conclusiveness(
            {"check_id": "h", "kind": "test", "outcome": "fail", "authority": {"class": "heuristic_static"}}
        )
        assert heur.conclusive is False


# ══════════════════════════════════════════════════════════════════════════════
# HG-2: Complete 4-Quadrant Truth Table + Edge Cases
# ══════════════════════════════════════════════════════════════════════════════


class TestHG2VerifierDisagreementTruthTable:
    # ── Conclusive quadrants ─────────────────────────────────────────────────

    def test_quadrant_approve_vs_conclusive_fail_escalates_with_fa_candidate(self) -> None:
        res = evaluate_verifier_disagreement(
            _review(ReviewDecision.APPROVE),
            {"report_id": "R-fa", "checks": [_conclusive_check("fail", check_id="unit_tests")]},
        )
        assert res.disposition is DisagreementDisposition.ESCALATE
        assert res.should_escalate is True
        assert res.disagreement_event == FA_CANDIDATE
        assert res.escalation_reason == VERIFIER_DISAGREEMENT_ESCALATION_REASON
        assert res.policy_action is PolicyAction.ESCALATE
        assert res.effective_decision == "escalate"
        assert res.has_conclusive_conflict is True
        assert len(res.conflicting_conclusive_checks) == 1
        assert "FA_CANDIDATE" in res.reason_codes

    def test_quadrant_approve_vs_conclusive_pass_agrees_no_escalation(self) -> None:
        res = evaluate_verifier_disagreement(
            _review(ReviewDecision.APPROVE),
            {"report_id": "R-ap", "checks": [_conclusive_check("pass", check_id="unit_tests")]},
        )
        assert res.disposition is DisagreementDisposition.AGREE
        assert res.should_escalate is False
        assert res.disagreement_event is None
        assert res.escalation_reason is None
        assert res.policy_action is PolicyAction.CONTINUE
        assert res.effective_decision == "approve"
        assert res.has_conclusive_conflict is False

    @pytest.mark.parametrize("decision", [ReviewDecision.REJECT, ReviewDecision.REJECT_TO_EMPTY])
    def test_quadrant_reject_vs_conclusive_pass_escalates_with_fr_candidate(
        self, decision: ReviewDecision
    ) -> None:
        res = evaluate_verifier_disagreement(
            _review(decision),
            {"report_id": "R-fr", "checks": [_conclusive_check("pass", check_id="typecheck", kind="typecheck")]},
        )
        assert res.disposition is DisagreementDisposition.ESCALATE
        assert res.should_escalate is True
        assert res.disagreement_event == FR_CANDIDATE
        assert res.escalation_reason == VERIFIER_DISAGREEMENT_ESCALATION_REASON
        assert res.policy_action is PolicyAction.ESCALATE
        assert res.effective_decision == "escalate"
        assert res.has_conclusive_conflict is True
        assert "FR_CANDIDATE" in res.reason_codes

    @pytest.mark.parametrize("decision", [ReviewDecision.REJECT, ReviewDecision.REJECT_TO_EMPTY])
    def test_quadrant_reject_vs_conclusive_fail_agrees_no_escalation(
        self, decision: ReviewDecision
    ) -> None:
        res = evaluate_verifier_disagreement(
            _review(decision),
            {"report_id": "R-rf", "checks": [_conclusive_check("fail", check_id="sandbox", kind="security")]},
        )
        assert res.disposition is DisagreementDisposition.AGREE
        assert res.should_escalate is False
        assert res.disagreement_event is None
        assert res.policy_action is PolicyAction.REPLAN
        assert res.effective_decision == decision.value
        assert res.has_conclusive_conflict is False

    # ── Inconclusive quadrants (stay with reviewer) ──────────────────────────

    def test_quadrant_approve_vs_inconclusive_fail_stays_with_reviewer(self) -> None:
        res = evaluate_verifier_disagreement(
            _review(ReviewDecision.APPROVE),
            {
                "report_id": "R-if",
                "checks": [
                    _inconclusive_check("fail", check_id="ruff_style_hint", kind="lint"),
                    _inconclusive_check("fail", check_id="soft_rubric", kind="soft_score"),
                ],
            },
        )
        assert res.disposition is DisagreementDisposition.STAY_WITH_REVIEWER
        assert res.should_escalate is False
        assert res.disagreement_event is None
        assert res.escalation_reason is None
        assert res.effective_decision == "approve"
        assert res.has_conclusive_conflict is False
        assert res.has_inconclusive_disagreement is True
        assert len(res.conflicting_inconclusive_checks) == 2

    def test_quadrant_approve_vs_inconclusive_pass_stays_with_reviewer(self) -> None:
        res = evaluate_verifier_disagreement(
            _review(ReviewDecision.APPROVE),
            {"report_id": "R-ip", "checks": [_inconclusive_check("pass", check_id="soft_score", kind="scorer")]},
        )
        assert res.disposition is DisagreementDisposition.STAY_WITH_REVIEWER
        assert res.should_escalate is False
        assert res.disagreement_event is None
        assert res.effective_decision == "approve"
        assert res.has_inconclusive_disagreement is False

    @pytest.mark.parametrize("decision", [ReviewDecision.REJECT, ReviewDecision.REJECT_TO_EMPTY])
    def test_quadrant_reject_vs_inconclusive_pass_stays_with_reviewer(
        self, decision: ReviewDecision
    ) -> None:
        res = evaluate_verifier_disagreement(
            _review(decision),
            {"report_id": "R-rip", "checks": [_inconclusive_check("pass", check_id="style_lint", kind="lint")]},
        )
        assert res.disposition is DisagreementDisposition.STAY_WITH_REVIEWER
        assert res.should_escalate is False
        assert res.disagreement_event is None
        assert res.escalation_reason is None
        assert res.effective_decision == decision.value
        assert res.has_conclusive_conflict is False
        assert res.has_inconclusive_disagreement is True
        assert len(res.conflicting_inconclusive_checks) == 1

    def test_quadrant_reject_vs_inconclusive_fail_stays_with_reviewer(self) -> None:
        res = evaluate_verifier_disagreement(
            _review(ReviewDecision.REJECT),
            {"report_id": "R-rif", "checks": [_inconclusive_check("fail", check_id="style_hint", kind="style_hint")]},
        )
        assert res.disposition is DisagreementDisposition.STAY_WITH_REVIEWER
        assert res.should_escalate is False
        assert res.disagreement_event is None
        assert res.effective_decision == "reject"
        assert res.has_inconclusive_disagreement is False

    # ── Edge cases: missing, abstained, timed-out, mixed gates ───────────────

    @pytest.mark.parametrize("verification", [None, {}, {"checks": []}, []])
    @pytest.mark.parametrize("decision", [ReviewDecision.APPROVE, ReviewDecision.REJECT])
    def test_missing_or_empty_verification_stays_with_reviewer(
        self, verification: Any, decision: ReviewDecision
    ) -> None:
        res = evaluate_verifier_disagreement(_review(decision), verification)
        assert res.disposition is DisagreementDisposition.STAY_WITH_REVIEWER
        assert res.should_escalate is False
        assert res.disagreement_event is None
        assert res.effective_decision == decision.value

    def test_abstained_and_timed_out_gates_stay_with_reviewer(self) -> None:
        report = {
            "checks": [
                {"check_id": "z3_solver", "kind": "constraint_check", "outcome": "inconclusive", "inconclusive_reason": "abstained"},
                {"check_id": "unit", "kind": "test", "outcome": "fail", "execution_status": "timeout"},
                {"check_id": "typecheck", "kind": "typecheck", "outcome": "pass", "execution_status": "error"},
            ]
        }
        for dec in (ReviewDecision.APPROVE, ReviewDecision.REJECT):
            res = evaluate_verifier_disagreement(_review(dec), report)
            assert res.disposition is DisagreementDisposition.STAY_WITH_REVIEWER
            assert res.should_escalate is False
            assert res.disagreement_event is None
            assert len(res.undecided_checks) == 3

    def test_mixed_gates_approve_any_conclusive_fail_escalates(self) -> None:
        report = {
            "checks": [
                _conclusive_check("pass", check_id="typecheck", kind="typecheck", criterion_id="typing"),
                _conclusive_check("fail", check_id="unit", kind="test", criterion_id="tests"),
                _inconclusive_check("pass", check_id="lint", kind="lint", criterion_id="style"),
                {"check_id": "slow_check", "kind": "test", "outcome": "inconclusive", "inconclusive_reason": "timeout"},
            ]
        }
        res = evaluate_verifier_disagreement(_review(ReviewDecision.APPROVE), report)
        assert res.disposition is DisagreementDisposition.ESCALATE
        assert res.should_escalate is True
        assert res.disagreement_event == FA_CANDIDATE
        assert [c.check_id for c in res.conflicting_conclusive_checks] == ["unit"]

    def test_mixed_gates_reject_conclusive_pass_plus_inconclusive_lint_fail_escalates(self) -> None:
        report = {
            "checks": [
                _conclusive_check("pass", check_id="unit", kind="test", criterion_id="tests"),
                _inconclusive_check("fail", check_id="lint_warn", kind="lint", criterion_id="style"),
                {"check_id": "z3", "kind": "constraint_check", "outcome": "inconclusive", "inconclusive_reason": "abstained"},
            ]
        }
        res = evaluate_verifier_disagreement(_review(ReviewDecision.REJECT), report)
        assert res.disposition is DisagreementDisposition.ESCALATE
        assert res.should_escalate is True
        assert res.disagreement_event == FR_CANDIDATE
        assert [c.check_id for c in res.conflicting_conclusive_checks] == ["unit"]

    def test_mixed_gates_reject_justified_by_conclusive_fail_alongside_other_conclusive_pass(self) -> None:
        report = {
            "checks": [
                _conclusive_check("pass", check_id="typecheck", kind="typecheck", criterion_id="typing"),
                _conclusive_check("fail", check_id="unit", kind="test", criterion_id="tests"),
            ]
        }
        res = evaluate_verifier_disagreement(_review(ReviewDecision.REJECT), report)
        assert res.disposition is DisagreementDisposition.AGREE
        assert res.should_escalate is False
        assert res.disagreement_event is None

    def test_same_criterion_conclusive_pass_and_fail_escalates_authoritative_conflict(self) -> None:
        report = {
            "checks": [
                _conclusive_check("pass", check_id="verifier_a", kind="test", criterion_id="functional_correctness"),
                _conclusive_check("fail", check_id="verifier_b", kind="schema", criterion_id="functional_correctness"),
            ]
        }
        res = evaluate_verifier_disagreement(_review(ReviewDecision.APPROVE), report)
        assert res.disposition is DisagreementDisposition.ESCALATE
        assert res.should_escalate is True
        assert res.escalation_reason == "CONFLICTING_AUTHORITATIVE_EVIDENCE"
        assert res.disagreement_event == FA_CANDIDATE

    def test_replay_determinism_and_serialization(self) -> None:
        review = _review(ReviewDecision.APPROVE)
        report = {"checks": [_conclusive_check("fail"), _inconclusive_check("fail")]}
        a = evaluate_verifier_disagreement(review, report)
        b = evaluate_verifier_disagreement(review, report)
        assert a == b
        payload = a.to_dict()
        assert payload["disposition"] == "escalate"
        assert payload["disagreement_event"] == FA_CANDIDATE
        assert json.loads(json.dumps(payload)) == payload


# ══════════════════════════════════════════════════════════════════════════════
# HG-2: Service, Reducer, and Durable EscalationSink Integration
# ══════════════════════════════════════════════════════════════════════════════


class TestHG2ReviewServiceAndReducerWiring:
    def test_service_conclusive_fa_conflict_escalates_emits_rd3_and_persists_sink(
        self, tmp_path: Path
    ) -> None:
        svc, events = _capturing_service()
        sink = EscalationSink(tmp_path / "events.sqlite")
        try:
            review = _review(ReviewDecision.APPROVE)
            report = {"report_id": "R-100", "checks": [_conclusive_check("fail", check_id="unit")]}
            adjusted, result = svc.apply_verifier_disagreement(
                review, report, escalation_sink=sink, session_id="sess-1"
            )
            assert adjusted.decision is ReviewDecision.ESCALATE
            assert adjusted.approved_output is None
            assert any(e.get("kind") == "gate_result" for e in adjusted.evidence)
            assert result.disagreement_event == FA_CANDIDATE
            assert any(ev.category == FA_CANDIDATE for ev in events)
            assert any(ev.category == CAT_REVIEW_ESCALATION for ev in events)
            opens = sink.open_escalations()
            assert len(opens) == 1
            assert opens[0]["reason_code"] == VERIFIER_DISAGREEMENT_ESCALATION_REASON
            assert opens[0]["subject"]["disagreement_event"] == FA_CANDIDATE
            assert sink.integrity_check() == []
        finally:
            sink.close()

    def test_service_conclusive_fr_conflict_escalates_emits_rd3_and_clears_tripwire(
        self, tmp_path: Path
    ) -> None:
        svc, events = _capturing_service()
        sink = EscalationSink(tmp_path / "events.sqlite")
        try:
            review = _review(ReviewDecision.REJECT, tripwire=True)
            report = {"report_id": "R-101", "checks": [_conclusive_check("pass", check_id="unit")]}
            adjusted, result = svc.apply_verifier_disagreement(
                review, report, escalation_sink=sink
            )
            assert adjusted.decision is ReviewDecision.ESCALATE
            assert adjusted.tripwire is False
            assert result.disagreement_event == FR_CANDIDATE
            assert any(ev.category == FR_CANDIDATE for ev in events)
            assert any(ev.category == CAT_REVIEW_ESCALATION for ev in events)
            assert len(sink.open_escalations()) == 1
        finally:
            sink.close()

    def test_service_inconclusive_conflict_stays_with_reviewer_and_no_sink_row(
        self, tmp_path: Path
    ) -> None:
        svc, events = _capturing_service()
        sink = EscalationSink(tmp_path / "events.sqlite")
        try:
            review = _review(ReviewDecision.APPROVE)
            report = {"report_id": "R-102", "checks": [_inconclusive_check("fail", check_id="lint")]}
            out, result = svc.apply_verifier_disagreement(review, report, escalation_sink=sink)
            assert out is review
            assert out.decision is ReviewDecision.APPROVE
            assert result.disposition is DisagreementDisposition.STAY_WITH_REVIEWER
            assert not any(ev.category in (FA_CANDIDATE, FR_CANDIDATE, CAT_REVIEW_ESCALATION) for ev in events)
            assert any(
                ev.category == CAT_REVIEW_DECISION and ev.status == "inconclusive_disagreement"
                for ev in events
            )
            assert sink.open_escalations() == []
        finally:
            sink.close()

    def test_shadow_decide_opt_in_hg2_vs_default_legacy_compat(self) -> None:
        # Default shadow_decide preserves legacy RD-3 REQUEST_EVIDENCE byte-identically.
        svc_default, _ = _capturing_service(warn_only=False)
        report = {"report_id": "R-103", "checks": [_conclusive_check("fail", check_id="unit")]}
        legacy_art = svc_default.shadow_decide(_review(ReviewDecision.APPROVE), verification_report=report)
        assert legacy_art["decision"] == "request_evidence"
        assert "verifier_disagreement" not in legacy_art

        # Opt-in HG-2 escalates on conclusive conflict and records structured disagreement.
        svc_hg2, events_hg2 = _capturing_service(warn_only=False)
        hg2_art = svc_hg2.shadow_decide(
            _review(ReviewDecision.APPROVE),
            verification_report=report,
            use_verifier_disagreement_rule=True,
        )
        assert hg2_art["decision"] == "escalate"
        assert hg2_art["verifier_disagreement"]["disagreement_event"] == FA_CANDIDATE
        assert any(ev.category == FA_CANDIDATE for ev in events_hg2)
        assert sum(1 for ev in events_hg2 if ev.category == CAT_REVIEW_ESCALATION) == 1

    def test_reduce_decision_enforce_verifier_disagreement_flag(self) -> None:
        prof = _profile()
        conclusive_fail = {
            "checks": [
                {
                    "check_id": "unit",
                    "criterion_id": "functional_correctness",
                    "kind": "test",
                    "outcome": "fail",
                    "logical_status": "fail",
                    "execution_status": "ok",
                    "severity": "critical",
                    "authority": {"class": "sound_refutation"},
                    "required": True,
                }
            ]
        }
        # Default False preserves CP1 Step-1 REPLAN behavior.
        legacy = reduce_decision(
            None, conclusive_fail, _review(ReviewDecision.APPROVE), prof, _AUTHORIZED
        )
        assert legacy.action is PolicyAction.REPLAN

        # Opt-in True enforces HG-2: APPROVE vs conclusive FAIL -> ESCALATE with FA_CANDIDATE.
        escalated = reduce_decision(
            None,
            conclusive_fail,
            _review(ReviewDecision.APPROVE),
            prof,
            _AUTHORIZED,
            enforce_verifier_disagreement=True,
        )
        assert escalated.action is PolicyAction.ESCALATE
        assert VERIFIER_DISAGREEMENT_ESCALATION_REASON in escalated.reason_codes
        assert "FA_CANDIDATE" in escalated.reason_codes


# ══════════════════════════════════════════════════════════════════════════════
# HG-3: Canonical Protected-Action List (All 5 Classes + Negative Controls)
# ══════════════════════════════════════════════════════════════════════════════


class TestHG3ProtectedActionClassification:
    def test_canonical_registry_covers_exact_five_classes(self) -> None:
        expected = frozenset(
            {
                "deploy",
                "baseline_change",
                "measurement_adjacent_edits",
                "protected_branch_merges",
                "db_migrations",
            }
        )
        assert PROTECTED_ACTION_NAMES == expected
        assert set(PROTECTED_ACTION_REGISTRY.keys()) == PROTECTED_ACTION_CLASSES
        assert len(PROTECTED_ACTION_REGISTRY) == 5
        for cls, spec in PROTECTED_ACTION_REGISTRY.items():
            assert spec.action_class is cls
            assert spec.requires_human_gate is True
            assert spec.safety_gate_hold is True
            assert spec.escalation_reason == PROTECTED_ACTION_ESCALATION_REASON

    @pytest.mark.parametrize(
        ("payload", "expected_class"),
        [
            # 1. deploy
            ({"action_type": "deploy"}, ProtectedActionClass.DEPLOY),
            ({"action_type": "kernel_promote"}, ProtectedActionClass.DEPLOY),
            ({"paths": ["kernels/production/cpu/llama-server"]}, ProtectedActionClass.DEPLOY),
            ({"paths": ["/workspace/kernels/production/gpu/libggml-hip.so"]}, ProtectedActionClass.DEPLOY),
            ({"paths": ["scripts/server/orchestrator_stack.py"]}, ProtectedActionClass.DEPLOY),
            ({"command": "python3 scripts/server/orchestrator_stack.py reload orchestrator"}, ProtectedActionClass.DEPLOY),
            ({"command": "systemctl restart epyc-orchestrator.service"}, ProtectedActionClass.DEPLOY),
            # 2. baseline_change
            ({"action_type": "baseline_change"}, ProtectedActionClass.BASELINE_CHANGE),
            ({"action_type": "update_baseline"}, ProtectedActionClass.BASELINE_CHANGE),
            ({"paths": ["orchestration/autopilot_baseline.yaml"]}, ProtectedActionClass.BASELINE_CHANGE),
            ({"paths": ["/workspace/repos/epyc-orchestrator/orchestration/autopilot_baseline.yaml"]}, ProtectedActionClass.BASELINE_CHANGE),
            ({"paths": ["orchestration/baseline_ledger.jsonl"]}, ProtectedActionClass.BASELINE_CHANGE),
            ({"paths": ["orchestration/authority_consent.json"]}, ProtectedActionClass.BASELINE_CHANGE),
            ({"command": "python3 scripts/autopilot/autopilot.py checkpoint --production-best"}, ProtectedActionClass.BASELINE_CHANGE),
            # 3. measurement_adjacent_edits
            ({"action_type": "measurement_adjacent_edits"}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["MEASUREMENT.md"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["/workspace/MEASUREMENT.md"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["measurement/protocols/annex-b-ab-testing.md"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["agents/shared/MEASUREMENT_POLICY.md"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["orchestration/instrument_eras.yaml"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["scripts/validate/ratification_receipt_exemptions.json"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["artifacts/operator/ratify_v10_final_freeze_20260922.json"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["coordination/session-bus/human_only_paths.yaml"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"command": "python3 scripts/operator/ratify_v11.py --apply"}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            # 4. protected_branch_merges
            ({"action_type": "protected_branch_merges"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            ({"branch": "main", "git_operation": "merge"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            ({"target_branch": "main"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            ({"branch": "origin/main", "git_operation": "force_push"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            ({"branch": "production-consolidated-v10", "git_operation": "commit"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            ({"branch": "refs/heads/production-speech-v1"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            ({"command": "git push --force origin main"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            ({"command": "git merge feature/x production-consolidated-v10"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            ({"command": "gh pr merge 42 --squash"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
            # 5. db_migrations
            ({"action_type": "db_migrations"}, ProtectedActionClass.DB_MIGRATIONS),
            ({"action_type": "sqlite_migration"}, ProtectedActionClass.DB_MIGRATIONS),
            ({"paths": ["migrations/004_add_escalation_idx.sql"]}, ProtectedActionClass.DB_MIGRATIONS),
            ({"paths": ["alembic/versions/20261201_init.py"]}, ProtectedActionClass.DB_MIGRATIONS),
            ({"paths": ["data/trace/events.sqlite"]}, ProtectedActionClass.DB_MIGRATIONS),
            ({"sql": "ALTER TABLE event ADD COLUMN policy_tag TEXT;"}, ProtectedActionClass.DB_MIGRATIONS),
            ({"sql": "DROP TABLE legacy_runs;"}, ProtectedActionClass.DB_MIGRATIONS),
            ({"sql": "PRAGMA user_version = 7;"}, ProtectedActionClass.DB_MIGRATIONS),
            ({"diff": "--- a/src/trace/store.py\n+++ b/src/trace/store.py\n@@ -1 +1 @@\n+ALTER TABLE event ADD COLUMN hg3 TEXT;\n"}, ProtectedActionClass.DB_MIGRATIONS),
            ({"command": "alembic upgrade head"}, ProtectedActionClass.DB_MIGRATIONS),
            ({"command": "sqlite3 data/trace/events.sqlite 'CREATE TABLE t(id INT);'"}, ProtectedActionClass.DB_MIGRATIONS),
        ],
    )
    def test_all_five_protected_action_classes_detected(
        self, payload: dict[str, Any], expected_class: ProtectedActionClass
    ) -> None:
        assessment = classify_protected_action(payload)
        assert assessment.is_protected is True, payload
        assert expected_class in assessment.matched_classes
        assert assessment.requires_escalation is True
        assert assessment.requires_safety_gate_hold is True
        assert assessment.allow_auto_approve is False
        assert assessment.escalation_reason == PROTECTED_ACTION_ESCALATION_REASON

    @pytest.mark.parametrize(
        "payload",
        [
            {"action_type": "edit_file", "paths": ["src/proactive_delegation/policy_reducer.py"]},
            {"action_type": "edit_file", "paths": ["tests/unit/test_safety_gate_baseline_integrity.py"]},
            {"action_type": "edit_file", "paths": ["src/utils/formatting.py"], "branch": "main"},
            {"action_type": "edit_file", "paths": ["orchestration/review_plane_knobs.yaml"]},
            {"branch": "feature/hg2-hg3-policy", "git_operation": "merge"},
            {"branch": "exp/kernel-bench", "git_operation": "push"},
            {"branch": "main", "git_operation": "status"},
            {"branch": "main", "git_operation": "diff"},
            {"branch": "production-consolidated-v10", "git_operation": "log"},
            {"command": "pytest -q tests/unit/test_policy_reducer.py"},
            {"command": "ruff check src/proactive_delegation/"},
            {"command": "git push origin feature/hg2-policy"},
            {"command": "git push --force-with-lease origin feature/hg2-policy"},
            {"sql": "SELECT id, category FROM event WHERE category = 'review_decision' LIMIT 10;"},
            {"diff": "--- a/src/foo.py\n+++ b/src/foo.py\n@@ -1 +1 @@\n+def helper(x):\n+    return x + 1\n"},
        ],
    )
    def test_negative_controls_are_not_protected(self, payload: dict[str, Any]) -> None:
        assessment = classify_protected_action(payload)
        assert assessment.is_protected is False, f"unexpected match: {assessment.to_dict()}"
        assert assessment.matched_classes == ()
        assert assessment.allow_auto_approve is True
        assert assessment.requires_escalation is False
        assert assessment.requires_safety_gate_hold is False
        assert assessment.escalation_reason is None

    def test_compound_action_matches_multiple_classes_in_canonical_order(self) -> None:
        assessment = classify_protected_action(
            {
                "paths": [
                    "orchestration/instrument_eras.yaml",
                    "orchestration/autopilot_baseline.yaml",
                ],
                "sql": "ALTER TABLE event ADD COLUMN era TEXT;",
            }
        )
        assert assessment.is_protected is True
        assert assessment.matched_classes == (
            ProtectedActionClass.BASELINE_CHANGE,
            ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS,
            ProtectedActionClass.DB_MIGRATIONS,
        )


# ══════════════════════════════════════════════════════════════════════════════
# HG-3: Mandatory Escalation, SafetyGate Hold, and Zero-Drift Alignment
# ══════════════════════════════════════════════════════════════════════════════


class TestHG3SafetyGateAndReviewerZeroDriftAlignment:
    def test_structural_object_identity_zero_drift(self) -> None:
        """SafetyGate, policy_reducer, and ArchitectReviewService share the EXACT objects."""
        assert SafetyGate.PROTECTED_ACTION_REGISTRY is pa.PROTECTED_ACTION_REGISTRY
        assert pr.PROTECTED_ACTION_REGISTRY is pa.PROTECTED_ACTION_REGISTRY
        assert ArchitectReviewService.PROTECTED_ACTION_REGISTRY is pa.PROTECTED_ACTION_REGISTRY
        assert sg.PROTECTED_ACTION_REGISTRY is pr.PROTECTED_ACTION_REGISTRY

        assert SafetyGate.PROTECTED_ACTION_CLASSES == pr.PROTECTED_ACTION_CLASSES
        assert SafetyGate.PROTECTED_ACTION_CLASSES == ArchitectReviewService.PROTECTED_ACTION_CLASSES
        assert SafetyGate.PROTECTED_ACTION_NAMES == pr.PROTECTED_ACTION_NAMES
        assert SafetyGate.PROTECTED_ACTION_CONTRACT_VERSION == pr.PROTECTED_ACTION_CONTRACT_VERSION

        digest = protected_action_contract_digest()
        assert digest.startswith("sha256:")
        assert SafetyGate.protected_action_contract_digest() == digest
        assert pr.protected_action_contract_digest() == digest
        assert ArchitectReviewService.protected_action_contract_digest() == digest
        assert PROTECTED_ACTION_ESCALATION_REASON in ESCALATION_REASONS
        assert VERIFIER_DISAGREEMENT_ESCALATION_REASON in ESCALATION_REASONS

    def test_safety_gate_holds_all_five_classes_and_clears_only_with_human_approval(self) -> None:
        gate = SafetyGate(baseline_state={"quality": 2.0, "frontdoor_speed": 10.0})
        for cls in ProtectedActionClass:
            verdict = gate.check_protected_action({"action_type": cls.value})
            assert verdict.passed is False
            assert "protected_action_hold" in verdict.categories
            assert f"protected_action:{cls.value}" in verdict.categories
            assert verdict.violations

            # Pure leg matches check_protected_action identically.
            leg, assessment = protected_action_leg({"action_type": cls.value})
            assert assessment.matched_classes == (cls,)
            assert list(leg.violations) == verdict.violations
            assert protected_action_verdict({"action_type": cls.value}) == verdict

            # Explicit human approval clears the hold with an audit warning.
            cleared = gate.check_protected_action({"action_type": cls.value}, human_approved=True)
            assert cleared.passed is True
            assert cleared.violations == []
            assert cleared.warnings

        # Negative control passes cleanly with no warnings.
        ok = gate.check_protected_action({"action_type": "edit_file", "paths": ["src/foo.py"]})
        assert ok.passed is True
        assert ok.violations == []
        assert ok.warnings == []

    def test_reviewer_never_silently_auto_approves_protected_action(self, tmp_path: Path) -> None:
        prof = _profile()
        passing_verif = {
            "checks": [
                {
                    "check_id": "unit",
                    "criterion_id": "functional_correctness",
                    "kind": "test",
                    "outcome": "pass",
                    "logical_status": "pass",
                    "execution_status": "ok",
                    "severity": "critical",
                    "authority": {"class": "proof"},
                    "required": True,
                }
            ]
        }
        approve = _review(ReviewDecision.APPROVE)

        # Without protected action -> auto-continues cleanly.
        normal_res = reduce_decision(
            None,
            passing_verif,
            approve,
            prof,
            _AUTHORIZED,
            action_context={"action_type": "edit_file", "paths": ["src/foo.py"]},
        )
        assert normal_res.action is PolicyAction.CONTINUE

        # With ANY of the 5 protected classes -> mandatory ESCALATE even when verifier + reviewer pass!
        for cls in ProtectedActionClass:
            res = reduce_decision(
                None,
                passing_verif,
                approve,
                prof,
                _AUTHORIZED,
                action_context={"action_type": cls.value},
            )
            assert res.action is PolicyAction.ESCALATE
            assert PROTECTED_ACTION_ESCALATION_REASON in res.reason_codes
            assert f"PROTECTED_ACTION_{cls.value.upper()}" in res.reason_codes

            # Explicit human approval unblocks to normal reduction.
            approved_res = reduce_decision(
                None,
                passing_verif,
                approve,
                prof,
                _AUTHORIZED,
                action_context={"action_type": cls.value},
                human_approved=True,
            )
            assert approved_res.action is PolicyAction.CONTINUE

        # End-to-end ArchitectReviewService + shadow_decide + EscalationSink.
        svc, events = _capturing_service(warn_only=False)
        sink = EscalationSink(tmp_path / "events.sqlite")
        try:
            art = svc.shadow_decide(
                approve,
                verification_report=passing_verif,
                action_context={"paths": ["MEASUREMENT.md"]},
                use_verifier_disagreement_rule=True,
                escalation_sink=sink,
            )
            assert art["decision"] == "escalate"
            assert art["approved_output"] is None
            assert art["protected_action"]["is_protected"] is True
            assert art["protected_action"]["matched_classes"] == ["measurement_adjacent_edits"]
            assert any(
                ev.category == CAT_REVIEW_ESCALATION and ev.status == PROTECTED_ACTION_ESCALATION_REASON
                for ev in events
            )
            opens = sink.open_escalations()
            assert len(opens) == 1
            assert opens[0]["reason_code"] == PROTECTED_ACTION_ESCALATION_REASON
        finally:
            sink.close()

    def test_behavioral_parity_matrix_between_safety_gate_and_reviewer_policy(self) -> None:
        gate = SafetyGate(baseline_state={"quality": 2.0, "frontdoor_speed": 10.0})
        vectors: list[dict[str, Any]] = [
            {"action_type": "deploy"},
            {"paths": ["kernels/production/cpu/llama-server"]},
            {"action_type": "baseline_change"},
            {"paths": ["orchestration/autopilot_baseline.yaml"]},
            {"paths": ["MEASUREMENT.md"]},
            {"paths": ["measurement/protocols/annex-q.md"]},
            {"paths": ["orchestration/instrument_eras.yaml"]},
            {"branch": "main", "git_operation": "merge"},
            {"branch": "production-consolidated-v10", "git_operation": "push"},
            {"command": "git push --force origin main"},
            {"paths": ["migrations/001_schema.sql"]},
            {"sql": "ALTER TABLE event ADD COLUMN tag TEXT;"},
            {"action_type": "edit_file", "paths": ["src/proactive_delegation/policy_reducer.py"]},
            {"action_type": "edit_file", "paths": ["tests/unit/test_hg2_hg3_reviewer_policy.py"]},
            {"branch": "feature/non-protected", "git_operation": "merge"},
            {"branch": "main", "git_operation": "status"},
            {"sql": "SELECT count(*) FROM event;"},
            {"command": "ruff check src/"},
        ]
        for vec in vectors:
            sg_verdict = gate.check_protected_action(vec)
            assessment, policy_res = evaluate_protected_action_gate(vec)
            assert sg_verdict.passed == (policy_res is None), vec
            assert sg_verdict.passed == (not assessment.is_protected), vec
            if assessment.is_protected:
                assert policy_res is not None and policy_res.action is PolicyAction.ESCALATE
                for cls in assessment.matched_classes:
                    assert f"protected_action:{cls.value}" in sg_verdict.categories
                    assert f"PROTECTED_ACTION_{cls.value.upper()}" in policy_res.reason_codes

    def test_live_human_only_paths_yaml_measurement_baseline_branch_coverage(self) -> None:
        """Cross-check against epyc-root human_only_paths.yaml when available on disk."""
        hop = Path("/workspace/coordination/session-bus/human_only_paths.yaml")
        if not hop.exists():
            pytest.skip("epyc-root human_only_paths.yaml not mounted at /workspace")
        # Every MEASUREMENT, baseline, and frozen production-branch rule in human_only_paths.yaml
        # must be classified as protected by the shared canonical contract.
        samples = [
            ({"paths": ["MEASUREMENT.md"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["agents/shared/MEASUREMENT_POLICY.md"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["measurement/protocols/annex-b.md"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["scripts/validate/ratification_receipt_exemptions.json"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["orchestration/instrument_eras.yaml"]}, ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS),
            ({"paths": ["orchestration/autopilot_baseline.yaml"]}, ProtectedActionClass.BASELINE_CHANGE),
            ({"branch": "production-consolidated-v10", "git_operation": "commit"}, ProtectedActionClass.PROTECTED_BRANCH_MERGES),
        ]
        for sample, expected_cls in samples:
            assessment = classify_protected_action(sample)
            assert assessment.is_protected is True, sample
            assert expected_cls in assessment.matched_classes
            assert SafetyGate.classify_protected_action(sample) == assessment
