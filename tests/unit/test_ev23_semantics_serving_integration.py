"""EV-23: reducer/authority/escalation wiring on the serving review path."""

from types import SimpleNamespace

import pytest

from src.features import Features, get_features
from src.proactive_delegation import semantics_serving as ss
from src.proactive_delegation.escalation_sink import EscalationSink
from src.proactive_delegation.review_service import ArchitectReviewService
from src.proactive_delegation.types import ArchitectReview, ReviewDecision as D

SPEC = {"task_id": "t1", "objective": "o"}
STEP = {"id": "S1", "action": "a"}


def _review(decision):
    return ArchitectReview(
        subtask_id="S1",
        decision=decision,
        feedback="fb",
        approved_output="out" if decision == D.APPROVE else None,
    )


def _check(outcome="fail", severity="high", **extra):
    check = {
        "criterion_id": "c1",
        "severity": severity,
        "logical_status": outcome,
        "execution_status": "ok",
        "authority": {"class": "proof", "may_block": True, "may_approve": True},
    }
    return {**check, **extra}


@pytest.fixture
def sink(tmp_path):
    with EscalationSink(tmp_path / "events.sqlite") as s:
        yield s


@pytest.fixture
def flag(monkeypatch, sink):
    def _set(on):
        monkeypatch.setattr(
            ss, "features", lambda: SimpleNamespace(review_semantics_serving=on)
        )

    monkeypatch.setattr(ss, "EscalationSink", lambda: EscalationSink(conn=sink._conn))
    return _set


def _serve(monkeypatch, review, step=STEP):
    service = ArchitectReviewService(primitives=None)
    monkeypatch.setattr(service, "_review_once", lambda *a, **k: review)
    return service.review(SPEC, step, "out")


def test_flag_defaults_off():
    assert Features().review_semantics_serving is False
    assert get_features(production=True).review_semantics_serving is False


@pytest.mark.parametrize("decision", list(D))
def test_off_returns_the_same_object(monkeypatch, flag, sink, decision):
    flag(False)
    review = _review(decision)
    step = {**STEP, "action_context": "anything", "verification_report": "junk"}
    assert _serve(monkeypatch, review, step) is review
    assert review.metadata == {}
    assert sink.open_escalations() == []


def test_on_clean_approve_stays_approved(monkeypatch, flag, sink):
    flag(True)
    result = _serve(monkeypatch, _review(D.APPROVE))
    assert (result.decision, result.approved_output) == (D.APPROVE, "out")
    assert result.metadata["semantics"]["action"] == "continue"
    assert sink.open_escalations() == []


@pytest.mark.parametrize("decision", [d for d in D if d != D.APPROVE])
def test_on_never_widens_a_non_approval(monkeypatch, flag, decision):
    flag(True)
    step = {**STEP, "verification_report": {"checks": [_check("pass")]}}
    assert _serve(monkeypatch, _review(decision), step).decision != D.APPROVE


def test_on_verifier_disagreement_escalates_durably(monkeypatch, flag, sink):
    flag(True)
    step = {**STEP, "verification_report": {"checks": [_check(kind="unit_test")]}}
    result = _serve(monkeypatch, _review(D.APPROVE), step)
    assert result.decision == D.ESCALATE
    assert result.approved_output is None
    (open_item,) = sink.open_escalations()
    assert open_item["escalation_id"] == result.metadata["semantics"]["escalation_id"]


@pytest.mark.parametrize("decision", [D.ESCALATE, D.ABSTAIN])
def test_on_escalation_recorded_once(monkeypatch, flag, sink, decision):
    flag(True)
    first = _serve(monkeypatch, _review(decision))
    second = _serve(monkeypatch, _review(decision))
    assert first.decision == second.decision == D.ESCALATE
    (open_item,) = sink.open_escalations()
    assert open_item["escalation_id"] == first.metadata["semantics"]["escalation_id"]


def test_on_authority_conflict_escalates(monkeypatch, flag, sink):
    flag(True)
    step = {**STEP, "verification_report": {"checks": [_check("pass"), _check("fail")]}}
    assert _serve(monkeypatch, _review(D.APPROVE), step).decision == D.ESCALATE
    assert len(sink.open_escalations()) == 1


def test_on_protected_action_cannot_be_self_approved(monkeypatch, flag, sink):
    from src.proactive_delegation.policy_reducer import PROTECTED_ACTION_NAMES

    flag(True)
    step = {**STEP, "action_context": sorted(PROTECTED_ACTION_NAMES)[0], "human_approved": True}
    assert _serve(monkeypatch, _review(D.APPROVE), step).decision == D.ESCALATE
    assert len(sink.open_escalations()) == 1


def test_malformed_report_fails_closed(monkeypatch, flag, sink):
    flag(True)
    result = _serve(monkeypatch, _review(D.APPROVE), {**STEP, "verification_report": "junk"})
    assert result.decision == D.ESCALATE
    assert result.approved_output is None
    assert len(sink.open_escalations()) == 1


def test_sink_failure_stays_escalated(monkeypatch, flag):
    flag(True)

    def _boom():
        raise OSError("disk")

    monkeypatch.setattr(ss, "EscalationSink", _boom)
    result = _serve(monkeypatch, _review(D.ESCALATE))
    assert result.decision == D.ESCALATE
    assert result.metadata["semantics"]["escalation_id"] is None


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_parallel_executor_unapproved_step(flag, on, raises):
    import asyncio

    from src.parallel_step_executor import StepExecutor

    flag(on)

    def _call(**kwargs):
        if raises:
            raise RuntimeError("boom")
        return _review(D.ESCALATE)

    executor = StepExecutor(
        primitives=SimpleNamespace(llm_call=lambda *a, **k: "out"),
        review_service=SimpleNamespace(review=_call),
    )
    result = asyncio.run(executor._execute_step(SPEC, {**STEP, "actor": "worker"}, "worker"))
    assert result.success is (not on)
