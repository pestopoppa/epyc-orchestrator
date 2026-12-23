"""Zero-inference coverage for startup aborts and routing guards."""

import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.classifiers.code_prompt_intent import (
    _is_code_impact_audit_prompt,
    _is_read_only_analysis_prompt,
)
from src.typed_decisions import transition_gates


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    ("threshold", "errors", "aborted"),
    [
        ("2", [True] * 5, True),
        ("2", [False, False, True, True, True], False),
        ("2", [True, True], False),
        ("0", [True] * 5, False),
        ("-1", [True] * 5, False),
        (None, [True] * 11, True),
    ],
)
def test_startup_abort(monkeypatch, tmp_path, workers, threshold, errors, aborted):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
    import eval_tower

    if threshold is None:
        monkeypatch.delenv("AUTOPILOT_EVAL_STARTUP_ABORT_K", raising=False)
    else:
        monkeypatch.setenv("AUTOPILOT_EVAL_STARTUP_ABORT_K", threshold)
    monkeypatch.setenv("AUTOPILOT_EVAL_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTOPILOT_EVAL_CONCURRENCY", str(workers))
    monkeypatch.setattr(
        eval_tower,
        "_eval_resource_lanes",
        lambda questions: (
            [SimpleNamespace(key="local", units=1, device="cpu", cohort="local")] * len(questions),
            {"local": workers},
        ),
    )
    tower = eval_tower.EvalTower()
    scored_wrong = Event()
    if not errors[0]:
        tower.on_progress = lambda progress: scored_wrong.set()

    def evaluate(question, client):
        if question["infra"]:
            if not errors[0]:
                assert scored_wrong.wait(5)
            return tower._failed_question_result(
                question, elapsed_s=0.1, error="endpoint unavailable"
            )
        return eval_tower.QuestionResult(
            question_id=question["id"],
            suite="unit",
            prompt="question",
            expected="right",
            answer="wrong",
            correct=False,
        )

    monkeypatch.setattr(tower, "_eval_question", evaluate)
    monkeypatch.setattr(
        tower,
        "_generate_question",
        lambda q, client: eval_tower._GenOutcome(time.time(), final_result=evaluate(q, client)),
    )
    questions = [
        {"id": str(i), "suite": "unit", "prompt": "question", "infra": infra}
        for i, infra in enumerate(errors)
    ]
    rows = tower._eval_batch(questions, object())
    result = tower._aggregate(rows, tier=1)
    if aborted:
        k = int(threshold or "10")
        assert len(rows) == result.infra_failed_count == k
        assert not result.quality_measured
        assert result.details["infra_aborted"] is True
        assert result.details["early_abort_reason"] == "startup_outage_first_k_infra_failed"
        assert result.details["early_abort_k"] == k
    else:
        assert len(rows) == len(errors)
        assert "infra_aborted" not in result.details
    assert {row.eval_concurrency for row in rows} == {workers}


@pytest.mark.parametrize(
    ("prompt", "context", "expected"),
    [
        (
            "What did Maria promise?\n--- CONTEXT ---\n"
            + "Audit affected callers after the signature change in src/worker.py. " * 300,
            "",
            False,
        ),
        ("What was the impact of the migration on the caller in the transcript?", "", False),
        ("Review the impact of the change to this function signature.", "", True),
        ("Review the impact of this change.", "See src/worker.py.", True),
        ("Review the impact of this change and return a unified diff.", "src/worker.py", False),
    ],
)
def test_impact_audit_requires_directive_and_code_evidence(prompt, context, expected):
    assert _is_code_impact_audit_prompt(prompt, context) is expected


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Triage the logs and explain the exit status.", True),
        ("Review the diff for regressions.", True),
        ("Draft a dispatch plan with file ownership.", True),
        ("What is the capital of Bhutan?", False),
        ("Who first orbited Earth?", False),
        ("What was the access code in the transcript?", False),
        ("Solve for x given x^2 + 3x = 4.", False),
        ("What is log(100)?", False),
        ("Review the diff and return a unified patch.", False),
    ],
)
def test_read_only_analysis_requires_explicit_intent(monkeypatch, prompt, expected):
    monkeypatch.delenv("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", raising=False)
    assert _is_read_only_analysis_prompt(prompt, "") is expected
    monkeypatch.setenv("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", "0")
    assert not _is_read_only_analysis_prompt(prompt, "")


@dataclass
class PostFrontdoorDecision:
    p_escalate: float
    mode: str = "enforce"
    should_escalate: bool = True


@pytest.mark.parametrize(
    ("prompt", "target", "expected"),
    [
        ("Triage the logs and explain the exit status.", "coder_escalation", "frontdoor"),
        ("Triage the logs and explain the exit status.", "architect_general", "architect_general"),
        ("What is the capital of Bhutan?", "coder_escalation", "coder_escalation"),
    ],
)
def test_post_frontdoor_read_only_guard(
    monkeypatch, mock_llm_primitives, mock_app_state, prompt, target, expected
):
    monkeypatch.delenv("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", raising=False)
    monkeypatch.setattr(direct_stage, "get_strict_solo_role", lambda: None)
    monkeypatch.setattr(direct_stage, "uncertainty_gate_mode", lambda: "off")
    monkeypatch.setattr(transition_gates, "post_frontdoor_gate_mode", lambda: "enforce")
    monkeypatch.setattr(transition_gates, "post_specialist_gate_mode", lambda: "off")
    monkeypatch.setattr(transition_gates, "post_frontdoor_arch_threshold", lambda: 0.99)
    monkeypatch.setattr(
        transition_gates,
        "evaluate_post_frontdoor_gate",
        lambda **kw: PostFrontdoorDecision(
            p_escalate=1.0 if target == "architect_general" else 0.8
        ),
    )
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: 0)
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda prompt: (False, None))
    monkeypatch.setattr(direct_stage, "score_completed_task", Mock())
    mock_app_state.admission = None
    mock_llm_primitives.llm_call.side_effect = ["First answer.", "Upgraded answer."]
    mock_llm_primitives.get_last_inference_meta.return_value = {"completion_reason": "stop"}
    response = direct_stage._execute_direct(
        ChatRequest(prompt=prompt, real_mode=True),
        RoutingResult(
            task_id="direct",
            task_ir={},
            use_mock=False,
            routing_decision=["frontdoor"],
            routing_strategy="decision_model_pre_routing",
        ),
        mock_llm_primitives,
        mock_app_state,
        time.perf_counter(),
        "frontdoor",
    )
    assert response.routed_to == expected


def test_code_impact_audit_skips_unbounded_long_document_payload():
    huge_doc = (
        "Context:\n"
        + ("background prose about policy updates and mineral outlook. " * 60)
        + "\nMention of src/example.py audit callers impact change in passing.\n"
        + ("additional handbook prose describing rules and chapters. " * 60)
        + "\nQuestion: What year was the handbook published?\n"
    )
    assert len(huge_doc) > 4000
    assert not _is_code_impact_audit_prompt(huge_doc)
