"""EV-29 prompt isolation, verdicts, and flag parity."""

import json
from dataclasses import asdict
from hashlib import sha256
from unittest.mock import Mock

import pytest

from src.features import Features, get_features
from src.runtime_flag_spec import baseline_posture, load_spec
from src.typed_decisions.commit_first_judge import (
    CommitFirstJudgeConfig,
    evaluate_commit_first,
)

ENV_FLAG = "ORCHESTRATOR_JUDGE_COMMIT_FIRST"
FEATURE_ENV_FLAG = "ORCHESTRATOR_FEATURE_JUDGE_COMMIT_FIRST"


def test_default_off_passes_through_legacy_verdict(monkeypatch):
    legacy_verdict = '  {"decision": "accept", "rationale": "café"}\r\n'
    legacy = Mock(return_value=legacy_verdict)
    judge = Mock()
    monkeypatch.setattr("src.typed_decisions.commit_first_judge.features", Features)

    receipt = evaluate_commit_first("task", "candidate", judge=judge, show_candidate_and_ask=legacy)

    judge.assert_not_called()
    legacy.assert_called_once_with()
    assert receipt.verdict.encode("utf-8") == legacy_verdict.encode("utf-8")
    assert receipt.committed_answer is None
    assert receipt.stage1_hash is None
    assert receipt.judge_commit_first is False
    assert receipt.agreement is None


@pytest.mark.parametrize(("decision", "agreement"), [("accept", True), ("reject", False)])
def test_clean_commit_first_is_blind_then_compares(monkeypatch, decision, agreement):
    candidate = 'unique candidate text\n"with quotes"'
    reference = " independent reference "
    task = "Solve this problem."
    legacy = Mock()
    prompts = []

    def judge(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            assert candidate not in prompt
            assert "unique candidate text" not in prompt
            assert task in prompt
            return json.dumps({"own_answer": reference})

        assert len(prompts) == 2
        instructions, data = prompt.split("\n\n", 1)
        assert "Rubric (clean)" in instructions
        assert json.loads(data) == {
            "task": task,
            "committed_answer": reference,
            "candidate_answer": candidate,
        }
        return json.dumps({"decision": decision})

    monkeypatch.delenv(FEATURE_ENV_FLAG, raising=False)
    monkeypatch.setenv(ENV_FLAG, "1")
    monkeypatch.setattr("src.typed_decisions.commit_first_judge.features", get_features)
    receipt = evaluate_commit_first(task, candidate, judge=judge, show_candidate_and_ask=legacy)

    legacy.assert_not_called()
    assert len(prompts) == 2
    assert receipt.agreement is agreement
    assert asdict(receipt) == {
        "committed_answer": reference,
        "candidate_answer": candidate,
        "verdict": decision,
        "rubric_mode": "clean",
        "stage1_hash": sha256(reference.encode("utf-8")).hexdigest(),
        "judge_commit_first": True,
        "schema_version": "ev29_commit_first.v1",
    }


@pytest.mark.parametrize("rubric_mode", ["bias_augmented", "Clean", ""])
def test_commit_first_rejects_nonclean_rubrics_before_any_call(rubric_mode):
    judge, legacy = Mock(), Mock()
    with pytest.raises(ValueError, match="requires rubric_mode='clean'"):
        evaluate_commit_first(
            "task",
            "candidate",
            judge=judge,
            show_candidate_and_ask=legacy,
            config=CommitFirstJudgeConfig(True, rubric_mode),
        )
    judge.assert_not_called()
    legacy.assert_not_called()


def test_nonclean_rubric_can_still_use_legacy_path():
    judge, legacy = Mock(), Mock(return_value="raw verdict")
    receipt = evaluate_commit_first(
        "task",
        "candidate",
        judge=judge,
        show_candidate_and_ask=legacy,
        config=CommitFirstJudgeConfig(rubric_mode="bias_augmented"),
    )
    judge.assert_not_called()
    legacy.assert_called_once_with()
    assert receipt.rubric_mode == "bias_augmented"
    assert receipt.verdict == "raw verdict"


@pytest.mark.parametrize(
    ("responses", "error"),
    [
        (["{}"], "own_answer"),
        (['{"own_answer":" "}'], "non-empty"),
        (['{"own_answer":"reference"}', "accept"], "Expecting value"),
        (['{"own_answer":"reference"}', '{"decision":true}'], "string 'decision'"),
        (['{"own_answer":"reference"}', '{"decision":"maybe"}'], "invalid decision"),
    ],
)
def test_invalid_model_output_stops_evaluation(responses, error):
    judge = Mock(side_effect=responses)
    legacy = Mock()
    with pytest.raises(ValueError, match=error):
        evaluate_commit_first(
            "task",
            "candidate",
            judge=judge,
            show_candidate_and_ask=legacy,
            config=CommitFirstJudgeConfig(judge_commit_first=True),
        )
    assert judge.call_count == len(responses)
    legacy.assert_not_called()


def test_feature_defaults_and_runtime_spec_agree(monkeypatch):
    monkeypatch.delenv(ENV_FLAG, raising=False)
    monkeypatch.delenv(FEATURE_ENV_FLAG, raising=False)

    assert Features().judge_commit_first is False
    assert get_features(production=False).judge_commit_first is False
    assert get_features(production=True).judge_commit_first is False
    assert load_spec().flags["judge_commit_first"].follows_baseline
    baseline, _ = baseline_posture()
    assert baseline["judge_commit_first"] is False


# --- live evaluator wiring (src/api/routes/typed_judge.py) ---


def _route_call(monkeypatch, flag, llm):
    import asyncio
    from types import SimpleNamespace

    from src.api.routes import typed_judge

    stub = SimpleNamespace(judge_commit_first=flag)
    monkeypatch.setattr(typed_judge, "features", lambda: stub)
    monkeypatch.setattr("src.typed_decisions.commit_first_judge.features", lambda: stub)
    monkeypatch.setattr(typed_judge, "_commit_first_llm", lambda state: llm)
    legacy = Mock()
    monkeypatch.setattr(typed_judge, "_judge_factory", lambda state: legacy)
    body = typed_judge.CoherenceJudgeBody(prompt="2+2?", base_output="b", candidate_output="4")
    req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
    out = asyncio.run(typed_judge.coherence_judge(body, req, SimpleNamespace()))
    return out, legacy


def test_route_flag_off_uses_legacy_judge_only(monkeypatch):
    llm = Mock()
    legacy_verdict = Mock()
    legacy_verdict.to_dict.return_value = {"verdict": "legacy"}
    import asyncio
    from types import SimpleNamespace

    from src.api.routes import typed_judge

    stub = SimpleNamespace(judge_commit_first=False)
    monkeypatch.setattr(typed_judge, "features", lambda: stub)
    monkeypatch.setattr(typed_judge, "_commit_first_llm", lambda state: llm)
    legacy = Mock()
    legacy.judge.return_value = legacy_verdict
    monkeypatch.setattr(typed_judge, "_judge_factory", lambda state: legacy)
    body = typed_judge.CoherenceJudgeBody(prompt="p", base_output="b", candidate_output="c")
    req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
    out = asyncio.run(typed_judge.coherence_judge(body, req, SimpleNamespace()))
    assert out == {"verdict": "legacy"}
    legacy.judge.assert_called_once()
    llm.assert_not_called()


def test_route_flag_on_runs_two_stage_commit_first(monkeypatch):
    llm = Mock(side_effect=['{"own_answer": "4"}', '{"decision": "accept"}'])
    out, legacy = _route_call(monkeypatch, True, llm)
    assert llm.call_count == 2
    legacy.judge.assert_not_called()
    assert out["commit_first"] is True
    assert out["committed_answer"] == "4"
    assert out["verdict"] == "accept" and out["passed"] is True
    assert out["stage1_hash"] == sha256(b"4").hexdigest()
