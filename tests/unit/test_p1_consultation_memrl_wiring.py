"""A downstream consultation outcome reaches the isolated MemRL reward head."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from orchestration.repl_memory.episodic_store import EpisodicStore
from orchestration.repl_memory.progress_logger import EventType, ProgressEntry
from orchestration.repl_memory.q_scorer import QScorer
from src.features import reset_features
from src.orchestration.consultation import consult, resolve_consult_outcome
from src.trace.harness_schema import query_consult_integration_quality


@pytest.mark.parametrize("reward_enabled", [False, True])
def test_consult_outcome_flows_through_normal_task_scoring(tmp_path, monkeypatch, reward_enabled):
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_INTEGRATION_METRICS", "1")
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", str(int(reward_enabled)))
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "flags.json"))
    reset_features()
    try:
        _check_consult_scoring(tmp_path, reward_enabled)
    finally:
        reset_features()


def _check_consult_scoring(tmp_path, reward_enabled):
    task_id = "task-consult"
    trace = tmp_path / "trace.db"
    primitives = Mock()
    primitives.request_context = None
    primitives.llm_call.return_value = json.dumps(
        {"risks": [], "blocking_issues": [], "confidence": 0.9, "recommended_delta": "keep"}
    )
    _, stats = consult(
        "architect_critic",
        "coder_escalation",
        "review_before_commit",
        "draft",
        primitives,
        task_id=task_id,
        session_id="session-consult",
    )
    assert query_consult_integration_quality(trace, task_id=task_id) == []
    record = resolve_consult_outcome(
        stats, advice_adopted_correctly=True, issue_catch_rate=0.8, target=trace
    )
    assert record.task_id == task_id
    assert record.session_id == "session-consult"
    resolve_consult_outcome(
        {**stats, "task_id": "unrelated-task"}, advice_adopted_correctly=False, target=trace
    )

    store = EpisodicStore(db_path=tmp_path / "episodic", embedding_dim=8, use_faiss=False)
    embedder = Mock()
    embedder.embed_task_ir.return_value = np.full(8, 8**-0.5, dtype=np.float32)
    reader = Mock()
    reader.get_task_trajectory.return_value = [
        ProgressEntry(
            event_type=EventType.TASK_STARTED, task_id=task_id, data={"objective": "draft"}
        ),
        ProgressEntry(event_type=EventType.TASK_COMPLETED, task_id=task_id, data={"success": True}),
    ]
    scorer = QScorer(store, embedder, Mock(), reader, consult_trace_path=trace)
    baseline = scorer._score_task(task_id, consult_records=[])
    scored = scorer._score_task(task_id)
    assert scored["reward"] == baseline["reward"]
    if reward_enabled:
        (head,) = scored["consult_reward_head"]
        assert head["valid"] and head["consult_reward"] > 0
        assert head["join_keys"]["task_id"] == task_id
        (memory,) = store.get_all_memories()
        assert memory.action_type == "consult_reward"
    else:
        assert "consult_reward_head" not in scored
        assert store.get_all_memories() == []


@pytest.mark.parametrize(
    ("metrics_enabled", "reward_enabled", "edit_ok"),
    [
        (True, True, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
        (False, False, True),
    ],
)
async def test_live_edit_consult_is_persisted_before_memrl_scores(
    tmp_path, monkeypatch, metrics_enabled, reward_enabled, edit_ok
):
    from types import SimpleNamespace

    from src.api.models import ChatRequest, ChatResponse
    from src.api.routes.chat_pipeline.edit_stage import _execute_edit
    from src.api.services import memrl
    from src.trace import store as trace_store

    for flag, enabled in {
        "EDIT_TRANSACTION": True,
        "FEATURE_REVIEW_BEFORE_COMMIT_CONSULT": True,
        "FEATURE_REVIEW_BEFORE_COMMIT_TARGETED_GATE": False,
        "CONSULT_INTEGRATION_METRICS": metrics_enabled,
        "CONSULT_REWARD_HEAD": reward_enabled,
    }.items():
        monkeypatch.setenv(f"ORCHESTRATOR_{flag}", str(int(enabled)))
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "flags.json"))
    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "calc.py"
    target.write_text("VALUE = 1\n")
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(root))
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: {"coder"})
    trace = tmp_path / "trace.sqlite"
    monkeypatch.setattr(trace_store, "DEFAULT_DB_PATH", trace)

    task_id = "live-edit"
    store = EpisodicStore(db_path=tmp_path / "episodic", embedding_dim=8, use_faiss=False)
    embedder = Mock()
    embedder.embed_task_ir.return_value = np.full(8, 8**-0.5, dtype=np.float32)
    reader = Mock()
    reader.get_task_trajectory.return_value = [
        ProgressEntry(
            event_type=EventType.TASK_STARTED, task_id=task_id, data={"objective": "update calc"}
        ),
        ProgressEntry(
            event_type=EventType.ROUTING_DECISION, task_id=task_id, data={"routing": ["coder"]}
        ),
        ProgressEntry(event_type=EventType.TASK_COMPLETED, task_id=task_id, outcome="success"),
    ]
    scorer = QScorer(store, embedder, Mock(), reader)
    state = SimpleNamespace(q_scorer=scorer, q_scorer_enabled=True, progress_logger=None)
    original_score = scorer._score_task
    results = []

    def submit(run, *args):
        if metrics_enabled and reward_enabled:
            assert trace.exists()
            assert target.read_text() == ("VALUE = 2\n" if edit_ok else "VALUE = 1\n")
        run(*args)

    monkeypatch.setattr(memrl, "_get_score_pool", lambda: SimpleNamespace(submit=submit))

    def capture_score(task_id):
        result = original_score(task_id)
        results.append(result)
        return result

    score = Mock(side_effect=capture_score)
    monkeypatch.setattr(scorer, "_score_task", score)

    drafts = ["VALUE = 2\n"] if edit_ok else ["VALUE = 2\n", "VALUE ="]

    def direct(request, routing, primitives, state, start, role):
        memrl.score_completed_task(state, routing.task_id, real_mode=True)
        return ChatResponse.model_construct(
            answer=json.dumps(
                {"files": [{"path": "calc.py", "content": drafts.pop(0)}], "deletes": []}
            ),
            delegation_diagnostics={},
        )

    primitives = Mock()
    primitives.request_context = None
    primitives.get_last_inference_meta.return_value = {}
    primitives.llm_call.return_value = json.dumps(
        {
            "risks": [],
            "blocking_issues": [] if edit_ok else ["wrong value"],
            "confidence": 0.9,
            "recommended_delta": "keep" if edit_ok else "change the value",
        }
    )
    reset_features()
    try:
        response = await _execute_edit(
            ChatRequest(prompt="update calc.py", session_id="edit-session", real_mode=True),
            SimpleNamespace(task_id=task_id),
            primitives,
            state,
            0,
            "coder",
            100,
            execute_direct_fn=direct,
        )
        score.assert_called_once_with(task_id)
        assert not drafts
        (scored,) = results
        assert response.mode == "edit"
        assert response.answer.startswith(
            "edit transaction applied" if edit_ok else "[edit-transaction failed]"
        )
        if metrics_enabled:
            (record,) = query_consult_integration_quality(task_id=task_id)
            assert record.session_id == "edit-session"
            assert record.requester_role == "coder"
            assert record.consult_role
            assert record.advice_adopted_correctly is edit_ok
        else:
            assert not trace.exists()

        if metrics_enabled and reward_enabled:
            (head,) = scored.pop("consult_reward_head")
            assert head["valid"]
            assert (head["consult_reward"] > 0) is edit_ok
            assert head["join_keys"]["task_id"] == task_id
            assert store.count(action_type="consult_reward") == 1
        else:
            assert "consult_reward_head" not in scored
            assert store.count(action_type="consult_reward") == 0

        baseline_store = EpisodicStore(
            db_path=tmp_path / "baseline", embedding_dim=8, use_faiss=False
        )
        baseline = QScorer(baseline_store, embedder, Mock(), reader)
        assert scored == baseline._score_task(task_id, consult_records=[])
        for action_type in ("routing", "escalation"):
            assert [
                (memory.action, memory.q_value)
                for memory in store.get_all_memories(action_type=action_type)
            ] == [
                (memory.action, memory.q_value)
                for memory in baseline_store.get_all_memories(action_type=action_type)
            ]
    finally:
        reset_features()
