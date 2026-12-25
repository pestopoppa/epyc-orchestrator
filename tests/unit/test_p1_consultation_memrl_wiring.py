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
