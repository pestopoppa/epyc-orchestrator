"""Wave BO-3: eval-fenced requests must not trigger Q-scoring (episodic.db freeze)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.services import memrl
from src.repl_environment import knowledge_fence
from src.runtime import quiescence


@pytest.fixture
def pool(monkeypatch, tmp_path):
    monkeypatch.setenv(quiescence.HOLD_DIR_ENV, str(tmp_path))
    monkeypatch.delenv("ORCHESTRATOR_EVAL_FREEZE_EPISODIC", raising=False)
    p = MagicMock()
    monkeypatch.setattr(memrl, "_get_score_pool", lambda: p)
    knowledge_fence.clear()
    yield p
    knowledge_fence.clear()


def _state():
    return SimpleNamespace(q_scorer=object(), q_scorer_enabled=True)


@pytest.mark.parametrize("flag", [True, False])
def test_skips_under_fence(pool, flag):
    try:
        knowledge_fence.begin(flag)
        memrl.score_completed_task(_state(), "t1")
        memrl.score_completed_task_with_mode(_state(), "t2")
        assert pool.submit.call_count == 0
        assert quiescence.is_excluded("t1") and quiescence.is_excluded("t2")
    finally:
        knowledge_fence.clear()


def test_submits_without_fence(pool):
    memrl.score_completed_task(_state(), "t3")
    assert pool.submit.call_count == 1
    assert not quiescence.is_excluded("t3")


def test_submits_when_freeze_disabled(pool, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_EVAL_FREEZE_EPISODIC", "0")
    try:
        knowledge_fence.begin(True)
        memrl.score_completed_task(_state(), "t4")
        assert pool.submit.call_count == 1
    finally:
        knowledge_fence.clear()
