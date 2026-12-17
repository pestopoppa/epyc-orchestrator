"""Wave BH-C: honest SkillBank reward writeback (no fabricated picked)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.api.services import memrl


def _state(result, bank):
    scorer = MagicMock()
    scorer._score_task.return_value = result
    return SimpleNamespace(q_scorer=scorer, skill_bank=bank, progress_logger=None)


def test_reward_written_and_picked_never_called():
    bank = MagicMock()
    memrl.register_task_skills("t1", ["a", "b"])
    memrl._do_score(_state({"reward": 0.7}, bank), "t1")
    bank.record_reward.assert_called_once_with(["a", "b"], 0.7)
    bank.record_picked.assert_not_called()


def test_no_reward_no_write():
    bank = MagicMock()
    memrl.register_task_skills("t2", ["a"])
    memrl._do_score(_state({"reward": None}, bank), "t2")
    bank.record_reward.assert_not_called()


def test_unregistered_task_noop():
    bank = MagicMock()
    memrl._do_score(_state({"reward": 1.0}, bank), "t3")
    bank.record_reward.assert_not_called()


def test_bank_error_swallowed():
    bank = MagicMock()
    bank.record_reward.side_effect = RuntimeError("db")
    memrl.register_task_skills("t4", ["a"])
    memrl._do_score(_state({"reward": 0.5}, bank), "t4")  # must not raise
