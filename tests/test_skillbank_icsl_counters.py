"""ICSL counters on SkillBank (SKILLBANK-ICSL-PRUNE-COUNTERS-1)."""
import sqlite3
from types import SimpleNamespace

import numpy as np

from orchestration.repl_memory.skill_bank import Skill, SkillBank, replay_icsl_prune_ab
from orchestration.repl_memory.skill_retriever import SkillRetriever


def _bank(tmp_path):
    return SkillBank(db_path=tmp_path / "skills.db", faiss_path=tmp_path)


def _skill(sid, **kw):
    return Skill(id=sid, title=sid, skill_type="general", principle="p",
                 when_to_apply="w", **kw)


def test_migration_preserves_rows(tmp_path):
    db = tmp_path / "skills.db"
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE skills (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, skill_type TEXT NOT NULL,
        principle TEXT NOT NULL, when_to_apply TEXT NOT NULL, task_types TEXT NOT NULL,
        source_trajectory_ids TEXT NOT NULL, source_outcome TEXT NOT NULL,
        confidence REAL DEFAULT 0.5, retrieval_count INTEGER DEFAULT 0,
        effectiveness_score REAL DEFAULT 0.5, embedding_idx INTEGER,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, revision INTEGER DEFAULT 1,
        deprecated INTEGER DEFAULT 0, parent_id TEXT, teacher_model TEXT NOT NULL)""")
    conn.execute(
        "INSERT INTO skills (id,title,skill_type,principle,when_to_apply,task_types,"
        "source_trajectory_ids,source_outcome,retrieval_count,created_at,updated_at,teacher_model)"
        " VALUES ('old1','t','general','p','w','[\"*\"]','[]','success',7,"
        "'2026-01-01T00:00:00','2026-01-01T00:00:00','x')")
    conn.commit()
    conn.close()
    for _ in range(2):  # idempotent
        bank = SkillBank(db_path=db, faiss_path=tmp_path)
        s = bank.get_by_id("old1")
        assert s.retrieval_count == 7
        assert (s.offered_count, s.picked_count, s.reward_sum, s.reward_count) == (0, 0, 0.0, 0)
        bank.close()


def test_record_and_stats(tmp_path):
    bank = _bank(tmp_path)
    bank.store(_skill("a"))
    bank.record_offered(["a", "a"])  # duplicate ids bump twice
    bank.record_offered(["a", "a"])
    bank.record_picked(["a"])
    bank.record_reward(["a"], 1.0)
    bank.record_reward(["a"], 0.0)
    bank.record_reward(["a"], float("nan"))
    bank.record_reward(["a"], float("inf"))
    st = bank.get_icsl_stats("a")
    assert st["offered_count"] == 4 and st["picked_count"] == 1
    assert st["pick_rate"] == 0.25
    assert st["reward_count"] == 2 and st["mean_reward"] == 0.5
    assert bank.get_icsl_stats("missing")["mean_reward"] is None
    bank.close()


def test_prune_candidates_advisory(tmp_path):
    bank = _bank(tmp_path)
    bank.store(_skill("lowpick", offered_count=10, picked_count=0))
    bank.store(_skill("lowrew", offered_count=4, picked_count=4, reward_sum=0.4, reward_count=4))
    bank.store(_skill("healthy", offered_count=10, picked_count=8, reward_sum=7.0, reward_count=8))
    bank.store(_skill("young", offered_count=3, picked_count=0))
    res = {c["skill_id"]: c["reason"] for c in bank.identify_icsl_prune_candidates()}
    assert res == {"lowpick": "low_pick_rate", "lowrew": "low_mean_reward"}
    assert not any(bank.get_by_id(i).deprecated for i in ("lowpick", "lowrew", "healthy", "young"))
    bank.close()


def test_replay_ab_deterministic():
    recs = [{"offered": ["bad", "ok"], "picked": ["ok"], "reward": 0.2} for _ in range(5)]
    recs += [{"offered": ["ok"], "picked": ["ok"], "reward": 1.0} for _ in range(5)]
    out = replay_icsl_prune_ab(recs)
    assert out == replay_icsl_prune_ab(recs)
    assert out["pruned_skill_ids"] == ["bad"]
    assert out["baseline_mean_reward"] == 0.6
    assert out["counterfactual_mean_reward"] == 1.0
    assert out["delta_mean_reward"] == 1.0 - 0.6
    assert out["no_live_mutation"] is True


def test_dict_roundtrip_and_backcompat():
    s = _skill("x", offered_count=3, picked_count=2, reward_sum=1.5, reward_count=2)
    d = s.to_dict()
    assert Skill.from_dict(d).to_dict() == d
    for k in ("offered_count", "picked_count", "reward_sum", "reward_count"):
        d.pop(k)
    old = Skill.from_dict(d)
    assert (old.offered_count, old.picked_count, old.reward_sum, old.reward_count) == (0, 0, 0.0, 0)


def test_retriever_records_offered(tmp_path):
    bank = _bank(tmp_path)
    bank.store(_skill("g1"))
    SkillRetriever(bank).retrieve_for_task(np.zeros(8, dtype=np.float32))
    s = bank.get_by_id("g1")
    assert s.retrieval_count == 1 and s.offered_count == 1 and s.picked_count == 0
    bank.close()


def test_retriever_mock_without_record_offered():
    sk = _skill("m1")
    calls = []
    mock = SimpleNamespace(
        get_skills=lambda **kw: [sk],
        search_by_embedding=lambda *a, **kw: [],
        increment_retrieval=lambda ids: calls.append(ids),
    )
    SkillRetriever(mock).retrieve_for_task(np.zeros(8, dtype=np.float32))
    assert calls == [["m1"]]
