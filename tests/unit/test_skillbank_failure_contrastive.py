"""Failure-contrastive delta-skills, BM25 drift retrieval, stale-skill decay."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from orchestration.repl_memory.delta_skill_contrastive import (
    StaleSkillDecayConfig,
    apply_skill_outcome_feedback,
    bm25_score_skills,
    distill_contrastive_delta_skill,
    extract_delta_from_trajectory_pair,
    failure_contrastive_enabled,
)
from orchestration.repl_memory.skill_bank import Skill, SkillBank
from orchestration.repl_memory.skill_retriever import SkillRetriever

ENV = "ORCHESTRATOR_SKILLBANK_FAILURE_CONTRASTIVE"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


@pytest.fixture
def bank(tmp_path):
    b = SkillBank(db_path=tmp_path / "skills.db", faiss_path=tmp_path, embedding_dim=8)
    yield b
    b.close()


def _skill(sid, title, principle, when="always", stype="routing", **kw):
    return Skill(id=sid, title=title, skill_type=stype, principle=principle,
                 when_to_apply=when, confidence=0.8, **kw)


def test_flag_default_off_and_env_toggle(monkeypatch):
    from src.features import features
    assert features().skillbank_failure_contrastive is False
    assert failure_contrastive_enabled() is False
    monkeypatch.setenv(ENV, "1")
    assert failure_contrastive_enabled() is True
    monkeypatch.setenv(ENV, "0")
    assert failure_contrastive_enabled() is False
    assert failure_contrastive_enabled(True) is True


def test_flag_off_is_noop(bank):
    bank.store(_skill("gen_1", "Be terse", "Answer briefly", stype="general"))
    bank.store(_skill("r_1", "Route code", "Send code to coder"))
    assert distill_contrastive_delta_skill(
        bank, failure_symptom="x", violated_assumption="y",
        corrected_rule="z", transition_edge="a->b") is None
    assert apply_skill_outcome_feedback(bank, ["r_1"], success=False) == {}
    assert bank.record_skill_outcome(["r_1"], success=False) == {}
    assert bank.get_by_id("r_1").retrieval_weight == 1.0
    r = SkillRetriever(bank)
    res = r.retrieve_for_task(None, query_text="code", failure_symptom="boom")
    assert [x.skill.id for x in res] == ["gen_1"]
    legacy = r.format_for_prompt(res)
    assert legacy == r.format_for_prompt(r.retrieve_for_task(None))
    assert "Failure Lessons" not in legacy


def test_legacy_db_migrates_in_place(tmp_path):
    db = tmp_path / "skills.db"
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE skills (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, skill_type TEXT NOT NULL,
        principle TEXT NOT NULL, when_to_apply TEXT NOT NULL, task_types TEXT NOT NULL,
        source_trajectory_ids TEXT NOT NULL, source_outcome TEXT NOT NULL,
        confidence REAL, retrieval_count INTEGER, effectiveness_score REAL,
        embedding_idx INTEGER, created_at TEXT, updated_at TEXT, revision INTEGER,
        deprecated INTEGER, parent_id TEXT, teacher_model TEXT)""")
    conn.execute(
        "INSERT INTO skills VALUES ('old_1','T','routing','P','W','[\"*\"]','[]',"
        "'success',0.7,0,0.5,NULL,'2026-01-01T00:00:00','2026-01-01T00:00:00',1,0,NULL,'t')")
    conn.commit()
    conn.close()
    b = SkillBank(db_path=db, faiss_path=tmp_path, embedding_dim=8)
    try:
        s = b.get_by_id("old_1")
        assert s is not None and s.principle == "P"
        assert (s.delta_metadata, s.failure_streak, s.retrieval_weight, s.quarantined) == (
            None, 0, 1.0, False)
        cols = {r["name"] for r in b._conn.execute("PRAGMA table_info(skills)")}
        assert {"delta_metadata", "failure_streak", "retrieval_weight", "quarantined"} <= cols
        assert b.count() == 1
    finally:
        b.close()
    legacy = {k: v for k, v in s.to_dict().items()
              if k not in ("delta_metadata", "failure_streak", "retrieval_weight", "quarantined")}
    assert Skill.from_dict(legacy).id == "old_1"


@pytest.mark.parametrize("failed,recovered,edge", [
    ({"role": "frontdoor", "failure_symptom": "answer truncated mid-proof",
      "violated_assumption": "frontdoor can finish long proofs", "trajectory_id": "t1"},
     {"role": "architect", "corrected_rule": "route long proofs to architect",
      "trajectory_id": "t2"}, "frontdoor->architect"),
    ({"role": "verifier_reject", "failure_symptom": "verifier rejected unit test output"},
     {"role": "turn2_fix", "corrected_rule": "rerun tests before answering",
      "transition_edge": "verifier_reject->turn2_fix"}, "verifier_reject->turn2_fix"),
])
def test_delta_distillation_from_pairs(bank, failed, recovered, edge):
    sk = extract_delta_from_trajectory_pair(bank, failed, recovered, enabled=True)
    assert sk is not None and sk.skill_type == "failure_lesson"
    assert sk.source_outcome == "mixed"
    assert sk.delta_metadata["transition_edge"] == edge
    assert set(sk.delta_metadata) == {
        "failure_symptom", "violated_assumption", "corrected_rule", "transition_edge"}
    back = bank.get_by_id(sk.id)
    assert back.delta_metadata == sk.delta_metadata
    assert back.retrieval_weight == 1.0 and back.quarantined is False


def test_drift_bm25_retrieval_preserves_positive_recall(bank):
    emb = np.zeros(8, dtype=np.float32)
    emb[0] = 1.0
    bank.store(_skill("route_1", "Code to coder", "Send code tasks to coder"), embedding=emb)
    delta = distill_contrastive_delta_skill(
        bank, failure_symptom="answer truncated mid-proof",
        violated_assumption="frontdoor finishes proofs",
        corrected_rule="route long proofs to architect",
        transition_edge="frontdoor->architect", enabled=True)
    bank.store(_skill("route_2", "Unrelated", "Cache embeddings"))
    r = SkillRetriever(bank)
    res = r.retrieve_for_task(emb, query_text="proof truncated", contrastive_enabled=True)
    ids = [x.skill.id for x in res]
    assert "route_1" in ids and delta.id in ids and "route_2" not in ids
    src = {x.skill.id: x.source for x in res}
    assert src[delta.id] == "delta_contrastive" and src["route_1"] == "task_specific"
    assert len(ids) == len(set(ids))
    prompt = r.format_for_prompt(res)
    assert "### Failure Lessons" in prompt and "mid-proof" in prompt
    scored = bm25_score_skills("proof truncated", bank.get_skills())
    assert scored[0][0].id == delta.id


def test_stale_decay_then_quarantine_excludes_from_retrieval(bank):
    bank.store(_skill("route_1", "Stale rule", "use stale thing", stype="routing"))
    bank.store(_skill("gen_1", "Gen", "general", stype="general"))
    cfg = StaleSkillDecayConfig()
    out = apply_skill_outcome_feedback(bank, ["route_1"], success=False, enabled=True)
    s = bank.get_by_id("route_1")
    assert s.retrieval_weight == pytest.approx(cfg.decay_factor)
    assert s.confidence == pytest.approx(0.8 - cfg.confidence_penalty)
    assert s.failure_streak == 1 and not s.quarantined
    assert out["route_1"]["failure_streak"] == 1
    r = SkillRetriever(bank)
    assert "route_1" in [x.skill.id for x in
                         r.retrieve_for_task(None, query_text="stale", contrastive_enabled=True)]
    bank.record_skill_outcome(["route_1"], success=False, enabled=True)
    s = bank.get_by_id("route_1")
    assert s.quarantined and s.failure_streak == 2
    ids = [x.skill.id for x in
           r.retrieve_for_task(None, query_text="stale", contrastive_enabled=True)]
    assert "route_1" not in ids and "gen_1" in ids
    # success recovers weight but never auto-unquarantines
    apply_skill_outcome_feedback(bank, ["route_1"], success=True, enabled=True)
    s = bank.get_by_id("route_1")
    assert s.failure_streak == 0 and s.quarantined
    assert s.retrieval_weight > cfg.decay_factor ** 2
    assert bank.get_skills(exclude_quarantined=True, skill_type="routing") == []
    assert len(bank.get_skills(skill_type="routing")) == 1


def test_pair_triggers_feedback_on_cited_skills(bank):
    bank.store(_skill("route_1", "Old", "old rule"))
    extract_delta_from_trajectory_pair(
        bank,
        {"role": "frontdoor", "failure_symptom": "wrong", "cited_skill_ids": ["route_1"]},
        {"role": "architect", "corrected_rule": "escalate"}, enabled=True)
    assert bank.get_by_id("route_1").failure_streak == 1
