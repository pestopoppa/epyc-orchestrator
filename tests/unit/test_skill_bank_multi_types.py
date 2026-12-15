import sqlite3

import numpy as np
import pytest

from orchestration.repl_memory.skill_bank import Skill, SkillBank
from orchestration.repl_memory.skill_retriever import SkillRetriever


@pytest.mark.parametrize("skill_type", ["tool_use", "decomposition", "failure_lesson", "routing"])
def test_store_reload_and_retrieve(tmp_path, skill_type):
    path = tmp_path / "skills.db"
    bank = SkillBank(db_path=path, faiss_path=tmp_path, embedding_dim=8)
    skill = Skill(id=skill_type, title=skill_type, skill_type=skill_type,
                  principle="Use this strategy.", when_to_apply="For testing")
    embedding = np.ones(8, dtype=np.float32)
    bank.store(skill, embedding)
    bank.close()
    bank = SkillBank(db_path=path, faiss_path=tmp_path, embedding_dim=8)
    assert bank.get_by_id(skill_type).skill_type == skill_type
    assert [s.id for s in bank.get_skills(skill_type=skill_type)] == [skill_type]
    retriever = SkillRetriever(bank)
    results = retriever.retrieve_for_task(embedding)
    assert [r.skill.id for r in results] == [skill_type]
    assert skill_type in retriever.format_for_prompt(results)
    bank.close()


def test_legacy_constraint_migration_preserves_rows(tmp_path):
    path = tmp_path / "skills.db"
    bank = SkillBank(db_path=path, faiss_path=tmp_path, embedding_dim=8)
    bank.store(Skill(id="old", title="Old", skill_type="routing",
                     principle="Keep it", when_to_apply="Always"))
    bank.close()
    with sqlite3.connect(path) as conn:
        schema = conn.execute("SELECT sql FROM sqlite_master WHERE name='skills'").fetchone()[0]
        legacy = schema.replace(", 'tool_use', 'decomposition'", "")
        conn.execute("PRAGMA writable_schema=ON")
        conn.execute("UPDATE sqlite_master SET sql=? WHERE name='skills'", (legacy,))
        conn.execute("PRAGMA writable_schema=OFF")
    bank = SkillBank(db_path=path, faiss_path=tmp_path, embedding_dim=8)
    assert bank.get_by_id("old").principle == "Keep it"
    bank.store(Skill(id="new", title="New", skill_type="tool_use",
                     principle="Use tools", when_to_apply="Always"))
    assert bank.count() == 2
    bank.close()


@pytest.mark.parametrize("skill_type", ["unknown", "", "Tool_use"])
def test_invalid_types_rejected(skill_type):
    with pytest.raises(ValueError, match="Invalid skill_type"):
        Skill(id="bad", title="Bad", skill_type=skill_type,
              principle="No", when_to_apply="Never")
