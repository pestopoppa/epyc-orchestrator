"""SkillBank factory shared by skill-related tests (A6-14)."""

from __future__ import annotations

from pathlib import Path


def make_skill_bank(tmp_path: Path, *, embedding_dim: int = 128, db_name: str = "skills.db"):
    """Build a SkillBank backed by SQLite + FAISS files under ``tmp_path``."""
    from orchestration.repl_memory.skill_bank import SkillBank

    return SkillBank(
        db_path=tmp_path / db_name,
        faiss_path=tmp_path,
        embedding_dim=embedding_dim,
    )
