import json
import sqlite3

import pytest

from scripts.skillbank import distill_vault_skills as distill


def clean_skill():
    return {
        "title": "Isolate Complex Failures",
        "skill_type": "general",
        "principle": "Reduce the failing input and inspect each boundary to identify the underlying cause.",
        "when_to_apply": "When debugging a complex coding or math problem.",
        "task_types": ["coding"],
    }


@pytest.mark.parametrize(
    "term", ["CLAUDE.md", "handoff", "antigravity", "/workspace/", "7B", "235B", "27B"]
)
def test_reject_meta_and_stale(term):
    item = clean_skill()
    item["principle"] += " " + term
    assert distill.is_meta_or_stale_skill(item)


def test_accept_general_skill():
    assert distill.is_meta_or_stale_skill(clean_skill()) is None


def test_semantic_dedup():
    assert distill.dedup_by_embedding(["a", "b", "c"], [[1, 0], [0.99, 0.01], [0, 1]]) == ["a", "c"]


def test_ingest_stamps_teacher(tmp_path):
    db = tmp_path / "skills.db"
    distill.ingest(db, [clean_skill()], "mock", teacher_model="claude-opus")
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT teacher_model FROM skills").fetchone()[0] == "claude-opus"


def test_rebuild_from_json(tmp_path, monkeypatch):
    source = tmp_path / "input.json"
    source.write_text(json.dumps([clean_skill()]))
    pool = tmp_path / "pool.jsonl"
    pool.write_text("")
    monkeypatch.setattr(distill, "teach", lambda *_: pytest.fail("teacher invoked"))
    db = tmp_path / "skills.db"
    assert (
        distill.main(
            [
                "--rebuild-from-json",
                str(source),
                "--ingest-db",
                str(db),
                "--leakage-pool",
                str(pool),
                "--embedder",
                "mock",
                "--teacher-model",
                "claude-opus",
                "--output-json",
                str(tmp_path / "out.json"),
                "--output-receipt",
                str(tmp_path / "receipt.json"),
            ]
        )
        == 0
    )
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT teacher_model FROM skills").fetchone()[0] == "claude-opus"
