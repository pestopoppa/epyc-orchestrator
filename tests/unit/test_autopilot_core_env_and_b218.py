"""LOOP-78 B2-18: shared env readers, qid dedupe, journal-shard delegation."""

from __future__ import annotations

import logging

from scripts.autopilot import eval_task_coverage_report, journal_shards, preflight_audit
from src.autopilot_core import env as env_mod
from src.autopilot_core import mutation_guards, question_identity
from src.autopilot_core.env import env_float, env_int


def test_env_float_valid_and_clamp(monkeypatch):
    monkeypatch.setenv("B218_F", "2.5")
    assert env_float("B218_F", 1.0) == 2.5
    assert env_float("B218_F", 1.0, minimum=5.0) == 5.0
    monkeypatch.delenv("B218_F")
    assert env_float("B218_F", 1.0) == 1.0


def test_env_int_valid_and_clamp(monkeypatch):
    monkeypatch.setenv("B218_I", "7")
    assert env_int("B218_I", 1) == 7
    assert env_int("B218_I", 1, minimum=10) == 10


def test_env_invalid_warns_once(monkeypatch, caplog):
    env_mod._warned.clear()
    monkeypatch.setenv("B218_BAD", "abc")
    monkeypatch.setenv("B218_NAN", "nan")
    with caplog.at_level(logging.WARNING):
        assert env_float("B218_BAD", 3.0) == 3.0
        assert env_float("B218_BAD", 3.0) == 3.0
        assert env_int("B218_BAD", 4, minimum=6) == 6
        assert env_float("B218_NAN", 1.5) == 1.5
    msgs = [r.getMessage() for r in caplog.records if "B218_BAD" in r.getMessage()]
    assert len(msgs) == 1
    assert any("B218_NAN" in r.getMessage() for r in caplog.records)


def test_stable_question_qid_is_shared():
    assert mutation_guards.stable_question_qid is question_identity.stable_question_qid


def test_shard_resolution_delegates_and_excludes_backup(tmp_path):
    for name in (
        "autopilot_journal.jsonl",
        "autopilot_journal_2.jsonl",
        "autopilot_journal_backup.jsonl",
    ):
        (tmp_path / name).write_text("{}\n", encoding="utf-8")
    expected = journal_shards.resolve_journal_paths(tmp_path / "autopilot_journal.jsonl")
    assert [p.name for p in expected] == ["autopilot_journal.jsonl", "autopilot_journal_2.jsonl"]
    assert eval_task_coverage_report.resolve_journal_paths(None, tmp_path) == expected
    assert eval_task_coverage_report.resolve_journal_paths([tmp_path], tmp_path) == expected
    assert preflight_audit._jsonl_paths(tmp_path) == expected
    assert preflight_audit._jsonl_paths(tmp_path / "autopilot_journal.jsonl") == expected
    for got in (
        eval_task_coverage_report.resolve_journal_paths(None, tmp_path),
        preflight_audit._jsonl_paths(tmp_path),
    ):
        assert "autopilot_journal_backup.jsonl" not in {p.name for p in got}
