import json
import stat
from types import SimpleNamespace

import pytest

from scripts.memory import harvest_harness_skills as hh
from scripts.memory.harvest_harness_skills import (
    contains_ceremony,
    privacy_safe,
    refuse_opencode,
    scrub_text,
    skill_allowed,
)


def test_ceremony_and_skill_admission():
    assert contains_ceremony("read " + "CLAUDE" + ".md")
    skill = SimpleNamespace(
        title="Use tests",
        principle="Check behavior",
        when_to_apply="During changes",
        to_dict=lambda: {"title": "Use tests"},
    )
    assert skill_allowed(skill)
    skill.principle = "run " + "serialized" + "_push"
    assert not skill_allowed(skill)


def test_scrubbing_and_post_check():
    synthetic = "sk-" + "a" * 32
    assert not privacy_safe(synthetic)
    cleaned = scrub_text(synthetic)
    assert cleaned is not None and synthetic not in cleaned and privacy_safe(cleaned)


def test_refuses_database_and_symlink(tmp_path):
    target = tmp_path / "opencode.db"
    link = tmp_path / "alias"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        refuse_opencode(link)


def _w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def _claude_rows(n_tools=4, extra_user=""):
    rows = [
        {"type": "user", "message": {"role": "user", "content": "fix the parser bug " + extra_user}}
    ]
    for i in range(n_tools):
        rows.append(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "text", "text": f"step {i}"},
                        {"type": "tool_use", "name": "Bash", "input": {"command": f"pytest t{i}"}},
                    ]
                },
            }
        )
        rows.append(
            {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}}
        )
    return rows


def test_parse_claude_and_codex(tmp_path):
    turns = hh.parse_vault_jsonl(_w(tmp_path / "a.jsonl", _claude_rows(2)))
    assert [t["role"] for t in turns].count("tool_call") == 2
    assert any(t["role"] == "tool_result" for t in turns)
    codex = [
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            },
        },
        {
            "type": "response_item",
            "payload": {"type": "function_call", "name": "sh", "arguments": "{}"},
        },
        {"type": "response_item", "payload": {"type": "function_call_output", "output": "done"}},
    ]
    roles = [t["role"] for t in hh.parse_vault_jsonl(_w(tmp_path / "b.jsonl", codex))]
    assert roles == ["user", "tool_call", "tool_result"]


def test_parse_antigravity(tmp_path):
    rows = [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "ok", "tool_calls": [{"name": "run", "args": {"x": 1}}]},
        {"role": "tool_result", "output": "fine"},
    ]
    turns = hh.parse_antigravity_transcript(_w(tmp_path / "transcript.jsonl", rows))
    assert [t["role"] for t in turns] == ["user", "assistant", "tool_call", "tool_result"]


def test_discover_sources_skips_legacy(tmp_path):
    agy = tmp_path / "agy"
    _w(agy / "brain/x/.system_generated/logs/transcript.jsonl", [{"role": "user", "content": "a"}])
    v = tmp_path / "vault"
    for rel in (
        "epyc/claude/s/a.jsonl",
        "twyne/codex/b.jsonl",
        "claude/legacy.jsonl",
        "codex/legacy.jsonl",
        "epyc/claude/2025-08-02/old.jsonl",
    ):
        _w(v / rel, [{"type": "user"}])
    found = hh.discover_sources(agy, v)
    names = sorted(p.name for _, p in found)
    assert names == ["a.jsonl", "b.jsonl", "transcript.jsonl"]
    assert len(hh.discover_sources(agy, v, limit=1)) == 1


def test_readers_refuse_opencode(tmp_path):
    with pytest.raises(ValueError):
        hh.parse_vault_jsonl(tmp_path / "opencode.db")
    with pytest.raises(ValueError):
        hh.parse_antigravity_transcript(tmp_path / "opencode.db")


def test_harvest_keeps_clean_and_hashes_path(tmp_path):
    path = _w(tmp_path / "a.jsonl", _claude_rows(4))
    rec, status = hh.harvest_file(path, "claude")
    assert status == "kept" and rec["tool_count"] == 4 and rec["ceremony_ratio"] == 0.0
    assert str(path) not in json.dumps(rec) and len(rec["source_id"]) == 16


def test_low_tool_drop(tmp_path):
    _, status = hh.harvest_file(_w(tmp_path / "a.jsonl", _claude_rows(2)), "claude")
    assert status == "dropped_low_tool"


def test_ceremony_span_strip_and_ratio_drop(tmp_path):
    cer = "\n".join("read CLAUDE" + ".md and BUS_" + "PROTOCOL now" for _ in range(2))
    # small ceremony span is stripped, trajectory kept
    rec, status = hh.harvest_file(_w(tmp_path / "a.jsonl", _claude_rows(4, "\n" + cer)), "claude")
    assert status == "kept" and 0 < rec["ceremony_ratio"] < 0.65
    assert not any(hh.contains_ceremony(t["text"]) for t in rec["sanitized_turns"])
    # zero-ceremony-only drops it
    _, status = hh.harvest_file(
        _w(tmp_path / "b.jsonl", _claude_rows(4, "\n" + cer)), "claude", zero_ceremony_only=True
    )
    assert status == "dropped_ceremony"
    # ceremony-dominated drops
    big = "\n".join("serialized" + "_push guard " * 30 for _ in range(20))
    _, status = hh.harvest_file(_w(tmp_path / "c.jsonl", _claude_rows(4, "\n" + big)), "claude")
    assert status == "dropped_ceremony"


def test_fail_closed_privacy_drop(tmp_path, monkeypatch):
    monkeypatch.setattr(hh, "scrub_text", lambda t: None if "parser" in t else t)
    _, status = hh.harvest_file(_w(tmp_path / "a.jsonl", _claude_rows(4)), "claude")
    assert status == "dropped_privacy"


def test_secret_never_in_output(tmp_path):
    secret = "sk-" + "b" * 30
    rec, status = hh.harvest_file(_w(tmp_path / "a.jsonl", _claude_rows(4, secret)), "claude")
    assert status in ("kept", "dropped_privacy")
    assert secret not in json.dumps(rec)


def test_teacher_loopback_only():
    assert hh.make_teacher("local", "http://127.0.0.1:8070")
    assert hh.make_teacher("local", "http://localhost:8070")
    for bad in ("http://example.com:8070", "http://10.0.0.5:8070", "https://api.openai.com"):
        with pytest.raises(ValueError):
            hh.make_teacher("local", bad)
    for cloud in ("claude", "codex"):
        with pytest.raises(ValueError):
            hh.make_teacher(cloud)


def test_cli_scan_aggregate_only(tmp_path, capsys):
    v = tmp_path / "vault"
    _w(v / "epyc/claude/a.jsonl", _claude_rows(4, "UNIQUE" + "MARKER"))
    _w(v / "epyc/codex/b.jsonl", _claude_rows(1))
    assert hh.main(["scan", "--vault-root", str(v)]) == 0
    out = capsys.readouterr().out
    stats = json.loads(out)
    assert stats["files_scanned"] == 2 and stats["kept"] == 1 and stats["dropped_low_tool"] == 1
    assert "MARKER" not in out and "parser" not in out


def test_cli_rejects_cloud_and_remote(tmp_path, capsys):
    t = _w(tmp_path / "t.jsonl", [{"source_id": "x"}])
    for argv in (
        ["--teacher", "claude"],
        ["--teacher", "local", "--local-url", "http://8.8.8.8:1"],
    ):
        assert (
            hh.main(["distill", "--trajectories", str(t), "--db-dir", str(tmp_path / "db")] + argv)
            == 2
        )
    assert not (tmp_path / "db").exists()


def test_end_to_end_mock(tmp_path, capsys):
    v = tmp_path / "vault"
    _w(v / "epyc/claude/a.jsonl", _claude_rows(4))
    out_dir, db = tmp_path / "out", tmp_path / "db"
    assert hh.main(["harvest", "--vault-root", str(v), "--out-dir", str(out_dir)]) == 0
    assert stat.S_IMODE(out_dir.stat().st_mode) == 0o700
    assert (out_dir / "trajectories.jsonl").exists() and (out_dir / "stats.json").exists()
    capsys.readouterr()
    assert (
        hh.main(
            [
                "distill",
                "--trajectories",
                str(out_dir / "trajectories.jsonl"),
                "--db-dir",
                str(db),
                "--teacher",
                "mock",
            ]
        )
        == 0
    )
    res = json.loads(capsys.readouterr().out)
    assert res["accepted"] >= 1 and res["db_rows"] >= 1
    assert {"distilled", "accepted", "rejected_ceremony_or_privacy", "db_rows"} <= set(res)
    assert stat.S_IMODE(db.stat().st_mode) == 0o700
    from orchestration.repl_memory.skill_bank import SkillBank, skill_embedding_text

    bank = SkillBank(db_path=db / "skills.db", faiss_path=db, embedding_dim=256)
    q = hh._HashEmbedder().embed_text(
        skill_embedding_text(
            "Verify changes with targeted tests",
            "Whenever a code change is made during a multi-step task.",
            ["*"],
        )
    )
    hits = bank.search_by_embedding(q, k=3, min_similarity=0.1)
    bank.close()
    assert hits and hits[0][0].title == "Verify changes with targeted tests"


def test_distill_gate_rejects_ceremony_skill(tmp_path):
    bad = json.dumps(
        [
            {
                "title": "Poll",
                "skill_type": "routing",
                "principle": "run serialized" + "_push first",
                "when_to_apply": "always",
                "task_types": ["*"],
            }
        ]
    )
    from orchestration.repl_memory.distillation.teachers import MockTeacher

    rec = {
        "source_id": "s1",
        "harness": "claude",
        "outcome": "success",
        "sanitized_turns": [{"role": "user", "text": "hi"}],
    }
    res = hh.distill_trajectories(
        [rec], tmp_path / "db", teacher=MockTeacher(["```json\n" + bad + "\n```"], "mock-teacher")
    )
    assert res["accepted"] == 0 and res["rejected_ceremony_or_privacy"] == 1


def test_live_bank_refused(tmp_path):
    from orchestration.repl_memory.skill_bank import DEFAULT_SKILLBANK_PATH

    with pytest.raises(ValueError):
        hh.distill_trajectories([], DEFAULT_SKILLBANK_PATH, "mock")


def _recs(n):
    return [
        {
            "source_id": f"s{i}",
            "harness": "claude",
            "outcome": "success",
            "sanitized_turns": [{"role": "user", "text": "fix bug " + "x" * 5000}],
        }
        for i in range(n)
    ]


def test_batching_resume_and_compaction(tmp_path):
    db = tmp_path / "db"
    r1 = hh.distill_trajectories(
        _recs(7), db, "mock", batch_size=3, max_trajectories=4, concurrency=3
    )
    assert r1["batches"] == 2 and r1["skipped_resumed"] == 0
    assert stat.S_IMODE(db.stat().st_mode) == 0o700
    assert len(json.loads((db / "distilled_sources.json").read_text())) == 4
    r2 = hh.distill_trajectories(_recs(7), db, "mock", batch_size=3, concurrency=3)
    assert r2["skipped_resumed"] == 4 and r2["batches"] == 1
    assert len(json.loads((db / "distilled_sources.json").read_text())) == 7
    assert len(json.dumps(hh._to_pipeline_trajectory(_recs(1)[0])["steps"])) <= 3200


def test_distill_uses_one_loop_across_batches(tmp_path):
    import asyncio
    from orchestration.repl_memory.distillation.teachers import MockTeacher

    class LoopTeacher(MockTeacher):
        def __init__(self):
            super().__init__(["```json\n" + hh._MOCK_RESPONSE + "\n```"] * 6, "mock-teacher")
            self.loops = []
            self.active = 0
            self.max_active = 0
            self.close_loop = None

        async def distill(self, prompt, max_tokens=4096):
            loop = asyncio.get_running_loop()
            assert not loop.is_closed()
            self.loops.append(loop)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                await asyncio.sleep(0.01)
                return await super().distill(prompt, max_tokens)
            finally:
                self.active -= 1

        async def close(self):
            self.close_loop = asyncio.get_running_loop()
            assert not self.close_loop.is_closed()

    teacher = LoopTeacher()
    result = hh.distill_trajectories(
        _recs(6), tmp_path / "db", teacher=teacher, batch_size=2, concurrency=2
    )
    assert result["batches"] == 3
    assert len(teacher.loops) == 6
    assert all(loop is teacher.loops[0] for loop in teacher.loops)
    assert teacher.close_loop is teacher.loops[0]
    assert teacher.max_active == 2


def test_inspect_and_promote(tmp_path, capsys):
    src, dst = tmp_path / "src", tmp_path / "dst"
    hh.distill_trajectories(_recs(2), src, "mock")
    assert hh.main(["inspect", "--db-dir", str(src)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert set(info) == {"db_rows", "by_type", "sample_titles"} and info["db_rows"] >= 1
    first = hh.promote(src, dst)
    assert first["promoted"] >= 1 and first["backup_dir"] is None
    second = hh.promote(src, dst)
    assert second["backup_dir"] and (tmp_path / "dst" / "skills.db").exists()
    assert not list(dst.glob("*.promote.tmp"))


def test_promote_rejects_contaminated(tmp_path):
    import sqlite3

    src, dst = tmp_path / "src", tmp_path / "dst"
    hh.distill_trajectories(_recs(1), src, "mock")
    con = sqlite3.connect(src / "skills.db")
    con.execute("UPDATE skills SET principle = ?", ("run serialized" + "_push first",))
    con.commit()
    con.close()
    with pytest.raises(ValueError):
        hh.promote(src, dst)
    assert not (dst / "skills.db").exists()


def test_distilled_specific_task_types_retrievable_via_wildcard(tmp_path):
    import numpy as np
    from orchestration.repl_memory.distillation.teachers import MockTeacher
    from orchestration.repl_memory.skill_bank import SkillBank
    from orchestration.repl_memory.skill_retriever import SkillRetrievalConfig, SkillRetriever

    resp = json.dumps(
        [
            {
                "title": "Locate code first",
                "skill_type": "routing",
                "principle": "Grep for the symbol before editing files.",
                "when_to_apply": "When asked to change unfamiliar code.",
                "task_types": ["harness_antigravity"],
                "source_outcome": "success",
            }
        ]
    )
    rec = {
        "source_id": "s1",
        "harness": "claude",
        "outcome": "success",
        "sanitized_turns": [{"role": "user", "text": "hi"}],
    }
    db = tmp_path / "db"
    res = hh.distill_trajectories(
        [rec], db, teacher=MockTeacher(["```json\n" + resp + "\n```"], "mock-teacher")
    )
    assert res["accepted"] == 1
    bank = SkillBank(db_path=db / "skills.db", faiss_path=db, embedding_dim=hh._EMBED_DIM)
    try:
        stored = bank.get_skills(deprecated=False, limit=10)
        assert (
            stored and "harness_antigravity" in stored[0].task_types and "*" in stored[0].task_types
        )
        emb = np.asarray(
            hh._HashEmbedder().embed_text(
                "Locate code first Grep for the symbol before editing files."
            ),
            dtype=np.float32,
        )
        got = SkillRetriever(
            bank, SkillRetrievalConfig(min_similarity=-1.0, min_confidence=0.0)
        ).retrieve_for_task(emb, task_type="code")
        assert any(r.skill.title == "Locate code first" for r in got)
    finally:
        bank.close()


@pytest.mark.parametrize(
    "kind,turns",
    [
        (
            "routing",
            [{"role": "assistant", "text": "Select the architect model for architecture."}],
        ),
        (
            "tool_use",
            [
                {"role": "tool_call", "text": "read: parser.py"},
                {"role": "tool_call", "text": "shell: pytest"},
            ],
        ),
        (
            "decomposition",
            [{"role": "assistant", "text": "Plan:\n1. Inspect parser\n2. Add tests"}],
        ),
        (
            "failure_lesson",
            [
                {"role": "tool_result", "text": "Error: import failed"},
                {"role": "tool_call", "text": "fix import"},
                {"role": "tool_result", "text": "tests passed"},
            ],
        ),
    ],
)
def test_structural_skill_types(kind, turns):
    rec = {"source_id": kind, "harness": "claude", "outcome": "success", "sanitized_turns": turns}
    assert hh.trajectory_skill_type(rec) == kind
    assert hh._to_pipeline_trajectory(rec)["procedural_type"] == kind


def test_multiple_types_stored_and_resumed(tmp_path):
    from orchestration.repl_memory.skill_bank import SkillBank

    records = [
        {
            "source_id": "tools",
            "sanitized_turns": [
                {"role": "tool_call", "text": "read"},
                {"role": "tool_call", "text": "test"},
            ],
        },
        {
            "source_id": "plan",
            "sanitized_turns": [
                {"role": "assistant", "text": "Plan parallel subtasks for implementation."}
            ],
        },
        {
            "source_id": "recovery",
            "sanitized_turns": [
                {"role": "tool_result", "text": "error"},
                {"role": "tool_result", "text": "passed"},
            ],
        },
        {
            "source_id": "route",
            "sanitized_turns": [{"role": "assistant", "text": "Select a model"}],
        },
    ]
    db = tmp_path / "db"
    result = hh.distill_trajectories(records, db, "mock")
    assert result["accepted"] == 4
    assert hh.inspect_db(db)["by_type"] == {
        "tool_use": 1,
        "decomposition": 1,
        "failure_lesson": 1,
        "routing": 1,
    }
    bank = hh._multi_type_bank(
        SkillBank, db_path=db / "skills.db", faiss_path=db, embedding_dim=hh._EMBED_DIM
    )
    try:
        skills = bank.get_skills(limit=10)
        assert len(skills) == 4 and all("*" in s.task_types for s in skills)
    finally:
        bank.close()
    assert hh.distill_trajectories(records, db, "mock")["skipped_resumed"] == 4


def test_distill_strict_ceremony_and_benchmark_guards(tmp_path):
    records = _recs(3)
    records[0]["ceremony_ratio"] = 0.151
    records[1]["sanitized_turns"][0]["text"] = "Solve the T4 benchmark question"
    records[2]["evaluator_provenance"] = {"schema": "untrusted"}
    result = hh.distill_trajectories(records, tmp_path / "db", "mock")
    assert result["accepted"] == result["distilled"] == 0
    assert json.loads((tmp_path / "db" / "distilled_sources.json").read_text()) == []


def test_refuses_intermediate_opencode_symlink(tmp_path):
    target = tmp_path / "archive.db"
    target.touch()
    middle = tmp_path / "opencode.db"
    middle.symlink_to(target)
    alias = tmp_path / "innocent.db"
    alias.symlink_to(middle)
    with pytest.raises(ValueError):
        refuse_opencode(alias)


def test_multitype_promotion_requires_production_reader_support(tmp_path, monkeypatch):
    from orchestration.repl_memory import skill_bank as bank_module

    rec = {
        "source_id": "tool",
        "sanitized_turns": [
            {"role": "tool_call", "text": "read"},
            {"role": "tool_call", "text": "test"},
        ],
    }
    hh.distill_trajectories([rec], tmp_path / "staged", "mock")
    # Fail closed if production reader lacks type support
    monkeypatch.setattr(bank_module, "SKILL_TYPES", ("general", "routing", "escalation", "failure_lesson"))
    with pytest.raises(ValueError, match="production SkillBank type support"):
        hh.promote(tmp_path / "staged", tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()

    # Succeeds and reloads cleanly when production SkillBank supports tool_use
    monkeypatch.undo()
    result = hh.promote(tmp_path / "staged", tmp_path / "production")
    assert result["promoted"] >= 1
    prod = tmp_path / "production"
    bank = bank_module.SkillBank(db_path=prod / "skills.db", faiss_path=prod, embedding_dim=256)
    try:
        skills = bank.get_skills(skill_type="tool_use")
        assert len(skills) >= 1
    finally:
        bank.close()
