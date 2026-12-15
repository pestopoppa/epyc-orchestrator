import json
from pathlib import Path
import sqlite3
import tempfile

import pytest

from scripts.memory import curate_t4_agent_eval as c
from scripts.memory import harvest_harness_skills as hh


PROMPT = (
    "Fix the parser regression in src/parser.py where nested expressions fail. "
    "Inspect the token handling and implement a correction that preserves operator precedence. "
    "Add regression tests in tests/test_parser.py for nested parentheses and invalid input, "
    "then verify the existing parser cases and explain the cause with evidence."
)


def turns(prompt=PROMPT):
    return [
        {"role": "user", "text": prompt},
        {"role": "assistant", "text": "Inspect parser implementation and reproduce."},
        {"role": "tool_call", "text": "read: src/parser.py"},
        {"role": "tool_result", "text": "Parser source read."},
        {"role": "tool_call", "text": "shell: pytest tests/test_parser.py"},
        {"role": "tool_result", "text": "passed"},
    ]


def write_trace(path, prompt=PROMPT, **metadata):
    rows = []
    for t in turns(prompt):
        rows.append({"role": t["role"], "content": t["text"], **metadata})
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_clean_self_contained_candidate_no_answers():
    t = turns()
    t[-1]["text"] = "UNIQUE_ASSISTANT_ANSWER"
    rec, status = c.candidate(t, "source")
    assert status == "kept"
    assert rec["prompt"] == PROMPT and rec["complexity_tier"] == "T4"
    assert rec["domain_tag"] == "debugging"
    assert all(rec[k] for k in ("expected_signals", "anti_patterns", "tool_requirements"))
    assert "UNIQUE_ASSISTANT_ANSWER" not in json.dumps(rec)
    assert any(s.get("target") == "src/parser.py" for s in rec["expected_signals"])


@pytest.mark.parametrize(
    "extra", ["sk-" + "x" * 32, "person@example.com", "/home/alice/private", "192.168.10.2"]
)
def test_privacy_drops_even_redactable(extra):
    assert c.candidate(turns(PROMPT + " " + extra), "s")[1] == "dropped_privacy"


def test_fail_closed_detector(monkeypatch):
    monkeypatch.setattr(hh, "scrub_text", lambda _: None)
    assert c.candidate(turns(), "s")[1] == "dropped_privacy"


def test_ceremony_stripping_and_strict_cap():
    rec, status = c.candidate(turns(PROMPT + "\nread CLAUDE.md"), "s")
    assert status == "kept" and "CLAUDE" not in rec["prompt"]
    t = turns(PROMPT + "\n" + "read CLAUDE.md\n" * 80)
    assert c.candidate(t, "s", max_ceremony=1)[1] == "dropped_ceremony"


@pytest.mark.parametrize(
    "prompt",
    [
        "continue as above src/parser.py",
        PROMPT + " Continue the previous session.",
        PROMPT + " benchmark T2",
        "Fix a bug and verify it " * 20,
    ],
)
def test_quality_and_benchmark_guards(prompt):
    assert c.candidate(turns(prompt), "s")[0] is None


def test_turn_and_tool_minimum():
    assert c.candidate(turns()[:3], "s")[1] == "dropped_quality"
    t = turns()
    t[2]["role"] = "assistant"
    assert c.candidate(t, "s")[1] == "dropped_quality"


def test_overlap_normalization_substring_and_paraphrase():
    assert c.overlaps(PROMPT.upper(), [c.normalize(PROMPT)])
    assert c.overlaps(PROMPT, [c.normalize("nested expressions fail")])
    assert c.overlaps(PROMPT.replace("regression", "defect"), [c.normalize(PROMPT)])
    assert not c.overlaps(PROMPT, ["design database replication topology"])


def test_nested_exclusions_and_ledger(tmp_path):
    ledger = tmp_path / "done.json"
    ledger.write_text('["a", "b"]')
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"skills": [{"source_trajectory_ids": ["native"]}]}))
    journal = tmp_path / "journal.jsonl"
    journal.write_text(
        json.dumps({"eval_details": {"details": [{"question_id": "q", "question": PROMPT}]}})
    )
    ids, jids, prompts = c.exclusions([str(ledger), str(manifest)], [str(journal)])
    assert ids == {"a", "b", "native"} and jids == {"q"}
    assert c.overlaps(PROMPT, prompts)
    with pytest.raises(ValueError):
        c.exclusions([str(tmp_path / "missing")], [str(journal)])
    ledger.write_text("broken-json")
    with pytest.raises(ValueError):
        c.exclusions([str(ledger)], [str(journal)])


def test_sqlite_read_only_and_refusal(tmp_path):
    path = tmp_path / "archive.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE messages(idx INTEGER, role TEXT, content TEXT)")
    conn.executemany(
        "INSERT INTO messages VALUES(?,?,?)",
        [(i, t["role"], t["text"]) for i, t in enumerate(turns())],
    )
    conn.commit()
    conn.close()
    before = path.read_bytes()
    result, _ = c.sqlite_turns(path)
    assert result == turns() and before == path.read_bytes()
    link = tmp_path / "opencode.db"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        c.sqlite_turns(link)
    alias = tmp_path / "alias.db"
    alias.symlink_to(link)
    with pytest.raises(ValueError):
        c.sqlite_turns(alias)


def test_sqlite_opaque_fails_closed(tmp_path):
    path = tmp_path / "opaque.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE steps(step_payload BLOB)")
    with pytest.raises(ValueError):
        c.sqlite_turns(path)


def test_curate_disjoint_native_path_prompt_and_duplicates(tmp_path):
    paths = [
        write_trace(tmp_path / f"{i}.jsonl", **({"trajectory_id": "native"} if i == 1 else {}))
        for i in range(5)
    ]
    before = [p.read_bytes() for p in paths]
    with tempfile.TemporaryDirectory(dir="/mnt/raid0/llm/tmp") as scratch:
        out = Path(scratch) / "suite.jsonl"
        stats = c.curate(
            [("antigravity", p) for p in paths],
            out,
            {hh.source_hash(paths[0]), "native"},
            set(),
            [],
            limit=60,
        )
        assert stats["total_scanned"] == 5 and stats["kept"] == 1
        assert stats["dropped_disjoint"] == 4
        assert json.loads((out.parent / "manifest.json").read_text()) == stats
        assert out.stat().st_mode & 0o777 == 0o600
        assert sum(stats["domains"].values()) == 1 and stats["llm_calls"] == 0
    assert before == [p.read_bytes() for p in paths]


def test_journal_overlap_and_output_safety(tmp_path):
    path = write_trace(tmp_path / "trace.jsonl")
    with pytest.raises(ValueError):
        c.curate([("antigravity", path)], tmp_path / "output", set(), set(), [])
    with tempfile.TemporaryDirectory(dir="/mnt/raid0/llm/tmp") as scratch:
        out = Path(scratch) / "suite.jsonl"
        stats = c.curate([("antigravity", path)], out, set(), set(), [c.normalize(PROMPT)])
        assert stats["kept"] == 0 and stats["dropped_disjoint"] == 1
        assert out.read_text() == ""


def test_cli_errors_do_not_echo_sensitive_inputs(tmp_path, capsys):
    secret = "sk-" + "s" * 32
    args = [
        "--exclude-skillbank-manifest",
        str(tmp_path / secret),
        "--exclude-journals",
        str(tmp_path / "absent"),
        "--output",
        str(tmp_path / "out"),
    ]
    assert c.main(args) == 2
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert json.loads(captured.out) == {"error_count": 1}


def test_skillbank_copy_prompt_exclusion(tmp_path):
    manifest = tmp_path / "trajectories.jsonl"
    manifest.write_text(
        json.dumps({"source_id": "different-path-hash", "sanitized_turns": turns()})
    )
    journal = tmp_path / "journal.jsonl"
    journal.write_text(
        json.dumps({"question_id": "other", "question": "Independent database topology task"})
    )
    ids, _, prompts = c.exclusions([str(manifest)], [str(journal)])
    assert "different-path-hash" in ids and c.overlaps(PROMPT, prompts)


def test_cli_success_counts_only(tmp_path, capsys):
    agy = tmp_path / "agy"
    transcript = agy / "brain" / "x" / ".system_generated" / "logs" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True)
    write_trace(transcript)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('["excluded-source"]')
    journal = tmp_path / "journal.jsonl"
    journal.write_text(
        json.dumps({"question_id": "unrelated", "question": "Independent replication design"})
    )
    with tempfile.TemporaryDirectory(dir="/mnt/raid0/llm/tmp") as scratch:
        args = [
            "--agy-root",
            str(agy),
            "--vault-root",
            str(tmp_path / "empty"),
            "--exclude-skillbank-manifest",
            str(manifest),
            "--exclude-journals",
            str(journal),
            "--output",
            str(Path(scratch) / "suite.jsonl"),
            "--limit",
            "1",
        ]
        assert c.main(args) == 0
        output = capsys.readouterr().out
        assert json.loads(output)["kept"] == 1
        assert "parser" not in output and PROMPT not in output


def test_selects_request_after_setup_and_sanitizes_unexported_results():
    t = [{"role": "user", "text": "Workspace setup information."}] + turns()
    t[-1]["text"] = "Test passed using token sk-" + "x" * 32
    rec, status = c.candidate(t, "source")
    assert status == "kept" and rec["prompt"] == PROMPT
    assert "sk-" not in json.dumps(rec)
    assert any(s["check"] == "requested_requirement" for s in rec["expected_signals"])


def test_sqlite_uncheckpointed_wal_rejected(tmp_path):
    db = tmp_path / "archive.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE messages(idx INTEGER, role TEXT, content TEXT)")
    Path(str(db) + "-wal").write_bytes(b"not-checkpointed")
    before = db.read_bytes()
    with pytest.raises(ValueError, match="uncheckpointed WAL"):
        c.sqlite_turns(db)
    assert db.read_bytes() == before
