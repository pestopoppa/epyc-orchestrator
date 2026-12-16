import importlib.util
import json
import sqlite3
from pathlib import Path

_p = Path(__file__).resolve().parents[2] / "scripts/skillbank/harvest_vault_traces.py"
_s = importlib.util.spec_from_file_location("hvt", _p)
hvt = importlib.util.module_from_spec(_s)
_s.loader.exec_module(hvt)

LONG = "Fix the parser bug in module so that the retry loop handles empty input properly. " * 3


def test_ceremony_strip():
    turns = [
        {"role": "user", "text": "<system-reminder>boilerplate " * 20 + "</system-reminder>"},
        {"role": "assistant", "tool": True, "cmd": None, "call_id": "a", "text": "[tool:Read] /x/CLAUDE.md"},
        {"role": "user", "is_result": True, "call_id": "a", "text": "# CLAUDE.md rules " * 10},
        {"role": "assistant", "tool": True, "cmd": "git status", "call_id": "b", "text": "[tool:Bash] git status"},
        {"role": "user", "is_result": True, "call_id": "b", "text": "On branch main clean"},
        {"role": "user", "text": LONG},
    ]
    clean, s = hvt.strip_ceremony(turns)
    assert [t["text"] for t in clean] == [LONG.strip()]
    assert s["turns_raw"] == 6 and s["turns_clean"] == 1
    assert s["raw_chars"] - s["clean_chars"] == s["ceremony_chars_removed"]
    assert s["ceremony_reduction_pct"] == round(100 * s["ceremony_chars_removed"] / s["raw_chars"], 2)


def test_redaction():
    sk = "sk-" + "a" * 16
    hf = "hf_" + "b" * 14
    gh = "ghp_" + "c" * 14
    num = "1234" * 4
    mail = "user" + "@" + "example.test"
    t = f"k {sk} {hf} Authorization: Bearer abc.def.ghijklmn {mail} {num} password=hunter22 {gh}"
    r = hvt.redact_secrets(t)
    for bad in (sk[:6], hf[:6], "abc.def", mail, num, "hunter22", gh[:6]):
        assert bad not in r


def test_leakage(tmp_path):
    pool = tmp_path / "pool.jsonl"
    pool.write_text(json.dumps({"prompt": "What is the capital of the fictional country Zarnovia?"}) + "\n")
    idx = hvt.LeakageIndex.from_pool(pool)
    assert idx.leaks([{"role": "user", "text": "what is the capital of the fictional country zarnovia? thanks"}])
    assert not idx.leaks([{"role": "user", "text": LONG}])


def test_cli_end_to_end(tmp_path):
    v = tmp_path / "vault"
    (v / "host/claude/proj").mkdir(parents=True)
    (v / "host/codex/2026/01/01").mkdir(parents=True)

    def cl(role, content):
        return json.dumps({"type": role, "message": {"role": role, "content": content}})

    secret = "sk-SECRETSECRET123456"
    lines = [
        cl("user", LONG + " contact me@x.com " + secret),
        cl("assistant", [{"type": "tool_use", "id": "1", "name": "Bash", "input": {"command": "pytest"}}]),
        cl("user", [{"type": "tool_result", "tool_use_id": "1", "content": "Traceback (most recent call last): AssertionError boom " * 3}]),
        cl("assistant", [{"type": "tool_use", "id": "2", "name": "Edit", "input": {"file_path": "a.py", "new_string": "x" * 50}}]),
        cl("assistant", [{"type": "text", "text": "Fixed the retry loop by guarding empty input in the parser. " * 3}]),
    ]
    (v / "host/claude/proj/s.jsonl").write_text("\n".join(lines))
    cx = [json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user",
          "content": [{"type": "input_text", "text": "Compare tradeoffs between design alternatives for the cache architecture. " * 3}]}}),
          json.dumps({"type": "response_item", "payload": {"type": "message", "role": "assistant",
          "content": [{"type": "output_text", "text": "The architecture tradeoff favors alternative B because of locality. " * 3}]}})]
    (v / "host/codex/2026/01/01/r.jsonl").write_text("\n".join(cx))
    db = tmp_path / "agy.db"
    con = sqlite3.connect(db)
    con.execute("create table conversation_summaries (title text, preview text)")
    con.execute("insert into conversation_summaries values ('t','p')")
    con.commit()
    con.close()
    out, rec = tmp_path / "o.jsonl", tmp_path / "r.json"
    rc = hvt.main(["--vault-root", str(v), "--agy-db", str(db), "--leakage-pool", str(tmp_path / "none"),
                   "--output-jsonl", str(out), "--output-receipt", str(rec)])
    assert rc == 0
    r = json.loads(rec.read_text())
    assert r["schema"] == "epyc.vault_ceremony_harvest.v1"
    assert r["files_scanned"] == 2 and r["agy_sessions"] == 1
    assert r["high_signal_kept"]["debugging_recovery"] == 1
    assert r["high_signal_kept"]["architecture_tradeoff"] == 1
    assert r["secret_redactions"] >= 2
    rt = rec.read_text()
    assert "retry loop" not in rt and secret not in rt
    assert secret not in out.read_text() and "me@x.com" not in out.read_text()
