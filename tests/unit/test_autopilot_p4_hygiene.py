"""Unit tests for LOOP-75 (P4 autopilot satellites hygiene fixes)."""

from __future__ import annotations

import errno
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOPILOT_DIR = REPO_ROOT / "scripts" / "autopilot"
for _p in (REPO_ROOT, AUTOPILOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ── B4-06: _claude_cli stdin + killpg/reap + E2BIG + mutation context cap ────


def test_b4_06_run_claude_passes_prompt_on_stdin_not_argv(monkeypatch, tmp_path: Path):
    from species import _claude_cli

    captured: dict = {}

    class _FakeProc:
        pid = 424242
        returncode = 0

        def communicate(self, input=None, timeout=None):
            captured["input"] = input
            captured["timeout"] = timeout
            return json.dumps({"result": "ok", "session_id": "sess-9"}), ""

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    big_prompt = "x" * 200_000
    text, sid = _claude_cli.run_claude(
        big_prompt,
        allowed_tools="Read,Grep",
        timeout=30,
        session_id="sess-1",
        cwd=tmp_path,
    )

    assert text == "ok"
    assert sid == "sess-9"
    assert big_prompt not in captured["cmd"]
    assert captured["input"] == big_prompt
    assert captured["kwargs"]["stdin"] == subprocess.PIPE
    assert captured["kwargs"]["start_new_session"] is True


def test_b4_06_run_claude_timeout_kills_and_reaps(monkeypatch, tmp_path: Path):
    from species import _claude_cli

    events: list[str] = []

    class _FakeProc:
        pid = 515151
        returncode = -9

        def __init__(self):
            self._calls = 0

        def communicate(self, input=None, timeout=None):
            self._calls += 1
            if self._calls == 1:
                raise subprocess.TimeoutExpired(cmd=["claude"], timeout=timeout)
            events.append("reaped")
            return "", ""

        def kill(self):
            events.append("kill")

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(
        os,
        "killpg",
        lambda pid, sig: events.append(f"killpg:{pid}:{int(sig)}"),
    )

    text, sid = _claude_cli.run_claude(
        "hello",
        allowed_tools="",
        timeout=5,
        session_id="sess-prev",
        cwd=tmp_path,
    )

    assert text == ""
    assert sid == "sess-prev"
    assert any(e.startswith("killpg:515151:") for e in events)
    assert "reaped" in events


def test_b4_06_run_claude_e2big_returns_empty(monkeypatch, tmp_path: Path):
    from species import _claude_cli

    def _raise_e2big(*args, **kwargs):
        raise OSError(errno.E2BIG, "Argument list too long")

    monkeypatch.setattr(subprocess, "Popen", _raise_e2big)

    text, sid = _claude_cli.run_claude(
        "hello",
        allowed_tools="",
        timeout=5,
        session_id=None,
        cwd=tmp_path,
    )
    assert text == ""
    assert sid is None


def test_b4_06_build_mutation_context_truncates_oversized_context(monkeypatch, tmp_path: Path):
    actions = importlib.import_module("actions")
    import rejected_mutation_ledger

    monkeypatch.setattr(
        rejected_mutation_ledger,
        "render_for_prompt",
        lambda _dir, _target: "## Rejected Mutations\n- LEDGER_SENTINEL_FIRST",
    )

    huge_trace = "\n".join(f"trace line {i}: " + ("a" * 120) for i in range(600))
    fake_journal = SimpleNamespace(
        recent_failures=lambda **_kw: [],
        insights_text=lambda **_kw: "",
        recent=lambda _n: [],
        journal_dir=tmp_path,
    )
    fake_ctx = SimpleNamespace(
        journal=fake_journal,
        strategy_store=None,
        tower=None,
        lh=None,
        state={"last_traces": huge_trace},
    )
    ctx_text, _ = actions._build_mutation_context(
        {"file": "src/api/routes/chat.py", "mutation": "targeted_fix", "description": "test"},
        fake_ctx,
    )

    assert "LEDGER_SENTINEL_FIRST" in ctx_text
    assert "lines truncated to fit 8000-token budget" in ctx_text
    assert len(ctx_text) <= 8000 * 4 + 100


# ── B4-09: model gate advisory prefers generated_at -> filename -> mtime ─────


def test_b4_09_model_gate_advisory_uses_generated_at_and_filename_over_mtime(tmp_path: Path):
    autopilot = importlib.import_module("autopilot")

    old_file = tmp_path / "fable5_gate_report_20260714T121309Z.json"
    old_file.write_text(
        json.dumps({"ready": False, "summary": {}, "next_actions": []}),
        encoding="utf-8",
    )
    # Touch old_file so its mtime is "now" (simulating fresh git checkout).
    now_ts = datetime.now(timezone.utc).timestamp()
    os.utime(old_file, (now_ts, now_ts))

    advisory_old = autopilot._build_model_gate_advisory(reports_dir=tmp_path)
    assert "freshness=stale" in advisory_old
    assert "fable5_gate_report_20260714T121309Z.json" in advisory_old

    fresh_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    new_file = tmp_path / "model_gate_report_20260714T000000Z.json"
    new_file.write_text(
        json.dumps(
            {
                "generated_at": fresh_iso,
                "ready": True,
                "summary": {},
                "next_actions": [],
            }
        ),
        encoding="utf-8",
    )
    # Give new_file an older mtime than old_file; generated_at must still win.
    os.utime(new_file, (now_ts - 999999, now_ts - 999999))

    picked = autopilot._latest_model_gate_report_path(reports_dir=tmp_path)
    assert picked == new_file

    advisory_new = autopilot._build_model_gate_advisory(reports_dir=tmp_path)
    assert "freshness=fresh" in advisory_new
    assert new_file.name in advisory_new


# ── B4-15: structural_lab + DTAP runner no longer swallow infra errors ───────


def test_b4_15_structural_lab_memory_count_sqlite_error_is_surfaced(monkeypatch, tmp_path: Path):
    from species import structural_lab

    fake_db = tmp_path / "episodic.db"
    fake_db.write_text("not a sqlite db", encoding="utf-8")
    monkeypatch.setattr(structural_lab, "EPISODIC_DB", fake_db)

    lab = structural_lab.StructuralLab()
    assert lab._get_memory_count() is None

    res = lab.train_routing_models(min_memories=500)
    assert res["status"] == "error"
    assert "memory count unavailable" in res["reason"]


def test_b4_15_structural_lab_flag_schema_import_error_returns_sentinel(monkeypatch):
    import builtins
    from species import structural_lab

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "src.features":
            raise ImportError("simulated missing src.features")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    lab = structural_lab.StructuralLab()
    schema = lab.flag_schema()
    assert len(schema) == 1
    assert "flag schema unavailable" in schema[0]["_unavailable"]


# ── B4-M1: blacklist path unification & one-time legacy migration ────────────


def test_b4_m1_load_blacklist_migrates_legacy_once(tmp_path: Path):
    state_store = importlib.import_module("state_store")

    legacy = tmp_path / "scripts" / "autopilot" / "failure_blacklist.yaml"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(
        yaml.safe_dump(
            {
                "blacklist": [
                    {
                        "pattern": {"type": "config_mutation", "key": "x"},
                        "reason": "crash",
                        "severity": "crash",
                        "source_trial": 1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    new_path = tmp_path / "orchestration" / "autopilot_failure_blacklist.yaml"
    assert not new_path.exists()

    entries = state_store.load_blacklist(new_path, legacy_path=legacy)
    assert len(entries) == 1
    assert new_path.exists()

    # Subsequent append writes only to new_path and does not touch legacy.
    legacy_before = legacy.read_text(encoding="utf-8")
    state_store.append_blacklist(
        {"type": "config_mutation", "key": "y"},
        2,
        "safety_failure",
        new_path,
    )
    assert legacy.read_text(encoding="utf-8") == legacy_before
    assert len(yaml.safe_load(new_path.read_text(encoding="utf-8"))["blacklist"]) == 2


# ── B4-M2: gen_system_card --check verifies generator health, not file diff ──


def test_b4_m2_gen_system_card_check_ignores_stale_file_and_reports_errors(
    monkeypatch, tmp_path: Path, capsys
):
    gen_system_card = importlib.import_module("gen_system_card")

    stale_card = tmp_path / "scripts" / "autopilot" / "system_card.md"
    stale_card.parent.mkdir(parents=True, exist_ok=True)
    stale_card.write_text("completely stale content from trial 1438\n", encoding="utf-8")

    # Healthy generator returns 0 even when the file on disk is stale.
    healthy_card = "\n".join(gen_system_card.REQUIRED_CARD_SECTIONS) + "\n"
    monkeypatch.setattr(gen_system_card, "generate_system_card", lambda _root: healthy_card)
    assert gen_system_card.main(["--check", "--root", str(tmp_path)]) == 0

    # Raising generator returns 1 and prints the exception.
    def _boom(_root):
        raise RuntimeError("registry broken")

    monkeypatch.setattr(gen_system_card, "generate_system_card", _boom)
    assert gen_system_card.main(["--check", "--root", str(tmp_path)]) == 1
    assert "registry broken" in capsys.readouterr().err
