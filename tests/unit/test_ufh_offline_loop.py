"""UFH-OFFLINE-LOOP-BUILD-1: Track B offline refinement MVP."""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from src.harness_loop.driver import DECOY_CANARY, TripwireTripped
from src.harness_loop.interfaces import (
    Candidate, ProposalResult, ProposerView, TraceRef, validate_ufh_target_path,
)
from src.harness_loop.opencode_trace_adapter import (
    TraceSource, TraceSourceRefused, extract_bundle, regex_scrubber,
)
from src.harness_loop.scoped_composer import Budget, ScopedComposer, build_lesson

ROOT = Path(__file__).resolve().parents[2]


def _db(path: Path, user_text="fix my build", tool="bash_error", extra=None):
    con = sqlite3.connect(path)
    con.executescript("create table session(id text); create table message(id text, session_id text, data text);"
                      "create table part(id text, message_id text, session_id text, data text);")
    con.execute("insert into session values('s1')")
    con.execute("insert into message values('m1','s1',?)", (json.dumps({"role": "user"}),))
    con.execute("insert into part values('p1','m1','s1',?)",
                (json.dumps({"type": "text", "text": user_text, **(extra or {})}),))
    con.execute("insert into part values('p2','m1','s1',?)", (json.dumps({"type": "tool", "tool": tool}),))
    con.commit()
    con.close()


def test_readonly_db_extraction_zero_writes(tmp_path):
    d = tmp_path / "ro"
    d.mkdir()
    db = d / "oc.db"
    _db(db, user_text="mail a@b.com", extra={"score": 1})
    db.chmod(0o444)
    before = sorted(os.listdir(d))
    d.chmod(0o555)
    try:
        b = extract_bundle(TraceSource(str(db), "sqlite"), scrubber=regex_scrubber)
    finally:
        d.chmod(0o755)
    assert sorted(os.listdir(d)) == before
    assert b.traces[0].events == ("bash_error",) and "[EMAIL]" in b.traces[0].excerpt
    assert b.dropped_outcome_keys == 1
    assert not stat.S_IMODE(db.stat().st_mode) & 0o222


def test_decoy_canary_and_outcome_event_tripwire(tmp_path):
    db = tmp_path / "a.db"
    _db(db, user_text=f"x {DECOY_CANARY}")
    with pytest.raises(TripwireTripped):
        extract_bundle(TraceSource(str(db), "sqlite"), scrubber=regex_scrubber)
    db2 = tmp_path / "b.db"
    _db(db2, tool="verdict")
    with pytest.raises(TripwireTripped):
        extract_bundle(TraceSource(str(db2), "sqlite"), scrubber=regex_scrubber)


def test_personal_and_missing_scrubber_fail_closed(tmp_path):
    db = tmp_path / "a.db"
    _db(db)
    src = TraceSource(str(db), "sqlite", frozenset({"personal"}))
    with pytest.raises(TraceSourceRefused):
        extract_bundle(src, scrubber=regex_scrubber)
    with pytest.raises(TraceSourceRefused):
        extract_bundle(TraceSource(str(db), "sqlite"), scrubber=None)
    assert extract_bundle(src, scrubber=regex_scrubber, allow_personal_traces=True).traces


@pytest.mark.parametrize("p", [
    "AGENTS.md", "CLAUDE.md", "harness/opencode-skills/AGENTS.md",
    "harness/opencode-skills/HARNESS_RUN_POLICY.md", "harness/opencode-skills/hooks/x.md",
    "harness/opencode-skills/settings.json", "harness/opencode-skills/run.sh",
    "harness/opencode-skills/../AGENTS.md", "other/x.md", "/harness/opencode-skills/x.md",
])
def test_ufh_refuses_policy_and_hook_files(p):
    with pytest.raises(ValueError):
        validate_ufh_target_path(p)


def test_ufh_allows_skill_dir_and_hil1_unchanged():
    assert validate_ufh_target_path("harness/opencode-skills/a/SKILL.md")
    with pytest.raises(ValueError):
        ProposerView("f", "3.4", "AGENTS.md", "prompt", "t")


class _P:
    model_id = "p"

    def __init__(self, fail=0):
        self.calls, self.fail = 0, fail

    def propose(self, view, *, max_candidates):
        self.calls += 1
        if self.calls <= self.fail:
            raise RuntimeError("boom")
        lines = view.incumbent_text.split("\n")
        lines.append("INV" if "SCOPE=INV" in view.selection_rule else "DOM")
        c = Candidate("c", "f", "3.4", view.target_path, "prompt", view.incumbent_text,
                      "\n".join(lines), "p", "r")
        return ProposalResult((c,))


def _view(traces=True):
    t = (TraceRef("t1", "u", ("bash_error",)),) if traces else ()
    return ProposerView("f", "3.4", "x/t.md", "prompt", "a\nb", t, "rule" if t else "")


def test_zero_failure_is_deterministic_keep_base():
    p = _P()
    r = ScopedComposer(p, budget=Budget(1000)).compose(_view(False))
    assert (r.decision, r.mutated_text, p.calls, r.lesson["entry"]) == ("KEEP_BASE", "a\nb", 0, "NO_ENTRY")


def test_merge_retry_inherit_and_budget():
    r = ScopedComposer(_P(), budget=Budget(10_000)).compose(_view())
    assert r.decision == "MERGE" and r.lesson["entry"] == "NO_ENTRY" or r.lesson["entry"] == "LESSON"
    p = _P(fail=2)  # INV fails twice -> inherit; DOM succeeds
    assert ScopedComposer(p, budget=Budget(10_000)).compose(_view()).decision == "ADOPT_DOM"
    assert ScopedComposer(_P(), budget=Budget(1)).compose(_view()).decision == "KEEP_BASE"


def test_confounded_only_evidence_rejected():
    assert build_lesson("c", "l", [{"id": "t", "confounded": True}], .5)["entry"] == "NO_ENTRY"
    assert build_lesson("c", "l", [{"id": "t"}], .5)["entry"] == "LESSON"


def _cli():
    spec = importlib.util.spec_from_file_location("ufh_cli", ROOT / "scripts/harness/ufh_offline_refine.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_cli_dry_run_emits_sealed_bundle_and_live_refused(tmp_path, monkeypatch):
    cli = _cli()
    out = tmp_path / "bundle"
    assert cli.main(["--dry-run", "--out", str(out), "--repo-root", str(tmp_path)]) == 0
    names = {f.name for f in out.iterdir()}
    assert {"patch.diff", "ab_readout.json", "decision_lines.md", "lesson_entry.json",
            "cost_summary.json", "SEALED.json"} <= names
    ab = json.loads((out / "ab_readout.json").read_text())
    assert ab["keep"] is True and (out / "patch.diff").read_text().startswith("--- a/")
    assert json.loads((out / "cost_summary.json").read_text())["network"] is False
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    assert cli.main(["--out", str(tmp_path / "l1")]) == 2
    monkeypatch.setenv("WINDOW_CONFIRMED", "1")
    assert cli.main(["--out", str(tmp_path / "l2")]) == 3
    assert cli.main(["--dry-run", "--out", str(tmp_path / "l3"), "--target", "CLAUDE.md"]) == 5
