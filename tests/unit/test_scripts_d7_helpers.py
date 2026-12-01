"""Unit tests for LOOP-88 / D7 script helpers (A5-13, A5-14, A5-15, A5-24, A5-25)."""

from __future__ import annotations

import json
import re
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from scripts._io import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    read_jsonl,
)
from scripts.datasets import _common as datasets_common
from scripts.graph_router import (
    build_offline_reward_oracle_stress_rows as gr_stress,
    prepare_answer_equivalence_review as gr_prepare,
)
from scripts.registry import stack_change_pipeline
from scripts.server import bench_core_claim
from scripts.tasks import materialize_real_suite_v1 as tasks_materialize
from scripts.validate import stack_change_guard

REPO_ROOT = Path(__file__).resolve().parents[2]


# ── A5-13: Shared JSONL reader semantics ────────────────────────────────────


def test_read_jsonl_flag_matrix(tmp_path: Path) -> None:
    missing = tmp_path / "absent.jsonl"
    assert read_jsonl(missing, missing_ok=True) == []
    with pytest.raises(FileNotFoundError):
        read_jsonl(missing, missing_ok=False)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n   \n", encoding="utf-8")
    assert read_jsonl(empty, allow_empty=True) == []
    with pytest.raises(ValueError, match="no rows"):
        read_jsonl(empty, allow_empty=False)
    with pytest.raises(SystemExit, match="no rows"):
        read_jsonl(empty, allow_empty=False, error_cls=SystemExit)

    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text('{"a": 1}\n[1, 2]\n{"b": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":2: row must be an object"):
        read_jsonl(mixed, non_object="raise")
    assert read_jsonl(mixed, non_object="skip") == [{"a": 1}, {"b": 2}]
    assert read_jsonl(mixed, non_object="keep") == [{"a": 1}, [1, 2], {"b": 2}]

    annotated = read_jsonl(mixed, non_object="skip", annotate_line=True)
    assert annotated == [{"a": 1, "_source_line": 1}, {"b": 2, "_source_line": 3}]

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"ok": 1}\n{not json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":2: invalid JSONL row"):
        read_jsonl(bad)


def test_migrated_jsonl_loaders_preserve_semantics(tmp_path: Path) -> None:
    p = tmp_path / "rows.jsonl"
    p.write_text('{"x": 1}\n[9]\n', encoding="utf-8")

    # tasks_materialize skips non-object rows
    assert tasks_materialize.load_jsonl(p) == [{"x": 1}]
    # gr_stress raises ValueError on non-object rows
    with pytest.raises(ValueError, match="row must be an object"):
        gr_stress.load_jsonl(p)
    # gr_prepare raises SystemExit on non-object rows
    with pytest.raises(SystemExit, match="row must be an object"):
        gr_prepare.load_jsonl(p)
    # datasets_common returns [] for missing and annotates _source_line
    assert datasets_common.load_jsonl(tmp_path / "missing.jsonl") == []
    good = tmp_path / "good.jsonl"
    good.write_text('{"k": "v"}\n', encoding="utf-8")
    assert datasets_common.load_jsonl(good) == [{"k": "v", "_source_line": 1}]


# ── A5-14: Shared atomic write helpers ──────────────────────────────────────


def test_atomic_write_text_json_and_mode(tmp_path: Path) -> None:
    txt_path = tmp_path / "sub" / "hello.txt"
    atomic_write_text(txt_path, "hello\n", fsync=False, mode=0o600)
    assert txt_path.read_text(encoding="utf-8") == "hello\n"
    assert stat.S_IMODE(txt_path.stat().st_mode) == 0o600

    json_path = tmp_path / "state.json"
    atomic_write_json(json_path, {"b": 2, "a": 1}, fsync=True)
    raw = json_path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert json.loads(raw) == {"a": 1, "b": 2}
    # No temp files left behind
    assert [p.name for p in tmp_path.iterdir() if ".tmp." in p.name] == []


def test_atomic_write_cleans_up_temp_file_on_error(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "out.bin"

    def _boom(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("scripts._io.os.replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_bytes(target, b"payload", fsync=False)

    assert not target.exists()
    assert [p.name for p in tmp_path.iterdir() if ".tmp." in p.name] == []


def test_atomic_write_concurrent_writers_produce_valid_json(tmp_path: Path) -> None:
    target = tmp_path / "concurrent.json"

    def _writer(i: int) -> None:
        atomic_write_json(target, {"writer": i, "items": list(range(20))}, fsync=False)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_writer, range(30)))

    parsed = json.loads(target.read_text(encoding="utf-8"))
    assert "writer" in parsed and len(parsed["items"]) == 20
    assert [p.name for p in tmp_path.iterdir() if ".tmp." in p.name] == []


# ── A5-15: Argv-aware process matching ──────────────────────────────────────


def test_running_processes_ignores_quoted_planner_prompts(monkeypatch) -> None:
    fake_ps = "\n".join(
        [
            "  PID COMMAND",
            '10001 claude --prompt "Check whether scripts/autopilot/autopilot.py start --max-trials 2000 is running"',
            "10002 .venv/bin/python3 scripts/autopilot/autopilot.py start --max-trials 2000",
            "10003 /usr/bin/python3 scripts/benchmark/seed_specialist_routing.py --suites math",
            '10004 bash -c "echo seed_specialist_routing.py"',
        ]
    )

    def _fake_run(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=fake_ps, stderr="")

    monkeypatch.setattr(bench_core_claim.subprocess, "run", _fake_run)

    ap = bench_core_claim.running_processes("autopilot", exclude_pid=99999)
    assert [pid for pid, _ in ap] == [10002]
    assert bench_core_claim.is_autopilot_running() is True

    qw = bench_core_claim.running_processes("quiet_window", exclude_pid=99999)
    assert [pid for pid, _ in qw] == [10002, 10003]


def test_running_processes_false_when_only_quoted_prompt_present(monkeypatch) -> None:
    fake_ps = "\n".join(
        [
            "  PID COMMAND",
            '20001 planner --note "do not run scripts/autopilot/autopilot.py start right now"',
        ]
    )

    def _fake_run(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=fake_ps, stderr="")

    monkeypatch.setattr(bench_core_claim.subprocess, "run", _fake_run)
    assert bench_core_claim.running_processes("autopilot", exclude_pid=99999) == []
    assert bench_core_claim.is_autopilot_running() is False


# ── A5-24: Single definition of hardcoded_surface_warning_bucket ────────────


def test_stack_change_pipeline_reuses_guard_warning_bucket() -> None:
    assert (
        stack_change_pipeline._hardcoded_surface_warning_bucket
        is stack_change_guard.hardcoded_surface_warning_bucket
    )
    assert stack_change_guard.hardcoded_surface_warning_bucket(
        "hardcoded_surface.waived.ports.extra"
    ) == "waived_ports"
    assert stack_change_guard.hardcoded_surface_warning_bucket(
        "hardcoded_surface.roles.foo"
    ) == "roles"
    assert stack_change_guard.hardcoded_surface_warning_bucket("other.warning") is None


# ── A5-25: No stale pre-move scripts/<name>.py usage paths in scripts/memory ─


def test_scripts_memory_usage_paths_are_not_stale_pre_move_paths() -> None:
    stale_re = re.compile(
        r"scripts/(?:migrate_to_faiss|q_scorer_runner|seed_graphs|"
        r"seed_success_patterns|backfill_faiss_embeddings)\.py"
    )
    memory_dir = REPO_ROOT / "scripts" / "memory"
    hits: list[str] = []
    for py_path in sorted(memory_dir.glob("*.py")):
        for lineno, line in enumerate(
            py_path.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            if stale_re.search(line):
                hits.append(f"{py_path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert hits == [], "Stale pre-move scripts/memory usage paths found:\n" + "\n".join(hits)
