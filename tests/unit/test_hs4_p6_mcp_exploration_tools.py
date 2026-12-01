#!/usr/bin/env python3
"""HS-4-P6 contract tests: bounded MCP exploration tools & catalog-growth gate.

Covers:
- MCP schema registration for ``code_search``, ``peek``, ``read_range``, ``grep``, ``peek_grep``
  (including ``root``, optional ``session_id``, and ``additionalProperties: false``).
- Fail-closed ``task_root.resolve_task_path`` resolution and active scope enforcement.
- Path escape refusal (``..``, outside absolute path, escaping symlinks) and FIFO refusal.
- Binary-file refusal (``\\x00`` bytes) on direct reads and clean skip during walks.
- Seat-aligned byte/line output caps (<=250 lines, <=12000 bytes, <=200 read lines, <=80 hits).
- ColGREP no-auto-build probe + bounded lexical fallback sharing ``lexical_code_search``.
- End-to-end verification of ``/workspace/scripts/harness/hs4_p6_catalog_gate.py`` on
  synthetic deterministic PASS, FAIL, UNKNOWN, and invalid manifests.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp import Client

from src.mcp_server import code_search, grep, mcp, peek, peek_grep, read_range
from src.repl_environment import mcp_exploration as me
from src.repl_environment import task_root as tr


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def sample_tree(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "kernel.cpp").write_text(
        "// header\n"
        "int mul_mat_q4k(int n) {\n"
        "    int acc = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        acc += i;\n"
        "    }\n"
        "    return acc;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "big.txt").write_text(
        "".join(f"line {i} needle\n" for i in range(1, 501)),
        encoding="utf-8",
    )
    (root / "blob.bin").write_bytes(b"\x7fELF\x00\x01\x02\x03binarypayload")

    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET_DO_NOT_READ\n", encoding="utf-8")
    os.symlink(outside, root / "escape_link.txt")
    os.symlink(tmp_path, root / "escape_dir")
    return root, outside


# ── 1. FastMCP catalog & schema contracts ─────────────────────────────────────


def test_hs4_p6_tools_registered_with_strict_schemas():
    async def _inspect():
        async with Client(mcp) as client:
            tools = {t.name: t.inputSchema for t in await client.list_tools()}
            undeclared = await client.call_tool(
                "peek",
                {"root": "/tmp", "path": "x", "undeclared_probe": 1},
                raise_on_error=False,
            )
            return tools, undeclared

    tools, undeclared = _run(_inspect())
    expected = ("code_search", "peek", "read_range", "grep", "peek_grep")
    for name in expected:
        assert name in tools
        schema = tools[name]
        assert schema.get("additionalProperties") is False
        assert "root" in schema.get("required", [])
        assert schema["properties"]["root"]["type"] == "string"
        assert schema["properties"]["session_id"]["type"] == "string"
        assert "session_id" not in schema.get("required", [])

    assert undeclared.is_error
    assert "undeclared_probe" in undeclared.content[0].text


def test_mcp_roundtrip_accepts_stamped_session_id(sample_tree):
    root, _ = sample_tree

    async def _call():
        async with Client(mcp) as client:
            return await client.call_tool(
                "read_range",
                {
                    "root": str(root),
                    "path": "src/kernel.cpp",
                    "start_line": 2,
                    "num_lines": 3,
                    "session_id": "ses_p6",
                },
                raise_on_error=False,
            )

    res = _run(_call())
    assert not res.is_error
    text = res.content[0].text
    assert "src/kernel.cpp lines 2-4 of 8" in text
    assert "2| int mul_mat_q4k(int n) {" in text


# ── 2. Fail-closed root resolution & path escape refusals ────────────────────


def test_root_resolution_uses_resolve_task_path_fail_closed(sample_tree, monkeypatch):
    root, outside = sample_tree

    # Empty / invalid roots must fail closed (never fall back to process cwd).
    for bad_root in ("", "   ", "\x00bad", str(root / "missing_dir"), str(root / "big.txt")):
        assert peek(root=bad_root, path="big.txt").startswith("ERROR:")
        assert read_range(root=bad_root, path="big.txt").startswith("ERROR:")
        assert grep(root=bad_root, pattern="needle").startswith("ERROR:")
        assert peek_grep(root=bad_root, path="big.txt", pattern="needle").startswith("ERROR:")
        assert code_search(root=bad_root, query="mul_mat_q4k").startswith("ERROR:")

    # Active ORCHESTRATOR_EDIT_ROOT resolves relative root inside task root, refuses escapes.
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(root))
    ok = read_range(root=".", path="src/kernel.cpp", start_line=1, num_lines=2)
    assert "src/kernel.cpp lines 1-2" in ok
    escaped_root = read_range(root="..", path=outside.name)
    assert escaped_root.startswith("ERROR:")
    assert "outside" in escaped_root.lower()


def test_active_request_scope_enforces_root_confinement(sample_tree, tmp_path):
    root, _ = sample_tree
    other = tmp_path / "other_workspace"
    other.mkdir()
    (other / "note.txt").write_text("hidden\n", encoding="utf-8")

    tr.begin_request_scope(str(root), edit_mode="none")
    try:
        assert "src/kernel.cpp lines 1-2" in read_range(root=".", path="src/kernel.cpp", num_lines=2)
        denied = peek(root=str(other), path="note.txt")
        assert denied.startswith("ERROR:")
        assert tr.SCOPE_DENY_PREFIX in denied
    finally:
        tr.clear_request_scope()


def test_path_escapes_and_fifos_are_refused(sample_tree):
    root, outside = sample_tree
    r = str(root)
    escapes = ("../secret.txt", str(outside), "escape_link.txt", "escape_dir/secret.txt")

    for bad_path in escapes:
        assert peek(r, bad_path).startswith("ERROR:"), bad_path
        assert read_range(r, bad_path).startswith("ERROR:"), bad_path
        assert peek_grep(r, bad_path, "SECRET").startswith("ERROR:"), bad_path
        assert grep(r, "SECRET", path=bad_path).startswith("ERROR:"), bad_path

    # Python walk in grep must never follow an escaping symlink.
    walk_out = grep(r, "TOP_SECRET_DO_NOT_READ")
    assert "no matches" in walk_out
    assert "secret.txt" not in walk_out
    assert "TOP_SECRET_DO_NOT_READ" not in "\n".join(walk_out.splitlines()[1:])

    # Named pipe (FIFO) must be refused without blocking.
    fifo = root / "pipe_node"
    os.mkfifo(fifo)
    assert peek(r, "pipe_node").startswith("ERROR:")
    assert read_range(r, "pipe_node").startswith("ERROR:")
    assert peek_grep(r, "pipe_node", "anything").startswith("ERROR:")


# ── 3. Binary-file refusal ────────────────────────────────────────────────────


def test_binary_files_refused_directly_and_skipped_in_walks(sample_tree):
    root, _ = sample_tree
    r = str(root)

    for fn in (
        lambda: peek(r, "blob.bin"),
        lambda: read_range(r, "blob.bin"),
        lambda: grep(r, "ELF", path="blob.bin"),
        lambda: peek_grep(r, "blob.bin", "ELF"),
    ):
        res = fn()
        assert res.startswith("ERROR:")
        assert "binary" in res.lower()

    # Directory grep and code_search skip binary files cleanly without crashing.
    dir_grep = grep(r, "binarypayload")
    assert "no matches" in dir_grep
    cs = code_search(r, "binarypayload")
    assert "blob.bin" not in cs


# ── 4. Seat-aligned byte/line output caps ────────────────────────────────────


def test_read_range_and_peek_caps(sample_tree):
    root, _ = sample_tree
    r = str(root)

    # read_range clamps num_lines to 200.
    out = read_range(r, "big.txt", start_line=1, num_lines=5000)
    assert "lines 1-200 of 500" in out
    assert "num_lines clamped from 5000 to max 200" in out
    assert "[truncated: 300 more line(s)" in out
    assert len(out.splitlines()) <= me.MAX_OUTPUT_LINES
    assert len(out.encode("utf-8")) <= me.MAX_OUTPUT_BYTES

    # Long lines are cut at 400 chars and total output stays <= 12000 bytes.
    (root / "wide.txt").write_text(("x" * 600 + "\n") * 100, encoding="utf-8")
    wide_out = read_range(r, "wide.txt", start_line=1, num_lines=100)
    assert len(wide_out.encode("utf-8")) <= me.MAX_OUTPUT_BYTES
    assert len(wide_out.splitlines()) <= me.MAX_OUTPUT_LINES
    assert "truncated" in wide_out

    # peek char-page caps n at 12000 and delegates to read_range when start_line is set.
    huge = root / "huge.txt"
    huge.write_text(("abcdefghij" * 40 + "\n") * 80, encoding="utf-8")
    page = peek(r, "huge.txt", n=50_000, offset=0)
    assert len(page.encode("utf-8")) <= me.MAX_OUTPUT_BYTES
    assert len(page.splitlines()) <= me.MAX_OUTPUT_LINES

    delegated = peek(r, "big.txt", start_line=10, num_lines=3)
    assert "big.txt lines 10-12 of 500" in delegated
    assert "10| line 10 needle" in delegated


def test_grep_and_peek_grep_caps_and_skip_dirs(sample_tree):
    root, _ = sample_tree
    r = str(root)

    # grep clamps max_hits=500 -> 80, context=9 -> 3, skips .git and build-hip.
    for d in (".git", "build-hip"):
        (root / d).mkdir()
        (root / d / "hidden.cpp").write_text("needle_hidden\n", encoding="utf-8")
    assert "no matches" in grep(r, "needle_hidden")

    g_out = grep(r, "needle", max_hits=500, context=9)
    assert "max_hits clamped from 500 to max 80" in g_out
    assert "context clamped from 9 to max 3" in g_out
    assert len(g_out.encode("utf-8")) <= me.MAX_OUTPUT_BYTES
    assert len(g_out.splitlines()) <= me.MAX_OUTPUT_LINES

    # Invalid regex refused cleanly.
    assert grep(r, "(unclosed").startswith("ERROR:")
    assert peek_grep(r, "big.txt", "(unclosed").startswith("ERROR:")

    # peek_grep caps output and context cleanly on single file.
    pg_out = peek_grep(r, "src/kernel.cpp", "acc", context=9, max_hits=200)
    assert "context clamped from 9 to max 3" in pg_out
    assert "max_hits clamped from 200 to max 80" in pg_out
    assert "src/kernel.cpp:3: " in pg_out
    assert len(pg_out.encode("utf-8")) <= me.MAX_OUTPUT_BYTES


# ── 5. code_search ColGREP no-auto-build & lexical fallback ───────────────────


def test_code_search_never_builds_index_and_falls_back_to_lexical(sample_tree, monkeypatch):
    root, _ = sample_tree
    r = str(root)

    calls: list[list[str]] = []

    def fake_run(cmd, **_kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="No index found\n", stderr="")

    monkeypatch.setattr(me, "_colgrep_bin", lambda: "/bin/colgrep")
    monkeypatch.setattr(me.subprocess, "run", fake_run)

    out = code_search(r, "mul_mat_q4k", k=50)
    assert len(calls) == 1
    assert calls[0][1] == "status"
    assert "k clamped from 50 to max 10" in out
    assert "[root-lexical]" in out
    assert "src/kernel.cpp" in out


def test_code_search_colgrep_ready_confines_paths_and_uses_alpha_095(sample_tree, monkeypatch):
    root, outside = sample_tree
    r = str(root)

    status = subprocess.CompletedProcess([], 0, stdout="Index: 10 units\n", stderr="")
    payload = json.dumps(
        [
            {"unit": {"file": str(root / "src" / "kernel.cpp"), "line": 2, "end_line": 8}, "score": 0.91234},
            {"unit": {"file": str(outside), "line": 1, "end_line": 1}, "score": 0.99},
        ]
    )
    search = subprocess.CompletedProcess([], 0, stdout=payload, stderr="")
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **_kw):
        seen_cmds.append(list(cmd))
        return status if len(seen_cmds) == 1 else search

    monkeypatch.setattr(me, "_colgrep_bin", lambda: "/bin/colgrep")
    monkeypatch.setattr(me.subprocess, "run", fake_run)

    out = code_search(r, "q4k mul_mat", k=4)
    assert len(seen_cmds) == 2
    assert "--alpha" in seen_cmds[1]
    assert seen_cmds[1][seen_cmds[1].index("--alpha") + 1] == "0.95"
    assert "[colgrep]" in out
    assert "src/kernel.cpp  lines 2-8  score 0.912" in out
    assert str(outside) not in out
    assert "secret.txt" not in out


# ── 6. Catalog-growth comparator gate contract ───────────────────────────────


def test_catalog_growth_comparator_gate_pass_fail_unknown_and_invalid(tmp_path: Path):
    gate_path = Path("/workspace/scripts/harness/hs4_p6_catalog_gate.py")
    if not gate_path.is_file():
        pytest.skip("epyc-root hs4_p6_catalog_gate.py not present")

    manifest = {
        "identity": {
            "model": "qwen-27b",
            "server": "llama-server-v10",
            "plugin": "epyc-opencode-plugin",
            "base_catalog": "sha256-base-cat",
        },
        "catalogs": {
            "baseline": "sha256-autokernel-tools-v1",
            "candidate": "sha256-orchestrator-shared-v2",
        },
        "tasks": [
            {"id": "task-1", "fixture": "fix-1", "previously_passing": True},
            {"id": "task-2", "fixture": "fix-2", "previously_passing": True},
        ],
    }

    def _rec(task: str, fixture: str, arm: str, trial: int, outcome: str, tokens: int | None):
        return {
            "task": task,
            "arm": arm,
            "trial": trial,
            "identity": manifest["identity"],
            "fixture": fixture,
            "catalog": manifest["catalogs"][arm],
            "outcome": outcome,
            "tokens": tokens,
        }

    def _run_gate(records: list[dict]) -> tuple[int, dict | None, str]:
        m_file = tmp_path / "manifest.json"
        r_file = tmp_path / "records.json"
        m_file.write_text(json.dumps(manifest), encoding="utf-8")
        r_file.write_text(json.dumps(records), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(gate_path), str(m_file), str(r_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        parsed = json.loads(proc.stdout) if proc.stdout.strip() else None
        return proc.returncode, parsed, proc.stderr

    # PASS: baseline passes, candidate passes at least 1/2 trials per task; token ratio computed.
    pass_records = [
        _rec("task-1", "fix-1", "baseline", 1, "pass", 1000),
        _rec("task-1", "fix-1", "baseline", 2, "pass", 1000),
        _rec("task-1", "fix-1", "candidate", 1, "pass", 800),
        _rec("task-1", "fix-1", "candidate", 2, "pass", 700),
        _rec("task-2", "fix-2", "baseline", 1, "pass", 2000),
        _rec("task-2", "fix-2", "baseline", 2, "pass", 2000),
        _rec("task-2", "fix-2", "candidate", 1, "fail", 1500),
        _rec("task-2", "fix-2", "candidate", 2, "pass", 1500),
    ]
    rc, res, _ = _run_gate(pass_records)
    assert rc == 0
    assert res["verdict"] == "pass"
    assert res["tasks"][0]["candidate_to_baseline_token_ratio"] == pytest.approx(0.75)

    # FAIL: baseline reproduced, task-2 failed BOTH candidate trials -> exit 1.
    fail_records = list(pass_records)
    fail_records[7] = _rec("task-2", "fix-2", "candidate", 2, "fail", 1600)
    rc, res, _ = _run_gate(fail_records)
    assert rc == 1
    assert res["verdict"] == "fail"

    # UNKNOWN: infra_error in candidate -> exit 2.
    unk_records = list(pass_records)
    unk_records[3] = _rec("task-1", "fix-1", "candidate", 2, "infra_error", None)
    rc, res, _ = _run_gate(unk_records)
    assert rc == 2
    assert res["verdict"] == "unknown"

    # INVALID: missing trial or catalog mismatch -> exit 2.
    bad_records = list(pass_records[:-1])
    rc, res, err = _run_gate(bad_records)
    assert rc == 2
    assert res is None
    assert "missing trials" in err
