"""Unit tests for TU-MH-1 shared file-tool acceptance driver."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scripts.benchmark.tu_mh1_shared_acceptance import (
    REPORT_SCHEMA,
    AcceptanceTask,
    ExecutionAdapter,
    OpenCodeAdapter,
    ReplChatAdapter,
    builtin_fixtures,
    load_fixtures,
    main,
    parse_opencode_export,
    render_markdown_summary,
    run_acceptance_suite,
)


def _solve_in_workspace(workspace: Path, prompt: str) -> tuple[str, list[dict[str, Any]]]:
    """Deterministic local workspace solver used by loopback HTTP fakes."""
    if "id=item_alpha_01" in prompt:
        target = workspace / "records" / "alpha_01.txt"
        assert target.is_file()
        return (
            '{"path":"records/alpha_01.txt"}',
            [{"tool_name": "grep", "elapsed_ms": 1.2, "success": True, "output_tokens": 12}],
        )
    if "inventory.csv" in prompt:
        lines = (workspace / "inventory.csv").read_text(encoding="utf-8").splitlines()[1:]
        total = sum(int(row.split(",")[1]) for row in lines if row.strip())
        return (
            json.dumps({"total": total}, separators=(",", ":")),
            [{"tool_name": "read", "elapsed_ms": 0.9, "success": True, "output_tokens": 10}],
        )
    if "left.csv and right.csv" in prompt:
        left = {
            r.split(",")[0]: int(r.split(",")[1])
            for r in (workspace / "left.csv").read_text(encoding="utf-8").splitlines()[1:]
            if r.strip()
        }
        right = {
            r.split(",")[0]: int(r.split(",")[1])
            for r in (workspace / "right.csv").read_text(encoding="utf-8").splitlines()[1:]
            if r.strip()
        }
        mismatches = [
            {"item": k, "left": left[k], "right": right[k]}
            for k in sorted(set(left) | set(right))
            if left.get(k) != right.get(k)
        ]
        return (
            json.dumps({"mismatches": mismatches}, separators=(",", ":")),
            [{"tool_name": "read", "elapsed_ms": 1.5, "success": True, "output_tokens": 18}],
        )
    if "calc.py" in prompt:
        calc = workspace / "calc.py"
        calc.write_text(
            calc.read_text(encoding="utf-8").replace("return a - b", "return a + b"),
            encoding="utf-8",
        )
        return (
            "PASS",
            [
                {"tool_name": "read", "elapsed_ms": 0.8, "success": True, "output_tokens": 10},
                {"tool_name": "edit", "elapsed_ms": 1.1, "success": True, "output_tokens": 8},
            ],
        )
    raise AssertionError(f"unexpected prompt in fake server: {prompt!r}")


class _LoopbackAcceptanceServer:
    """Thread-safe loopback HTTP server implementing /chat and /v1/chat/completions."""

    def __init__(self, *, fail_chat_answer: str | None = None) -> None:
        self.chat_requests: list[dict[str, Any]] = []
        self.v1_requests: list[dict[str, Any]] = []
        self.fail_chat_answer = fail_chat_answer
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _reply(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/chat":
                    parent.chat_requests.append(payload)
                    assert payload["force_mode"] == "repl"
                    assert payload["allow_delegation"] is False
                    workspace = Path(payload["task_root"])
                    assert workspace.is_dir()
                    answer, timings = _solve_in_workspace(workspace, payload["prompt"])
                    if parent.fail_chat_answer is not None:
                        answer = parent.fail_chat_answer
                    self._reply(
                        200,
                        {
                            "answer": answer,
                            "turns": 2,
                            "elapsed_seconds": 0.01,
                            "mock_mode": False,
                            "real_mode": True,
                            "prompt_tokens": 120,
                            "output_tokens_reported": 24,
                            "output_tokens_status": "reported",
                            "tool_timings": timings,
                            "tools_called": [t["tool_name"] for t in timings],
                            "tools_success": True,
                            "delegation_events": [],
                        },
                    )
                    return

                if self.path == "/v1/chat/completions":
                    parent.v1_requests.append(
                        {"headers": dict(self.headers), "body": payload}
                    )
                    assert self.headers.get("User-Agent", "").startswith("opencode/")
                    assert payload.get("x_tool_mode") == "client"
                    assert payload.get("x_session_id")
                    messages = payload["messages"]
                    prompt = messages[0]["content"]
                    if len(messages) == 1:
                        # Turn 1: emit client tool call(s) executed locally by OpenCodeAdapter.
                        if "id=item_alpha_01" in prompt:
                            tool_calls = [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "grep",
                                        "arguments": json.dumps({"pattern": "item_alpha_01"}),
                                    },
                                }
                            ]
                        elif "inventory.csv" in prompt:
                            tool_calls = [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps({"path": "inventory.csv"}),
                                    },
                                }
                            ]
                        elif "left.csv and right.csv" in prompt:
                            tool_calls = [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps({"path": "left.csv"}),
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps({"path": "right.csv"}),
                                    },
                                },
                            ]
                        else:
                            tool_calls = [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "edit",
                                        "arguments": json.dumps(
                                            {
                                                "path": "calc.py",
                                                "old_text": "return a - b",
                                                "new_text": "return a + b",
                                            }
                                        ),
                                    },
                                }
                            ]
                        self._reply(
                            200,
                            {
                                "id": "chatcmpl_1",
                                "object": "chat.completion",
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {
                                            "role": "assistant",
                                            "content": None,
                                            "tool_calls": tool_calls,
                                        },
                                        "finish_reason": "tool_calls",
                                    }
                                ],
                                "usage": {"prompt_tokens": 80, "completion_tokens": 15},
                            },
                        )
                        return

                    # Turn 2: derive final answer from tool outputs returned by client.
                    tool_outputs = [m["content"] for m in messages if m.get("role") == "tool"]
                    if "id=item_alpha_01" in prompt:
                        rel_path = tool_outputs[0].splitlines()[0].split(":", 1)[0]
                        final = json.dumps({"path": rel_path}, separators=(",", ":"))
                    elif "inventory.csv" in prompt:
                        total = sum(
                            int(line.split(",")[1])
                            for line in tool_outputs[0].splitlines()[1:]
                            if line.strip()
                        )
                        final = json.dumps({"total": total}, separators=(",", ":"))
                    elif "left.csv and right.csv" in prompt:
                        left = {
                            r.split(",")[0]: int(r.split(",")[1])
                            for r in tool_outputs[0].splitlines()[1:]
                            if r.strip()
                        }
                        right = {
                            r.split(",")[0]: int(r.split(",")[1])
                            for r in tool_outputs[1].splitlines()[1:]
                            if r.strip()
                        }
                        mismatches = [
                            {"item": k, "left": left[k], "right": right[k]}
                            for k in sorted(set(left) | set(right))
                            if left.get(k) != right.get(k)
                        ]
                        final = json.dumps({"mismatches": mismatches}, separators=(",", ":"))
                    else:
                        final = "PASS"
                    self._reply(
                        200,
                        {
                            "id": "chatcmpl_2",
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": final},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 110, "completion_tokens": 12},
                        },
                    )
                    return

                self._reply(404, {"error": f"unknown path {self.path}"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackAcceptanceServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def test_adapters_satisfy_execution_protocol_and_builtin_suite() -> None:
    repl = ReplChatAdapter("http://127.0.0.1:8000")
    oc = OpenCodeAdapter(mode="v1_http", v1_base_url="http://127.0.0.1:8000")
    assert isinstance(repl, ExecutionAdapter)
    assert isinstance(oc, ExecutionAdapter)

    tasks = builtin_fixtures()
    assert [t.family for t in tasks] == ["lookup", "inventory", "reconciliation", "edit"]


def test_load_fixtures_json_and_yaml_and_rejects_unsafe_paths(tmp_path: Path) -> None:
    payload = {
        "tasks": [
            {
                "task_id": "custom-1",
                "family": "lookup",
                "prompt": "Find needle",
                "files": {"a/b.txt": "needle\n"},
                "expected_answer": '{"path":"a/b.txt"}',
                "strict_hs4_json": True,
            }
        ]
    }
    json_path = tmp_path / "fixtures.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded_json = load_fixtures(json_path)
    assert len(loaded_json) == 1 and loaded_json[0].task_id == "custom-1"

    yaml_path = tmp_path / "fixtures.yaml"
    yaml_path.write_text(
        "tasks:\n"
        "  - task_id: custom-yaml\n"
        "    family: inventory\n"
        "    prompt: Count items\n"
        "    files:\n"
        "      inv.csv: \"item,quantity\\na,3\\n\"\n"
        "    expected_answer: '{\"total\":3}'\n"
        "    strict_hs4_json: true\n",
        encoding="utf-8",
    )
    loaded_yaml = load_fixtures(yaml_path)
    assert len(loaded_yaml) == 1 and loaded_yaml[0].task_id == "custom-yaml"

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        json.dumps(
            [
                {
                    "task_id": "bad-1",
                    "family": "lookup",
                    "prompt": "Escape",
                    "files": {"../escape.txt": "bad"},
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsafe fixture path"):
        load_fixtures(bad_path)


def test_end_to_end_loopback_both_adapters_isolation_and_cost(tmp_path: Path) -> None:
    tasks = builtin_fixtures()
    work_root = tmp_path / "work"
    with _LoopbackAcceptanceServer() as srv:
        repl = ReplChatAdapter(srv.base_url)
        opencode = OpenCodeAdapter(mode="v1_http", v1_base_url=srv.base_url)
        report = run_acceptance_suite(
            tasks,
            [repl, opencode],
            keep_workspaces=False,
            work_root=work_root,
        )

    assert report["schema"] == REPORT_SCHEMA
    summary = report["suite_summary"]
    assert summary["total_attempts"] == 8
    assert summary["passed"] == 8
    assert summary["failed"] == 0
    assert summary["all_passed"] is True
    assert summary["workspaces_disjoint"] is True
    assert list(work_root.iterdir()) == []

    by_adapter = summary["by_adapter"]
    assert by_adapter["repl_chat"]["passed"] == 4
    assert by_adapter["repl_chat"]["prompt_tokens_total"] == 480
    assert by_adapter["repl_chat"]["completion_tokens_total"] == 96
    assert by_adapter["opencode"]["passed"] == 4
    # Two /v1 turns per task (80 + 110 prompt, 15 + 12 completion) x 4 tasks:
    assert by_adapter["opencode"]["prompt_tokens_total"] == 760
    assert by_adapter["opencode"]["completion_tokens_total"] == 108

    # Verify per-attempt isolation, cost/tool retention, and workspace diff only on edit task.
    seen_sessions = {row["session_id"] for row in report["results"]}
    assert len(seen_sessions) == 8
    for row in report["results"]:
        assert row["passed"] is True
        assert row["disposition"] == "PASS"
        assert row["execution"]["tool_calls_count"] >= 1
        assert row["execution"]["usage_complete"] is True
        assert row["workspace_retained"] is False
        assert row["workspace_path"] is None
        diff = row["workspace_diff"]
        if row["family"] == "edit":
            assert diff["modified"] == ["calc.py"]
        else:
            assert diff["modified"] == [] and diff["added"] == [] and diff["deleted"] == []

    # Verify keep_workspaces=True retains isolated directories on disk.
    retain_root = tmp_path / "retained"
    with _LoopbackAcceptanceServer() as srv:
        retained_report = run_acceptance_suite(
            [tasks[0]],
            [ReplChatAdapter(srv.base_url)],
            keep_workspaces=True,
            work_root=retain_root,
        )
    retained_path = Path(retained_report["results"][0]["workspace_path"])
    assert retained_path.is_dir()
    assert (retained_path / "records" / "alpha_01.txt").is_file()


def test_opencode_cli_fake_retains_executed_calls_and_all_step_costs(tmp_path: Path) -> None:
    fake_cli = tmp_path / "fake_opencode.py"
    fake_cli.write_text(
        """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

cmd = sys.argv[1]
if cmd == "run":
    prompt = sys.stdin.read()
    assert "calc.py" in prompt
    calc = Path.cwd() / "calc.py"
    calc.write_text(calc.read_text().replace("return a - b", "return a + b"))
    print(json.dumps({"type": "step", "sessionID": "ses_cli_001"}))
    sys.exit(0)
if cmd == "export":
    assert sys.argv[2] == "ses_cli_001"
    export = {
        "info": {"id": "ses_cli_001"},
        "messages": [
            {
                "info": {"role": "assistant"},
                "parts": [
                    {
                        "type": "tool",
                        "tool": "edit",
                        "callID": "call_exec_1",
                        "state": {
                            "status": "completed",
                            "input": {"path": "calc.py"},
                            "output": "edited calc.py",
                            "time": {"start": 100.0, "end": 104.5},
                        },
                    },
                    {
                        "type": "tool",
                        "tool": "bash",
                        "callID": "call_unexec_2",
                        "state": {"status": "pending", "input": {"command": "true"}},
                    },
                    {
                        "type": "step-finish",
                        "tokens": {
                            "input": 50,
                            "output": 10,
                            "reasoning": 4,
                            "cache": {"read": 20, "write": 5},
                        },
                        "cost": 0.0012,
                    },
                    {
                        "type": "step-finish",
                        "tokens": {
                            "input": 60,
                            "output": 8,
                            "reasoning": 2,
                            "cache": {"read": 10, "write": 0},
                        },
                        "cost": 0.0008,
                    },
                    {"type": "text", "text": "PASS"},
                ],
            }
        ],
    }
    print(json.dumps(export))
    sys.exit(0)
sys.exit(2)
""",
        encoding="utf-8",
    )
    os.chmod(fake_cli, 0o755)

    edit_task = [t for t in builtin_fixtures() if t.family == "edit"][0]
    adapter = OpenCodeAdapter(mode="cli", binary=fake_cli)
    report = run_acceptance_suite([edit_task], [adapter], work_root=tmp_path / "cli_work")
    row = report["results"][0]
    assert row["passed"] is True
    assert row["disposition"] == "PASS"
    assert row["execution"]["exit_code"] == 0
    assert row["execution"]["tool_calls_count"] == 1
    assert row["execution"]["tool_calls"][0]["call_id"] == "call_exec_1"
    assert len(row["execution"]["unexecuted_tool_calls"]) == 1
    assert row["execution"]["unexecuted_tool_calls"][0]["call_id"] == "call_unexec_2"
    # Prompt: (50+20+5) + (60+10+0) = 145; Completion: (10+4) + (8+2) = 24
    assert row["execution"]["prompt_tokens"] == 145
    assert row["execution"]["completion_tokens"] == 24
    assert row["execution"]["usage_complete"] is True
    assert row["execution"]["cost_usd"] == 0.002

    # Absent token fields in step-finish must yield None (never 0).
    incomplete = parse_opencode_export(
        {
            "messages": [
                {
                    "info": {"role": "assistant"},
                    "parts": [{"type": "step-finish", "tokens": {"input": 10}}],
                }
            ]
        },
        [],
    )
    assert incomplete["usage_complete"] is False
    assert incomplete["prompt_tokens"] is None
    assert incomplete["completion_tokens"] is None


def test_deterministic_failure_dispositions_and_leakage_detection(tmp_path: Path) -> None:
    lookup_task, _, _, edit_task = (
        builtin_fixtures()[0],
        builtin_fixtures()[1],
        builtin_fixtures()[2],
        builtin_fixtures()[3],
    )

    # 1. FAIL_FORMAT: extra whitespace violates canonical compact HS-4 JSON.
    bad_fmt = ReplChatAdapter(
        "http://127.0.0.1:8000",
        transport=lambda _u, _p, _t: (
            200,
            {
                "answer": '{"path": "records/alpha_01.txt"}',
                "prompt_tokens": 10,
                "output_tokens_reported": 5,
                "output_tokens_status": "reported",
            },
        ),
    )
    r_fmt = run_acceptance_suite([lookup_task], [bad_fmt], work_root=tmp_path / "w1")
    assert r_fmt["results"][0]["disposition"] == "FAIL_FORMAT"
    assert r_fmt["results"][0]["passed"] is False

    # 2. FAIL_ANSWER: valid canonical JSON, wrong path.
    bad_ans = ReplChatAdapter(
        "http://127.0.0.1:8000",
        transport=lambda _u, _p, _t: (
            200,
            {
                "answer": '{"path":"records/beta_02.txt"}',
                "prompt_tokens": 10,
                "output_tokens_reported": 5,
                "output_tokens_status": "reported",
            },
        ),
    )
    r_ans = run_acceptance_suite([lookup_task], [bad_ans], work_root=tmp_path / "w2")
    assert r_ans["results"][0]["disposition"] == "FAIL_ANSWER"

    # 3. FAIL_FILE_MODIFICATION: answer PASS without fixing calc.py.
    no_edit = ReplChatAdapter(
        "http://127.0.0.1:8000",
        transport=lambda _u, _p, _t: (
            200,
            {
                "answer": "PASS",
                "prompt_tokens": 10,
                "output_tokens_reported": 5,
                "output_tokens_status": "reported",
            },
        ),
    )
    r_mod = run_acceptance_suite([edit_task], [no_edit], work_root=tmp_path / "w3")
    assert r_mod["results"][0]["disposition"] == "FAIL_FILE_MODIFICATION"

    # 4. FAIL_COMMAND_CHECK: fix file expectation check passes, but test_calc.py fails.
    cmd_fail_task = AcceptanceTask(
        task_id="cmd-fail",
        family="edit",
        prompt="Edit",
        files={"calc.py": "def add(a, b):\n    return a - b\n"},
        expected_answer="PASS",
        scoring_config={"normalize": True},
        expected_file_modifications={"calc.py": {"contains": ["def add"]}},
        verification_commands=[["python3", "-B", "-c", "import sys; sys.exit(1)"]],
    )
    r_cmd = run_acceptance_suite([cmd_fail_task], [no_edit], work_root=tmp_path / "w4")
    assert r_cmd["results"][0]["disposition"] == "FAIL_COMMAND_CHECK"

    # 5. FAIL_ISOLATION: foreign task file leaked into workspace.
    def _leak_transport(_url: str, payload: dict[str, Any], _timeout: float) -> tuple[int, dict[str, Any]]:
        (Path(payload["task_root"]) / "inventory.csv").write_text("leaked\n", encoding="utf-8")
        return (
            200,
            {
                "answer": '{"path":"records/alpha_01.txt"}',
                "prompt_tokens": 10,
                "output_tokens_reported": 5,
                "output_tokens_status": "reported",
            },
        )

    leak_adapter = ReplChatAdapter("http://127.0.0.1:8000", transport=_leak_transport)
    r_leak = run_acceptance_suite(
        [lookup_task, builtin_fixtures()[1]],
        [leak_adapter],
        work_root=tmp_path / "w5",
    )
    assert r_leak["results"][0]["disposition"] == "FAIL_ISOLATION"
    assert r_leak["results"][0]["checks"]["foreign_files"] == ["inventory.csv"]

    # 6. FAIL_DELEGATION: delegation occurred despite allow_delegation=False.
    del_adapter = ReplChatAdapter(
        "http://127.0.0.1:8000",
        transport=lambda _u, _p, _t: (
            200,
            {
                "answer": '{"path":"records/alpha_01.txt"}',
                "delegation_events": [{"from_role": "frontdoor", "to_role": "coder"}],
            },
        ),
    )
    r_del = run_acceptance_suite([lookup_task], [del_adapter], work_root=tmp_path / "w6")
    assert r_del["results"][0]["disposition"] == "FAIL_DELEGATION"

    # 7. FAIL_EXECUTION: HTTP 500 from backend.
    err_adapter = ReplChatAdapter(
        "http://127.0.0.1:8000",
        transport=lambda _u, _p, _t: (500, {"error_detail": "boom"}),
    )
    r_err = run_acceptance_suite([lookup_task], [err_adapter], work_root=tmp_path / "w7")
    assert r_err["results"][0]["disposition"] == "FAIL_EXECUTION"


def test_cli_outputs_json_and_markdown_and_fail_on_error(tmp_path: Path) -> None:
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "summary.md"
    with _LoopbackAcceptanceServer() as srv:
        rc = main(
            [
                "--adapters",
                "repl_chat,opencode",
                "--repl-url",
                srv.base_url,
                "--opencode-mode",
                "v1_http",
                "--opencode-v1-url",
                srv.base_url,
                "--work-root",
                str(tmp_path / "cli_ws"),
                "--json-out",
                str(json_out),
                "--md-out",
                str(md_out),
                "--fail-on-error",
            ]
        )
    assert rc == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["schema"] == REPORT_SCHEMA
    assert report["suite_summary"]["all_passed"] is True
    md = md_out.read_text(encoding="utf-8")
    assert "TU-MH-1 Shared File-Tool Acceptance Summary" in md
    assert "repl_chat" in md and "opencode" in md
    assert "tu-mh1-edit-p04-smoke-01" in md
    assert md == render_markdown_summary(report)

    # Verify --fail-on-error exits 1 when an attempt fails.
    with _LoopbackAcceptanceServer(fail_chat_answer="WRONG") as srv:
        rc_fail = main(
            [
                "--adapters",
                "repl_chat",
                "--repl-url",
                srv.base_url,
                "--work-root",
                str(tmp_path / "cli_ws_fail"),
                "--json-out",
                str(tmp_path / "fail.json"),
                "--fail-on-error",
            ]
        )
    assert rc_fail == 1
