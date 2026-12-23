"""Offline shell, edit and request identity contracts."""

import asyncio
import json
import os
import re
import select
import signal
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.analysis.audit_reasoning_replay_bloat import inventory, main as audit_main
from src import edit_transaction, spec_policy, ufh_controls
from src.api.routes.chat_pipeline import edit_stage
from src.backends.llama_server import _apply_pinned_slot, _cache_prompt
from src.backends.llama_wire.payloads import build_chat_payload
from src.llm_cache import ContentAddressableCache
from src.llm_primitives.inference import _sampling_cache_key
from src.repl_environment import broker_v6, task_root
from src.repl_environment.environment import REPLEnvironment


@pytest.fixture
def repl(monkeypatch, tmp_path):
    from src.repl_environment import exec_containment, session_artifacts

    monkeypatch.setattr(exec_containment, "flag_enabled", lambda _: False)
    monkeypatch.setattr(session_artifacts, "session_artifact_root", lambda: tmp_path / "artifacts")
    return REPLEnvironment(context="")


@pytest.fixture
def scoped_root(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    task_root.begin_request_scope(str(root), edit_mode="direct")
    try:
        yield root
    finally:
        task_root.clear_request_scope()


def test_shell_collapses_only_progress_and_keeps_stderr(repl, scoped_root):
    result = repl._run_shell_inner(r"printf 'first\r\nold\rnew café\r\nlast\n'", 2, {})
    assert result == "first\nnew café\nlast\n"
    result = repl._run_shell_inner("cat missing.txt", 2, {})
    assert result.startswith("\n[STDERR]\n")
    assert "missing.txt" in result


def test_shell_spills_long_progress_even_if_preview_is_short(repl, scoped_root):
    preview = repl._run_shell_inner(r"printf '%s\rdone\r\n' " + "x" * 9000, 2, {})
    assert preview.startswith("[full output: peek(")
    assert preview.endswith("]\ndone\n")
    assert "[truncated middle:" not in preview


@pytest.mark.parametrize("timed_out", [False, True])
def test_shell_keeps_both_ends_and_spills_exact_bytes(repl, scoped_root, monkeypatch, timed_out):
    stdout = b"start\r\nold progress\rfinal progress\n" + b"x" * 10_000 + b"\xff\n"
    trace = b'Traceback (most recent call last):\n  File "foo.py", line 2\nValueError: problem\n'

    def run(argv, **kwargs):
        assert not kwargs.get("text")
        if timed_out:
            raise subprocess.TimeoutExpired(argv, 2, stdout, trace)
        return subprocess.CompletedProcess(argv, 1, stdout, trace)

    monkeypatch.setattr(subprocess, "run", run)
    audit = {}
    preview = repl._run_shell_inner("cat sample", 2, audit)
    assert len(preview) <= 8000
    assert "start\nfinal progress\n" in preview
    assert "old progress" not in preview
    assert "[truncated middle:" in preview
    assert preview.endswith(trace.decode())
    assert (audit.get("outcome") == "timeout") is timed_out
    assert ("[ERROR: Command timed out" in preview) is timed_out
    pointer = re.search(r'peek\(file_path=("[^"]+"), offset=0, length=(\d+)\)', preview)
    assert pointer
    path = Path(json.loads(pointer[1]))
    full_output = stdout + b"\n[STDERR]\n" + trace
    assert path.read_bytes() == full_output
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert int(pointer[2]) == len(full_output)
    assert repl._peek(file_path=str(path), offset=0, length=int(pointer[2])) == full_output.decode(
        "utf-8", errors="replace"
    )
    other_repl = REPLEnvironment(context="")
    assert other_repl._peek(file_path=str(path), length=1).startswith("[ERROR")


@pytest.mark.parametrize("failure", ["write", "register"])
def test_shell_spill_failure_returns_bounded_preview(repl, monkeypatch, failure):
    from src.tool_output import compress

    def fail_spill(*args, **kwargs):
        raise OSError("disk unavailable")

    if failure == "write":
        monkeypatch.setattr(compress, "bound_tool_output", fail_spill)
    else:
        monkeypatch.setattr(repl, "_register_session_artifact", lambda *args: False)
    command = f"printf 'first %s last' {'x' * 9000}"
    result = repl._run_shell_inner(command, 2, {})
    assert result.startswith("[ERROR: Full shell output spill failed]\nfirst ")
    assert result.endswith(" last")
    assert "peek(" not in result
    assert len(result) <= 8000
    assert not list(repl._session_artifact_dir.iterdir())


@pytest.fixture
def background_service(tmp_path):
    """Own a separate, bounded service lifetime, with file-backed output and EOF shutdown."""
    with (tmp_path / "service.log").open("w+b", buffering=0) as log:
        with subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                "import sys\nfor line in sys.stdin: print(line.rstrip().upper())",
            ],
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=log,
            start_new_session=True,
        ) as service:
            try:
                yield service, tmp_path / "service.log"
            finally:
                service.stdin.close()
                try:
                    service.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    service.kill()
                    service.wait(timeout=5)
                    raise


def test_scoped_service_survives_foreground_sigint(background_service):
    service, log_path = background_service
    with subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            "import signal, sys\n"
            "def interrupt(*_):\n print('interrupted'); sys.exit(130)\n"
            "signal.signal(signal.SIGINT, interrupt)\nprint('ready')\nsignal.pause()",
        ],
        stdout=subprocess.PIPE,
        start_new_session=True,
    ) as foreground:
        try:
            assert select.select([foreground.stdout], [], [], 5)[0]
            assert foreground.stdout.readline() == b"ready\n"
            os.killpg(foreground.pid, signal.SIGINT)
            assert foreground.communicate(timeout=5)[0] == b"interrupted\n"
            assert foreground.returncode == 130
        finally:
            if foreground.poll() is None:
                foreground.kill()
    assert service.poll() is None
    service.stdin.write(b"ping\n")
    service.stdin.close()
    assert service.wait(timeout=5) == 0
    assert log_path.read_bytes() == b"PING\n"


@pytest.fixture
def broker_shim(monkeypatch):
    monkeypatch.setattr(
        broker_v6, "probe_broker_v6_capabilities", lambda: {"broker_v6_ready": True}
    )
    monkeypatch.setattr(broker_v6, "build_broker_v6_landlock_rules", lambda *a, **kw: [])
    monkeypatch.setattr(broker_v6, "_write_spec", lambda spec: "unused")
    monkeypatch.setattr(
        broker_v6,
        "shim_source",
        lambda: (
            "import os,sys; os.read(int(os.environ['EPYC_BROKER_V6_SYNC_FD']), 1); "
            "os.execvp(sys.argv[3], sys.argv[3:])"
        ),
    )


@pytest.mark.parametrize("timed_out", [False, True])
def test_broker_captures_raw_without_changing_cgroup_cleanup(
    broker_shim,
    monkeypatch,
    tmp_path,
    timed_out,
):
    calls = []

    def kill_all():
        calls.append("kill")
        return 1

    cgroup = SimpleNamespace(
        rel_path="owned-cgroup",
        attach=lambda pid: calls.append("attach"),
        kill_all=kill_all,
        members=lambda: [],
        destroy=lambda: calls.append("destroy"),
    )
    monkeypatch.setattr(broker_v6.BrokerV6Cgroup, "create", lambda *, require: cgroup)
    program = (
        "import signal; signal.pause()"
        if timed_out
        else (r"import os; os.write(1, b'first\rfinal\r\n')")
    )
    result = broker_v6.run_contained(
        [sys.executable, "-c", program],
        policy=broker_v6.BrokerV6Policy(use_cgroup_v2=True, require_cgroup_v2=True),
        env=dict(os.environ),
        cwd=str(tmp_path),
        capture_raw=True,
        timeout=0 if timed_out else 5,
    )
    assert result.timed_out is timed_out
    assert result.raw_output == ((b"" if timed_out else b"first\rfinal\r\n"), b"")
    assert result.returncode == (-signal.SIGKILL if timed_out else 0)
    assert result.cgroup_survivors_after_kill == []
    assert result.cgroup_reaped_count == 1
    assert calls == ["attach", "kill", "destroy"]


def test_scoped_safe_write_summarizes_only_changed_lines(repl, scoped_root):
    path = scoped_root / "data.txt"
    assert "created, +3/-0 lines" in repl._file_write_safe("data.txt", "a\nold\nz\n")
    summary = repl._file_write_safe("data.txt", "a\nnew café\nz\n")
    assert "Wrote 14 bytes" in summary
    assert "'data.txt'" in summary or str(path) in summary
    assert "modified, +1/-1 lines (-2/+2)" in summary
    assert "old" not in summary and "new café" not in summary
    assert path.read_text() == "a\nnew café\nz\n"
    assert list(scoped_root.iterdir()) == [path]


@pytest.mark.parametrize("invalid", [False, True])
def test_edit_stage_receipt_and_transaction_rollback(scoped_root, monkeypatch, invalid):
    monkeypatch.setattr(edit_transaction, "edit_transaction_enabled", lambda: True)
    monkeypatch.setattr(edit_transaction, "shepherd_edit_confinement_enabled", lambda: False)
    monkeypatch.setattr(
        edit_stage, "features", lambda: SimpleNamespace(review_before_commit_consult=False)
    )
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: {"worker"})
    (scoped_root / "data.txt").write_text("one\nold")
    (scoped_root / "obsolete.txt").write_text("remove me")
    files = [{"path": "data.txt", "content": "one\nnew"}]
    if invalid:
        files.append({"path": "invalid.py", "content": "def syntax(:\n"})

    class Response(SimpleNamespace):
        def model_copy(self, *, update):
            return Response(**(vars(self) | update))

    request = SimpleNamespace(
        prompt="Update the files",
        model_copy=lambda *, update: SimpleNamespace(**update),
    )
    response = asyncio.run(
        edit_stage._execute_edit(
            request,
            None,
            SimpleNamespace(get_last_inference_meta=lambda: {}),
            None,
            0,
            "worker",
            10,
            execute_direct_fn=lambda *args: Response(
                answer=json.dumps(
                    {
                        "files": files,
                        "deletes": ["obsolete.txt"],
                    }
                )
            ),
        )
    )
    if invalid:
        assert response.answer.startswith("[edit-transaction failed]")
        assert "+1/-1" not in response.answer
        assert (scoped_root / "data.txt").read_text() == "one\nold"
        assert (scoped_root / "obsolete.txt").read_text() == "remove me"
        assert not (scoped_root / "invalid.py").exists()
    else:
        assert "'data.txt': modified, +1/-1 lines (-2/+2)" in response.answer
        assert "'obsolete.txt': deleted, +0/-1 lines (-1/+—)" in response.answer
        assert (scoped_root / "data.txt").read_text() == "one\nnew"
        assert not (scoped_root / "obsolete.txt").exists()


def test_inventory_counts_replayed_utf8_and_typed_fields():
    user = {"role": "user", "content": "first"}
    assistant = {
        "role": "assistant",
        "reasoning_content": "秘密",
        "reasoning_details": [{"text": "δ"}],
        "content": [{"type": "thinking", "thinking": "opaque"}],
    }
    followup = {"role": "user", "content": "again"}
    report = inventory(
        [
            {"session_id": "a", "messages": [user, assistant]},
            {"session_id": "a", "payload": {"messages": [user, assistant, followup]}},
            {"session_id": "b", "messages": [user, assistant]},
        ]
    )
    assert report["request_count"] == 3
    assert report["replayed_by_field_bytes"] == {
        "reasoning_content": 8,
        "reasoning_details": 15,
        "content.thinking": 39,
    }
    assert report["reasoning_bytes"] == 3 * report["replayed_reasoning_bytes"]
    assert report["requests"][1]["messages"][0]["replayed"]
    assert not report["requests"][2]["messages"][0]["replayed"]
    assert "opaque" not in json.dumps(report)


def test_inventory_cli_accepts_ordered_jsonl(monkeypatch, tmp_path, capsys):
    history = tmp_path / "captured.jsonl"
    first = {"input": [{"type": "reasoning", "summary": [{"text": "private"}]}]}
    second = {"input": first["input"] + [{"role": "user", "content": "continue"}]}
    history.write_text("\n".join(map(json.dumps, [first, second])), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["audit_reasoning_replay_bloat.py", str(history)])
    audit_main()
    captured = capsys.readouterr().out
    report = json.loads(captured)
    assert report["request_count"] == 2
    assert (
        report["requests"][1]["replayed_reasoning_bytes"]
        == report["requests"][0]["reasoning_bytes"]
    )
    assert "private" not in captured and "continue" not in captured


def test_cache_key_distinguishes_model_and_sampling_identity():
    def key(model_hash="model-a/revision-1", **sampling):
        return ContentAddressableCache.make_key(
            "same prompt",
            "worker",
            64,
            model_hash=model_hash,
            sampling_key=_sampling_cache_key(**sampling),
        )

    assert key() == key(thinking_budget=0)
    assert key(seed=3, top_k=20) == key(top_k=20, seed=3)
    assert len({key(), key("model-b/revision-1"), key(thinking_budget=64), key(seed=3)}) == 4


@pytest.mark.parametrize("stream", [False, True])
def test_wire_distinguishes_adapter_backend_and_speculation_identity(monkeypatch, stream):
    monkeypatch.setenv(ufh_controls.LORA_PORTS_ENV, "8070")
    monkeypatch.delenv(ufh_controls.DEFAULT_LORA_MODE_ENV, raising=False)
    role = SimpleNamespace(name="worker")

    def payload(port=8070, request_override=None, slot=None):
        request = SimpleNamespace(
            prompt="same input",
            n_tokens=48,
            stop_sequences=None,
            n_probs=1,
            speculative_n_max=request_override,
            cache_prompt=False,
            pin_slot=slot is not None,
            slot_id=slot,
        )
        return build_chat_payload(
            role,
            request,
            base_url=f"http://localhost:{port}",
            stream=stream,
            apply_sampling=lambda *args: None,
            apply_schema=lambda *args: None,
            chat_payload_fn=lambda request: None,
            cache_prompt_fn=_cache_prompt,
            apply_pinned_slot_fn=_apply_pinned_slot,
            chat_template_kwargs_fn=lambda *args: None,
        )[0]

    base = payload()
    with ufh_controls.controls_scope(ufh_controls.UFHControls.from_values("specialist")):
        with spec_policy.speculative_n_max_override(0):
            monkeypatch.setenv(ufh_controls.LORA_ADAPTER_ID_ENV, "2")
            first = payload()
            monkeypatch.setenv(ufh_controls.LORA_ADAPTER_ID_ENV, "7")
            second = payload()
            assert "lora" not in payload(port=8071)
            assert payload(request_override=4)["speculative.n_max"] == 4
            assert payload(slot=3)["id_slot"] == 3
            assert "id_slot" not in second
            assert first["speculative.n_max"] == second["speculative.n_max"] == 0
            assert first["lora"] == [{"id": 2, "scale": 1.0}]
            assert second["lora"] == [{"id": 7, "scale": 1.0}]
            assert first["cache_prompt"] is False
    assert payload() == base
    assert "lora" not in base and "speculative.n_max" not in base
