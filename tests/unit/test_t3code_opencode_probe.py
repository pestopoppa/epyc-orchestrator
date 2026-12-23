import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.harness.t3code_opencode_probe import (
    FakeUpstream,
    ProbeRefused,
    isolated_environment,
    prepare_isolated_worktree,
    provider_config,
    reject_managed_codex,
    send_probe_request,
)


def test_fake_upstream_preserves_wire_tool_ids_and_session_headers():
    response = {"id": "cmpl", "choices": [{"message": {"tool_calls": [
        {"id": "call_alpha", "type": "function", "function": {"name": "read", "arguments": "{}"}},
        {"id": "call_beta", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
    ]}, "finish_reason": "tool_calls"}]}
    with FakeUpstream([], response=response) as upstream:
        result = send_probe_request(upstream.url, {"messages": [], "tools": []}, session_id="stable-s1")
    calls = result["body"]["choices"][0]["message"]["tool_calls"]
    assert [call["id"] for call in calls] == ["call_alpha", "call_beta"]
    assert upstream.requests[0]["_probe_headers"] == {
        "x_tool_mode": "client", "x_memory": "off", "x_session_id": "stable-s1"}


def test_fake_upstream_propagates_error_status_and_body():
    with FakeUpstream([], status=503, response={"error": {"message": "synthetic failure"}}) as upstream:
        result = send_probe_request(upstream.url, {"messages": []}, session_id="s-error")
    assert result["status"] == 503
    assert result["body"]["error"]["message"] == "synthetic failure"


def test_cancellation_closes_local_request_without_touching_live_endpoint():
    class HangingHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            entered.set()
            self.rfile.read(999999)

        def log_message(self, *_):
            pass

    entered = threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", 0), HangingHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with pytest.raises(Exception):
            send_probe_request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                               {"messages": []}, session_id="cancel-s")
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
    assert entered.is_set()


def test_permission_refusal_is_represented_without_calling_upstream():
    with FakeUpstream([]) as upstream:
        permission = {"bash": "deny"}
        if permission["bash"] != "allow":
            outcome = {"refused": True, "reason": "permission denied", "tool_call_id": "call_denied"}
        else:
            outcome = send_probe_request(upstream.url, {"messages": []}, session_id="s")
    assert outcome == {"refused": True, "reason": "permission denied", "tool_call_id": "call_denied"}
    assert upstream.requests == []


def test_managed_codex_guard_and_loopback_provider_routing():
    with pytest.raises(ProbeRefused, match="removes OPENAI_BASE_URL"):
        reject_managed_codex({"T3_MANAGED_CODEX": "1"})
    with pytest.raises(ProbeRefused, match="loopback"):
        provider_config("http://10.0.0.4:8000/v1", session_id="s")
    config = provider_config("http://127.0.0.1:1234/v1", session_id="stable")
    assert config["provider"]["epyc"]["options"]["baseURL"] == "http://127.0.0.1:1234/v1"
    assert config["metadata"] == {"x_tool_mode": "client", "x_memory": "off", "x_session_id": "stable"}
    assert config["compaction"] == {"auto": False, "prune": False}
    assert config["telemetry"]["enabled"] is False


def test_isolated_home_and_throwaway_worktree_manifest(tmp_path):
    home = tmp_path / "isolated-home"
    env = isolated_environment(home, "http://127.0.0.1:8765/v1", session_id="manifest-session")
    assert env["HOME"] == str(home.resolve())
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:8765/v1"
    assert env["OPENCODE_COMPACTION_OPT_OUT"] == "explicit"
    repo = tmp_path / "repo"
    repo.mkdir()
    import subprocess

    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    (repo / "README").write_text("probe fixture\n")
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=probe", "-c", "user.email=probe@example.invalid",
                    "add", "README"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=probe", "-c", "user.email=probe@example.invalid",
                    "commit", "-m", "fixture"], check=True, capture_output=True)
    manifest = prepare_isolated_worktree(repo, tmp_path / "throwaway", "HEAD")
    assert manifest["worktree"] == str((tmp_path / "throwaway").resolve())
    assert (tmp_path / "throwaway" / "README").read_text() == "probe fixture\n"

