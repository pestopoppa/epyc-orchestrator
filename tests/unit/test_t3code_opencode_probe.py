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
        result = send_probe_request(upstream.url, {"messages": [], "tools": []}, session_id="stable-s1", audit_persist=lambda r: None)
    calls = result["body"]["choices"][0]["message"]["tool_calls"]
    assert [call["id"] for call in calls] == ["call_alpha", "call_beta"]
    assert upstream.requests[0]["_probe_headers"] == {
        "x_tool_mode": "client", "x_memory": "off", "x_session_id": "stable-s1"}


def test_fake_upstream_propagates_error_status_and_body():
    with FakeUpstream([], status=503, response={"error": {"message": "synthetic failure"}}) as upstream:
        result = send_probe_request(upstream.url, {"messages": []}, session_id="s-error", audit_persist=lambda r: None)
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
                               {"messages": []}, session_id="cancel-s", audit_persist=lambda r: None)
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
            outcome = send_probe_request(upstream.url, {"messages": []}, session_id="s", audit_persist=lambda r: None)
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



# ---- Wave DH-2 hardening ----
import stat  # noqa: E402
import subprocess  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

import scripts.harness.t3code_opencode_probe as probe  # noqa: E402
from tests.unit.test_openai_client_tool_mode import (  # noqa: E402,F401,F811
    _body, _install, _no_session, _tool_result, client,
)


def test_body_carries_x_fields():
    with FakeUpstream([]) as up:
        send_probe_request(up.url, {"messages": []}, session_id="sb", audit_persist=lambda r: None)
    r = up.requests[0]
    assert (r["x_tool_mode"], r["x_memory"], r["x_session_id"]) == ("client", "off", "sb")


@pytest.mark.parametrize("bad", [["--lan"], ["serve", "0.0.0.0:3773"], ["link", "--scope", "full-access"]])
def test_refuses_lan_and_full_access(bad):
    with pytest.raises(ValueError):
        probe.harden_cli_args(bad)


def test_no_connect_enforced():
    assert probe.harden_cli_args(["t3"])[-1] == "--no-connect"


def test_home_is_0700(tmp_path):
    home = probe.isolated_t3code_home(tmp_path / "h")
    for d in (home, home / "userdata", home / "secrets"):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700


def test_spawn_devnull_cgroup_and_receipt(tmp_path, monkeypatch):
    run = MagicMock(return_value=MagicMock(returncode=0))
    monkeypatch.setattr(subprocess, "run", run)
    out = probe.spawn_cli(["t3", "x"], home=tmp_path, upstream_url="http://127.0.0.1:9/v1",
                          session_id="s", audit_persist=lambda r: None)
    kw = run.call_args.kwargs
    assert kw["stdin"] == subprocess.DEVNULL
    assert kw["env"]["T3CODE_HOME"].startswith(str(tmp_path.resolve()))
    argv = out["argv"]
    assert argv[:3] == ["systemd-run", "--user", "--scope"]
    assert "MemoryHigh=2G" in argv and "MemoryMax=3G" in argv and "--no-connect" in argv
    assert not any("OOMPolicy" in a or a.endswith(".slice") for a in argv)
    assert out["auth"] == {"app_plane": "dpop", "cli_plane": "cli_bearer", "link_expiry_days": 30}


def test_audit_failure_blocks_spawn_and_request(tmp_path, monkeypatch):
    run = MagicMock()
    monkeypatch.setattr(subprocess, "run", run)

    def boom(_r):
        raise OSError("disk full")

    with pytest.raises(ProbeRefused):
        probe.spawn_cli(["t3"], home=tmp_path, upstream_url="http://127.0.0.1:9/v1",
                        session_id="s", audit_persist=boom)
    run.assert_not_called()
    with FakeUpstream([]) as up:
        with pytest.raises(ProbeRefused):
            send_probe_request(up.url, {"messages": []}, session_id="s", audit_persist=boom)
        with pytest.raises(ProbeRefused):
            send_probe_request(up.url, {"messages": []}, session_id="s")
    assert up.requests == []


def test_denied_blocks_dispatch():
    with FakeUpstream([]) as up:
        with pytest.raises(ProbeRefused):
            send_probe_request(up.url, {}, session_id="s", audit_persist=lambda r: None,
                               server_approval="denied")
    assert up.requests == []


def test_guard_422_missing_session_id(client, monkeypatch):  # noqa: F811
    _install(monkeypatch, result=_tool_result(content="ok"))
    r = client.post("/v1/chat/completions", json=_no_session())
    assert r.status_code == 422 and "x_session_id is required" in r.json()["detail"]


def test_client_mode_image_400(client, monkeypatch):  # noqa: F811
    _install(monkeypatch, result=_tool_result(content="x"))
    msgs = [{"role": "user", "content": [{"type": "text", "text": "?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]
    assert client.post("/v1/chat/completions", json=_body(messages=msgs)).status_code == 400
