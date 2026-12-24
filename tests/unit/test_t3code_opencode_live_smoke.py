import base64
import http.client
import json
import socket
import stat
from pathlib import Path

import pytest

import scripts.harness.t3code_opencode_probe as probe
from src.runtime import t3code_opencode_spike as spike


def test_isolated_git_and_home_are_private_and_cleaned(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "shared-index"))
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", "production")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8070")
    production = tmp_path / ".config" / "opencode"
    production.mkdir(parents=True)
    (production / "probe-sentinel").write_text("original")
    with spike.isolated_workspace() as ws:
        for key in (
            "HOME",
            "T3CODE_HOME",
            "TMPDIR",
            "XDG_DATA_HOME",
            "XDG_CONFIG_HOME",
            "XDG_STATE_HOME",
            "XDG_CACHE_HOME",
            "XDG_RUNTIME_DIR",
        ):
            assert Path(ws.env[key]).resolve().is_relative_to(ws.root)
        for key in ("OPENAI_BASE_URL", "GIT_INDEX_FILE", "OPENCODE_CONFIG_CONTENT", "HTTP_PROXY"):
            assert key not in ws.env
        for path in (
            Path(ws.env["T3CODE_HOME"]),
            *(ws.root / "t3" / s for s in ("userdata", "secrets")),
        ):
            assert stat.S_IMODE(path.stat().st_mode) == 0o700
        git_dir = (ws.worktree / ".git").read_text().split(": ", 1)[1].strip()
        assert Path(git_dir).is_relative_to(ws.root / "fixture.git")
        head = (Path(git_dir) / "HEAD").read_text().strip()
        assert len(head) == 40 and all(c in "0123456789abcdef" for c in head)
    assert not ws.root.exists()
    assert (production / "probe-sentinel").read_text() == "original"
    assert not (tmp_path / "shared-index").exists()


def test_cleanup_after_failure():
    with pytest.raises(RuntimeError, match="fixture failure"), spike.isolated_workspace() as ws:
        raise RuntimeError("fixture failure")
    assert not ws.root.exists()


@pytest.mark.parametrize(
    "environment", [{"T3_MANAGED_CODEX": "1"}, {"T3_AGENT_PROVIDER": "managed-codex"}, {}]
)
def test_managed_codex_refused_before_provisioning(environment, monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("managed Codex reached provisioning")

    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(spike.tempfile, "TemporaryDirectory", unexpected)
    with pytest.raises(probe.ProbeRefused, match="removes OPENAI_BASE_URL"):
        with spike.isolated_workspace("opencode" if environment else "managed-codex"):
            pass


def test_reference_wire_and_reviewer_refusal():
    with spike.isolated_workspace() as ws:
        result = spike.run_wire_probe(ws)
        assert not (ws.worktree / "forbidden-marker").exists()
        rows = [json.loads(row) for row in (ws.root / "audit.jsonl").read_text().splitlines()]
    assert result == {
        "status": "pass",
        "requests": 4,
        "tool_call_ids": spike.TOOL_IDS,
        "error_http": 503,
        "peer_cancelled": True,
        "permission_denied": True,
        "compaction": {"auto": False, "background": False},
    }
    assert [row["kind"] for row in rows] == ["artifact", "verdict", "artifact", "verdict"]
    assert len({row["session_id"] for row in rows}) == 1

    verdicts = [json.loads(base64.b64decode(row["payload_base64"])) for row in rows[1::2]]
    assert [item["allowed"] for item in verdicts] == [True, False]
    assert [item["server_approval"] for item in verdicts] == ["approved", "denied"]


@pytest.mark.parametrize(
    "change", [{"x_memory": "on"}, {"x_session_id": "different"}, {"x_tool_mode": None}]
)
def test_wire_rejects_bad_body_envelope(change):
    fields = spike.request_fields("stable")
    with pytest.raises(AssertionError, match="EPYC body fields differ"):
        spike.assert_envelope([fields, {**fields, **change}], "stable")


def test_tool_roundtrip_rejects_changed_result_id():
    body = {
        "messages": [
            {"role": "assistant", "tool_calls": spike.tool_calls()},
            {"role": "tool", "tool_call_id": spike.TOOL_IDS[0]},
            {"role": "tool", "tool_call_id": "incorrect"},
        ]
    }
    with pytest.raises(AssertionError, match="tool result IDs differ"):
        spike.assert_tool_roundtrip(body, spike.TOOL_IDS)


def test_fake_server_route_and_compaction_config():
    with spike.FakeUpstream() as upstream:
        config = spike.opencode_config(upstream, "stable")
        assert config["compaction"] == {"auto": False, "background": False}
        provider = config["providers"]["epyc"]
        assert provider["body"] == spike.request_fields("stable")
        assert provider["settings"]["baseURL"] == upstream.base_url
        assert upstream.server_address[0] == "127.0.0.1"
        assert upstream.server_port not in {8000, 8070, 8083}
        conn = http.client.HTTPConnection(*upstream.server_address, timeout=2)
        try:
            conn.request("POST", "/other", "{}")
            with conn.getresponse() as response:
                assert response.status == 404
        finally:
            conn.close()
        assert upstream.requests == []


def test_missing_binary_reported_without_launch(tmp_path):
    with spike.isolated_workspace() as ws:
        result = spike.run_opencode_smoke(ws, tmp_path / "missing")
    assert result["status"] == "unavailable"


def test_smoke_confinement_blocks_other_tcp_and_external_files(tmp_path):
    sentinel = tmp_path / "external"
    sentinel.write_text("external")
    with spike.isolated_workspace() as ws, spike.FakeUpstream() as up, socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        code = f"""
import errno, http.client, socket
from pathlib import Path
path = Path({str(sentinel)!r})
for mode in ('r', 'w'):
    try:
        path.open(mode).close()
    except PermissionError:
        pass
    else:
        raise AssertionError('external file access succeeded')
try:
    socket.create_connection({other.getsockname()!r}, timeout=1).close()
except PermissionError as exc:
    assert exc.errno == errno.EACCES
else:
    raise AssertionError('unapproved port connection succeeded')
conn = http.client.HTTPConnection('127.0.0.1', {up.server_port}, timeout=1)
conn.request('POST', '/v1/chat/completions', '{{}}')
assert conn.getresponse().status == 200
conn.close()
"""
        result = spike._opencode(ws, Path("/usr/bin/python3"), up.server_port, "-c", code)
        if "requires Landlock ABI" in result.stdout or "requires Linux Landlock" in result.stdout:
            pytest.skip(result.stdout.strip().splitlines()[-1])
        assert result.returncode == 0, result.stdout
        assert up.requests == [{}]
    assert sentinel.read_text() == "external"

