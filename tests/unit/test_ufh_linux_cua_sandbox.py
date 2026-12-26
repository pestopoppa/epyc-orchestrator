"""Hermetic tests for the Linux CUA sandbox harness (no display/D-Bus/GPU)."""

import pytest

from src.cua.linux_sandbox_harness import (
    AtSpiLinuxCuaAdapter,
    CaptchaChallengeRefusedError,
    EphemeralLinuxWorkspaceSpec,
    ForbiddenCuaToolError,
    ReconnectEnvelope,
    SandboxedWidgetSpec,
    ScreenGenerationApproval,
    SeatApprovalError,
    StaleScreenGenerationError,
    compact_ril_telemetry,
    detect_and_refuse_challenge,
    execute_action_plan,
    extract_local_document_provenance,
    validate_cua_tool_call,
    verify_screen_generation,
)
from src.mcp_client import MCPServerConfig, validate_server_command


def _adapter(text="ok"):
    spec = EphemeralLinuxWorkspaceSpec("w1", tools=("click", "run_shell", "js", "eval", "type"))
    return AtSpiLinuxCuaAdapter(
        spec,
        read_tree=lambda: {"text": text, "n": 1},
        perform=lambda a, p: {"ok": True, "action": a},
    )


def test_spec_strips_forbidden_tools_and_http():
    spec = EphemeralLinuxWorkspaceSpec("w", tools=("click", "run_shell", "js", "eval"))
    assert spec.tools == ("click",)
    with pytest.raises(ForbiddenCuaToolError):
        EphemeralLinuxWorkspaceSpec("w", mcp_endpoints=("http://x/mcp",))
    with pytest.raises(ForbiddenCuaToolError):
        EphemeralLinuxWorkspaceSpec("w", tools=("skypro_driver",))


def test_atspi_action_verified_and_stale_rejected():
    a = _adapter()
    obs = a.observe()
    ap = ScreenGenerationApproval("tok", obs["screen_generation"], obs["frame_sha256"])
    assert a.act("click", {}, ap)["verified"] is True
    assert a.timings_ms and compact_ril_telemetry(a.timings_ms)["n"] == 1
    a.observe()
    with pytest.raises(StaleScreenGenerationError):
        a.act("click", {}, ap)
    with pytest.raises(StaleScreenGenerationError):
        verify_screen_generation(ap, 1, "0" * 64)
    with pytest.raises(ForbiddenCuaToolError):
        a.act("run_shell", {}, ap)


def test_plan_stops_on_first_failure():
    calls = []

    def run(step):
        calls.append(step["n"])
        return {"verified": step["n"] != 2}

    out = execute_action_plan([{"n": i} for i in range(5)], run)
    assert calls == [0, 1, 2] and out["failed_index"] == 2 and out["skipped"] == 2
    assert execute_action_plan([{"n": 0}], run)["completed"] is True


def test_reconnect_and_seat_approval_replay():
    key, seen = b"k" * 32, set()
    env = ReconnectEnvelope.issue(key, "seat", "sess", "n1", 3)
    verify_seat_approval(env, key, seen, 3)
    with pytest.raises(SeatApprovalError):
        verify_seat_approval(env, key, seen, 3)
    with pytest.raises(StaleScreenGenerationError):
        verify_seat_approval(ReconnectEnvelope.issue(key, "s", "x", "n2", 2), key, seen, 3)
    with pytest.raises(SeatApprovalError):
        verify_seat_approval(ReconnectEnvelope.issue(b"z" * 32, "s", "x", "n3", 3), key, seen, 3)


from src.cua.linux_sandbox_harness import verify_seat_approval  # noqa: E402


@pytest.mark.parametrize("name", ["run_shell", "js", "eval", "skypro_conceal", "2captcha_solve"])
def test_forbidden_tools_refused(name):
    with pytest.raises(ForbiddenCuaToolError):
        validate_cua_tool_call(name)


def test_mcp_client_refuses_plaintext_http_and_forbidden_server():
    with pytest.raises(ForbiddenCuaToolError):
        validate_server_command(MCPServerConfig("cua", "bin", ["--url", "http://h/mcp"]))
    with pytest.raises(ForbiddenCuaToolError):
        validate_server_command(MCPServerConfig("skypro", "bin"))
    validate_server_command(MCPServerConfig("cua", "bin", ["--url", "https://h/mcp"]))


def test_captcha_fail_closed():
    with pytest.raises(CaptchaChallengeRefusedError):
        detect_and_refuse_challenge("Please complete the reCAPTCHA")
    with pytest.raises(CaptchaChallengeRefusedError):
        _adapter("verify you are human").observe()
    with pytest.raises(CaptchaChallengeRefusedError):
        extract_local_document_provenance("a.html", b"<div>hCaptcha</div>")


def test_provenance_and_widget():
    rec = extract_local_document_provenance("a.txt", b"a\nb")
    assert rec["line_count"] == 2 and rec["twocaptcha_enabled"] is False
    w = SandboxedWidgetSpec(100, "loading")
    assert [k for k, _ in w.progressive()][0] == "initial_height"
    with pytest.raises(ForbiddenCuaToolError):
        SandboxedWidgetSpec(1, "p", html="<script src='http://x'>")
