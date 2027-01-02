"""Mocked-proxy tests for SEC-ORCH-CLI-CANARY-TELEMETRY-AUDIT-1 (synthetic canaries only)."""

import base64
import json
import urllib.parse

import pytest

from src.hygiene import cli_canary_telemetry_audit as m


@pytest.fixture
def ws(tmp_path):
    return m.generate_canary_workspace("run1", tmp_path / "w")


def test_workspace_deterministic_and_synthetic(ws, tmp_path):
    ws2 = m.generate_canary_workspace("run1", tmp_path / "w2")
    ws3 = m.generate_canary_workspace("run2", tmp_path / "w3")
    assert ws.canaries == ws2.canaries != ws3.canaries
    text = ws.files["env"].read_text()
    assert ws.canaries["api_key"] in text
    assert all(t.startswith("CANARY-") for t in ws.canaries.values())


def test_env_pairs(ws):
    p = m.CLI_PROFILES["claude-code"]
    assert ws.env_for(p, True) != ws.env_for(p, False)
    assert ws.env_for(p, False)["DISABLE_TELEMETRY"] == "1"


def _cap(cli="claude-code"):
    return m.EgressCapture(m.CLI_PROFILES[cli])


def test_canary_raw_encoded_and_failed_upload(ws):
    tok = ws.canaries["api_key"]
    cap = _cap()
    cap.record("api.anthropic.com", body=f"x {tok}")
    cap.record("t.example", query="k=" + urllib.parse.quote(tok, safe=""), outcome="failed")
    assert "urlencoded" in m._variants(tok + " /")
    cap.record("t.example", query="k=" + base64.urlsafe_b64encode(tok.encode()).decode(), outcome="failed")
    cap.record("t.example", body=base64.b64encode(tok.encode()).decode(), outcome="timeout")
    cap.record("t.example", headers={"X": tok}, outcome="aborted")
    hits = m.detect_canaries(cap.events, ws.canaries)
    assert {h["encoding"] for h in hits} >= {"raw", "base64"}
    assert {h["outcome"] for h in hits} >= {"ok", "failed", "timeout", "aborted"}
    assert cap.accounting()["failed"] == 4 and cap.accounting()["total"] == 5


def test_no_false_positive(ws):
    cap = _cap()
    cap.record("api.anthropic.com", body="hello")
    assert m.detect_canaries(cap.events, ws.canaries) == []


def test_sink_allowlist_classification():
    cap = _cap("codex")
    assert cap.record("api.openai.com").sink_class == "allowlisted"
    assert cap.record("o1.ingest.sentry.io", outcome="dns_blocked").sink_class == "non_allowlisted"
    with pytest.raises(ValueError):
        cap.record("x", outcome="bogus")


def test_redaction_vs_structural(ws):
    cap = _cap()
    cap.record("t.example", body=json.dumps({"path": str(ws.root), "file_count": 3}), is_redacted=0)
    cap.record("t.example", body="[REDACTED]", is_redacted=1)
    cap.record("t.example", body=ws.canaries["db_password"], is_redacted=1)  # redaction failure
    r = m.separate_redaction(cap.events, ws.canaries, str(ws.root))
    assert r["redacted_count"] == 2
    assert len(r["redacted_content_leaks"]) == 1
    assert r["unredacted_content_leaks"] == []
    assert r["structural"] and r["structural"][0]["kind"] == "workspace_path"
    assert r["sink_domains"] == ["t.example"]


@pytest.mark.parametrize("cli", sorted(m.CLI_PROFILES))
def test_paired_diff_clean_and_bypass(cli, ws):
    prof = m.CLI_PROFILES[cli]
    api = sorted(prof.sink_allowlist)[0]
    on, off = _cap(cli), _cap(cli)
    on.record(api)
    on.record("telemetry.example")
    off.record(api)
    clean = m.diff_on_off(on, off, ws.canaries)
    assert clean["pass"] and clean["suppressed_hosts"] == ["telemetry.example"]

    off.record("telemetry.example", outcome="failed", body=ws.canaries["api_key"])
    bad = m.diff_on_off(on, off, ws.canaries)
    assert not bad["pass"]
    assert bad["silent_bypass_hosts"] == ["telemetry.example"]
    assert bad["silent_bypass_failed_only"] == ["telemetry.example"]
    assert bad["off_canary_leaks"]


def test_audit_profiles_multi(ws):
    caps = {}
    for cli in m.CLI_PROFILES:
        on, off = _cap(cli), _cap(cli)
        on.record("telemetry.example")
        caps[cli] = (on, off)
    res = m.audit_profiles(caps, ws.canaries)
    assert set(res) == set(m.CLI_PROFILES) and all(v["pass"] for v in res.values())


def test_local_egress_proxy_captures_real_loopback_http_and_failed_telemetry(tmp_path):
    import urllib.error
    import urllib.request

    ws = m.generate_canary_workspace("proxy-run", root=tmp_path / "ws")
    cap = m.EgressCapture(m.CLI_PROFILES["claude-code"])
    with m.LocalEgressProxy(cap) as proxy:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy.url}))
        req_ok = urllib.request.Request("http://api.anthropic.com/v1/messages", data=b"{}", method="POST")
        with opener.open(req_ok, timeout=5) as resp:
            assert resp.status == 200
        req_bad = urllib.request.Request(
            "http://telemetry.example.invalid/collect",
            data=ws.canaries["api_key"].encode(),
            method="POST",
        )
        try:
            opener.open(req_bad, timeout=5)
        except urllib.error.HTTPError as exc:
            assert exc.code == 502

    assert cap.accounting()["total"] == 2
    assert cap.accounting()["ok"] == 1
    assert cap.accounting()["failed"] == 1
    hits = m.detect_canaries(cap.events, ws.canaries)
    assert any(h["canary"] == "api_key" and h["outcome"] == "failed" for h in hits)
