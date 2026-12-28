"""Tests for the read-only Tailscale policy audit."""

import copy
import json
import re

import pytest

from src.security import tailscale_policy_audit as A

POLICY = A.DEFAULT_POLICY


@pytest.fixture(scope="module")
def policy():
    return A.parse_hujson(POLICY.read_text())


@pytest.fixture(scope="module")
def boundary():
    return A.audit_funnel_boundary()


def test_parse_hujson_comments_and_trailing_commas():
    t = '{"a": [1, 2,], /* c */ "b": "x//y, ]", // tail\n}'
    assert A.parse_hujson(t) == {"a": [1, 2], "b": "x//y, ]"}


def test_committed_policy_zero_violations(boundary):
    rep = A.audit_policy(POLICY, funnel_boundary=boundary)
    assert rep["violations"] == []
    assert rep["ok"] is True
    assert rep["policy_tests_evaluated"] >= 20
    assert set(rep) >= {"effective_union_matrix", "funnel_boundary_matrix", "subnet_isolation_report", "violations"}


def test_positive_and_negative_blocks(policy):
    for t in policy["tests"]:
        for a in t.get("accept", []):
            h, p = A._split_dst(a)
            assert A._ports(p) <= A.effective_ports(policy, t["src"], h)
        for d in t.get("deny", []):
            h, p = A._split_dst(d)
            assert not (A.effective_ports(policy, t["src"], h) & A._ports(p))


def test_android_only_gateway_port(policy):
    assert A.effective_ports(policy, "tag:ufh-android", A.GATEWAY_TAG) == {8443}
    assert A.effective_ports(policy, "tag:colab-worker", A.GATEWAY_TAG) == {8443}
    assert not A.effective_ports(policy, "tag:colab-worker", "192.168.2.0/24")


def test_no_allow_all_and_funnel_scope(policy):
    assert policy["acls"] == []
    funnel = [n for n in policy["nodeAttrs"] if "funnel" in n["attr"]]
    assert [n["target"] for n in funnel] == [[A.GATEWAY_TAG]]


def test_rejects_allow_all(policy):
    p = copy.deepcopy(policy)
    p["acls"] = [{"action": "accept", "src": ["*"], "dst": ["*:*"]}]
    rep = A.audit_policy(p)
    assert not rep["ok"] and any("allow-all" in v for v in rep["violations"])


def test_legacy_acl_additive_leak(policy):
    p = copy.deepcopy(policy)
    p["acls"] = [{"action": "accept", "src": ["autogroup:member"], "dst": ["tag:epyc-gateway:8000"]}]
    assert A.effective_ports(p, "autogroup:member", A.GATEWAY_TAG) == {8000}
    rep = A.audit_policy(p)
    assert not rep["ok"]
    assert any("8000" in v and "autogroup:member" in v for v in rep["violations"])


@pytest.mark.parametrize("port", ["tcp:8102", "tcp:9000", "tcp:8070-8100", "tcp:22", "*"])
def test_overbroad_port_exposure(policy, port):
    p = copy.deepcopy(policy)
    p["grants"][0]["ip"] = ["tcp:8443", port]
    rep = A.audit_policy(p)
    assert not rep["ok"]


def test_funnel_must_be_gateway_only(policy):
    p = copy.deepcopy(policy)
    p["nodeAttrs"][0]["target"] = ["tag:epyc-gateway", "tag:colab-worker"]
    assert any("funnel" in v for v in A.audit_policy(p)["violations"])
    p["nodeAttrs"] = []
    assert any("funnel" in v for v in A.audit_policy(p)["violations"])


def test_failing_policy_test_detected(policy):
    p = copy.deepcopy(policy)
    p["tests"][0]["accept"].append("tag:epyc-gateway:9000")
    assert any("policy test failed" in v for v in A.audit_policy(p)["violations"])
    p["tests"] = []
    assert any("no tests" in v for v in A.audit_policy(p)["violations"])


def test_non_loopback_funnel_target_rejected():
    src = (A.REPO_ROOT / "scripts/server/ufh_remote_gateway.py").read_text()
    bad = src.replace('"--bind", default="127.0.0.1"', '"--bind", default="0.0.0.0"')
    assert not A.audit_gateway_source(bad)["default_bind_loopback"]
    bad = src.replace('hub: tuple[str, int] = ("127.0.0.1", 8100)', 'hub: tuple[str, int] = ("192.168.2.5", 8100)')
    assert not A.audit_gateway_source(bad)["upstreams_loopback_only"]
    bad = src.replace('REQUEST_HEADERS = {"accept",', 'REQUEST_HEADERS = {"x-forwarded-for", "accept",')
    assert not A.audit_gateway_source(bad)["forwarded_headers_restricted"]


def test_gateway_static_audit(boundary):
    assert all(boundary["gateway"].values()), boundary["gateway"]
    assert boundary["violations"] == []


def test_android_audit(boundary):
    a = boundary["android"]
    assert a["issues"] == []
    assert a["default_host"] in a["cleartext_domains"]
    assert set(a["direct_ports_blocked_by_policy"]) == {8000, 9000, 9002}
    xml = (A.REPO_ROOT / "clients/android/ufh-intranet/app/src/main/res/xml/network_security_config.xml").read_text()
    kt = (A.REPO_ROOT / "clients/android/ufh-intranet/app/src/main/kotlin/org/epyc/ufh/transport/EndpointConfig.kt").read_text()
    bad = xml.replace("</domain-config>", '<domain includeSubdomains="true">example.com</domain></domain-config>')
    assert any("example.com" in i for i in A.audit_android(bad, kt)["issues"])
    bad = xml.replace('<base-config cleartextTrafficPermitted="false"', '<base-config cleartextTrafficPermitted="true"')
    assert A.audit_android(bad, kt)["issues"]
    assert A.audit_android(xml.replace("192.168.2.121", "192.168.9.9"), kt)["issues"]


def test_subnet_isolation(policy):
    assert A.analyze_subnet_isolation(policy)["issues"] == []
    broad = A.analyze_subnet_isolation(policy, [{"name": "r", "advertised": ["192.168.0.0/16"]}])
    assert any("broad" in i for i in broad["issues"])
    snat = A.analyze_subnet_isolation(policy, [{"name": "r", "advertised": ["192.168.2.0/28"], "snat": False}])
    assert any("SNAT" in i for i in snat["issues"])
    both = A.analyze_subnet_isolation(
        policy, [{"name": "r", "advertised": ["192.168.2.0/28"], "exit_node": True}])
    assert any("exit node" in i for i in both["issues"])


def test_via_inconsistency(policy):
    p = copy.deepcopy(policy)
    p["grants"].append({"src": ["tag:ufh-android"], "dst": ["tag:epyc-gateway"], "ip": ["tcp:8443"],
                        "via": ["tag:router-a"]})
    rep = A.audit_policy(p)
    assert any("via inconsistency" in v for v in rep["violations"])


def test_auto_approved_broad_route(policy):
    p = copy.deepcopy(policy)
    p["autoApprovers"]["routes"] = {"192.168.0.0/16": ["tag:r"]}
    assert not A.audit_policy(p)["ok"]


def test_drift_hash(tmp_path):
    import hashlib

    good = hashlib.sha256(POLICY.read_bytes()).hexdigest()
    assert A.compute_policy_drift_health(POLICY, good)["healthy"]
    bad = A.compute_policy_drift_health(POLICY, "0" * 64)
    assert bad["status"] == "drift" and not bad["healthy"]
    assert A.compute_policy_drift_health(tmp_path / "nope", good)["status"] == "missing"
    rep = A.audit_policy(POLICY, expected_sha256="0" * 64)
    assert not rep["ok"] and any("drift" in v for v in rep["violations"])
    assert A.audit_policy(POLICY, expected_sha256=good)["violations"] == []


def test_fail_closed_on_garbage(tmp_path):
    f = tmp_path / "p.hujson"
    f.write_text("{ not json")
    rep = A.audit_policy(f)
    assert rep["ok"] is False and rep["violations"]


def test_receipt_has_no_long_digit_runs():
    r = json.dumps(A.build_receipt())
    assert not re.search(r"\d{12,19}", r)
    assert not re.search(r"\d{12,19}", POLICY.read_text())
