"""Read-only Tailscale policy / Funnel boundary audit (no API tokens, no writes)."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from pathlib import Path
from typing import Any

PROTECTED_PORTS = frozenset({22, 8000, 8070, 8074, 8083, 8090, 8099, 8100, 8102, 8197, 8198, 9000, 9002})
GATEWAY_TAG = "tag:epyc-gateway"
GATEWAY_PORT = 8443
ALL_PORTS = frozenset(range(1, 65536))
_ALLOWED_FWD_REQ = {"accept", "content-type", "range", "if-range"}
DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "security/tailscale/tailnet_policy.hujson"
REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------- HuJSON
def parse_hujson(text: str) -> Any:
    """Strip // and /* */ comments and trailing commas (string-aware), then json.loads."""
    out: list[str] = []
    i, n, in_str = 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise ValueError("unterminated block comment")
            i = end + 2
            continue
        else:
            out.append(c)
        i += 1
    stripped = "".join(out)
    # Remove trailing commas outside strings.
    res: list[str] = []
    in_str = False
    for idx, c in enumerate(stripped):
        if in_str:
            res.append(c)
            if c == "\\":
                continue
            if c == '"' and not _escaped(stripped, idx):
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == ",":
            j = idx + 1
            while j < len(stripped) and stripped[j].isspace():
                j += 1
            if j < len(stripped) and stripped[j] in "]}":
                continue
        res.append(c)
    return json.loads("".join(res))


def _escaped(s: str, idx: int) -> bool:
    k, count = idx - 1, 0
    while k >= 0 and s[k] == "\\":
        count += 1
        k -= 1
    return count % 2 == 1


# ------------------------------------------------------------ union evaluator
def _ports(spec: str) -> frozenset[int]:
    spec = spec.strip()
    if spec == "*":
        return ALL_PORTS
    out: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        elif part:
            out.add(int(part))
    return frozenset(out)


def _ip_ports(entry: str) -> frozenset[int]:
    entry = entry.strip().lower()
    if entry == "*":
        return ALL_PORTS
    proto, _, ports = entry.partition(":")
    if not ports:  # bare protocol (e.g. "icmp", "tcp") -> tcp/all ports only for tcp
        return ALL_PORTS if proto in ("tcp", "udp") else frozenset()
    if proto not in ("tcp", "udp", "*"):
        return frozenset()
    return _ports(ports)


def _split_dst(dst: str) -> tuple[str, str]:
    host, _, port = dst.rpartition(":")
    if not host or not (port == "*" or re.fullmatch(r"[0-9,\-]+", port)):
        return dst, "*"
    return host, port


def _src_match(rule_srcs: list[str], probe: str) -> bool:
    for s in rule_srcs:
        if s == "*" or s == probe:
            return True
        if s == "autogroup:member" and probe == "autogroup:member":
            return True
        if _cidr_overlap(s, probe):
            return True
    return False


def _cidr_overlap(a: str, b: str) -> bool:
    try:
        na = ipaddress.ip_network(a, strict=False)
        nb = ipaddress.ip_network(b, strict=False)
    except ValueError:
        return False
    return na.version == nb.version and na.overlaps(nb)


def _dst_match(rule_dst: str, probe: str) -> bool:
    if rule_dst == "*" or rule_dst == probe:
        return True
    return _cidr_overlap(rule_dst, probe)


def _rules(policy: dict) -> list[tuple[str, list[str], str, frozenset[int], dict]]:
    """Normalise legacy acls + grants into (kind, srcs, dst, ports, raw)."""
    rules = []
    for acl in policy.get("acls", []) or []:
        if acl.get("action", "accept") != "accept":
            continue
        for d in acl.get("dst", []):
            host, port = _split_dst(d)
            rules.append(("acl", acl.get("src", []), host, _ports(port), acl))
    for g in policy.get("grants", []) or []:
        ports: set[int] = set()
        for ip in g.get("ip", []) or []:
            ports |= _ip_ports(ip)
        if not ports:
            continue
        for d in g.get("dst", []):
            rules.append(("grant", g.get("src", []), d, frozenset(ports), g))
    return rules


def effective_ports(policy: dict, src: str, dst: str) -> frozenset[int]:
    """Additive union of every matching grant AND legacy ACL (no override semantics)."""
    acc: set[int] = set()
    for _kind, srcs, rdst, ports, _raw in _rules(policy):
        if _src_match(srcs, src) and _dst_match(rdst, dst):
            acc |= ports
    return frozenset(acc)


def _probe_sources(policy: dict) -> list[str]:
    tags = set(policy.get("tagOwners", {}) or {})
    for _k, srcs, _d, _p, _r in _rules(policy):
        tags.update(s for s in srcs if s.startswith("tag:"))
    return sorted(tags) + ["autogroup:member", "tag:__unknown__"]


def effective_union_matrix(policy: dict) -> dict[str, dict[str, list[int]]]:
    """src -> dst -> sorted reachable ports (compressed: protected hits + 8443 + count)."""
    matrix: dict[str, dict[str, list[int]]] = {}
    dsts = {GATEWAY_TAG}
    for _k, _s, d, _p, _r in _rules(policy):
        dsts.add(d)
    for src in _probe_sources(policy):
        row: dict[str, list[int]] = {}
        for dst in sorted(dsts):
            ports = effective_ports(policy, src, dst)
            if not ports:
                continue
            row[dst] = sorted(ports) if len(ports) <= 64 else ["ALL" if ports == ALL_PORTS else len(ports)]
        if row:
            matrix[src] = row
    return matrix


def _allow_all_violations(policy: dict) -> list[str]:
    v = []
    for kind, srcs, dst, ports, _raw in _rules(policy):
        if "*" in srcs and dst == "*" and ports == ALL_PORTS:
            v.append(f"allow-all {kind}: *:* present")
        elif dst == "*" and ports == ALL_PORTS:
            v.append(f"{kind} grants all ports on all destinations to {srcs}")
    return v


def _protected_exposure(policy: dict) -> list[str]:
    v = []
    for src in _probe_sources(policy):
        for dst in ({GATEWAY_TAG, "192.168.2.121", "192.168.2.0/24"} | {d for _k, _s, d, _p, _r in _rules(policy)}):
            hit = sorted(effective_ports(policy, src, dst) & PROTECTED_PORTS)
            if hit:
                v.append(f"protected ports {hit} reachable {src} -> {dst}")
    return v


def _tests_violations(policy: dict) -> tuple[list[str], int]:
    v: list[str] = []
    tests = policy.get("tests") or []
    if not tests:
        return ["policy has no tests block"], 0
    count = 0
    has_pos = has_neg = False
    for t in tests:
        src = t.get("src", "")
        for kind, want in (("accept", True), ("deny", False)):
            for target in t.get(kind, []) or []:
                count += 1
                host, port = _split_dst(target)
                ok = bool(effective_ports(policy, src, host) & _ports(port)) if port != "*" else bool(
                    effective_ports(policy, src, host))
                if want:
                    has_pos = True
                else:
                    has_neg = True
                if ok != want:
                    v.append(f"policy test failed: {src} {kind} {target}")
    if not (has_pos and has_neg):
        v.append("tests must contain both accept and deny cases")
    return v, count


def _funnel_violations(policy: dict) -> list[str]:
    v = []
    funnel_targets: set[str] = set()
    for na in policy.get("nodeAttrs", []) or []:
        if "funnel" in (na.get("attr") or []):
            funnel_targets.update(na.get("target", []))
    if funnel_targets != {GATEWAY_TAG}:
        v.append(f"funnel nodeAttr must target exactly {GATEWAY_TAG}, got {sorted(funnel_targets)}")
    return v


# ----------------------------------------------------------- subnet analyzer
def analyze_subnet_isolation(policy: dict, routers: list[dict] | None = None) -> dict:
    """Router entries: {name, advertised:[cidr], via:[tag], snat:bool, exit_node:bool, tag}."""
    issues: list[str] = []
    routers = list(routers or [])
    for cidr, owners in ((policy.get("autoApprovers") or {}).get("routes") or {}).items():
        routers.append({"name": "autoApprover", "advertised": [cidr], "via": list(owners)})
    if (policy.get("autoApprovers") or {}).get("exitNode"):
        routers.append({"name": "autoApprover-exit", "advertised": [], "exit_node": True})
    for r in routers:
        for cidr in r.get("advertised", []):
            net = ipaddress.ip_network(cidr, strict=False)
            if net.prefixlen == 0 or (net.version == 4 and net.prefixlen < 24):
                issues.append(f"broad LAN prefix advertisement {cidr} by {r.get('name')}")
        if r.get("exit_node") and r.get("advertised"):
            issues.append(f"{r.get('name')}: subnet router combined with exit node (isolate roles)")
        if r.get("exit_node") and not r.get("advertised"):
            issues.append(f"{r.get('name')}: exit node offered; not permitted")
        if r.get("advertised") and r.get("snat") is False and not r.get("return_route"):
            issues.append(f"{r.get('name')}: SNAT disabled without return route; attribution/return path lost")
        if r.get("advertised") and r.get("snat") is True and r.get("require_source_attribution"):
            issues.append(f"{r.get('name')}: SNAT attribution loss (router address replaces client)")
    # via consistency: all grants matching the same (src,dst) must share the via set
    by_pair: dict[tuple, list[set]] = {}
    for g in policy.get("grants", []) or []:
        via = frozenset(g.get("via") or [])
        for s in g.get("src", []):
            for d in g.get("dst", []):
                by_pair.setdefault((s, d), []).append(via)
    for (s, d), vias in by_pair.items():
        if len(set(vias)) > 1:
            issues.append(f"router-via inconsistency for {s}->{d}: {[sorted(x) for x in vias]}")
    return {"routers": routers, "issues": issues}


# ----------------------------------------------------------- funnel boundary
def audit_gateway_source(text: str) -> dict:
    """Static checks of scripts/server/ufh_remote_gateway.py."""
    c: dict[str, bool] = {}
    c["default_bind_loopback"] = bool(re.search(r'"--bind",\s*default="127\.0\.0\.1"', text))
    c["non_loopback_rejected"] = "is_loopback" in text and "allow_non_loopback" in text and "raise ValueError" in text
    c["upstreams_loopback_only"] = all(
        "127.0.0.1" in line
        for line in text.splitlines()
        if re.match(r"\s+(orchestrator|hub|stt|tts): tuple\[str, int\] =", line)
    ) and bool(re.search(r"orchestrator: tuple\[str, int\] = \(", text))
    m = re.search(r"REQUEST_HEADERS\s*=\s*\{([^}]*)\}", text)
    hdrs = set(re.findall(r'"([^"]+)"', m.group(1))) if m else {"?"}
    c["forwarded_headers_restricted"] = hdrs <= _ALLOWED_FWD_REQ and not any(
        h.startswith(("x-forwarded", "tailscale-", "forwarded", "authorization", "cookie")) for h in hdrs
    )
    d = text.find("def dispatch")
    body = text[d:] if d >= 0 else ""
    auth_i = body.find("self.server.auth.valid")
    reply_i = body.find("self.reply(401")
    route_i = min([i for i in (body.find("route("), body.find("self.proxy(")) if i >= 0] or [10**9])
    c["auth_before_routing"] = 0 <= auth_i < reply_i < route_i
    return c


def audit_android(xml_text: str, kt_text: str) -> dict:
    """Reconcile network_security_config.xml cleartext allowlist with EndpointConfig.kt."""
    issues: list[str] = []
    base = re.search(r"<base-config[^>]*cleartextTrafficPermitted=\"(\w+)\"", xml_text)
    if not base or base.group(1) != "false":
        issues.append("base-config must disable cleartext")
    cfg = re.search(r'<domain-config[^>]*cleartextTrafficPermitted="true"[^>]*>(.*?)</domain-config>', xml_text, re.S)
    domains = re.findall(r"<domain[^>]*>([^<]+)</domain>", cfg.group(1)) if cfg else []

    def intranet(h: str) -> bool:
        h = h.strip().lower()
        if h in ("localhost", "127.0.0.1") or h.endswith((".local", ".ts.net")):
            return True
        try:
            ip = ipaddress.ip_address(h)
        except ValueError:
            return False
        return ip.is_private or ip in ipaddress.ip_network("100.64.0.0/10")

    for dom in domains:
        if not intranet(dom):
            issues.append(f"cleartext permitted for non-intranet domain {dom}")
    default_host = re.search(r'val host: String = "([^"]+)"', kt_text)
    host = default_host.group(1) if default_host else ""
    if not host or host not in domains:
        issues.append(f"EndpointConfig default host {host!r} missing from cleartext allowlist")
    if "isAllowedIntranetHost" not in kt_text:
        issues.append("EndpointConfig lacks intranet host validation")
    if not re.search(r'startsWith\("https://"', kt_text):
        issues.append("remote endpoint is not https-only")
    direct = sorted({int(p) for p in re.findall(r"DEFAULT_\w+_PORT = (\d+)", kt_text)})
    return {
        "cleartext_domains": domains,
        "default_host": host,
        "direct_mode_ports": direct,
        "direct_ports_blocked_by_policy": sorted(set(direct) & PROTECTED_PORTS),
        "issues": issues,
    }


def audit_funnel_boundary(
    gateway_path: Path | None = None, xml_path: Path | None = None, kt_path: Path | None = None
) -> dict:
    gp = gateway_path or REPO_ROOT / "scripts/server/ufh_remote_gateway.py"
    xp = xml_path or REPO_ROOT / "clients/android/ufh-intranet/app/src/main/res/xml/network_security_config.xml"
    kp = kt_path or REPO_ROOT / "clients/android/ufh-intranet/app/src/main/kotlin/org/epyc/ufh/transport/EndpointConfig.kt"
    out: dict[str, Any] = {"gateway": {}, "android": {}, "violations": []}
    try:
        out["gateway"] = audit_gateway_source(gp.read_text())
        out["android"] = audit_android(xp.read_text(), kp.read_text())
    except OSError as exc:
        out["violations"].append(f"funnel boundary source unreadable: {exc}")
        return out
    for k, ok in out["gateway"].items():
        if not ok:
            out["violations"].append(f"gateway check failed: {k}")
    out["violations"].extend(out["android"]["issues"])
    return out


# --------------------------------------------------------------- drift / audit
def compute_policy_drift_health(policy_path: Path | str, expected_sha256: str) -> dict:
    """Read-only drift telemetry: compares file sha256 with expected. No API calls."""
    p = Path(policy_path)
    try:
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return {"status": "missing", "healthy": False, "actual_sha256": None, "expected_sha256": expected_sha256}
    healthy = actual == (expected_sha256 or "").strip().lower()
    return {
        "status": "ok" if healthy else "drift",
        "healthy": healthy,
        "actual_sha256": actual,
        "expected_sha256": expected_sha256,
    }


def audit_policy(
    policy: dict | str | Path,
    *,
    routers: list[dict] | None = None,
    funnel_boundary: dict | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Fail-closed: any parse error or violation => ok False."""
    violations: list[str] = []
    path = None
    try:
        if isinstance(policy, (str, Path)):
            path = Path(policy)
            policy = parse_hujson(path.read_text())
        if not isinstance(policy, dict):
            raise ValueError("policy must be an object")
        matrix = effective_union_matrix(policy)
        violations += _allow_all_violations(policy)
        violations += _protected_exposure(policy)
        tv, ntests = _tests_violations(policy)
        violations += tv
        violations += _funnel_violations(policy)
        subnet = analyze_subnet_isolation(policy, routers)
        violations += subnet["issues"]
    except Exception as exc:  # fail closed
        return {
            "ok": False,
            "effective_union_matrix": {},
            "funnel_boundary_matrix": funnel_boundary or {},
            "subnet_isolation_report": {},
            "violations": [f"policy unparseable/invalid: {exc}"],
        }
    fb = funnel_boundary if funnel_boundary is not None else {}
    violations += fb.get("violations", [])
    drift = None
    if expected_sha256 is not None and path is not None:
        drift = compute_policy_drift_health(path, expected_sha256)
        if not drift["healthy"]:
            violations.append(f"policy drift: {drift['status']}")
    return {
        "ok": not violations,
        "effective_union_matrix": matrix,
        "funnel_boundary_matrix": fb,
        "subnet_isolation_report": subnet,
        "policy_tests_evaluated": ntests,
        "drift": drift,
        "violations": violations,
    }


def build_receipt(policy_path: Path = DEFAULT_POLICY) -> dict:
    rep = audit_policy(policy_path, funnel_boundary=audit_funnel_boundary())
    sha = compute_policy_drift_health(policy_path, "")["actual_sha256"] or ""
    return {
        "task": "TS-HARDENING-FUNNEL-AND-GITOPS-AUDIT-1",
        "date": "20261228",
        "ok": rep["ok"],
        "violations": rep["violations"],
        "policy_tests_evaluated": rep.get("policy_tests_evaluated", 0),
        "policy_sha256_prefix": sha[:16],
        "gateway_checks": rep["funnel_boundary_matrix"].get("gateway", {}),
        "subnet_issues": rep["subnet_isolation_report"].get("issues", []),
    }


if __name__ == "__main__":  # pragma: no cover
    import sys

    receipt = build_receipt()
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/raid0/llm/tmp/ts_hardening_audit_receipt_20261228.json")
    dest.write_text(json.dumps(receipt, indent=1, sort_keys=True))
    print(json.dumps({"ok": receipt["ok"], "violations": len(receipt["violations"])}))
    raise SystemExit(0 if receipt["ok"] else 1)
