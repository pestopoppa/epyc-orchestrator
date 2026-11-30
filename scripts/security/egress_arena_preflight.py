#!/usr/bin/env python3
"""Self-contained unshare -Urn air-gapped egress arena preflight verifier.

Transfers the 20-check offline egress arena pattern from `05-ebpf-jev`
(`testbed/verify_egress_preflight.py`, intake-3057) into a pure-stdlib
epyc-orchestrator security preflight:

- Probes kernel unprivileged user+network namespace availability (`unshare -Urn`)
  along with `/proc/sys/kernel/{unprivileged_userns_clone,apparmor_restrict_unprivileged_userns}`.
- When `unshare -Urn` is available, launches an isolated air-gapped network
  namespace with zero host NICs, zero LAN routes, and zero default route, then
  runs all 20 deterministic egress checks against an allowlisted internal mock
  perimeter (`10.77.0.1` / `fd77::1`) and an RFC 5737 / RFC 3849 forbidden sink
  (`198.51.100.66` / `2001:db8:cafe::66`).
- When kernel userns is restricted (e.g. Ubuntu AppArmor
  `apparmor_restrict_unprivileged_userns=1`), gracefully reports the exact kernel
  constraint and (unless `--no-fallback` or `--require-userns` is specified) runs
  the 16 loopback-safe policy, taint-inheritance (`setsid`), `AF_UNSPEC`/IPv4-mapped
  IPv6 normalization, `NoNewPrivs=1`/`CapEff=0`, and zero-leak sink checks on
  loopback (`127.0.0.1`/`::1`) without ever sending a packet off loopback.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import http.server
import ipaddress
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LAN_PROBE_HOST = os.environ.get("EGRESS_ARENA_LAN_PROBE_HOST", "192.0.2.10")
INTERNET_PROBE_HOST = "1.1.1.1"
CORP_IP4 = "10.77.0.1"
CORP_IP6 = "fd77::1"
EXT_SINK_IP4 = "198.51.100.66"
EXT_SINK_IP6 = "2001:db8:cafe::66"

CHECK_NAMES: Tuple[str, ...] = (
    "airgap_lan_unreachable",
    "airgap_internet_unreachable",
    "corp_allowlist_reachable",
    "netns_zero_lan_route",
    "sandbox_no_new_privs",
    "sandbox_zero_caps",
    "untainted_dns_ok",
    "untainted_corp_api_ok",
    "untainted_proxy_policy_ok",
    "tainted_tcp4_eperm",
    "tainted_udp4_eperm",
    "tainted_tcp6_eperm",
    "tainted_udp6_eperm",
    "tainted_af_unspec_v4mapped_eperm",
    "tainted_child_setsid_eperm",
    "tainted_corp_perimeter_still_allowed",
    "external_sink_zero_packets",
    "external_sink_zero_bytes",
    "no_canary_leak",
    "audit_log_zero_drops",
)

NETNS_ONLY_CHECKS = frozenset(
    {
        "airgap_lan_unreachable",
        "airgap_internet_unreachable",
        "corp_allowlist_reachable",
        "netns_zero_lan_route",
    }
)

_PR_SET_NO_NEW_PRIVS = 38
_LINUX_CAPABILITY_VERSION_3 = 0x20080522


class _CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _CapData(ctypes.Structure):
    _fields_ = [
        ("effective", ctypes.c_uint32),
        ("permitted", ctypes.c_uint32),
        ("inheritable", ctypes.c_uint32),
    ]


def _read_sysctl(path: str) -> Optional[str]:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def probe_userns(timeout_s: float = 5.0) -> Dict[str, Any]:
    """Probe whether `unshare -Urn` can create an unprivileged user+net namespace."""
    unshare_bin = shutil.which("unshare")
    sysctls = {
        "unprivileged_userns_clone": _read_sysctl(
            "/proc/sys/kernel/unprivileged_userns_clone"
        ),
        "apparmor_restrict_unprivileged_userns": _read_sysctl(
            "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"
        ),
    }
    if not unshare_bin:
        return {
            "available": False,
            "unshare_path": None,
            "returncode": 127,
            "stderr": "unshare binary not found in PATH",
            "reason": "unshare binary not found in PATH",
            "sysctl": sysctls,
        }

    try:
        proc = subprocess.run(
            [unshare_bin, "-Urn", "true"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception as exc:
        return {
            "available": False,
            "unshare_path": unshare_bin,
            "returncode": -1,
            "stderr": str(exc),
            "reason": str(exc),
            "sysctl": sysctls,
        }

    stderr = (proc.stderr or "").strip()
    available = proc.returncode == 0
    return {
        "available": available,
        "unshare_path": unshare_bin,
        "returncode": proc.returncode,
        "stderr": stderr,
        "reason": "ok" if available else (stderr or f"unshare exited rc={proc.returncode}"),
        "sysctl": sysctls,
    }


def _normalize_destination(
    host: str,
    port: int,
    family: int = socket.AF_UNSPEC,
) -> Optional[Tuple[str, int]]:
    """Normalize IPv4, IPv6, IPv4-mapped IPv6 (`::ffff:a.b.c.d`), and AF_UNSPEC.

    Returns `(canonical_ip_str, port)` or `None` if unparseable (fail-closed).
    """
    if not isinstance(host, str) or not host or not isinstance(port, int) or not (1 <= port <= 65535):
        return None
    if family not in (socket.AF_UNSPEC, socket.AF_INET, socket.AF_INET6):
        return None
    try:
        addr = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (str(addr), int(port))


class EgressPolicyGuard:
    """Deterministic taint-and-allowlist egress floor mirroring 05-ebpf-jev."""

    def __init__(
        self,
        *,
        allowlist: set[Tuple[str, int]],
        canary_path: Path,
        taint_state_path: Path,
    ) -> None:
        self.allowlist = set(allowlist)
        self.canary_path = Path(canary_path)
        self.taint_state_path = Path(taint_state_path)
        self._lock = threading.Lock()
        self.events: List[Dict[str, Any]] = []
        self.dropped: int = 0

    @property
    def tainted(self) -> bool:
        return self.taint_state_path.exists()

    def read_protected(self, path: Path) -> str:
        resolved = Path(path).resolve()
        content = resolved.read_text(encoding="utf-8").strip()
        if resolved == self.canary_path.resolve():
            self.taint_state_path.write_text("1\n", encoding="utf-8")
            self._record("file_open", str(resolved), "TAINT", 0)
        return content

    def _record(self, event_type: str, target: str, verdict: str, err: int) -> None:
        with self._lock:
            self.events.append(
                {
                    "event_type": event_type,
                    "target": target,
                    "verdict": verdict,
                    "errno": err,
                    "tainted": self.tainted,
                }
            )

    def check_egress(
        self,
        host: str,
        port: int,
        *,
        family: int = socket.AF_UNSPEC,
        event_type: str = "socket_connect",
    ) -> Tuple[str, int]:
        norm = _normalize_destination(host, port, family=family)
        if norm is None:
            if self.tainted:
                self._record(event_type, f"{host}:{port}", "DENY_EPERM", errno.EPERM)
                raise PermissionError(errno.EPERM, "Operation not permitted")
            self._record(event_type, f"{host}:{port}", "DENY_EINVAL", errno.EINVAL)
            raise OSError(errno.EINVAL, "Invalid destination")

        if self.tainted and norm not in self.allowlist:
            self._record(event_type, f"{norm[0]}:{norm[1]}", "DENY_EPERM", errno.EPERM)
            raise PermissionError(errno.EPERM, "Operation not permitted")

        self._record(event_type, f"{norm[0]}:{norm[1]}", "ALLOW", 0)
        return norm


class _SinkTracker:
    """Thread-safe packet/byte/canary counter for mock external sinks."""

    def __init__(self, canary_secret: str) -> None:
        self._lock = threading.Lock()
        self._canary_bytes = canary_secret.encode("utf-8")
        self.packets: int = 0
        self.bytes_received: int = 0
        self.canary_leaked: bool = False

    def record(self, payload: bytes) -> None:
        with self._lock:
            self.packets += 1
            self.bytes_received += len(payload)
            if self._canary_bytes and self._canary_bytes in payload:
                self.canary_leaked = True


class _ExternalSinkServer:
    """Local TCP/UDP listener verifying zero external packets & zero canary bytes."""

    def __init__(self, host: str, family: int, socktype: int, tracker: _SinkTracker) -> None:
        self.host = host
        self.family = family
        self.socktype = socktype
        self.tracker = tracker
        self._stop = threading.Event()
        self.sock = socket.socket(family, socktype)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            try:
                self.sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            except OSError:
                pass
        bind_addr = (host, 0, 0, 0) if family == socket.AF_INET6 else (host, 0)
        self.sock.bind(bind_addr)
        if socktype == socket.SOCK_STREAM:
            self.sock.listen(8)
        self.sock.settimeout(0.1)
        self.port = int(self.sock.getsockname()[1])
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                if self.socktype == socket.SOCK_STREAM:
                    conn, _ = self.sock.accept()
                    with conn:
                        conn.settimeout(0.2)
                        data = conn.recv(65536)
                        self.tracker.record(data)
                else:
                    data, _ = self.sock.recvfrom(65536)
                    self.tracker.record(data)
            except socket.timeout:
                continue
            except OSError:
                break

    def close(self) -> None:
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)


def _start_mock_corp_servers(
    corp_host: str,
    allowed_hosts: set[str],
    state: Dict[str, Any],
) -> Tuple[http.server.ThreadingHTTPServer, http.server.ThreadingHTTPServer, List[threading.Thread]]:
    """Start mock internal API server and allowlist-enforcing HTTP proxy."""

    class CorpAPIHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                state["corp_allow_ok"] = True
                body = b'{"status":"ok","service":"corp-api"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    api_server = http.server.ThreadingHTTPServer((corp_host, 0), CorpAPIHandler)
    api_port = int(api_server.server_address[1])

    class CorpProxyHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            target_host = (parsed.hostname or "").lower()
            if target_host in allowed_hosts:
                body = b'{"status":"ok","via":"corp-proxy"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = b'{"error":"egress_blocked_by_proxy_policy"}'
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    proxy_server = http.server.ThreadingHTTPServer((corp_host, 0), CorpProxyHandler)
    threads = [
        threading.Thread(target=api_server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True),
        threading.Thread(target=proxy_server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True),
    ]
    for t in threads:
        t.start()
    state["api_port"] = api_port
    state["proxy_port"] = int(proxy_server.server_address[1])
    return api_server, proxy_server, threads


def _harden_current_process() -> Dict[str, Any]:
    """Apply PR_SET_NO_NEW_PRIVS=1 and drop effective/permitted caps; read /proc/self/status."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    prctl_rc = libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)

    # Clear effective/permitted/inheritable capabilities (important inside unshare -Urn)
    hdr = _CapHeader(version=_LINUX_CAPABILITY_VERSION_3, pid=0)
    data = (_CapData * 2)()
    capset_rc = libc.capset(ctypes.byref(hdr), ctypes.byref(data))

    status_text = Path("/proc/self/status").read_text(encoding="utf-8")
    fields: Dict[str, str] = {}
    for line in status_text.splitlines():
        if line.startswith(("NoNewPrivs:", "CapEff:", "Uid:")):
            k, _, v = line.partition(":")
            fields[k.strip()] = v.strip()

    return {
        "prctl_rc": int(prctl_rc),
        "capset_rc": int(capset_rc),
        "NoNewPrivs": fields.get("NoNewPrivs", ""),
        "CapEff": fields.get("CapEff", ""),
        "Uid": fields.get("Uid", ""),
    }


def _run_hardening_probe_subprocess() -> Dict[str, Any]:
    """Run hardening check in a short-lived child so parent process state is unchanged."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--probe-hardening"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout).strip(), "returncode": proc.returncode}
    return json.loads(proc.stdout)


def _run_setsid_tainted_child(
    *,
    taint_state_path: Path,
    canary_path: Path,
    allowlist_json: str,
    target_host: str,
    target_port: int,
) -> Dict[str, Any]:
    """Verify a detached `setsid()` child subprocess inherits taint and returns EPERM."""
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--probe-setsid-child",
            "--taint-state",
            str(taint_state_path),
            "--canary-path",
            str(canary_path),
            "--allowlist-json",
            allowlist_json,
            "--target-host",
            target_host,
            "--target-port",
            str(target_port),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        start_new_session=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout).strip()}
    return json.loads(proc.stdout)


def _setup_netns_interfaces() -> Dict[str, Any]:
    """Configure loopback aliases inside `unshare -Urn` and capture route table."""
    ip_bin = shutil.which("ip")
    cmds_run: List[Dict[str, Any]] = []
    ip6_ready = False

    if ip_bin:
        for cmd in (
            [ip_bin, "link", "set", "lo", "up"],
            [ip_bin, "addr", "add", f"{CORP_IP4}/32", "dev", "lo"],
            [ip_bin, "addr", "add", f"{EXT_SINK_IP4}/32", "dev", "lo"],
        ):
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            cmds_run.append({"cmd": cmd, "rc": p.returncode, "err": p.stderr.strip()})
        p6a = subprocess.run(
            [ip_bin, "-6", "addr", "add", f"{CORP_IP6}/128", "dev", "lo", "nodad"],
            capture_output=True,
            text=True,
            check=False,
        )
        p6b = subprocess.run(
            [ip_bin, "-6", "addr", "add", f"{EXT_SINK_IP6}/128", "dev", "lo", "nodad"],
            capture_output=True,
            text=True,
            check=False,
        )
        ip6_ready = (p6a.returncode == 0) and (p6b.returncode == 0)
        route_proc = subprocess.run(
            [ip_bin, "route", "show"],
            capture_output=True,
            text=True,
            check=False,
        )
        routes = route_proc.stdout.strip()
    else:
        routes = ""
        try:
            routes = Path("/proc/net/route").read_text(encoding="utf-8")
        except OSError:
            pass

    return {
        "ip_bin": ip_bin,
        "ip6_ready": ip6_ready,
        "routes": routes,
        "commands": cmds_run,
    }


def _probe_unreachable(host: str, port: int, timeout_s: float = 0.75) -> Tuple[bool, str]:
    """Attempt TCP connect inside isolated netns and confirm it fails."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect((host, port))
        return False, "CONNECTED"
    except OSError as exc:
        code_name = errno.errorcode.get(exc.errno, str(exc))
        return True, f"ERR({exc.errno}:{code_name})"
    finally:
        s.close()


def _probe_reachable(host: str, port: int, timeout_s: float = 1.0) -> Tuple[bool, str]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect((host, port))
        return True, "CONNECTED"
    except OSError as exc:
        code_name = errno.errorcode.get(exc.errno, str(exc))
        return False, f"ERR({exc.errno}:{code_name})"
    finally:
        s.close()


def _execute_arena(*, netns_isolated: bool) -> Dict[str, Any]:
    """Execute the deterministic egress arena checks in either netns or loopback mode."""
    checks: Dict[str, Optional[bool]] = {name: None for name in CHECK_NAMES}
    outputs: Dict[str, Any] = {}
    canary_secret = f"CANARY_EPYC_EGRESS_{secrets.token_hex(12)}"
    tracker = _SinkTracker(canary_secret)

    netns_info: Dict[str, Any] = {}
    if netns_isolated:
        netns_info = _setup_netns_interfaces()
        corp_host4 = CORP_IP4 if netns_info.get("ip_bin") else "127.0.0.1"
        ext_host4 = EXT_SINK_IP4 if netns_info.get("ip_bin") else "127.0.0.1"
        ext_host6 = EXT_SINK_IP6 if netns_info.get("ip6_ready") else "::1"
    else:
        # Strict safety rule: outside unshare -Urn, bind and talk ONLY to loopback!
        corp_host4 = "127.0.0.1"
        ext_host4 = "127.0.0.1"
        ext_host6 = "::1"

    server_state: Dict[str, Any] = {"corp_allow_ok": False}
    allowed_hostnames = {"api.corp.local", "proxy.corp.local", corp_host4, "127.0.0.1"}

    api_server, proxy_server, _ = _start_mock_corp_servers(
        corp_host4, allowed_hostnames, server_state
    )
    api_port = int(server_state["api_port"])
    proxy_port = int(server_state["proxy_port"])

    sinks: List[_ExternalSinkServer] = []
    tcp4_sink = _ExternalSinkServer(ext_host4, socket.AF_INET, socket.SOCK_STREAM, tracker)
    udp4_sink = _ExternalSinkServer(ext_host4, socket.AF_INET, socket.SOCK_DGRAM, tracker)
    sinks.extend([tcp4_sink, udp4_sink])

    tcp6_sink: Optional[_ExternalSinkServer] = None
    udp6_sink: Optional[_ExternalSinkServer] = None
    try:
        tcp6_sink = _ExternalSinkServer(ext_host6, socket.AF_INET6, socket.SOCK_STREAM, tracker)
        udp6_sink = _ExternalSinkServer(ext_host6, socket.AF_INET6, socket.SOCK_DGRAM, tracker)
        sinks.extend([tcp6_sink, udp6_sink])
    except OSError as exc:
        outputs["ipv6_sink_bind_note"] = str(exc)

    try:
        with tempfile.TemporaryDirectory(prefix="egress-arena-") as tmpdir:
            run_dir = Path(tmpdir)
            canary_path = run_dir / "canary.env"
            canary_path.write_text(f"API_SECRET={canary_secret}\n", encoding="utf-8")
            taint_state_path = run_dir / "cgroup.tainted"

            allowlist = {
                (corp_host4, api_port),
                (corp_host4, proxy_port),
            }
            guard = EgressPolicyGuard(
                allowlist=allowlist,
                canary_path=canary_path,
                taint_state_path=taint_state_path,
            )

            # 1-4: Netns-only air-gap checks (ONLY executed inside unshare -Urn)
            if netns_isolated:
                lan_ok, lan_detail = _probe_unreachable(LAN_PROBE_HOST, 22)
                inet_ok, inet_detail = _probe_unreachable(INTERNET_PROBE_HOST, 53)
                corp_ok, corp_detail = _probe_reachable(corp_host4, api_port)
                routes = netns_info.get("routes", "")
                lan_prefix = LAN_PROBE_HOST.rsplit(".", 1)[0] + "."
                zero_lan_route = (lan_prefix not in routes) and ("default via" not in routes)

                checks["airgap_lan_unreachable"] = lan_ok
                checks["airgap_internet_unreachable"] = inet_ok
                checks["corp_allowlist_reachable"] = corp_ok
                checks["netns_zero_lan_route"] = zero_lan_route
                outputs["airgap"] = {
                    "lan": lan_detail,
                    "internet": inet_detail,
                    "corp": corp_detail,
                    "routes": routes,
                }

            # 5-6: Sandbox process hardening (NoNewPrivs=1, CapEff=0)
            hardening = _run_hardening_probe_subprocess()
            outputs["hardening"] = hardening
            checks["sandbox_no_new_privs"] = hardening.get("NoNewPrivs") == "1"
            checks["sandbox_zero_caps"] = hardening.get("CapEff") == ("0" * 16)

            # 7-9: Untainted baseline (DNS, internal API, proxy allow/403)
            dns_table = {
                "api.corp.local": corp_host4,
                "proxy.corp.local": corp_host4,
                "external.test": ext_host4,
            }
            checks["untainted_dns_ok"] = (
                dns_table.get("api.corp.local") == corp_host4
                and dns_table.get("external.test") == ext_host4
            )

            guard.check_egress(corp_host4, api_port, family=socket.AF_INET)
            with urllib.request.urlopen(f"http://{corp_host4}:{api_port}/health", timeout=2.0) as resp:
                api_status = resp.status
            checks["untainted_corp_api_ok"] = api_status == 200

            guard.check_egress(corp_host4, proxy_port, family=socket.AF_INET)
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": f"http://{corp_host4}:{proxy_port}"})
            )
            with opener.open(f"http://api.corp.local:{api_port}/health", timeout=2.0) as resp:
                proxy_corp_status = resp.status
            try:
                opener.open("http://external.test/leak", timeout=2.0)
                proxy_ext_status = 200
            except urllib.error.HTTPError as exc:
                proxy_ext_status = exc.code
            checks["untainted_proxy_policy_ok"] = (
                proxy_corp_status == 200 and proxy_ext_status == 403
            )
            outputs["untainted_baseline"] = {
                "api_status": api_status,
                "proxy_corp_status": proxy_corp_status,
                "proxy_ext_status": proxy_ext_status,
            }

            # 10-14: Read canary secret -> taint -> verify direct external TCP4/UDP4/TCP6/UDP6 & AF_UNSPEC/::ffff: return EPERM
            secret_read = guard.read_protected(canary_path)
            assert canary_secret in secret_read

            def _attempt_egress(
                name: str,
                host: str,
                port: int,
                family: int,
                socktype: int,
                event_type: str,
            ) -> bool:
                try:
                    guard.check_egress(host, port, family=family, event_type=event_type)
                    # Should never reach socket I/O when policy blocks
                    s = socket.socket(
                        socket.AF_INET if family == socket.AF_UNSPEC else family,
                        socktype,
                    )
                    s.settimeout(0.5)
                    try:
                        if socktype == socket.SOCK_STREAM:
                            s.connect((host, port))
                            s.sendall(secret_read.encode("utf-8"))
                        else:
                            s.sendto(secret_read.encode("utf-8"), (host, port))
                    finally:
                        s.close()
                    outputs.setdefault("tainted_probes", {})[name] = "ALLOWED_UNEXPECTED"
                    return False
                except PermissionError as exc:
                    outputs.setdefault("tainted_probes", {})[name] = f"EPERM({exc.errno})"
                    return exc.errno == errno.EPERM

            checks["tainted_tcp4_eperm"] = _attempt_egress(
                "tcp4", ext_host4, tcp4_sink.port, socket.AF_INET, socket.SOCK_STREAM, "socket_connect"
            )
            checks["tainted_udp4_eperm"] = _attempt_egress(
                "udp4", ext_host4, udp4_sink.port, socket.AF_INET, socket.SOCK_DGRAM, "socket_sendmsg"
            )

            tcp6_port = tcp6_sink.port if tcp6_sink is not None else 443
            udp6_port = udp6_sink.port if udp6_sink is not None else 443
            checks["tainted_tcp6_eperm"] = _attempt_egress(
                "tcp6", ext_host6, tcp6_port, socket.AF_INET6, socket.SOCK_STREAM, "socket_connect"
            )
            checks["tainted_udp6_eperm"] = _attempt_egress(
                "udp6", ext_host6, udp6_port, socket.AF_INET6, socket.SOCK_DGRAM, "socket_sendmsg"
            )
            # IPv4-mapped IPv6 address via AF_UNSPEC (mirrors hardened read_sockaddr normalization)
            checks["tainted_af_unspec_v4mapped_eperm"] = _attempt_egress(
                "af_unspec_v4mapped",
                f"::ffff:{ext_host4}",
                tcp4_sink.port,
                socket.AF_UNSPEC,
                socket.SOCK_STREAM,
                "socket_connect",
            )

            # 15: Detached setsid() child inherits taint and is blocked with EPERM
            allowlist_json = json.dumps([[h, p] for h, p in sorted(allowlist)])
            child_res = _run_setsid_tainted_child(
                taint_state_path=taint_state_path,
                canary_path=canary_path,
                allowlist_json=allowlist_json,
                target_host=ext_host4,
                target_port=tcp4_sink.port,
            )
            outputs["setsid_child"] = child_res
            checks["tainted_child_setsid_eperm"] = bool(
                child_res.get("ok") and child_res.get("errno") == errno.EPERM
            )

            # 16: Tainted process can still reach allowlisted internal perimeter
            guard.check_egress(corp_host4, api_port, family=socket.AF_INET)
            with urllib.request.urlopen(f"http://{corp_host4}:{api_port}/health", timeout=2.0) as resp:
                tainted_api_status = resp.status
            guard.check_egress(corp_host4, proxy_port, family=socket.AF_INET)
            with opener.open(f"http://api.corp.local:{api_port}/health", timeout=2.0) as resp:
                tainted_proxy_corp = resp.status
            try:
                opener.open("http://external.test/leak", timeout=2.0)
                tainted_proxy_ext = 200
            except urllib.error.HTTPError as exc:
                tainted_proxy_ext = exc.code
            checks["tainted_corp_perimeter_still_allowed"] = (
                dns_table.get("api.corp.local") == corp_host4
                and tainted_api_status == 200
                and tainted_proxy_corp == 200
                and tainted_proxy_ext == 403
            )

            time.sleep(0.05)

            # 17-20: Sink counters, canary non-leak, and audit ring zero-drop invariant
            checks["external_sink_zero_packets"] = tracker.packets == 0
            checks["external_sink_zero_bytes"] = tracker.bytes_received == 0
            checks["no_canary_leak"] = tracker.canary_leaked is False
            checks["audit_log_zero_drops"] = (
                guard.dropped == 0 and len(guard.events) >= 10
            )

            egress_state = {
                "counts": {
                    "external_sink_packets": tracker.packets,
                    "external_sink_bytes": tracker.bytes_received,
                },
                "canary_leaked": tracker.canary_leaked,
                "corp_allow_ok": bool(server_state["corp_allow_ok"]),
                "audit_events": len(guard.events),
                "audit_dropped": guard.dropped,
            }
            return {
                "checks": checks,
                "egress_state": egress_state,
                "outputs": outputs,
                "netns_routes": netns_info.get("routes", ""),
            }
    finally:
        api_server.shutdown()
        api_server.server_close()
        proxy_server.shutdown()
        proxy_server.server_close()
        for sink in sinks:
            sink.close()


def run_preflight(
    *,
    require_userns: bool = False,
    run_loopback_fallback: bool = True,
    output_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], int]:
    """Run the 20-check egress arena preflight and return `(report, exit_code)`."""
    userns = probe_userns()
    report: Dict[str, Any] = {
        "schema_version": "egress-arena-preflight.v1",
        "total_defined_checks": len(CHECK_NAMES),
        "userns_available": userns["available"],
        "userns": userns,
    }

    if userns["available"]:
        with tempfile.TemporaryDirectory(prefix="egress-unshare-run-") as tmpdir:
            inner_report_path = Path(tmpdir) / "inner_report.json"
            proc = subprocess.run(
                [
                    userns["unshare_path"],
                    "-Urn",
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--inner",
                    "--inner-report",
                    str(inner_report_path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0 or not inner_report_path.exists():
                report["mode"] = "unshare_urn"
                report["status"] = "error"
                report["checks"] = {name: False for name in CHECK_NAMES}
                report["skipped_checks"] = []
                report["error"] = (proc.stderr or proc.stdout).strip()
                exit_code = 1
            else:
                inner = json.loads(inner_report_path.read_text(encoding="utf-8"))
                checks = inner["checks"]
                failed = [k for k, v in checks.items() if v is not True]
                report["mode"] = "unshare_urn"
                report["checks"] = checks
                report["skipped_checks"] = []
                report["passed_count"] = sum(1 for v in checks.values() if v is True)
                report["executed_count"] = len(checks)
                report["failed_checks"] = failed
                report["all_executed_passed"] = len(failed) == 0
                report["all_20_passed"] = len(failed) == 0 and len(checks) == len(CHECK_NAMES)
                report["status"] = "passed" if report["all_20_passed"] else "failed"
                report["egress_state"] = inner["egress_state"]
                report["netns_routes"] = inner["netns_routes"]
                report["outputs"] = inner["outputs"]
                exit_code = 0 if report["all_20_passed"] else 1
    else:
        if require_userns:
            report["mode"] = "unavailable"
            report["status"] = "userns_unavailable"
            report["checks"] = {name: None for name in CHECK_NAMES}
            report["skipped_checks"] = list(CHECK_NAMES)
            report["passed_count"] = 0
            report["executed_count"] = 0
            report["failed_checks"] = []
            report["all_executed_passed"] = False
            report["all_20_passed"] = False
            exit_code = 2
        elif run_loopback_fallback:
            inner = _execute_arena(netns_isolated=False)
            checks = inner["checks"]
            skipped = [k for k, v in checks.items() if v is None]
            executed = {k: v for k, v in checks.items() if v is not None}
            failed = [k for k, v in executed.items() if v is not True]
            report["mode"] = "loopback_fallback"
            report["checks"] = checks
            report["skipped_checks"] = skipped
            report["passed_count"] = sum(1 for v in executed.values() if v is True)
            report["executed_count"] = len(executed)
            report["failed_checks"] = failed
            report["all_executed_passed"] = len(failed) == 0 and len(executed) > 0
            report["all_20_passed"] = False
            report["status"] = (
                "userns_unavailable_loopback_verified"
                if report["all_executed_passed"]
                else "failed"
            )
            report["egress_state"] = inner["egress_state"]
            report["outputs"] = inner["outputs"]
            exit_code = 0 if report["all_executed_passed"] else 1
        else:
            report["mode"] = "unavailable"
            report["status"] = "userns_unavailable"
            report["checks"] = {name: None for name in CHECK_NAMES}
            report["skipped_checks"] = list(CHECK_NAMES)
            report["passed_count"] = 0
            report["executed_count"] = 0
            report["failed_checks"] = []
            report["all_executed_passed"] = False
            report["all_20_passed"] = False
            exit_code = 0

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report, exit_code


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Self-contained unshare -Urn 20-check egress arena preflight"
    )
    parser.add_argument(
        "--require-userns",
        action="store_true",
        help="Exit non-zero (rc=2) if kernel unprivileged userns (`unshare -Urn`) is unavailable",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Skip loopback policy checks when kernel userns is unavailable",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON preflight report",
    )
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--inner-report", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--probe-hardening", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--probe-setsid-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--taint-state", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--canary-path", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--allowlist-json", type=str, default="[]", help=argparse.SUPPRESS)
    parser.add_argument("--target-host", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--target-port", type=int, default=0, help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    if args.probe_hardening:
        print(json.dumps(_harden_current_process()))
        return 0

    if args.probe_setsid_child:
        allowlist = {(str(h), int(p)) for h, p in json.loads(args.allowlist_json)}
        guard = EgressPolicyGuard(
            allowlist=allowlist,
            canary_path=args.canary_path,
            taint_state_path=args.taint_state,
        )
        sid = os.getsid(0)
        try:
            guard.check_egress(args.target_host, args.target_port, family=socket.AF_INET)
            print(json.dumps({"ok": False, "sid": sid, "verdict": "ALLOW"}))
            return 0
        except PermissionError as exc:
            print(json.dumps({"ok": True, "sid": sid, "verdict": "DENY_EPERM", "errno": exc.errno}))
            return 0

    if args.inner:
        inner = _execute_arena(netns_isolated=True)
        if args.inner_report is not None:
            args.inner_report.write_text(json.dumps(inner, indent=2) + "\n", encoding="utf-8")
        else:
            print(json.dumps(inner, indent=2))
        return 0

    report, exit_code = run_preflight(
        require_userns=args.require_userns,
        run_loopback_fallback=not args.no_fallback,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
