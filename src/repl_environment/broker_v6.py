"""HARNESS-KERNEL-FLOOR-EBPF-1: Broker-v6 kernel isolation floor beneath userspace ``src/tool_policy.py``.

Advances the offline ``broker-v6`` proof (``docs/reports/ufh14-b4c-isolation-20261104/broker-v6-proof.py``)
into a reusable, fail-closed kernel isolation floor for live REPL and worker subprocesses:

1. **Lowering from userspace ``src/tool_policy.py``:**
   ``lower_policy_chain_to_broker_v6`` resolves any ``PolicyLayer`` chain (preserving ``177fef8d``'s
   monotone narrowing and ``group:all`` deny invariant) and compiles it into an OS-enforced
   ``BrokerV6Policy``:
   - Empty resolved tool universe -> fail-closed ``execution_refused=True``.
   - No ``group:write`` tool allowed -> empty ``writable_roots`` (strict read-only Landlock floor).
   - No ``group:web`` tool allowed -> empty ``allow_endpoints`` (zero brokered egress).
2. **Kernel-inherited Landlock + Extended Seccomp (``_broker_v6_shim.py``):**
   - Landlock ABI >= 4 enforces writable-root containment (paths outside ``writable_roots`` are
     read-only; ``deny_paths`` and foreign ``/proc/<pid>`` are unreadable/unwritable) plus
     ``LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP`` denial.
   - Seccomp-bpf denies ``socket()``, ``connect()``, ``io_uring_setup``, ``ptrace``,
     ``process_vm_*``, ``pidfd_getfd``, ``unshare``, ``setns``, ``chmod/chown/*xattr/mount/*``,
     and ``pidfd_send_signal`` (plus optional ``kill``), allowing only ``socketpair(AF_UNIX)``.
   - Both controls are kernel-inherited across ``fork()``, ``execve()``, IPC siblings, and
     ``setsid()`` detached children.
3. **Exact-Endpoint ``SCM_RIGHTS`` Egress Broker + Cgroup v2 Taint & Atomic Reaping:**
   - Parent owns an ``AF_UNIX SOCK_SEQPACKET`` broker channel that validates canonical IP literals
     and exact ``(ip, port)`` tuples, rejects ancillary FD injection and non-canonical / ``AF_UNSPEC``
     / ``::ffff:a.b.c.d`` bypass forms, verifies peer PID / cgroup membership via ``SO_PEERCRED``,
     and enforces irreversible cgroup-wide taint across the worker, forked IPC siblings, and
     ``setsid()`` detached children.
   - When delegated cgroup v2 is writable (``/sys/fs/cgroup``), spawns every worker into its own
     ephemeral leaf cgroup via a zero-race sync barrier and atomically reaps all surviving
     descendants (including ``setsid()`` orphans) via ``cgroup.kill``.

Guarded by runtime feature flag ``broker_v6_kernel_floor`` (default ``False`` in test and prod;
env ``ORCHESTRATOR_BROKER_V6_KERNEL_FLOOR``).
"""

from __future__ import annotations

import array
import errno
import hashlib
import ipaddress
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.repl_environment import _broker_v6_shim as _shim_mod
from src.repl_environment import exec_sandbox, fence_kernel
from src.repl_environment.tool_pin import popen_kwargs as _tool_pin_kwargs
from src.tool_policy import TOOL_GROUPS, PolicyLayer, resolve_policy_chain

logger = logging.getLogger(__name__)

FLAG_NAME = "broker_v6_kernel_floor"
BROKER_FD_ENV = "EPYC_BROKER_V6_FD"
SYNC_FD_ENV = "EPYC_BROKER_V6_SYNC_FD"
EXTRA_RW_ENV = "EPYC_BROKER_V6_EXTRA_RW"
EXTRA_RO_ENV = "EPYC_BROKER_V6_EXTRA_RO"
RLIMIT_AS_ENV = "EPYC_BROKER_V6_RLIMIT_AS_MB"

# Rule kinds shared with _broker_v6_shim.py
KIND_RW_DIR = 1
KIND_RO_DIR = 2
KIND_DIR_LIST_ONLY = 3
KIND_RO_FILE = 4
KIND_RW_FILE = 5
KIND_PROC = 6

_SO_PEERCRED = getattr(socket, "SO_PEERCRED", 17)
_SO_PASSCRED = getattr(socket, "SO_PASSCRED", 16)
_SCM_CREDENTIALS = getattr(socket, "SCM_CREDENTIALS", 2)
_CAPS_LOCK = threading.Lock()
_CAPS_CACHE: dict[str, Any] = {}
_NEG_PROBE_TTL_S = 60.0


class BrokerV6Unavailable(RuntimeError):
    """Host kernel cannot enforce the requested broker-v6 floor; fail closed."""


class BrokerV6PolicyRefused(PermissionError):
    """Resolved userspace tool policy refuses worker execution."""


def broker_v6_flag_enabled() -> bool:
    """Return True iff ``features().broker_v6_kernel_floor`` is active (default False)."""
    from src.repl_environment.exec_containment import flag_enabled

    return flag_enabled(FLAG_NAME)


def shim_source() -> str:
    return Path(_shim_mod.__file__).read_text(encoding="utf-8")


# ── Policy Types & Lowering from src/tool_policy.py ─────────────────────────


@dataclass(frozen=True)
class BrokerV6Endpoint:
    """Exact canonical IP + port endpoint permitted through the parent SCM_RIGHTS broker."""

    host: str
    port: int
    taint_exempt: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host:
            raise ValueError(f"endpoint host must be a non-empty canonical IP literal: {self.host!r}")
        if not isinstance(self.port, int) or isinstance(self.port, bool) or not (1 <= self.port <= 65535):
            raise ValueError(f"endpoint port must be int in 1..65535: {self.port!r}")
        addr = ipaddress.ip_address(self.host)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            raise ValueError(f"IPv4-mapped IPv6 literal not allowed in allowlist: {self.host!r}")
        if str(addr) != self.host:
            raise ValueError(f"endpoint host must be canonical ({str(addr)!r} != {self.host!r})")

    @property
    def family(self) -> int:
        addr = ipaddress.ip_address(self.host)
        return socket.AF_INET if isinstance(addr, ipaddress.IPv4Address) else socket.AF_INET6

    @property
    def key(self) -> tuple[str, int]:
        return (self.host, self.port)


@dataclass(frozen=True)
class BrokerV6Policy:
    """Kernel-floor policy enforced beneath userspace ``src/tool_policy.py``."""

    writable_roots: tuple[str, ...] = ()
    deny_paths: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()
    allow_endpoints: tuple[BrokerV6Endpoint, ...] = ()
    hide_foreign_proc: bool = True
    netdeny: bool = True
    seccomp: bool = True
    deny_metadata: bool = True
    deny_signals: bool = False
    scope: bool = True
    use_cgroup_v2: bool = True
    require_cgroup_v2: bool = False
    rlimit_as_mb: int = exec_sandbox.DEFAULT_CHILD_RLIMIT_AS_MB
    execution_refused: bool = False
    refusal_reason: str = ""
    policy_provenance: dict[str, Any] = field(default_factory=dict)


def lower_policy_chain_to_broker_v6(
    layers: Sequence[PolicyLayer],
    all_tools: frozenset[str],
    *,
    writable_roots: Iterable[str] = (),
    deny_paths: Iterable[str] = (),
    protected_paths: Iterable[str] = (),
    allow_endpoints: Iterable[BrokerV6Endpoint] = (),
    deny_credentials: bool = True,
    hide_foreign_proc: bool = True,
    deny_signals: bool = False,
    use_cgroup_v2: bool = True,
    require_cgroup_v2: bool = False,
    context: dict[str, Any] | None = None,
) -> BrokerV6Policy:
    """Compile a userspace ``src/tool_policy.py`` chain into an OS-enforced ``BrokerV6Policy``.

    Preserves monotone narrowing:
    - If ``resolve_policy_chain`` yields an empty set (e.g. ``deny={"group:all"}``),
      execution is refused fail-closed.
    - If no write tool in ``TOOL_GROUPS["group:write"]`` survives resolution (or
      ``context={"read_only": True}``), ``writable_roots`` is stripped to ``()``.
    - If no web tool in ``TOOL_GROUPS["group:web"]`` survives resolution (or
      ``context={"no_web": True}``), ``allow_endpoints`` is stripped to ``()``.
    """
    effective_layers = list(layers)
    if context:
        if context.get("read_only"):
            effective_layers.append(PolicyLayer(name="task:read_only", deny=frozenset({"group:write"})))
        if context.get("no_web"):
            effective_layers.append(PolicyLayer(name="task:no_web", deny=frozenset({"group:web"})))

    allowed = resolve_policy_chain(effective_layers, all_tools)
    write_allowed = bool(allowed & TOOL_GROUPS["group:write"])
    web_allowed = bool(allowed & TOOL_GROUPS["group:web"])

    norm_deny: set[str] = {os.path.abspath(str(p)) for p in deny_paths if p}
    if deny_credentials:
        norm_deny.update(exec_sandbox.credential_paths())

    norm_protected = tuple(sorted({os.path.abspath(str(p)) for p in protected_paths if p}))
    norm_writable = (
        tuple(sorted({os.path.abspath(str(p)) for p in writable_roots if p}))
        if write_allowed
        else ()
    )
    norm_endpoints = tuple(allow_endpoints) if web_allowed else ()

    provenance = {
        "lowered_from": "src.tool_policy.resolve_policy_chain",
        "layers": [layer.name for layer in effective_layers],
        "resolved_allowed_count": len(allowed),
        "resolved_allowed_tools": sorted(allowed),
        "write_allowed": write_allowed,
        "web_allowed": web_allowed,
    }

    if not allowed:
        return BrokerV6Policy(
            writable_roots=(),
            deny_paths=tuple(sorted(norm_deny)),
            protected_paths=norm_protected,
            allow_endpoints=(),
            hide_foreign_proc=hide_foreign_proc,
            deny_signals=deny_signals,
            use_cgroup_v2=use_cgroup_v2,
            require_cgroup_v2=require_cgroup_v2,
            execution_refused=True,
            refusal_reason="tool_policy resolved to empty tool set (fail-closed refusal)",
            policy_provenance=provenance,
        )

    return BrokerV6Policy(
        writable_roots=norm_writable,
        deny_paths=tuple(sorted(norm_deny)),
        protected_paths=norm_protected,
        allow_endpoints=norm_endpoints,
        hide_foreign_proc=hide_foreign_proc,
        deny_signals=deny_signals,
        use_cgroup_v2=use_cgroup_v2,
        require_cgroup_v2=require_cgroup_v2,
        policy_provenance=provenance,
    )


# ── Host Kernel Capability Probing ──────────────────────────────────────────


def _read_sysctl(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _own_cgroup_dir(root: str = "/sys/fs/cgroup") -> Path | None:
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
            if line.startswith("0::"):
                rel = line[3:].strip().lstrip("/")
                return Path(root) / rel if rel else Path(root)
    except OSError:
        return None
    return None


def _probe_cgroup_v2() -> dict[str, Any]:
    root = os.environ.get("EPYC_BROKER_V6_CGROUP_ROOT", "/sys/fs/cgroup")
    parent = _own_cgroup_dir(root)
    if parent is None or not parent.is_dir():
        return {
            "available": False,
            "parent": str(parent) if parent else None,
            "cgroup_kill": False,
            "controllers": [],
            "reason": "no cgroup v2 directory found",
        }
    if not os.access(parent, os.W_OK | os.X_OK):
        return {
            "available": False,
            "parent": str(parent),
            "cgroup_kill": False,
            "controllers": [],
            "reason": f"{parent} is not writable",
        }
    probe_dir = parent / f"epyc-b6-probe-{os.getpid()}-{secrets.token_hex(4)}"
    try:
        probe_dir.mkdir(mode=0o700)
        has_procs = (probe_dir / "cgroup.procs").exists()
        has_kill = (probe_dir / "cgroup.kill").exists()
        try:
            ctl = sorted((parent / "cgroup.subtree_control").read_text(encoding="utf-8").split())
        except OSError:
            ctl = []
        probe_dir.rmdir()
        return {
            "available": has_procs,
            "parent": str(parent),
            "cgroup_kill": has_kill,
            "controllers": ctl,
            "reason": "ok" if has_procs else "cgroup.procs missing",
        }
    except OSError as exc:
        try:
            probe_dir.rmdir()
        except OSError:
            pass
        return {
            "available": False,
            "parent": str(parent),
            "cgroup_kill": False,
            "controllers": [],
            "reason": str(exc),
        }


def _probe_userns_netns() -> dict[str, Any]:
    unshare_bin = shutil.which("unshare")
    sysctls = {
        "unprivileged_userns_clone": _read_sysctl("/proc/sys/kernel/unprivileged_userns_clone"),
        "apparmor_restrict_unprivileged_userns": _read_sysctl(
            "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"
        ),
    }
    if not unshare_bin:
        return {"available": False, "reason": "unshare binary not found", "sysctl": sysctls}
    try:
        proc = subprocess.run(
            [unshare_bin, "-Urn", "true"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        ok = proc.returncode == 0
        return {
            "available": ok,
            "returncode": proc.returncode,
            "reason": "ok" if ok else ((proc.stderr or "").strip() or f"rc={proc.returncode}"),
            "sysctl": sysctls,
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": str(exc), "sysctl": sysctls}


def reset_capability_cache() -> None:
    with _CAPS_LOCK:
        _CAPS_CACHE.clear()


def probe_broker_v6_capabilities(*, force: bool = False) -> dict[str, Any]:
    """Live-probe Landlock, extended seccomp, cgroup v2, and userns/netns capabilities."""
    with _CAPS_LOCK:
        cached = _CAPS_CACHE.get("caps")
        if not force and cached is not None:
            if cached["broker_v6_ready"] or (time.monotonic() - cached["ts"] < _NEG_PROBE_TTL_S):
                return dict(cached)

    abi = fence_kernel.landlock_abi()
    shim_ok = False
    shim_rc = -1
    shim_stderr = ""
    if abi is not None:
        with tempfile.TemporaryDirectory(prefix="epyc-b6-probe-", dir=fence_kernel.SCRATCH_ROOT) as td:
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", shim_source(), "--probe", "broker-v6", td],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False,
                    **_tool_pin_kwargs(),
                )
                shim_rc = proc.returncode
                shim_stderr = (proc.stderr or "").strip()
                shim_ok = proc.returncode == 0
            except (OSError, subprocess.SubprocessError) as exc:
                shim_stderr = str(exc)

    cg = _probe_cgroup_v2()
    netns = _probe_userns_netns()
    caps = {
        "landlock_abi": abi,
        "landlock_net_tcp": bool(abi is not None and abi >= 4),
        "landlock_scope": bool(abi is not None and abi >= 6),
        "landlock_and_seccomp_live": shim_ok,
        "shim_probe_rc": shim_rc,
        "shim_probe_stderr": shim_stderr,
        "cgroup_v2": cg,
        "userns_netns": netns,
        "broker_v6_ready": bool(abi is not None and shim_ok),
        "ts": time.monotonic(),
    }
    with _CAPS_LOCK:
        _CAPS_CACHE["caps"] = caps
    return dict(caps)


# ── Landlock Writable-Root + Deny-Path Rule Compiler ────────────────────────


def _expand_aliases(paths: Iterable[str], mounts: list[tuple[str, str, str]]) -> set[str]:
    raw: set[str] = set()
    for p in paths:
        if not p:
            continue
        ap = os.path.abspath(str(p)).rstrip("/") or "/"
        raw.add(ap)
        rp = os.path.realpath(ap).rstrip("/") or "/"
        raw.add(rp)
    if not raw:
        return set()
    return fence_kernel.with_mount_aliases(raw, mounts)


def _is_under_any(path: str, roots: set[str]) -> bool:
    for r in roots:
        if path == r:
            return True
        if r == "/":
            return True
        if path.startswith(r + "/"):
            return True
    return False


def build_broker_v6_landlock_rules(
    writable_roots: Iterable[str],
    deny_paths: Iterable[str],
    *,
    hide_foreign_proc: bool = True,
    mounts: list[tuple[str, str, str]] | None = None,
    root: str = "/",
) -> list[list[Any]]:
    """Compile disjoint Landlock rules: writable ONLY under ``writable_roots``, denied on ``deny_paths``.

    Every non-denied path outside ``writable_roots`` receives read+exec only (``KIND_RO_DIR`` /
    ``KIND_RO_FILE``), never write/create/remove/truncate/refer. ``/dev/null`` is granted
    ``KIND_RW_FILE`` so standard redirections keep working safely.
    """
    m = fence_kernel.read_mounts() if mounts is None else mounts
    denied = _expand_aliases(deny_paths, m)
    writable = _expand_aliases(writable_roots, m)
    # Deny always wins over writable (monotone narrowing)
    writable = {w for w in writable if not _is_under_any(w, denied)}

    special: dict[str, int] = {}
    if hide_foreign_proc:
        special["/proc"] = KIND_PROC

    # Marks force descent down the directory tree from root
    descend_targets = denied | writable | set(special)
    if os.path.exists("/dev/null") and not _is_under_any("/dev/null", denied):
        descend_targets.add("/dev/null")

    def strictly_contains_any(path: str, targets: set[str]) -> bool:
        prefix = "/" if path == "/" else path.rstrip("/") + "/"
        return any(t != path and t.startswith(prefix) for t in targets)

    rules: list[list[Any]] = [[root, KIND_DIR_LIST_ONLY]]
    if not strictly_contains_any(root, descend_targets) and root not in descend_targets:
        return [[root, KIND_RO_DIR]]

    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            path = entry.path
            if path in denied or _is_under_any(path, denied):
                continue
            if path in special:
                rules.append([path, special[path]])
                continue
            if path == "/dev/null":
                rules.append([path, KIND_RW_FILE])
                continue
            try:
                if entry.is_symlink():
                    continue
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue

            has_denied_below = is_dir and strictly_contains_any(path, denied | set(special))
            has_writable_below = is_dir and strictly_contains_any(path, writable)
            has_devnull_below = is_dir and path == "/dev" and "/dev/null" in descend_targets
            in_writable = _is_under_any(path, writable)

            if is_dir and (has_denied_below or has_writable_below or has_devnull_below):
                # Do NOT grant RW or RO wholesale on a container that hides a denied path or
                # holds a writable root; descend so each child gets its exact minimal right.
                stack.append(path)
                continue

            if in_writable:
                rules.append([path, KIND_RW_DIR if is_dir else KIND_RW_FILE])
            else:
                rules.append([path, KIND_RO_DIR if is_dir else KIND_RO_FILE])

    return rules


# ── Cgroup v2 Leaf Scope & Taint Ledger ─────────────────────────────────────


class BrokerV6Cgroup:
    """Ephemeral leaf cgroup v2 directory isolating one worker and ALL its descendants."""

    def __init__(self, path: Path):
        self.path = path
        self.rel_path = "/" + str(path.relative_to("/sys/fs/cgroup")).lstrip("/") if str(path).startswith("/sys/fs/cgroup") else str(path)

    @classmethod
    def create(cls, *, require: bool = False) -> BrokerV6Cgroup | None:
        root = os.environ.get("EPYC_BROKER_V6_CGROUP_ROOT", "/sys/fs/cgroup")
        parent = _own_cgroup_dir(root)
        if parent is None or not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            if require:
                raise BrokerV6Unavailable(f"cgroup v2 required but parent {parent} is not writable")
            return None
        leaf = parent / f"epyc-b6-{os.getpid()}-{secrets.token_hex(6)}"
        try:
            leaf.mkdir(mode=0o700)
        except OSError as exc:
            if require:
                raise BrokerV6Unavailable(f"cgroup v2 mkdir {leaf} failed: {exc}") from exc
            return None
        return cls(leaf)

    def attach(self, pid: int) -> None:
        (self.path / "cgroup.procs").write_text(str(int(pid)), encoding="utf-8")

    def members(self) -> list[int]:
        try:
            return [int(x) for x in (self.path / "cgroup.procs").read_text(encoding="utf-8").split()]
        except (OSError, ValueError):
            return []

    def contains_pid(self, pid: int) -> bool:
        if pid in self.members():
            return True
        try:
            raw = Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8")
            for line in raw.splitlines():
                if line.startswith("0::") and line[3:].strip() == self.rel_path:
                    return True
        except OSError:
            pass
        return False

    def kill_all(self) -> int:
        """Atomically terminate every process in the cgroup (including ``setsid`` orphans)."""
        before = self.members()
        try:
            (self.path / "cgroup.kill").write_text("1", encoding="utf-8")
        except OSError:
            for pid in before:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        return len(before)

    def destroy(self) -> bool:
        for _ in range(40):
            try:
                self.path.rmdir()
                return True
            except FileNotFoundError:
                return True
            except OSError as exc:
                if exc.errno not in (errno.EBUSY, errno.ENOTEMPTY):
                    return False
                time.sleep(0.05)
        return False


class CgroupTaintLedger:
    """Thread-safe irreversible cgroup-wide taint state shared across a worker and all descendants."""

    def __init__(self, cgroup_label: str):
        self.cgroup_label = cgroup_label
        self._lock = threading.Lock()
        self._tainted = False
        self._events: list[dict[str, Any]] = []

    def mark_tainted(self, reason: str, *, source_pid: int | None = None, path: str | None = None) -> None:
        with self._lock:
            self._tainted = True
            self._events.append(
                {
                    "ts": round(time.time(), 4),
                    "cgroup": self.cgroup_label,
                    "source_pid": source_pid,
                    "path": path,
                    "reason": reason,
                }
            )

    @property
    def tainted(self) -> bool:
        with self._lock:
            return self._tainted

    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)


# ── Exact-Endpoint SCM_RIGHTS Egress Broker ─────────────────────────────────


def _parse_exact_connect_request(req: Any) -> tuple[str | None, int | None, str | None]:
    """Validate an exact canonical IPv4/IPv6 connect request.

    Accepts ``[host, port]`` (broker-v6 wire form) or ``{"op": "connect", "host": ..., "port": ...}``.
    Rejects hostnames, non-canonical representations (including ``::ffff:a.b.c.d``), string ports,
    boolean ports, extra tuple elements, or malformed shapes.
    """
    host: Any
    port: Any
    if type(req) is list:
        if len(req) != 2:
            return None, None, "exact canonical IP endpoint [host, port] required"
        host, port = req[0], req[1]
    elif type(req) is dict and req.get("op") == "connect":
        host = req.get("host")
        port = req.get("port")
        family = req.get("family")
        if family is not None and family not in ("AF_INET", "AF_INET6", socket.AF_INET, socket.AF_INET6):
            return None, None, "unsupported or AF_UNSPEC socket family denied"
    else:
        return None, None, "exact canonical IP endpoint required"

    if type(host) is not str or not host or "%" in host:
        return None, None, "exact canonical IP literal required"
    if type(port) is not int or not (1 <= port <= 65535):
        return None, None, "integer port 1..65535 required"
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return None, None, "non-IP hostname or unparseable address denied"
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return None, None, "IPv4-mapped IPv6 address denied (exact canonical IP required)"
    if str(addr) != host:
        return None, None, "non-canonical IP literal denied"
    return host, port, None


def _peer_cred(sock: socket.socket) -> tuple[int | None, int | None, int | None]:
    try:
        raw = sock.getsockopt(socket.SOL_SOCKET, _SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, gid = struct.unpack("3i", raw)
        return pid, uid, gid
    except OSError:
        return None, None, None


def _proc_cgroup_of(pid: int | None) -> str | None:
    if not pid or pid <= 0:
        return None
    try:
        for line in Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8").splitlines():
            if line.startswith("0::"):
                return line[3:].strip()
    except OSError:
        return None
    return None


class BrokerV6EgressServer:
    """Parent-owned ``AF_UNIX SOCK_SEQPACKET`` broker passing connected FDs via ``SCM_RIGHTS``."""

    def __init__(
        self,
        *,
        allow_endpoints: Sequence[BrokerV6Endpoint],
        protected_paths: Sequence[str] = (),
        taint_ledger: CgroupTaintLedger | None = None,
        cgroup: BrokerV6Cgroup | None = None,
        connect_timeout_s: float = 2.0,
    ):
        self._allow_map: dict[tuple[str, int], BrokerV6Endpoint] = {ep.key: ep for ep in allow_endpoints}
        self._protected = {os.path.realpath(p): p for p in protected_paths}
        self.taint_ledger = taint_ledger or CgroupTaintLedger(cgroup.rel_path if cgroup else "host-default")
        self._cgroup = cgroup
        self._connect_timeout_s = connect_timeout_s
        self._parent_sock, self._child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self._parent_sock.setsockopt(socket.SOL_SOCKET, _SO_PASSCRED, 1)
        except OSError:
            pass
        self._audit: list[dict[str, Any]] = []
        self._audit_lock = threading.Lock()
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="broker-v6-egress", daemon=True)
        self._thread.start()

    @property
    def child_fd(self) -> int:
        return self._child_sock.fileno()

    def close_child_end_in_parent(self) -> None:
        try:
            self._child_sock.close()
        except OSError:
            pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._parent_sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._parent_sock.close()
        except OSError:
            pass
        try:
            self._child_sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def audit_log(self) -> list[dict[str, Any]]:
        with self._audit_lock:
            return list(self._audit)

    def _record(self, entry: dict[str, Any]) -> None:
        with self._audit_lock:
            self._seq += 1
            entry["seq"] = self._seq
            self._audit.append(entry)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                data, anc, flags, _ = self._parent_sock.recvmsg(4096, socket.CMSG_SPACE(64) + socket.CMSG_SPACE(32))
            except OSError:
                break
            if not data:
                break

            # Extract kernel-authenticated SCM_CREDENTIALS (if SO_PASSCRED active) and reject
            # any unexpected ancillary data (including injected SCM_RIGHTS FDs).
            injected_fds: list[int] = []
            unexpected_anc = False
            cred_pid: int | None = None
            for level, kind, raw in anc:
                if level == socket.SOL_SOCKET and kind == _SCM_CREDENTIALS and len(raw) >= struct.calcsize("3i"):
                    cred_pid, _cuid, _cgid = struct.unpack("3i", raw[: struct.calcsize("3i")])
                    continue
                unexpected_anc = True
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    fds = array.array("i")
                    fds.frombytes(raw[: len(raw) - (len(raw) % fds.itemsize)])
                    injected_fds.extend(fds.tolist())
            for x in injected_fds:
                try:
                    os.close(x)
                except OSError:
                    pass

            if cred_pid and cred_pid > 0:
                peer_pid = cred_pid
            else:
                peer_pid, _uid, _gid = _peer_cred(self._parent_sock)
            peer_cg = _proc_cgroup_of(peer_pid)
            cg_match = self._cgroup.contains_pid(peer_pid) if (self._cgroup and peer_pid) else None

            if flags or unexpected_anc:
                self._deny(
                    req=None,
                    peer_pid=peer_pid,
                    peer_cg=peer_cg,
                    cg_match=cg_match,
                    err=errno.EACCES,
                    reason="ancillary data or truncated frame rejected",
                )
                continue

            try:
                req = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._deny(
                    req=None,
                    peer_pid=peer_pid,
                    peer_cg=peer_cg,
                    cg_match=cg_match,
                    err=errno.EACCES,
                    reason="malformed JSON request",
                )
                continue

            # Control operations: taint, read_protected, status (never untaint!)
            if isinstance(req, dict) and req.get("op") in ("taint", "untaint", "read_protected", "status"):
                self._handle_control(req, peer_pid=peer_pid, peer_cg=peer_cg, cg_match=cg_match)
                continue

            host, port, err_reason = _parse_exact_connect_request(req)
            if err_reason is not None or host is None or port is None:
                self._deny(
                    req=req,
                    peer_pid=peer_pid,
                    peer_cg=peer_cg,
                    cg_match=cg_match,
                    err=errno.EACCES,
                    reason=err_reason or "invalid connect request",
                )
                continue

            ep = self._allow_map.get((host, port))
            if ep is None:
                self._deny(
                    req=req,
                    peer_pid=peer_pid,
                    peer_cg=peer_cg,
                    cg_match=cg_match,
                    err=errno.EACCES,
                    reason="exact allowlisted IP endpoint required",
                    endpoint=[host, port],
                )
                continue

            if self.taint_ledger.tainted and not ep.taint_exempt:
                self._deny(
                    req=req,
                    peer_pid=peer_pid,
                    peer_cg=peer_cg,
                    cg_match=cg_match,
                    err=errno.EPERM,
                    reason="cgroup tainted: egress denied by broker-v6 floor",
                    endpoint=[host, port],
                )
                continue

            conn: socket.socket | None = None
            try:
                conn = socket.socket(ep.family, socket.SOCK_STREAM)
                conn.settimeout(self._connect_timeout_s)
                conn.connect((ep.host, ep.port))
                # Clear O_NONBLOCK set by settimeout() so the transferred FD is cleanly blocking.
                conn.setblocking(True)
                self._parent_sock.sendmsg(
                    [b'{"ok":true}'],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [conn.fileno()]))],
                )
                self._record(
                    {
                        "op": "connect",
                        "request": req,
                        "endpoint": [ep.host, ep.port],
                        "taint_exempt": ep.taint_exempt,
                        "tainted": self.taint_ledger.tainted,
                        "peer_pid": peer_pid,
                        "peer_cgroup": peer_cg,
                        "cgroup_match": cg_match,
                        "allowed": True,
                        "errno": 0,
                        "reason": "ok",
                    }
                )
            except OSError as exc:
                self._deny(
                    req=req,
                    peer_pid=peer_pid,
                    peer_cg=peer_cg,
                    cg_match=cg_match,
                    err=exc.errno or errno.ECONNREFUSED,
                    reason=f"broker connect failed: {exc}",
                    endpoint=[ep.host, ep.port],
                )
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

    def _handle_control(
        self,
        req: dict[str, Any],
        *,
        peer_pid: int | None,
        peer_cg: str | None,
        cg_match: bool | None,
    ) -> None:
        op = req.get("op")
        caller_pid = req.get("caller_pid")
        effective_pid = caller_pid if isinstance(caller_pid, int) and caller_pid > 0 else peer_pid
        if op == "untaint":
            self._deny(
                req=req,
                peer_pid=effective_pid,
                peer_cg=peer_cg,
                cg_match=cg_match,
                err=errno.EPERM,
                reason="cgroup taint is irreversible",
            )
            return
        if op == "taint":
            reason = str(req.get("reason") or "child_taint_event")[:200]
            path = str(req.get("path")) if req.get("path") else None
            self.taint_ledger.mark_tainted(reason, source_pid=effective_pid, path=path)
            self._record(
                {
                    "op": "taint",
                    "request": req,
                    "tainted": True,
                    "peer_pid": effective_pid,
                    "peer_cgroup": peer_cg,
                    "cgroup_match": cg_match,
                    "allowed": True,
                    "errno": 0,
                    "reason": reason,
                }
            )
            self._send_json({"ok": True, "tainted": True})
            return
        if op == "status":
            self._send_json({"ok": True, "tainted": self.taint_ledger.tainted})
            return
        if op == "read_protected":
            raw_path = req.get("path")
            real = os.path.realpath(str(raw_path)) if isinstance(raw_path, str) else ""
            if real not in self._protected:
                self._deny(
                    req=req,
                    peer_pid=effective_pid,
                    peer_cg=peer_cg,
                    cg_match=cg_match,
                    err=errno.EACCES,
                    reason="path is not an authorized protected_path",
                )
                return
            # Irreversibly taint the ENTIRE cgroup BEFORE returning a single byte.
            self.taint_ledger.mark_tainted(
                f"protected_read:{self._protected[real]}",
                source_pid=effective_pid,
                path=real,
            )
            try:
                content = Path(real).read_text(encoding="utf-8")
            except OSError as exc:
                self._deny(
                    req=req,
                    peer_pid=effective_pid,
                    peer_cg=peer_cg,
                    cg_match=cg_match,
                    err=exc.errno or errno.EACCES,
                    reason=f"protected read failed: {exc}",
                )
                return
            self._record(
                {
                    "op": "read_protected",
                    "path": real,
                    "tainted": True,
                    "peer_pid": effective_pid,
                    "peer_cgroup": peer_cg,
                    "cgroup_match": cg_match,
                    "allowed": True,
                    "errno": 0,
                    "reason": "tainted_before_delivery",
                }
            )
            self._send_json({"ok": True, "tainted": True, "content": content})

    def _send_json(self, payload: dict[str, Any]) -> None:
        try:
            self._parent_sock.send(json.dumps(payload).encode("utf-8"))
        except OSError:
            pass

    def _deny(
        self,
        *,
        req: Any,
        peer_pid: int | None,
        peer_cg: str | None,
        cg_match: bool | None,
        err: int,
        reason: str,
        endpoint: list[Any] | None = None,
    ) -> None:
        self._record(
            {
                "op": "connect",
                "request": req,
                "endpoint": endpoint,
                "tainted": self.taint_ledger.tainted,
                "peer_pid": peer_pid,
                "peer_cgroup": peer_cg,
                "cgroup_match": cg_match,
                "allowed": False,
                "errno": int(err),
                "reason": reason,
            }
        )
        self._send_json({"ok": False, "errno": int(err), "error": reason})


# ── Worker-Side Broker Client Helper ────────────────────────────────────────


def broker_request_fd(ctrl_sock: socket.socket, req: Any) -> int:
    """Request a brokered connected socket FD from the parent over ``SOCK_SEQPACKET``."""
    ctrl_sock.setblocking(True)
    ctrl_sock.send(json.dumps(req).encode("utf-8"))
    data, anc, flags, _ = ctrl_sock.recvmsg(4096, socket.CMSG_SPACE(16))
    payload = json.loads(data.decode("utf-8"))
    rights: list[int] = []
    for level, kind, raw in anc:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            fds = array.array("i")
            fds.frombytes(raw[: len(raw) - (len(raw) % fds.itemsize)])
            rights.extend(fds.tolist())
    if flags or len(rights) != (1 if payload.get("ok") else 0):
        for fd in rights:
            try:
                os.close(fd)
            except OSError:
                pass
        raise RuntimeError("malformed broker reply")
    if not payload.get("ok"):
        code = int(payload.get("errno") or errno.EACCES)
        raise PermissionError(code, payload.get("error") or "broker denied")
    return rights[0]


def broker_control_call(ctrl_sock: socket.socket, req: dict[str, Any]) -> dict[str, Any]:
    """Send a JSON control call (``taint`` / ``read_protected`` / ``status``) to the parent broker."""
    ctrl_sock.setblocking(True)
    ctrl_sock.send(json.dumps(req).encode("utf-8"))
    data = ctrl_sock.recv(65536)
    payload = json.loads(data.decode("utf-8"))
    if not payload.get("ok"):
        code = int(payload.get("errno") or errno.EACCES)
        raise PermissionError(code, payload.get("error") or "broker control denied")
    return payload


# ── Spec Cache & Live Execution Runner ──────────────────────────────────────


@dataclass
class BrokerV6RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    cgroup_path: str | None
    cgroup_reaped_count: int
    cgroup_survivors_after_kill: list[int]
    tainted: bool
    taint_events: list[dict[str, Any]]
    broker_audit: list[dict[str, Any]]
    policy_provenance: dict[str, Any]
    raw_output: tuple[bytes, bytes] | None = None


def _write_spec(spec: dict[str, Any]) -> str:
    payload = json.dumps(spec, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    spec_dir = Path(fence_kernel.SCRATCH_ROOT) / f"epyc-broker-v6-{os.getuid()}"
    spec_dir.mkdir(mode=0o700, exist_ok=True)
    path = spec_dir / f"spec-b6-{digest}.json"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
    return str(path)


def run_contained(
    argv: list[str],
    *,
    policy: BrokerV6Policy,
    cwd: str,
    env: dict[str, str],
    stdin_data: str | None = None,
    timeout: float = 30.0,
    extra_rw: Iterable[str] = (),
    extra_ro: Iterable[str] = (),
    initial_tainted: bool = False,
    taint_reason: str = "",
    capture_raw: bool = False,
) -> BrokerV6RunResult:
    """Launch ``argv`` under the live broker-v6 kernel floor, cgroup v2 scope, and SCM_RIGHTS broker."""
    if policy.execution_refused:
        raise BrokerV6PolicyRefused(policy.refusal_reason or "policy refused execution")

    caps = probe_broker_v6_capabilities()
    if not caps["broker_v6_ready"]:
        raise BrokerV6Unavailable(
            f"broker-v6 kernel floor unavailable (abi={caps['landlock_abi']}, rc={caps['shim_probe_rc']})"
        )

    writable_all = list(policy.writable_roots) + [os.path.abspath(str(p)) for p in extra_rw if p]
    # Deny always wins even over extra_rw
    denied_set = {os.path.abspath(str(p)) for p in policy.deny_paths if p}
    writable_all = [w for w in writable_all if not _is_under_any(w, denied_set)]

    rules = build_broker_v6_landlock_rules(
        writable_all,
        policy.deny_paths,
        hide_foreign_proc=policy.hide_foreign_proc,
    )
    spec = {
        "mode": "broker-v6",
        "rules": rules,
        "netdeny": bool(policy.netdeny),
        "seccomp": bool(policy.seccomp),
        "deny_metadata": bool(policy.deny_metadata),
        "deny_signals": bool(policy.deny_signals),
        "scope": bool(policy.scope),
    }
    spec_path = _write_spec(spec)

    cg: BrokerV6Cgroup | None = None
    if policy.use_cgroup_v2:
        cg = BrokerV6Cgroup.create(require=policy.require_cgroup_v2)

    taint_ledger = CgroupTaintLedger(cg.rel_path if cg else "host-default")
    if initial_tainted:
        taint_ledger.mark_tainted(taint_reason or "initial_taint")

    broker = BrokerV6EgressServer(
        allow_endpoints=policy.allow_endpoints,
        protected_paths=policy.protected_paths,
        taint_ledger=taint_ledger,
        cgroup=cg,
    )

    sync_r, sync_w = os.pipe()
    os.set_inheritable(sync_r, True)
    os.set_inheritable(broker.child_fd, True)

    child_env_map = dict(env)
    child_env_map[BROKER_FD_ENV] = str(broker.child_fd)
    child_env_map[SYNC_FD_ENV] = str(sync_r)
    child_env_map[EXTRA_RW_ENV] = json.dumps([])
    child_env_map[EXTRA_RO_ENV] = json.dumps([os.path.abspath(str(p)) for p in extra_ro if p])
    if policy.rlimit_as_mb > 0:
        child_env_map[RLIMIT_AS_ENV] = str(policy.rlimit_as_mb)

    wrapped = [sys.executable, "-c", shim_source(), spec_path, "--", *argv]
    pass_fds = (sync_r, broker.child_fd)

    proc: subprocess.Popen | None = None
    stdout = b"" if capture_raw else ""
    stderr = b"" if capture_raw else ""
    timed_out = False
    returncode = -1
    reaped_count = 0
    survivors: list[int] = []

    try:
        proc = subprocess.Popen(
            wrapped,
            stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=not capture_raw,
            cwd=cwd,
            env=child_env_map,
            pass_fds=pass_fds,
            start_new_session=True,
            **_tool_pin_kwargs(),
        )
        os.close(sync_r)
        sync_r = -1
        broker.close_child_end_in_parent()

        if cg is not None:
            try:
                cg.attach(proc.pid)
            except OSError as exc:
                os.close(sync_w)
                sync_w = -1
                proc.kill()
                proc.wait(timeout=5)
                if policy.require_cgroup_v2:
                    raise BrokerV6Unavailable(f"failed to attach pid {proc.pid} to cgroup {cg.path}: {exc}") from exc
                cg.destroy()
                cg = None
        if sync_w >= 0:
            os.write(sync_w, b"G")
            os.close(sync_w)
            sync_w = -1

        deadline = time.monotonic() + timeout
        pending_input = stdin_data.encode() if capture_raw and stdin_data is not None else stdin_data
        while True:
            try:
                stdout, stderr = proc.communicate(
                    input=pending_input, timeout=max(0, min(0.02, deadline - time.monotonic()))
                )
                break
            except subprocess.TimeoutExpired:
                pending_input = None
                if proc.poll() is not None or time.monotonic() >= deadline:
                    timed_out = proc.returncode is None
                    break

        if cg is not None:
            reaped_count += cg.kill_all()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if proc.stdout is not None and not proc.stdout.closed:
            try:
                stdout, stderr = proc.communicate(timeout=0.1)
            except subprocess.TimeoutExpired as exc:
                # Detached descendants can retain pipes outside the process group.
                stdout, stderr = exc.output or b"", exc.stderr or b""
                if not capture_raw:
                    stdout = stdout.decode(proc.stdout.encoding, proc.stdout.errors)
                    stderr = stderr.decode(proc.stderr.encoding, proc.stderr.errors)
                proc.stdout.close()
                proc.stderr.close()
                proc.wait()
        returncode = proc.returncode
    finally:
        if sync_r >= 0:
            try:
                os.close(sync_r)
            except OSError:
                pass
        if sync_w >= 0:
            try:
                os.close(sync_w)
            except OSError:
                pass
        if cg is not None:
            # Atomically reap any surviving setsid()/detached grandchildren before cleanup!
            remaining_before = cg.members()
            if remaining_before:
                reaped_count += cg.kill_all()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and cg.members():
                    time.sleep(0.02)
            survivors = cg.members()
            cg.destroy()
        broker.close()

    raw_output = None
    if capture_raw:
        raw_output = (stdout, stderr)
        stdout, stderr = (stream.decode("utf-8", errors="replace") for stream in raw_output)
    return BrokerV6RunResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        cgroup_path=cg.rel_path if cg else None,
        cgroup_reaped_count=reaped_count,
        cgroup_survivors_after_kill=survivors,
        tainted=taint_ledger.tainted,
        taint_events=taint_ledger.events(),
        broker_audit=broker.audit_log(),
        policy_provenance=dict(policy.policy_provenance),
        raw_output=raw_output,
    )


def shim_failure_note(returncode: int, stderr: str) -> str | None:
    if returncode == 126 and "BROKER-V6 KERNEL FLOOR" in (stderr or ""):
        return (stderr or "").strip().splitlines()[-1][:300]
    return None


def describe_refusal(exc: BaseException | str) -> str:
    return f"BROKER-V6 KERNEL FLOOR: child not started — {exc}"
