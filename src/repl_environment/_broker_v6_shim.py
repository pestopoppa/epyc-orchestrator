"""HARNESS-KERNEL-FLOOR-EBPF-1: standalone stdlib-only broker-v6 kernel-floor exec shim.

Executed as ``<python> -c <this source> <spec.json> -- <argv...>`` (or ``--probe broker-v6``).

Applies four layered kernel controls BEFORE ``execvp(argv)`` — every control is
kernel-inherited across ``fork()``, ``vfork()``, ``clone()``, ``execve()``, and
``setsid()`` detached child processes:

1. **Zero-race cgroup v2 attach barrier (optional):** when ``EPYC_BROKER_V6_SYNC_FD``
   is set, waits for a 1-byte ``b"G"`` release token from the parent (after the parent
   has written this process's PID into its leaf cgroup ``cgroup.procs``) and closes the
   sync FD before applying restrictions or executing untrusted code.
2. **Landlock ABI >= 4 writable-root + deny-path + TCP netdeny (+ ABI >= 6 scope):**
   - Handles read, execute, write, create, remove, refer (ABI>=2), and truncate (ABI>=3).
   - Grants READ+EXEC only on allowed read-only paths (never on ``deny_paths`` or
     foreign ``/proc/<pid>`` directories).
   - Grants WRITE/CREATE/REMOVE/TRUNCATE/REFER **exclusively** on ``writable_roots``.
     Every path outside ``writable_roots`` is kernel-enforced read-only (``EACCES``).
   - Handles ``LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP`` with
     zero allowed TCP port rules when ``netdeny`` is true (ABI >= 4).
   - Handles ``LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL`` when
     ``scope`` is true and ABI >= 6.
3. **Extended broker-v6 seccomp-bpf filter (after ``PR_SET_NO_NEW_PRIVS``):**
   - Wrong architecture -> ``SECCOMP_RET_KILL``; x32 compat bit -> ``EACCES``.
   - Denies ``socket()``, ``connect()``, ``io_uring_setup``, ``ptrace``,
     ``process_vm_readv/writev``, ``pidfd_getfd``, ``unshare``, ``setns``,
     filesystem metadata/mount escapes (``chmod``/``fchmod``/``fchmodat``/``fchmodat2``/
     ``chown``/``fchown``/``lchown``/``fchownat``/``*xattr``/``mount``/``umount2``/
     ``pivot_root``/``open_by_handle_at``), and ``pidfd_send_signal`` (plus ``kill`` when
     ``deny_signals`` is requested).
   - Allows ``socketpair(AF_UNIX, ...)`` only, so stdlib asyncio/IPC pipes continue to
     work while raw network egress and inherited-socket ``connect()`` are denied.
4. **Resource ceilings:** ``RLIMIT_CORE=0`` and optional ``RLIMIT_AS`` inherited by all
   descendants.

Fail-closed: any error while reading the spec or installing any requested control exits
with code 126 and NEVER falls through to an unrestricted ``execvp``.
"""

import ctypes as _b6_ctypes
import errno as _b6_errno
import json as _b6_json
import os as _b6_os
import platform as _b6_platform
import resource as _b6_resource
import sys as _b6_sys

_B6_SYS = {"x86_64": (444, 445, 446), "aarch64": (444, 445, 446)}
_B6_CREATE_RULESET_VERSION = 1
_B6_RULE_PATH_BENEATH = 1

# Landlock FS rights
_B6_EXECUTE = 1 << 0
_B6_WRITE_FILE = 1 << 1
_B6_READ_FILE = 1 << 2
_B6_READ_DIR = 1 << 3
_B6_REMOVE_DIR = 1 << 4
_B6_REMOVE_FILE = 1 << 5
_B6_MAKE_CHAR = 1 << 6
_B6_MAKE_DIR = 1 << 7
_B6_MAKE_REG = 1 << 8
_B6_MAKE_SOCK = 1 << 9
_B6_MAKE_FIFO = 1 << 10
_B6_MAKE_BLOCK = 1 << 11
_B6_MAKE_SYM = 1 << 12
_B6_REFER = 1 << 13      # ABI >= 2
_B6_TRUNCATE = 1 << 14   # ABI >= 3

# Landlock Net (ABI >= 4) & Scope (ABI >= 6)
_B6_NET_BIND_TCP = 1 << 0
_B6_NET_CONNECT_TCP = 1 << 1
_B6_SCOPE_ABSTRACT_UNIX = 1 << 0
_B6_SCOPE_SIGNAL = 1 << 1

# Rule kinds emitted by broker_v6.build_broker_v6_landlock_rules
_B6_KIND_RW_DIR = 1
_B6_KIND_RO_DIR = 2
_B6_KIND_DIR_LIST_ONLY = 3
_B6_KIND_RO_FILE = 4
_B6_KIND_RW_FILE = 5
_B6_KIND_PROC = 6

_B6_O_PATH = 0o10000000
_B6_PR_SET_NO_NEW_PRIVS = 38
_B6_PR_SET_SECCOMP = 22
_B6_SECCOMP_MODE_FILTER = 2
_B6_SECCOMP_RET_KILL = 0x80000000
_B6_SECCOMP_RET_ALLOW = 0x7FFF0000
_B6_SECCOMP_RET_ERRNO = 0x00050000
_B6_EACCES = 13
_B6_AF_UNIX = 1

# Classic BPF opcodes
_B6_BPF_LD_W_ABS = 0x20
_B6_BPF_JEQ_K = 0x15
_B6_BPF_JSET_K = 0x45
_B6_BPF_RET_K = 0x06
_B6_AUDIT_ARCH_X86_64 = 0xC000003E
_B6_AUDIT_ARCH_AARCH64 = 0xC00000B7
_B6_X32_BIT = 0x40000000

# Per-arch seccomp tables:
#   (audit_arch, socketpair_nr, base_deny_nrs, metadata_deny_nrs, signal_deny_nrs)
# x86_64 base: socket(41), connect(42), io_uring_setup(425), ptrace(101),
#              process_vm_readv(310), process_vm_writev(311), pidfd_getfd(438),
#              unshare(272), setns(308), pidfd_send_signal(424)
# x86_64 meta: chmod(90), fchmod(91), chown(92), fchown(93), lchown(94),
#              pivot_root(155), mount(165), umount2(166),
#              setxattr(188), lsetxattr(189), fsetxattr(190),
#              removexattr(197), lremovexattr(198), fremovexattr(199),
#              fchownat(260), fchmodat(268), open_by_handle_at(304), fchmodat2(452)
# x86_64 sig : kill(62)
_B6_SECCOMP_ARCH = {
    "x86_64": (
        _B6_AUDIT_ARCH_X86_64,
        53,
        (41, 42, 425, 101, 310, 311, 438, 272, 308, 424),
        (90, 91, 92, 93, 94, 155, 165, 166, 188, 189, 190, 197, 198, 199, 260, 268, 304, 452),
        (62,),
    ),
    "aarch64": (
        _B6_AUDIT_ARCH_AARCH64,
        199,
        (198, 203, 425, 117, 270, 271, 438, 97, 268, 424),
        (52, 53, 54, 55, 41, 40, 39, 5, 6, 7, 14, 15, 16, 264, 452),
        (129,),
    ),
}


def _b6_libc():
    libc = _b6_ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = _b6_ctypes.c_long
    return libc


def _b6_fail(msg):
    _b6_sys.stderr.write("BROKER-V6 KERNEL FLOOR: enforcement failed: %s\n" % msg)
    _b6_sys.stderr.flush()
    _b6_os._exit(126)


class _B6PathBeneath(_b6_ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", _b6_ctypes.c_uint64), ("parent_fd", _b6_ctypes.c_int32)]


class _B6RulesetAttrV6(_b6_ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", _b6_ctypes.c_uint64),
        ("handled_access_net", _b6_ctypes.c_uint64),
        ("scoped", _b6_ctypes.c_uint64),
    ]


class _B6SockFilter(_b6_ctypes.Structure):
    _fields_ = [
        ("code", _b6_ctypes.c_uint16),
        ("jt", _b6_ctypes.c_uint8),
        ("jf", _b6_ctypes.c_uint8),
        ("k", _b6_ctypes.c_uint32),
    ]


class _B6SockFprog(_b6_ctypes.Structure):
    _fields_ = [("len", _b6_ctypes.c_uint16), ("filter", _b6_ctypes.POINTER(_B6SockFilter))]


def _b6_landlock_abi(libc):
    nums = _B6_SYS.get(_b6_platform.machine())
    if nums is None:
        return 0
    abi = libc.syscall(
        nums[0], None, _b6_ctypes.c_size_t(0), _b6_ctypes.c_uint32(_B6_CREATE_RULESET_VERSION)
    )
    return int(abi) if abi > 0 else 0


def _b6_fs_masks(abi):
    handled = (1 << 13) - 1  # EXECUTE..MAKE_SYM
    if abi >= 2:
        handled |= _B6_REFER
    if abi >= 3:
        handled |= _B6_TRUNCATE
    ro_dir = (_B6_READ_FILE | _B6_READ_DIR | _B6_EXECUTE) & handled
    ro_file = (_B6_READ_FILE | _B6_EXECUTE) & handled
    rw_dir = handled
    rw_file = (_B6_READ_FILE | _B6_WRITE_FILE | _B6_EXECUTE | (_B6_TRUNCATE if abi >= 3 else 0)) & handled
    dir_list = _B6_READ_DIR & handled
    return {
        "handled": handled,
        "rw_dir": rw_dir,
        "ro_dir": ro_dir,
        "dir_list": dir_list,
        "ro_file": ro_file,
        "rw_file": rw_file,
    }


def _b6_proc_rules():
    """Grant non-numeric /proc entries and ONLY this worker's own /proc/<pid> read-only."""
    me = str(_b6_os.getpid())
    out = []
    with _b6_os.scandir("/proc") as it:
        for entry in it:
            name = entry.name
            if name.isdigit() and name != me:
                continue
            try:
                if entry.is_symlink():
                    continue
                kind = _B6_KIND_RO_DIR if entry.is_dir(follow_symlinks=False) else _B6_KIND_RO_FILE
                out.append(("/proc/" + name, kind))
            except OSError:
                continue
    return out


def _b6_landlock_restrict(rules, extra_rw, extra_ro, netdeny=True, scope=True):
    nums = _B6_SYS.get(_b6_platform.machine())
    if nums is None:
        raise OSError(_b6_errno.ENOSYS, "landlock syscall numbers unknown for this arch")
    create, add, restrict = nums
    libc = _b6_libc()
    abi = _b6_landlock_abi(libc)
    if abi <= 0:
        raise OSError(_b6_errno.ENOSYS, "landlock unavailable on host kernel")
    masks = _b6_fs_masks(abi)
    handled_fs = masks["handled"]
    handled_net = (_B6_NET_BIND_TCP | _B6_NET_CONNECT_TCP) if (netdeny and abi >= 4) else 0
    scoped = (_B6_SCOPE_ABSTRACT_UNIX | _B6_SCOPE_SIGNAL) if (scope and abi >= 6) else 0
    attr = _B6RulesetAttrV6(handled_fs, handled_net, scoped)
    size = 8 if abi < 4 else (16 if abi < 6 else 24)
    ruleset = libc.syscall(create, _b6_ctypes.byref(attr), _b6_ctypes.c_size_t(size), _b6_ctypes.c_uint32(0))
    if ruleset < 0:
        e = _b6_ctypes.get_errno()
        raise OSError(e, "landlock_create_ruleset: " + _b6_os.strerror(e))
    try:
        entries = []
        for path, kind in rules:
            if kind == _B6_KIND_PROC:
                entries.extend(_b6_proc_rules())
            else:
                entries.append((path, kind))
        for path in extra_ro:
            entries.append((path, _B6_KIND_RO_DIR if _b6_os.path.isdir(path) else _B6_KIND_RO_FILE))
        for path in extra_rw:
            entries.append((path, _B6_KIND_RW_DIR if _b6_os.path.isdir(path) else _B6_KIND_RW_FILE))

        for path, kind in entries:
            try:
                fd = _b6_os.open(path, _B6_O_PATH | _b6_os.O_CLOEXEC)
            except OSError:
                continue
            try:
                is_dir = _b6_os.path.isdir(path)
                if kind == _B6_KIND_RW_DIR:
                    access = masks["rw_dir"] if is_dir else masks["rw_file"]
                elif kind == _B6_KIND_RO_DIR:
                    access = masks["ro_dir"] if is_dir else masks["ro_file"]
                elif kind == _B6_KIND_DIR_LIST_ONLY:
                    access = masks["dir_list"] if is_dir else 0
                elif kind == _B6_KIND_RW_FILE:
                    access = masks["rw_file"]
                else:
                    access = masks["ro_file"]
                if not access:
                    continue
                rule = _B6PathBeneath(access, fd)
                rc = libc.syscall(
                    add,
                    _b6_ctypes.c_int(ruleset),
                    _b6_ctypes.c_int(_B6_RULE_PATH_BENEATH),
                    _b6_ctypes.byref(rule),
                    _b6_ctypes.c_uint32(0),
                )
                if rc < 0:
                    e = _b6_ctypes.get_errno()
                    if e != _b6_errno.EINVAL:
                        raise OSError(e, "landlock_add_rule(%s): %s" % (path, _b6_os.strerror(e)))
            finally:
                _b6_os.close(fd)

        if libc.prctl(_B6_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            e = _b6_ctypes.get_errno()
            raise OSError(e, "prctl(NO_NEW_PRIVS): " + _b6_os.strerror(e))
        if libc.syscall(restrict, _b6_ctypes.c_int(ruleset), _b6_ctypes.c_uint32(0)) < 0:
            e = _b6_ctypes.get_errno()
            raise OSError(e, "landlock_restrict_self: " + _b6_os.strerror(e))
    finally:
        _b6_os.close(ruleset)


def _b6_seccomp_restrict(deny_metadata=True, deny_signals=False):
    machine = _b6_platform.machine()
    cfg = _B6_SECCOMP_ARCH.get(machine)
    if cfg is None:
        raise OSError(_b6_errno.ENOSYS, "no broker-v6 seccomp table for arch %s" % machine)
    arch, socketpair_nr, base_nrs, meta_nrs, sig_nrs = cfg
    deny_nrs = list(base_nrs)
    if deny_metadata:
        deny_nrs.extend(meta_nrs)
    if deny_signals:
        deny_nrs.extend(sig_nrs)

    prog = []
    labels = {}

    def emit(code, k=0, jt=0, jf=0):
        prog.append([code, jt, jf, k])

    emit(_B6_BPF_LD_W_ABS, 4)                    # seccomp_data.arch
    emit(_B6_BPF_JEQ_K, arch, 1, 0)
    emit(_B6_BPF_RET_K, _B6_SECCOMP_RET_KILL)    # wrong arch: kill
    emit(_B6_BPF_LD_W_ABS, 0)                    # seccomp_data.nr
    if machine == "x86_64":
        emit(_B6_BPF_JSET_K, _B6_X32_BIT, "deny", 0)
    for nr in deny_nrs:
        emit(_B6_BPF_JEQ_K, nr, "deny", 0)
    emit(_B6_BPF_JEQ_K, socketpair_nr, 0, "allow")
    emit(_B6_BPF_LD_W_ABS, 16)                   # args[0] = socketpair domain
    emit(_B6_BPF_JEQ_K, _B6_AF_UNIX, "allow", "deny")
    labels["allow"] = len(prog)
    emit(_B6_BPF_RET_K, _B6_SECCOMP_RET_ALLOW)
    labels["deny"] = len(prog)
    emit(_B6_BPF_RET_K, _B6_SECCOMP_RET_ERRNO | _B6_EACCES)

    for idx, ins in enumerate(prog):
        for pos in (1, 2):
            if isinstance(ins[pos], str):
                off = labels[ins[pos]] - idx - 1
                if not 0 <= off <= 255:
                    raise OSError(_b6_errno.EINVAL, "seccomp jump offset out of range")
                ins[pos] = off

    n = len(prog)
    arr = (_B6SockFilter * n)(*[_B6SockFilter(c, jt, jf, k) for c, jt, jf, k in prog])
    fprog = _B6SockFprog(n, _b6_ctypes.cast(arr, _b6_ctypes.POINTER(_B6SockFilter)))
    libc = _b6_libc()
    if libc.prctl(_B6_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        e = _b6_ctypes.get_errno()
        raise OSError(e, "prctl(NO_NEW_PRIVS): " + _b6_os.strerror(e))
    if libc.prctl(_B6_PR_SET_SECCOMP, _B6_SECCOMP_MODE_FILTER, _b6_ctypes.byref(fprog), 0, 0) != 0:
        e = _b6_ctypes.get_errno()
        raise OSError(e, "prctl(SECCOMP_MODE_FILTER): " + _b6_os.strerror(e))


def _b6_probe(probe_dir=None):
    import socket as _b6_socket
    import tempfile as _b6_tempfile

    td = probe_dir if probe_dir else _b6_tempfile.mkdtemp(prefix="b6-probe-")
    rw_dir = _b6_os.path.join(td, "rw")
    ro_dir = _b6_os.path.join(td, "ro")
    _b6_os.makedirs(rw_dir, mode=0o700, exist_ok=True)
    _b6_os.makedirs(ro_dir, mode=0o700, exist_ok=True)
    ro_file = _b6_os.path.join(ro_dir, "sentinel.txt")
    with open(ro_file, "w") as fh:
        fh.write("ok")
    try:
        _b6_landlock_restrict(
            [("/", _B6_KIND_RO_DIR), (rw_dir, _B6_KIND_RW_DIR)],
            [],
            [],
            netdeny=True,
            scope=True,
        )
        _b6_seccomp_restrict(deny_metadata=True, deny_signals=False)

        # 1. Writing inside rw_dir must succeed
        with open(_b6_os.path.join(rw_dir, "ok.txt"), "w") as fh:
            fh.write("yes")
        # 2. Writing outside rw_dir must fail with EACCES
        try:
            with open(ro_file, "a") as fh:
                fh.write("bad")
            return 3
        except PermissionError:
            pass
        # 3. chmod outside/inside must fail with EACCES via seccomp
        try:
            _b6_os.chmod(ro_file, 0o600)
            return 4
        except PermissionError:
            pass
        # 4. Raw AF_INET and AF_INET6 sockets must fail with EACCES
        for fam in (_b6_socket.AF_INET, _b6_socket.AF_INET6):
            try:
                _b6_socket.socket(fam, _b6_socket.SOCK_STREAM).close()
                return 5
            except PermissionError:
                pass
        # 5. Raw connect() syscall must fail with EACCES
        libc = _b6_libc()
        connect_nr = 42 if _b6_platform.machine() == "x86_64" else 203
        a, b = _b6_socket.socketpair(_b6_socket.AF_UNIX, _b6_socket.SOCK_SEQPACKET)
        try:
            rc = libc.syscall(connect_nr, a.fileno(), 0, 0)
            if rc >= 0 or _b6_ctypes.get_errno() != _b6_errno.EACCES:
                return 6
        finally:
            a.close()
            b.close()
        return 0
    except OSError:
        return 2
    finally:
        try:
            _b6_os.unlink(_b6_os.path.join(rw_dir, "ok.txt"))
        except OSError:
            pass


def _b6_wait_sync_barrier():
    raw_fd = _b6_os.environ.pop("EPYC_BROKER_V6_SYNC_FD", "")
    if not raw_fd:
        return
    fd = int(raw_fd)
    try:
        token = _b6_os.read(fd, 1)
        if token != b"G":
            _b6_fail("cgroup sync barrier aborted before release")
    finally:
        try:
            _b6_os.close(fd)
        except OSError:
            pass


def _b6_main(argv):
    if argv[:2] == ["--probe", "broker-v6"]:
        return _b6_probe(argv[2] if len(argv) > 2 else None)
    if "--" not in argv:
        _b6_fail("usage: <spec.json> -- <argv...>")
    sep = argv.index("--")
    spec_path = argv[0]
    command = argv[sep + 1:]
    if not command:
        _b6_fail("empty command")
    try:
        _b6_wait_sync_barrier()
        with open(spec_path, "r", encoding="utf-8") as fh:
            spec = _b6_json.load(fh)
        extra_rw = _b6_json.loads(_b6_os.environ.pop("EPYC_BROKER_V6_EXTRA_RW", "") or "[]")
        extra_ro = _b6_json.loads(_b6_os.environ.pop("EPYC_BROKER_V6_EXTRA_RO", "") or "[]")
        _b6_landlock_restrict(
            spec.get("rules") or [],
            extra_rw,
            extra_ro,
            netdeny=bool(spec.get("netdeny", True)),
            scope=bool(spec.get("scope", True)),
        )
        if spec.get("seccomp", True):
            _b6_seccomp_restrict(
                deny_metadata=bool(spec.get("deny_metadata", True)),
                deny_signals=bool(spec.get("deny_signals", False)),
            )
    except Exception as exc:  # noqa: BLE001 - never exec unrestricted
        _b6_fail("%s: %s" % (type(exc).__name__, exc))

    # Resource bounds inherited by all descendants
    try:
        _b6_resource.setrlimit(_b6_resource.RLIMIT_CORE, (0, 0))
    except OSError:
        pass
    try:
        rlimit_mb = int(_b6_os.environ.pop("EPYC_BROKER_V6_RLIMIT_AS_MB", "") or "0")
        if rlimit_mb > 0:
            cap = rlimit_mb * 1024 * 1024
            _b6_resource.setrlimit(_b6_resource.RLIMIT_AS, (cap, cap))
    except (ValueError, OSError) as exc:
        _b6_fail("rlimit: %s" % (exc,))

    try:
        _b6_os.execvp(command[0], command)
    except OSError as exc:
        _b6_sys.stderr.write("%s: %s\n" % (command[0], exc.strerror))
        _b6_os._exit(127 if exc.errno == _b6_errno.ENOENT else 126)


if __name__ == "__main__":
    _b6_sys.exit(_b6_main(_b6_sys.argv[1:]))
