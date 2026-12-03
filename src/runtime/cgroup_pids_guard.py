"""EV-32: bound sandboxed-scorer process/thread COUNT via cgroup v2 ``pids.max``.

``pids.max`` counts tasks (processes AND threads) in the scorer's own cgroup
subtree only, so co-tenants cannot perturb it -- unlike ``RLIMIT_NPROC`` which
counts every task owned by the real UID. The concrete blow-up this bounds is
numpy/OpenBLAS sizing its pool to ``nproc`` (192 on this host).

Primary backend (``cgroup_v2``): a per-run child cgroup under a delegated,
writable parent (``CODEEXEC_CGROUP_PARENT``) with ``pids.max`` plus
``cpuset.cpus`` (eval quadrant 112-119) and optional ``memory.max``. The child
joins it from ``preexec_fn`` (writes ``0`` to ``cgroup.procs``) so no task ever
runs unbounded; teardown writes ``cgroup.kill`` (reaps ``setsid`` escapees) and
removes the directory.

Fallback (``rlimit_nproc``): when cgroup v2 is unmounted, the parent is not
delegated/writable, or ``pids`` is not an available controller. The limit is
``current tasks of this UID + budget`` because RLIMIT_NPROC is per-UID.

Every decision is a :class:`GuardPlan` with an explicit ``reason`` so callers can
attest which mechanism actually enforced the bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import resource
import subprocess
from typing import Callable, Mapping, Sequence
import uuid

CGROUP_PARENT_ENV = "CODEEXEC_CGROUP_PARENT"
CGROUP2_ROOT = Path("/sys/fs/cgroup")
DEFAULT_PIDS_MAX = 64
DEFAULT_CPUSET = "112-119"
PIDS_MAX_CEILING = 4_194_304  # kernel pid_max upper bound (PID_MAX_LIMIT)

BACKEND_CGROUP = "cgroup_v2"
BACKEND_RLIMIT = "rlimit_nproc"

_CPUSET_RE = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
_MEM_RE = re.compile(r"^(\d+)([KMGT]?)$")
_MEM_MULT = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class CgroupPidsGuardError(ValueError):
    """Invalid spec or unusable cgroup state; ``code`` is stable for callers."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


# --------------------------------------------------------------------------- spec


def validate_pids_max(value: int | str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CgroupPidsGuardError("BAD_PIDS_MAX", f"pids_max must be int, got {value!r}")
    if value < 1 or value > PIDS_MAX_CEILING:
        raise CgroupPidsGuardError("BAD_PIDS_MAX", f"pids_max out of range [1, {PIDS_MAX_CEILING}]: {value}")
    return value


def parse_cpuset(spec: str) -> tuple[int, ...]:
    """Parse a cgroup cpuset list (``"112-119"``, ``"1,3-4"``) into sorted CPUs."""
    s = spec.strip()
    if not s or not _CPUSET_RE.match(s):
        raise CgroupPidsGuardError("BAD_CPUSET", f"malformed cpuset {spec!r}")
    cpus: set[int] = set()
    for part in s.split(","):
        lo_s, _, hi_s = part.partition("-")
        lo = int(lo_s)
        hi = int(hi_s) if hi_s else lo
        if hi < lo:
            raise CgroupPidsGuardError("BAD_CPUSET", f"descending range {part!r}")
        cpus.update(range(lo, hi + 1))
    return tuple(sorted(cpus))


def parse_memory_max(value: int | str | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise CgroupPidsGuardError("BAD_MEMORY_MAX", f"bad memory_max {value!r}")
    if isinstance(value, int):
        n = value
    else:
        m = _MEM_RE.match(str(value).strip().upper())
        if not m:
            raise CgroupPidsGuardError("BAD_MEMORY_MAX", f"bad memory_max {value!r}")
        n = int(m.group(1)) * _MEM_MULT[m.group(2)]
    if n <= 0:
        raise CgroupPidsGuardError("BAD_MEMORY_MAX", f"memory_max must be > 0: {value!r}")
    return n


@dataclass(frozen=True)
class PidsLimitSpec:
    pids_max: int = DEFAULT_PIDS_MAX
    cpuset_cpus: str | None = DEFAULT_CPUSET
    memory_max: int | str | None = None

    def __post_init__(self) -> None:
        validate_pids_max(self.pids_max)
        if self.cpuset_cpus is not None:
            parse_cpuset(self.cpuset_cpus)
        object.__setattr__(self, "memory_max", parse_memory_max(self.memory_max))

    def required_controllers(self) -> tuple[str, ...]:
        ctrls = ["pids"]
        if self.cpuset_cpus is not None:
            ctrls.append("cpuset")
        if self.memory_max is not None:
            ctrls.append("memory")
        return tuple(ctrls)

    def cgroup_writes(self) -> list[tuple[str, str]]:
        """Ordered (file, value) writes for the child cgroup; pids.max first."""
        writes = [("pids.max", str(self.pids_max))]
        if self.cpuset_cpus is not None:
            writes.append(("cpuset.cpus", self.cpuset_cpus))
        if self.memory_max is not None:
            writes.append(("memory.max", str(self.memory_max)))
        return writes

    def thread_env(self) -> dict[str, str]:
        """Cap BLAS/OpenMP pool sizes so the bound is not hit by design."""
        n = len(parse_cpuset(self.cpuset_cpus)) if self.cpuset_cpus else 1
        val = str(max(1, min(n, self.pids_max)))
        return {k: val for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}


# --------------------------------------------------------------------------- probing


def _read_tokens(path: Path) -> set[str]:
    try:
        return set(path.read_text().split())
    except OSError:
        return set()


def is_cgroup2_root(root: Path = CGROUP2_ROOT) -> bool:
    return (root / "cgroup.controllers").is_file()


@dataclass(frozen=True)
class GuardPlan:
    backend: str
    spec: PidsLimitSpec
    reason: str
    parent: Path | None = None
    missing_controllers: tuple[str, ...] = field(default_factory=tuple)

    @property
    def uses_cgroup(self) -> bool:
        return self.backend == BACKEND_CGROUP


def probe_parent(parent: Path, spec: PidsLimitSpec) -> tuple[bool, str, tuple[str, ...]]:
    """Return (usable, reason, missing_controllers) for a delegated parent."""
    if not parent.is_dir():
        return False, f"parent {parent} missing", ()
    if not (parent / "cgroup.controllers").is_file():
        return False, f"parent {parent} is not a cgroup v2 directory", ()
    if not os.access(parent, os.W_OK | os.X_OK):
        return False, f"parent {parent} not writable (not delegated)", ()
    available = _read_tokens(parent / "cgroup.controllers")
    missing = tuple(c for c in spec.required_controllers() if c not in available)
    if missing:
        return False, f"controllers unavailable in parent: {','.join(missing)}", missing
    enabled = _read_tokens(parent / "cgroup.subtree_control")
    need = [c for c in spec.required_controllers() if c not in enabled]
    if need and not os.access(parent / "cgroup.subtree_control", os.W_OK):
        return False, f"cannot enable {','.join(need)} in subtree_control", tuple(need)
    return True, "delegated cgroup v2 parent usable", ()


def plan_guard(
    spec: PidsLimitSpec | None = None,
    *,
    parent: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    cgroup_root: Path = CGROUP2_ROOT,
) -> GuardPlan:
    spec = spec or PidsLimitSpec()
    env = os.environ if env is None else env
    raw = parent if parent is not None else env.get(CGROUP_PARENT_ENV, "")
    if not raw:
        return GuardPlan(BACKEND_RLIMIT, spec, f"{CGROUP_PARENT_ENV} unset; no delegated parent")
    if not is_cgroup2_root(cgroup_root):
        return GuardPlan(BACKEND_RLIMIT, spec, f"cgroup v2 not mounted at {cgroup_root}")
    p = Path(raw)
    ok, reason, missing = probe_parent(p, spec)
    if not ok:
        return GuardPlan(BACKEND_RLIMIT, spec, reason, parent=p, missing_controllers=missing)
    return GuardPlan(BACKEND_CGROUP, spec, reason, parent=p)


# --------------------------------------------------------------------------- rlimit fallback


def count_user_tasks(uid: int | None = None, proc: Path = Path("/proc")) -> int:
    """Count tasks (threads) owned by ``uid`` -- what RLIMIT_NPROC charges."""
    uid = os.getuid() if uid is None else uid
    total = 0
    for d in proc.iterdir() if proc.is_dir() else ():
        if not d.name.isdigit():
            continue
        try:
            status = (d / "status").read_text()
        except OSError:
            continue
        ruid = threads = None
        for line in status.splitlines():
            if line.startswith("Uid:"):
                ruid = int(line.split()[1])
            elif line.startswith("Threads:"):
                threads = int(line.split()[1])
        if ruid == uid:
            total += threads or 1
    return total


def compute_rlimit_nproc(budget: int, current_tasks: int, hard: int) -> int:
    validate_pids_max(budget)
    want = max(0, current_tasks) + budget
    if hard != resource.RLIM_INFINITY:
        want = min(want, hard)
    return want


def rlimit_preexec(limit: int) -> Callable[[], None]:
    def _apply() -> None:
        _, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        val = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
        resource.setrlimit(resource.RLIMIT_NPROC, (val, val))

    return _apply


# --------------------------------------------------------------------------- cgroup backend


class CgroupPidsGuard:
    """Lifecycle of one per-run child cgroup under a delegated parent."""

    def __init__(self, parent: Path, spec: PidsLimitSpec, name: str | None = None) -> None:
        name = name if name is not None else f"ev32-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        if not _NAME_RE.match(name) or name in (".", ".."):
            raise CgroupPidsGuardError("BAD_NAME", f"invalid cgroup name {name!r}")
        self.parent = Path(parent)
        self.spec = spec
        self.path = self.parent / name
        self.created = False

    def _enable_controllers(self) -> None:
        enabled = _read_tokens(self.parent / "cgroup.subtree_control")
        need = [c for c in self.spec.required_controllers() if c not in enabled]
        if need:
            (self.parent / "cgroup.subtree_control").write_text(" ".join(f"+{c}" for c in need))

    def create(self) -> Path:
        self._enable_controllers()
        try:
            self.path.mkdir()
        except FileExistsError as exc:
            raise CgroupPidsGuardError("CGROUP_EXISTS", str(self.path)) from exc
        self.created = True
        try:
            for fname, value in self.spec.cgroup_writes():
                (self.path / fname).write_text(value)
            self.verify()
        except BaseException:
            self.destroy()
            raise
        return self.path

    def verify(self) -> None:
        for fname, value in self.spec.cgroup_writes():
            got = (self.path / fname).read_text().strip()
            if fname == "cpuset.cpus":
                ok = parse_cpuset(got) == parse_cpuset(value) if got else False
            else:
                ok = got == value
            if not ok:
                raise CgroupPidsGuardError("CGROUP_VERIFY_FAILED", f"{fname}={got!r} want {value!r}")

    def attach(self, pid: int = 0) -> None:
        (self.path / "cgroup.procs").write_text(str(pid))

    def preexec(self) -> Callable[[], None]:
        procs = str(self.path / "cgroup.procs")

        def _join() -> None:
            fd = os.open(procs, os.O_WRONLY)
            try:
                os.write(fd, b"0")
            finally:
                os.close(fd)

        return _join

    def pids_current(self) -> int | None:
        try:
            return int((self.path / "pids.current").read_text().strip())
        except (OSError, ValueError):
            return None

    def pids_events_max(self) -> int:
        """Number of fork/clone denials due to pids.max (``pids.events: max N``)."""
        try:
            for line in (self.path / "pids.events").read_text().splitlines():
                k, _, v = line.partition(" ")
                if k == "max":
                    return int(v)
        except (OSError, ValueError):
            pass
        return 0

    def kill(self) -> None:
        kill_file = self.path / "cgroup.kill"
        if self.created and kill_file.exists():
            try:
                kill_file.write_text("1")
            except OSError:
                pass

    def destroy(self) -> None:
        if not self.created:
            return
        self.kill()
        try:
            self.path.rmdir()
        except OSError:
            # Fake/regular dirs hold written control files; remove only those.
            for child in self.path.iterdir():
                if child.is_file():
                    try:
                        child.unlink()
                    except OSError:
                        pass
            try:
                self.path.rmdir()
            except OSError:
                return
        self.created = False

    def __enter__(self) -> "CgroupPidsGuard":
        self.create()
        return self

    def __exit__(self, *exc: object) -> None:
        self.destroy()


# --------------------------------------------------------------------------- wrapper


@dataclass(frozen=True)
class BoundedResult:
    returncode: int
    stdout: str
    stderr: str
    backend: str
    reason: str
    limit: int
    pids_denials: int = 0
    timed_out: bool = False


def run_bounded(
    argv: Sequence[str],
    spec: PidsLimitSpec | None = None,
    *,
    plan: GuardPlan | None = None,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    input: str | None = None,
    task_counter: Callable[[], int] = count_user_tasks,
) -> BoundedResult:
    """Run a scorer subprocess with its task count bounded (cgroup or RLIMIT_NPROC)."""
    plan = plan or plan_guard(spec)
    spec = plan.spec
    child_env = dict(os.environ if env is None else env)
    for k, v in spec.thread_env().items():
        child_env.setdefault(k, v)

    def _run(preexec: Callable[[], None]) -> tuple[int, str, str, bool]:
        try:
            cp = subprocess.run(
                list(argv), env=child_env, cwd=cwd, input=input, capture_output=True,
                text=True, timeout=timeout, preexec_fn=preexec, check=False,
            )
            return cp.returncode, cp.stdout, cp.stderr, False
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return -9, out, err, True

    if plan.uses_cgroup:
        assert plan.parent is not None
        with CgroupPidsGuard(plan.parent, spec) as guard:
            rc, out, err, to = _run(guard.preexec())
            denials = guard.pids_events_max()
        return BoundedResult(rc, out, err, BACKEND_CGROUP, plan.reason, spec.pids_max, denials, to)

    _, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    limit = compute_rlimit_nproc(spec.pids_max, task_counter(), hard)
    rc, out, err, to = _run(rlimit_preexec(limit))
    return BoundedResult(rc, out, err, BACKEND_RLIMIT, plan.reason, limit, 0, to)
