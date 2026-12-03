"""EV-33: bubblewrap (``bwrap``) isolation wrapper for the sandboxed code-exec scorer.

Builds a ``bwrap`` argv that runs untrusted scorer code with:

* ``--unshare-net`` (no network), ``--unshare-pid`` (own PID namespace),
  ``--unshare-ipc``/``--unshare-uts``/``--unshare-cgroup-try``, and
  ``--die-with-parent`` + ``--new-session`` (no TTY injection, no orphans);
* the host root (``/usr``, ``/lib*``, ``/bin``, ``/etc`` ...) and the Python
  venv bound **read-only**;
* a private ``tmpfs`` ``/tmp`` plus an optional private writable scratch dir
  (the only writable host path), ``/proc`` and a minimal ``/dev``;
* a sanitized environment (``--clearenv`` + allow-listed vars only).

Availability is probed (binary present AND a trivial sandbox actually starts --
AppArmor ``apparmor_restrict_unprivileged_userns=1`` makes ``bwrap`` exist but
fail). Policy is **fail-closed** by default: if bwrap is unavailable,
:func:`plan_isolation` raises :class:`BwrapUnavailableError`. Unwrapped
execution only happens under the explicit ``allow_fallback`` policy, and the
returned :class:`IsolationPlan` records ``isolated=False`` with a reason so the
caller can attest what actually enforced isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
from typing import Callable, Mapping, Sequence

BWRAP_BINARY_ENV = "CODEEXEC_BWRAP_BIN"
BWRAP_POLICY_ENV = "CODEEXEC_BWRAP_POLICY"
DEFAULT_BWRAP_BINARY = "bwrap"

POLICY_FAIL_CLOSED = "fail_closed"
POLICY_ALLOW_FALLBACK = "allow_fallback"
VALID_POLICIES = frozenset({POLICY_FAIL_CLOSED, POLICY_ALLOW_FALLBACK})

BACKEND_BWRAP = "bwrap"
BACKEND_NONE = "none"

SANDBOX_SCRATCH = "/scratch"
SANDBOX_HOME = "/tmp/home"

# Host paths bound read-only when they exist. Order matters for bwrap: parent
# mounts must precede nested ones.
DEFAULT_RO_ROOTS: tuple[str, ...] = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/etc",
)

# Env vars allowed through --clearenv (values copied from the base env if set).
DEFAULT_ENV_ALLOWLIST: tuple[str, ...] = (
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PYTHONHASHSEED",
)

# Never forwarded, even if explicitly requested via ``extra_env``.
FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "LD_",
    "PYTHONSTARTUP",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONUSERBASE",
    "BASH_ENV",
    "ENV",
    "SSH_",
    "AWS_",
    "GCP_",
    "GOOGLE_",
    "AZURE_",
    "HF_TOKEN",
    "HUGGING",
    "OPENAI_",
    "ANTHROPIC_",
    "GITHUB_",
    "GH_",
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
)
_SECRET_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "API_KEY", "APIKEY", "CREDENTIAL")

SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"

Runner = Callable[..., subprocess.CompletedProcess]


class BwrapUnavailableError(RuntimeError):
    """bwrap cannot provide isolation and the policy is fail-closed."""


@dataclass(frozen=True)
class BwrapConfig:
    """Inputs for the bwrap argv builder."""

    ro_binds: Sequence[str] = DEFAULT_RO_ROOTS
    venv: str | None = None
    scratch_dir: str | None = None
    extra_ro_binds: Sequence[str] = ()
    env_allowlist: Sequence[str] = DEFAULT_ENV_ALLOWLIST
    extra_env: Mapping[str, str] = field(default_factory=dict)
    chdir: str | None = None
    tmpfs_size_bytes: int | None = None
    share_net: bool = False  # tests only; production must stay False


@dataclass(frozen=True)
class ProbeResult:
    available: bool
    binary: str | None
    reason: str


@dataclass(frozen=True)
class IsolationPlan:
    argv: list[str]
    env: dict[str, str] | None
    isolated: bool
    backend: str
    policy: str
    reason: str


def _is_forbidden_env(name: str) -> bool:
    if any(name.startswith(p) for p in FORBIDDEN_ENV_PREFIXES):
        return True
    upper = name.upper()
    return any(m in upper for m in _SECRET_MARKERS)


def sanitize_env(
    base_env: Mapping[str, str] | None = None,
    allowlist: Sequence[str] = DEFAULT_ENV_ALLOWLIST,
    extra_env: Mapping[str, str] | None = None,
    *,
    venv: str | None = None,
) -> dict[str, str]:
    """Return the minimal env forwarded into the sandbox.

    Only allow-listed names are copied from ``base_env``; ``extra_env`` may add
    names but forbidden/secret-looking names are always dropped. ``PATH`` and
    ``HOME`` are always overridden with safe sandbox values.
    """
    base = os.environ if base_env is None else base_env
    out: dict[str, str] = {}
    for name in allowlist:
        if name in base and not _is_forbidden_env(name):
            out[name] = base[name]
    for name, value in (extra_env or {}).items():
        if _is_forbidden_env(name):
            continue
        if "=" in name or not name or "\0" in name or "\0" in str(value):
            raise ValueError(f"invalid env var name/value: {name!r}")
        out[name] = str(value)
    path = SAFE_PATH
    if venv:
        path = f"{Path(venv) / 'bin'}:{path}"
        out["VIRTUAL_ENV"] = str(venv)
    out["PATH"] = path
    out["HOME"] = SANDBOX_HOME
    out["TMPDIR"] = "/tmp"
    out["PYTHONDONTWRITEBYTECODE"] = "1"
    out["PYTHONNOUSERSITE"] = "1"
    return out


def _check_abs(path: str, what: str) -> str:
    if not path or not os.path.isabs(path):
        raise ValueError(f"{what} must be an absolute path: {path!r}")
    if "\0" in path:
        raise ValueError(f"{what} contains NUL: {path!r}")
    return os.path.normpath(path)


def build_bwrap_argv(
    command: Sequence[str],
    config: BwrapConfig | None = None,
    *,
    bwrap_binary: str = DEFAULT_BWRAP_BINARY,
    base_env: Mapping[str, str] | None = None,
    path_exists: Callable[[str], bool] = os.path.exists,
) -> list[str]:
    """Build the full ``bwrap ... -- command`` argv."""
    if not command:
        raise ValueError("command must be non-empty")
    cfg = config or BwrapConfig()
    if cfg.tmpfs_size_bytes is not None and cfg.tmpfs_size_bytes <= 0:
        raise ValueError("tmpfs_size_bytes must be positive")

    argv: list[str] = [bwrap_binary]
    if not cfg.share_net:
        argv.append("--unshare-net")
    argv += [
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup-try",
        "--die-with-parent",
        "--new-session",
        "--hostname",
        "sandbox",
    ]

    seen: set[str] = set()
    for raw in list(cfg.ro_binds) + list(cfg.extra_ro_binds):
        src = _check_abs(raw, "ro bind")
        if src in seen or not path_exists(src):
            continue
        seen.add(src)
        argv += ["--ro-bind", src, src]

    venv = None
    if cfg.venv:
        venv = _check_abs(cfg.venv, "venv")
        if venv not in seen:
            seen.add(venv)
            argv += ["--ro-bind", venv, venv]

    argv += ["--proc", "/proc", "--dev", "/dev"]
    if cfg.tmpfs_size_bytes is not None:
        argv += ["--size", str(int(cfg.tmpfs_size_bytes))]
    argv += ["--tmpfs", "/tmp", "--dir", SANDBOX_HOME]

    chdir = "/tmp"
    if cfg.scratch_dir:
        scratch = _check_abs(cfg.scratch_dir, "scratch_dir")
        if scratch == "/" or scratch in seen:
            raise ValueError(f"scratch_dir must be a private dir, got {scratch!r}")
        argv += ["--bind", scratch, SANDBOX_SCRATCH]
        chdir = SANDBOX_SCRATCH
    if cfg.chdir:
        chdir = _check_abs(cfg.chdir, "chdir")
    argv += ["--chdir", chdir]

    argv.append("--clearenv")
    env = sanitize_env(base_env, cfg.env_allowlist, cfg.extra_env, venv=venv)
    for name in sorted(env):
        argv += ["--setenv", name, env[name]]

    argv.append("--")
    argv += list(command)
    return argv


def resolve_policy(policy: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """Explicit arg > ``CODEEXEC_BWRAP_POLICY`` > fail-closed."""
    src = os.environ if env is None else env
    value = policy if policy is not None else src.get(BWRAP_POLICY_ENV, POLICY_FAIL_CLOSED)
    value = (value or POLICY_FAIL_CLOSED).strip().lower()
    if value not in VALID_POLICIES:
        raise ValueError(f"unknown bwrap policy {value!r}; expected one of {sorted(VALID_POLICIES)}")
    return value


def probe_bwrap(
    binary: str | None = None,
    *,
    which: Callable[[str], str | None] = shutil.which,
    runner: Runner = subprocess.run,
    timeout_s: float = 5.0,
    env: Mapping[str, str] | None = None,
) -> ProbeResult:
    """Check bwrap is installed AND can actually create the namespaces we need."""
    src = os.environ if env is None else env
    name = binary or src.get(BWRAP_BINARY_ENV) or DEFAULT_BWRAP_BINARY
    path = which(name)
    if not path:
        return ProbeResult(False, None, f"bwrap binary {name!r} not found on PATH")
    smoke = [
        path,
        "--unshare-net",
        "--unshare-pid",
        "--die-with-parent",
        "--ro-bind",
        "/",
        "/",
        "--",
        "/bin/true",
    ]
    try:
        proc = runner(smoke, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return ProbeResult(False, path, f"bwrap smoke test timed out after {timeout_s}s")
    except OSError as exc:
        return ProbeResult(False, path, f"bwrap smoke test failed to exec: {exc}")
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        detail = err[-1] if err else f"rc={proc.returncode}"
        return ProbeResult(
            False,
            path,
            f"bwrap present but sandbox creation failed ({detail}); "
            "check apparmor_restrict_unprivileged_userns",
        )
    return ProbeResult(True, path, "bwrap smoke test passed")


def plan_isolation(
    command: Sequence[str],
    config: BwrapConfig | None = None,
    *,
    policy: str | None = None,
    probe: ProbeResult | None = None,
    base_env: Mapping[str, str] | None = None,
    probe_fn: Callable[[], ProbeResult] = probe_bwrap,
    path_exists: Callable[[str], bool] = os.path.exists,
) -> IsolationPlan:
    """Decide how to run ``command``; fail closed unless fallback is explicit.

    In fallback mode the returned ``env`` is still sanitized (only network/FS
    isolation is lost), and ``isolated=False`` records the degradation.
    """
    if not command:
        raise ValueError("command must be non-empty")
    pol = resolve_policy(policy, base_env)
    result = probe if probe is not None else probe_fn()
    if result.available and result.binary:
        argv = build_bwrap_argv(
            command, config, bwrap_binary=result.binary, base_env=base_env, path_exists=path_exists
        )
        return IsolationPlan(argv, None, True, BACKEND_BWRAP, pol, result.reason)
    if pol == POLICY_FAIL_CLOSED:
        raise BwrapUnavailableError(f"bwrap isolation unavailable (fail-closed): {result.reason}")
    cfg = config or BwrapConfig()
    env = sanitize_env(base_env, cfg.env_allowlist, cfg.extra_env, venv=cfg.venv)
    return IsolationPlan(
        list(command),
        env,
        False,
        BACKEND_NONE,
        pol,
        f"UNISOLATED fallback (explicit {POLICY_ALLOW_FALLBACK}): {result.reason}",
    )
