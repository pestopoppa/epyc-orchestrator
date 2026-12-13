"""Capability gate for a future disposable CoW candidate workspace.

This prototype deliberately refuses to execute candidate code.  An overlay alone
is not an execution sandbox: absolute paths and symlinks can still reach the host.
"""

from __future__ import annotations

import errno
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CowStatus:
    available: bool
    stage: str
    errno: int | None
    detail: str


class CowForkUnavailable(RuntimeError):
    def __init__(self, status: CowStatus):
        self.status = status
        super().__init__(f"{status.stage}: {status.detail}")


def probe_cow_fork() -> CowStatus:
    """Probe prerequisites without creating mounts or changing the workspace."""
    if not hasattr(os, "memfd_create"):
        return CowStatus(False, "memfd", errno.ENOSYS, "os.memfd_create unavailable")
    try:
        fd = os.memfd_create("cow-probe", os.MFD_CLOEXEC)
        os.close(fd)
    except OSError as exc:
        return CowStatus(False, "memfd", exc.errno, str(exc))
    unshare = shutil.which("unshare")
    if not unshare:
        return CowStatus(False, "userns", errno.ENOENT, "unshare not found")
    try:
        result = subprocess.run(
            [unshare, "-Urm", "true"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CowStatus(False, "userns", getattr(exc, "errno", None), str(exc))
    if result.returncode:
        detail = result.stderr.strip() or f"unshare exited {result.returncode}"
        error = errno.EPERM if "Operation not permitted" in detail else None
        return CowStatus(False, "userns", error, detail)
    return CowStatus(
        False, "containment", None,
        "candidate execution containment and overlay mount are not verified; refusing to run",
    )


class CowFork:
    """Fail-closed placeholder; no base directory is exposed for mutation."""

    def __init__(self, lowerdir: str | os.PathLike[str]):
        self.lowerdir = Path(lowerdir)

    def __enter__(self) -> CowFork:
        raise CowForkUnavailable(probe_cow_fork())

    def __exit__(self, *args: object) -> None:
        pass
