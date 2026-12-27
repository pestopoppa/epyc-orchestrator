"""Opt-in, per-request CPython subprocess with resource and output budgets.

Use the REPL's security policy separately for filesystem and network isolation.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import resource
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MAX_REQUEST_BYTES = 1 << 20


@dataclass(frozen=True)
class ContainmentLimits:
    memory_bytes: int = 256 << 20
    cpu_seconds: int = 5
    wall_seconds: float = 1.0
    max_output_chars: int = 8192

    def __post_init__(self) -> None:
        for value in (self.memory_bytes, self.cpu_seconds, self.max_output_chars):
            if type(value) is not int or value <= 0:
                raise ValueError("integer limits must be positive")
        if not math.isfinite(self.wall_seconds) or self.wall_seconds <= 0:
            raise ValueError("wall_seconds must be finite and positive")


@dataclass(frozen=True)
class CgroupDelegationStatus:
    memory_delegated: bool = False
    pids_delegated: bool = False
    memory_limit_backend: str = "RLIMIT_AS"


def probe_cgroup_delegation(
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> CgroupDelegationStatus:
    """Inspect v2 controller availability and delegation without writing controls."""
    root = Path(cgroup_root)
    try:
        membership = next(
            line[3:]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::/")
        )
        directory = root / membership.lstrip("/")
        if not directory.resolve().is_relative_to(root.resolve()):
            return CgroupDelegationStatus()
        controllers = (directory / "cgroup.controllers").read_text().split()
        writable = os.access(directory, os.W_OK) and os.access(
            directory / "cgroup.subtree_control", os.W_OK
        )
    except (OSError, StopIteration, ValueError):
        return CgroupDelegationStatus()
    return CgroupDelegationStatus(
        memory_delegated=writable and "memory" in controllers,
        pids_delegated=writable and "pids" in controllers,
    )


class ContainedPythonLane:
    """Sequential cell execution with one isolated interpreter per lane.

    The lease callback must confirm admission. Its caller owns the lease lifetime.
    CPU time is cumulative across cells. A terminated lane is never restarted.
    """

    def __init__(
        self,
        limits: ContainmentLimits | None = None,
        *,
        acquire_lease: Callable[[], bool] | None = None,
    ) -> None:
        self.limits = limits or ContainmentLimits()
        self._acquire_lease = acquire_lease
        self._process: subprocess.Popen | None = None
        self._channel: socket.socket | None = None
        self._closed = False

    def _start(self) -> None:
        parent, child = socket.socketpair()
        try:
            with child:
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        str(Path(__file__).resolve()),
                        str(child.fileno()),
                        str(self.limits.memory_bytes),
                        str(self.limits.cpu_seconds),
                        str(self.limits.wall_seconds),
                        str(self.limits.max_output_chars),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={},
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                )
        except BaseException:
            parent.close()
            raise
        self._channel = parent

    def _exchange(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("lane is closed")
        frame = json.dumps(request, allow_nan=False).encode() + b"\n"
        if len(frame) > _MAX_REQUEST_BYTES:
            raise ValueError("cell or restore state exceeds the IPC limit")
        if self._channel is None:
            self._start()
        channel = self._channel
        deadline = time.monotonic() + self.limits.wall_seconds
        response = bytearray()
        max_frame = self.limits.max_output_chars * 12 + 512
        try:
            channel.settimeout(self.limits.wall_seconds)
            channel.sendall(frame)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                channel.settimeout(remaining)
                chunk = channel.recv(min(65536, max_frame + 1 - len(response)))
                if not chunk:
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    raise RuntimeError("contained interpreter closed the IPC channel")
                response.extend(chunk)
                if len(response) > max_frame:
                    raise RuntimeError("contained interpreter exceeded IPC output limit")
                if b"\n" in chunk:
                    return json.loads(response)
        except TimeoutError as exc:
            self.kill()
            raise TimeoutError("contained Python cell exceeded its wall-clock budget") from exc
        except BaseException:
            self.kill()
            raise

    def execute(self, source: str) -> dict[str, Any]:
        return self._exchange({"op": "execute", "source": source})

    def restore_state(self, state: dict[str, Any]) -> None:
        if self._acquire_lease is None or self._acquire_lease() is not True:
            raise PermissionError("restoring state requires a session lease")
        self._exchange({"op": "restore", "state": state})

    def kill(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._channel is not None:
            self._channel.close()
        if self._process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._process.pid, signal.SIGKILL)
            self._process.wait()

    def close(self) -> None:
        self.kill()

    def __enter__(self) -> ContainedPythonLane:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


_ERR_MSG_CHARS = 200


class _FinalSignal(BaseException):
    pass


class _Output:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.parts: list[str] = []
        self.truncated = False

    def emit(self, value: str) -> int:
        piece = value[: self.limit]
        if piece:
            self.parts.append(piece)
            self.limit -= len(piece)
        self.truncated |= len(value) > len(piece)
        return len(value)

    write = emit

    def flush(self) -> None:
        pass


def _child_main(fd: int, memory: int, cpu: int, wall: float, output_limit: int) -> None:
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    state: dict[str, Any] = {"__name__": "__main__"}
    final: list[str] = []

    def FINAL(answer: Any) -> None:
        final[:] = [str(answer)[:output_limit]]
        raise _FinalSignal

    def FINAL_VAR(name: str) -> None:
        FINAL(state[name])

    state["FINAL"] = FINAL
    state["FINAL_VAR"] = FINAL_VAR
    with socket.socket(fileno=fd) as channel, channel.makefile("rb") as requests:
        os.set_inheritable(fd, False)
        while frame := requests.readline(_MAX_REQUEST_BYTES):
            request = json.loads(frame)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            # The parent owns the deadline and kills the whole process group.
            # The child alarm is a backstop if the parent stops responding.
            signal.setitimer(signal.ITIMER_REAL, wall + 0.1)
            output = _Output(output_limit)
            ok = True
            error = None
            final.clear()
            try:
                if request["op"] == "restore":
                    state.update(request["state"])
                else:
                    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                        exec(compile(request["source"], "<cell>", "exec"), state)
            except _FinalSignal:
                pass
            except BaseException as exc:
                ok = False
                output.emit(type(exc).__name__)
                try:
                    message = str(exc)
                except BaseException:
                    message = ""
                error = {
                    "type": type(exc).__name__[:64],
                    "message": message[:_ERR_MSG_CHARS],
                    "truncated": len(message) > _ERR_MSG_CHARS,
                }
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            result = {
                "ok": ok,
                "output": "".join(output.parts),
                "truncated": output.truncated,
                "error": error,
                "final": final[0] if final else None,
            }
            channel.sendall(json.dumps(result).encode() + b"\n")


if __name__ == "__main__":
    fd, memory, cpu, wall, output_limit = sys.argv[1:]
    _child_main(int(fd), int(memory), int(cpu), float(wall), int(output_limit))
