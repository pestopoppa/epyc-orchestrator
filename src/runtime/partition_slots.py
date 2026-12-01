"""Static 4-slot hardware partitioning for region-lock (plus helpers).

Deterministic named slots: cpu list, GPU mode, default role, port band, pin
command and environment. Also a worktree exec/mutate flock so a build or git
mutation cannot run underneath a binary executing from the same worktree.
"""

from __future__ import annotations

import fcntl
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

WORKTREE_LOCK_NAME = ".region-lock-exec.lock"
_CPU_ENV = {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1"}


@dataclass(frozen=True)
class SlotSpec:
    name: str
    cpu_list: str
    gpu_mode: str | None
    default_role: str
    port_min: int
    port_max: int
    pin_cmd: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))

    @property
    def port_band(self) -> str:
        return f"{self.port_min}-{self.port_max}"


def _slot(name: str, cpu_list: str, gpu_mode: str | None, role: str, pmin: int, pmax: int,
          pin: tuple[str, ...], env: dict[str, str]) -> SlotSpec:
    return SlotSpec(name, cpu_list, gpu_mode, role, pmin, pmax, pin, env)


STATIC_SLOTS: dict[str, SlotSpec] = {
    s.name: s
    for s in (
        _slot("mi210-run", "0-15", "exclusive", "bench", 18300, 18399,
              ("numactl", "--physcpubind=0-15", "--membind=0"),
              {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0", "EPYC_SLOT": "mi210-run",
               "EPYC_PORT_BAND": "18300-18399", "EPYC_PORT_MIN": "18300", "EPYC_PORT_MAX": "18399",
               "EPYC_CPU_LIST": "0-15", "EPYC_NUMA_MEMBIND": "0"}),
        _slot("node0-build", "16-23", None, "build", 18300, 18399,
              ("numactl", "--physcpubind=16-23", "--membind=0"),
              {**_CPU_ENV, "EPYC_SLOT": "node0-build", "EPYC_PORT_BAND": "18300-18399",
               "EPYC_CPU_LIST": "16-23", "EPYC_BUILD_JOBS": "8"}),
        _slot("node1-24t", "24-47", None, "bench", 18400, 18499,
              ("numactl", "--cpunodebind=1", "--membind=1"),
              {**_CPU_ENV, "OMP_NUM_THREADS": "24", "EPYC_SLOT": "node1-24t",
               "EPYC_PORT_BAND": "18400-18499", "EPYC_PORT_MIN": "18400", "EPYC_PORT_MAX": "18499",
               "EPYC_CPU_LIST": "24-47", "EPYC_NUMA_MEMBIND": "1"}),
        _slot("nodes23-48t", "48-95", None, "bench", 18400, 18499,
              ("numactl", "--cpunodebind=2,3"),
              {**_CPU_ENV, "OMP_NUM_THREADS": "48", "EPYC_SLOT": "nodes23-48t",
               "EPYC_PORT_BAND": "18400-18499", "EPYC_PORT_MIN": "18400", "EPYC_PORT_MAX": "18499",
               "EPYC_CPU_LIST": "48-95", "EPYC_NUMA_MEMBIND": "2,3"}),
        _slot("fullbox-96t", "0-95", None, "bench", 18400, 18499, (),
              {**_CPU_ENV, "OMP_NUM_THREADS": "96", "EPYC_SLOT": "fullbox-96t",
               "EPYC_PORT_BAND": "18400-18499", "EPYC_PORT_MIN": "18400", "EPYC_PORT_MAX": "18499",
               "EPYC_CPU_LIST": "0-95"}),
        _slot("orch-light", "20-23", None, "build", 18500, 18599, ("taskset", "-c", "20-23"),
              {**_CPU_ENV, "EPYC_SLOT": "orch-light", "EPYC_PORT_BAND": "18500-18599",
               "EPYC_PORT_MIN": "18500", "EPYC_PORT_MAX": "18599", "EPYC_CPU_LIST": "20-23"}),
    )
}


def get_slot(name: str) -> SlotSpec:
    try:
        return STATIC_SLOTS[name]
    except KeyError:
        raise ValueError(f"unknown slot {name!r}; valid: {sorted(STATIC_SLOTS)}") from None


def find_free_port(slot_name: str, host: str = "127.0.0.1") -> int:
    """First port in the slot's band that can be bound right now (inherently racy; advisory)."""
    slot = get_slot(slot_name)
    for port in range(slot.port_min, slot.port_max + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port in {slot.port_band} for slot {slot_name!r}")


class WorktreeLockTimeout(TimeoutError):
    """The worktree exec/mutate lock could not be acquired within the budget."""


@contextmanager
def worktree_lock(worktree_path: Path, mode: str, timeout_s: float) -> Iterator[None]:
    """Hold `<worktree>/.region-lock-exec.lock`: exec=LOCK_SH (runners coexist), mutate=LOCK_EX.

    timeout_s <= 0 blocks indefinitely. Released on exit (and by the kernel on death).
    """
    if mode not in ("exec", "mutate"):
        raise ValueError(f"worktree lock mode must be 'exec' or 'mutate', got {mode!r}")
    kind = fcntl.LOCK_SH if mode == "exec" else fcntl.LOCK_EX
    path = Path(worktree_path) / WORKTREE_LOCK_NAME
    with open(path, "a+b") as fh:
        deadline = time.monotonic() + timeout_s if timeout_s > 0 else None
        while True:
            try:
                fcntl.flock(fh.fileno(), kind | fcntl.LOCK_NB)
                break
            except OSError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise WorktreeLockTimeout(f"{mode} lock on {path} not acquired in {timeout_s}s") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
