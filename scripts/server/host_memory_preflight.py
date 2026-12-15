#!/usr/bin/env python3
"""Host memory & DS41 single-server preflight gate (RATIFY-HOST-MEMORY-RULES-20261021).

Enforces the ratified host-memory rules from INC-20261021-earlyoom-session-kills:
  1. At most ONE DS41-class CPU server (private-RAM footprint >= 200 GiB) on the
     host at once, across all sessions.
  2. Before loading a model, MemAvailable (/proc/meminfo) minus the expected
     footprint must stay >= 100.0 GiB; otherwise refuse fail-closed.
  3. Unreadable or unparseable /proc/meminfo or /proc fails closed (exit 2).

Pure evaluation functions accept injectable memory and /proc probes so unit tests
remain deterministic and never touch live servers or invoke pkill/pgrep.

CLI:
    python3 scripts/server/host_memory_preflight.py --model <path-or-name> [--expected-gib N] [--json]
    Exit 0 = allowed, Exit 2 = refused (fail-closed).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

RATIFICATION_ID = "RATIFY-HOST-MEMORY-RULES-20261021"
DEFAULT_MEMORY_FLOOR_GIB = 100.0
DS41_PRIVATE_RAM_THRESHOLD_GIB = 200.0
DS41_MXFP4_REPACK_FLOOR_GIB = 276.0
DS41_MXFP4_REPACK_MULTIPLIER = 0.60
MXFP4_REPACK_MULTIPLIER = 0.65
DEFAULT_NON_DS41_MULTIPLIER = 1.10

KIB_PER_GIB = 1024 * 1024
BYTES_PER_GIB = 1024**3

_MEMAVAILABLE_RE = re.compile(r"^MemAvailable:\s+(\d+)\s+kB\b", re.MULTILINE)
_STATUS_RSS_ANON_RE = re.compile(r"^RssAnon:\s+(\d+)\s+kB\b", re.MULTILINE)
_SMAPS_FIELD_RE = re.compile(
    r"^(Anonymous|Private_Dirty|Private_Clean|Private_Hugetlb|Locked):\s+(\d+)\s+kB\b",
    re.MULTILINE,
)
_SHARD_GGUF_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$")
_PARAM_BILLIONS_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_.])")

_DS41_DRAFTER_RE = re.compile(r"(?:dspark|draft)", re.IGNORECASE)
_DS41_TARGET_PATTERNS = (
    re.compile(r"(?:^|[^a-z0-9])ds41(?:[^a-z0-9]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])ds[-_.]?4\.?1(?:[^a-z0-9]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])deepseek[-_.]?v?4\.?1(?:[^a-z0-9]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[-_/])(?:1017|1214)[-_.]?(?:ad[-_.])?mxfp4", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])480b(?:[^a-z0-9]|$)", re.IGNORECASE),
)
_DS41_PARENT_PATTERNS = (
    re.compile(r"^deepseek[-_.]?v?4\.?1", re.IGNORECASE),
    re.compile(r"^ds41[-_.]?(?:1017|1214)", re.IGNORECASE),
)

_WRAPPER_EXECUTABLES = frozenset(
    {"numactl", "taskset", "env", "setsid", "nice", "ionice", "nohup", "timeout", "stdbuf"}
)
_CPU_DEVICES = frozenset({"", "none", "cpu"})


class ProcObservationError(RuntimeError):
    """Raised when /proc cannot be inspected reliably (fail-closed)."""


class HostMemoryPreflightRefusal(RuntimeError):
    """Raised when host memory preflight refuses a launch."""

    def __init__(self, decision: MemoryPreflightDecision) -> None:
        self.decision = decision
        super().__init__(decision.format_diagnostic())


@dataclass(frozen=True)
class RunningDS41Process:
    """Observed live DS41-class CPU llama-server process from /proc."""

    pid: int
    cmdline: list[str]
    model_arg: str | None
    private_rss_gib: float | None
    matched_by: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "cmdline": list(self.cmdline),
            "model_arg": self.model_arg,
            "private_rss_gib": self.private_rss_gib,
            "matched_by": list(self.matched_by),
        }


@dataclass(frozen=True)
class MemoryPreflightDecision:
    """Structured result of the RATIFY-HOST-MEMORY-RULES-20261021 preflight gate."""

    allowed: bool
    reason_code: str
    mem_available_gib: float | None
    expected_footprint_gib: float
    projected_headroom_gib: float | None
    floor_gib: float = DEFAULT_MEMORY_FLOOR_GIB
    active_ds41_pids: list[int] = field(default_factory=list)
    ratification_id: str = RATIFICATION_ID
    reason_detail: str = ""
    model: str | None = None
    is_ds41_class: bool = False
    footprint_source: str = ""
    active_ds41_processes: list[dict[str, Any]] = field(default_factory=list)
    meminfo_source: str = "/proc/meminfo"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_diagnostic(self) -> str:
        avail = (
            f"{self.mem_available_gib:.2f} GiB"
            if self.mem_available_gib is not None
            else "UNREADABLE"
        )
        headroom = (
            f"{self.projected_headroom_gib:.2f} GiB"
            if self.projected_headroom_gib is not None
            else "UNKNOWN"
        )
        status = "ALLOWED" if self.allowed else "REFUSED"
        parts = [
            f"[{status}] [{self.ratification_id}] {self.reason_code}: {self.reason_detail}",
            (
                f"MemAvailable={avail}, expected={self.expected_footprint_gib:.2f} GiB, "
                f"projected_headroom={headroom}, floor={self.floor_gib:.2f} GiB, "
                f"active_ds41_pids={self.active_ds41_pids}"
            ),
        ]
        return " | ".join(parts)


# ---------------------------------------------------------------------------
# Pure /proc parsers
# ---------------------------------------------------------------------------


def parse_meminfo_available_gib(text: str) -> float | None:
    """Parse MemAvailable in GiB from /proc/meminfo text, or None if invalid."""
    if not isinstance(text, str) or not text:
        return None
    match = _MEMAVAILABLE_RE.search(text)
    if not match:
        return None
    try:
        kb = int(match.group(1))
    except ValueError:
        return None
    if kb < 0:
        return None
    return kb / KIB_PER_GIB


def read_mem_available_gib(meminfo_path: Path | str = "/proc/meminfo") -> float | None:
    """Read MemAvailable in GiB from /proc/meminfo, returning None on any error."""
    try:
        text = Path(meminfo_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return parse_meminfo_available_gib(text)


def parse_proc_status_rss_anon_gib(text: str) -> float | None:
    """Parse RssAnon in GiB from /proc/<pid>/status text."""
    if not isinstance(text, str) or not text:
        return None
    match = _STATUS_RSS_ANON_RE.search(text)
    if not match:
        return None
    try:
        kb = int(match.group(1))
    except ValueError:
        return None
    return kb / KIB_PER_GIB if kb >= 0 else None


def parse_proc_smaps_rollup_private_gib(text: str) -> float | None:
    """Parse non-reclaimable private RAM (Anonymous/Private_Dirty + Hugetlb/Locked) in GiB."""
    if not isinstance(text, str) or not text:
        return None
    fields: dict[str, int] = {}
    for key, val in _SMAPS_FIELD_RE.findall(text):
        try:
            fields[key] = int(val)
        except ValueError:
            continue
    if not fields:
        return None
    anon_or_dirty = max(fields.get("Anonymous", 0), fields.get("Private_Dirty", 0))
    hugetlb = fields.get("Private_Hugetlb", 0)
    locked = fields.get("Locked", 0)
    if "Anonymous" not in fields and "Private_Dirty" not in fields and "Locked" not in fields:
        # Synthetic minimal smaps_rollup carrying only Private_Clean + Private_Hugetlb
        private_kb = fields.get("Private_Clean", 0) + hugetlb
    else:
        private_kb = max(anon_or_dirty + hugetlb, locked)
    return private_kb / KIB_PER_GIB if private_kb >= 0 else None


def read_proc_private_rss_gib(pid_dir: Path) -> float | None:
    """Read private RAM (GiB) from /proc/<pid>/smaps_rollup and /proc/<pid>/status."""
    candidates: list[float] = []
    try:
        smaps_text = (pid_dir / "smaps_rollup").read_text(encoding="utf-8", errors="replace")
        val = parse_proc_smaps_rollup_private_gib(smaps_text)
        if val is not None:
            candidates.append(val)
    except OSError:
        pass
    try:
        status_text = (pid_dir / "status").read_text(encoding="utf-8", errors="replace")
        val = parse_proc_status_rss_anon_gib(status_text)
        if val is not None:
            candidates.append(val)
    except OSError:
        pass
    return max(candidates) if candidates else None


def parse_proc_cmdline(raw: bytes) -> list[str]:
    """Split NUL-delimited /proc/<pid>/cmdline bytes into argv tokens."""
    if not raw:
        return []
    return [tok for tok in raw.decode("utf-8", errors="replace").split("\0") if tok]


# ---------------------------------------------------------------------------
# Cmdline & model classification helpers (pure)
# ---------------------------------------------------------------------------


def _is_llama_binary_name(token: str) -> bool:
    name = Path(token).name.lower()
    return (
        name == "llama-server"
        or name.startswith("llama-server")
        or "ik-llama-server" in name
        or "ik_llama" in name
    )


def is_llama_server_cmdline(cmdline: Sequence[str]) -> bool:
    """Return True iff argv launches a llama-server binary (directly or via launcher wrapper)."""
    if not cmdline:
        return False
    exe = Path(cmdline[0]).name.lower()
    if _is_llama_binary_name(cmdline[0]):
        return True
    if exe not in _WRAPPER_EXECUTABLES:
        return False
    for token in cmdline[1:]:
        if token.startswith("-"):
            continue
        if _is_llama_binary_name(token):
            return True
    return False


def _flag_values(cmdline: Sequence[str], *flags: str) -> list[str]:
    values: list[str] = []
    flag_set = set(flags)
    for idx, token in enumerate(cmdline):
        if token in flag_set and idx + 1 < len(cmdline):
            values.append(cmdline[idx + 1])
            continue
        for flag in flags:
            prefix = f"{flag}="
            if token.startswith(prefix):
                values.append(token[len(prefix) :])
    return values


def extract_model_arg(cmdline: Sequence[str]) -> str | None:
    """Extract the target model path/name (-m / --model) from a llama-server argv."""
    vals = _flag_values(cmdline, "-m", "--model")
    if vals:
        return vals[-1]
    skip_next = False
    for token in cmdline:
        if skip_next:
            skip_next = False
            continue
        if token in {"-md", "--model-draft", "--mmproj"}:
            skip_next = True
            continue
        if token.startswith(("-md=", "--model-draft=", "--mmproj=")):
            continue
        if token.endswith(".gguf"):
            return token
    return None


def extract_device_arg(cmdline: Sequence[str]) -> str | None:
    """Extract the --device / -dev argument from a llama-server argv."""
    vals = _flag_values(cmdline, "--device", "-dev")
    return vals[-1] if vals else None


def is_cpu_llama_server_cmdline(cmdline: Sequence[str]) -> bool:
    """Return True for CPU-resident llama-server argvs (no GPU device or --device none/cpu)."""
    if not is_llama_server_cmdline(cmdline):
        return False
    device = extract_device_arg(cmdline)
    if device is None:
        return True
    return device.strip().lower() in _CPU_DEVICES


def is_ds41_model_name(model: str | None) -> bool:
    """Identify DS41-class target models while excluding small DSpark/draft models."""
    if not model:
        return False
    text = str(model).strip()
    if not text:
        return False
    path = Path(text)
    leaf = path.name
    if _DS41_DRAFTER_RE.search(leaf) and "mxfp4" not in leaf.lower():
        return False
    if any(pat.search(leaf) for pat in _DS41_TARGET_PATTERNS):
        return True
    parent_name = path.parent.name
    if parent_name and any(pat.search(parent_name) for pat in _DS41_PARENT_PATTERNS):
        return True
    return False


# ---------------------------------------------------------------------------
# /proc scanner
# ---------------------------------------------------------------------------


def detect_active_ds41_cpu_servers(
    *,
    proc_root: Path | str = "/proc",
    private_rss_threshold_gib: float = DS41_PRIVATE_RAM_THRESHOLD_GIB,
    exclude_pids: Iterable[int] = (),
) -> list[RunningDS41Process]:
    """Scan /proc for active DS41-class CPU llama-server processes.

    Never invokes pkill/pgrep. Raises ProcObservationError if proc_root itself
    is unreadable, while gracefully skipping vanished or unowned per-PID entries.
    """
    root = Path(proc_root)
    try:
        entries = list(root.iterdir())
    except OSError as exc:
        raise ProcObservationError(f"cannot list {root}: {exc}") from exc

    excluded = {int(p) for p in exclude_pids}
    found: list[RunningDS41Process] = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in excluded:
            continue
        try:
            cmdline = parse_proc_cmdline((entry / "cmdline").read_bytes())
        except OSError:
            continue
        if not is_llama_server_cmdline(cmdline):
            continue

        private_rss_gib = read_proc_private_rss_gib(entry)
        model_arg = extract_model_arg(cmdline)
        is_cpu = is_cpu_llama_server_cmdline(cmdline)

        matched_by: list[str] = []
        if private_rss_gib is not None and private_rss_gib >= private_rss_threshold_gib:
            matched_by.append("private_rss")
        if is_cpu and is_ds41_model_name(model_arg):
            matched_by.append("cmdline_model")

        if matched_by:
            found.append(
                RunningDS41Process(
                    pid=pid,
                    cmdline=cmdline,
                    model_arg=model_arg,
                    private_rss_gib=(
                        round(private_rss_gib, 3) if private_rss_gib is not None else None
                    ),
                    matched_by=tuple(matched_by),
                )
            )
    found.sort(key=lambda proc: proc.pid)
    return found


# ---------------------------------------------------------------------------
# Footprint estimation
# ---------------------------------------------------------------------------


def measure_gguf_footprint_gib(model_path: Path) -> float | None:
    """Return total GGUF size in GiB on disk, summing all shards if multi-shard."""
    try:
        if not model_path.exists() or not model_path.is_file():
            return None
        match = _SHARD_GGUF_RE.match(model_path.name)
        if match:
            prefix, _idx, total, suffix = match.groups()
            shard_paths = sorted(model_path.parent.glob(f"{prefix}-*-of-{total}{suffix}"))
            if shard_paths:
                total_bytes = sum(p.stat().st_size for p in shard_paths if p.is_file())
                return total_bytes / BYTES_PER_GIB
        return model_path.stat().st_size / BYTES_PER_GIB
    except OSError:
        return None


def _descriptor_float(desc: Mapping[str, Any] | None, *keys: str) -> float | None:
    if not isinstance(desc, Mapping):
        return None
    for key in keys:
        raw = desc.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = float(raw)
            if math.isfinite(val) and val >= 0:
                return val
    return None


def _estimate_from_param_count(model: str) -> float | None:
    match = _PARAM_BILLIONS_RE.search(Path(model).name)
    if not match:
        return None
    billions = float(match.group(1))
    lower = model.lower()
    if "f16" in lower or "bf16" in lower:
        bytes_per_param = 2.0
    elif "q8" in lower:
        bytes_per_param = 1.05
    else:
        bytes_per_param = 0.60
    return max(1.0, round(billions * bytes_per_param, 2))


def estimate_expected_footprint_gib(
    model: str | None = None,
    *,
    expected_gib: float | None = None,
    model_descriptor: Mapping[str, Any] | None = None,
    device: str | None = None,
    no_mmap: bool = False,
    mlock: bool = False,
    kv_cache_gib: float | None = None,
    file_size_gib: float | None = None,
) -> tuple[float, bool, str]:
    """Estimate expected host private-RAM footprint (GiB), DS41 classification, and source."""
    effective_model = model
    if not effective_model and isinstance(model_descriptor, Mapping):
        effective_model = (
            model_descriptor.get("model_path")
            or model_descriptor.get("name")
            or model_descriptor.get("model")
        )
    effective_device = device
    if effective_device is None and isinstance(model_descriptor, Mapping):
        effective_device = model_descriptor.get("device")
    is_cpu = (
        effective_device is None
        or str(effective_device).strip().lower() in _CPU_DEVICES
    )

    if isinstance(model_descriptor, Mapping):
        no_mmap = no_mmap or bool(model_descriptor.get("no_mmap", False))
        mlock = mlock or bool(model_descriptor.get("mlock", False))
        if kv_cache_gib is None:
            kv_cache_gib = _descriptor_float(model_descriptor, "kv_gib", "kv_cache_gib")

    ds41_named = is_ds41_model_name(effective_model)

    if expected_gib is not None:
        val = float(expected_gib)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"expected_gib must be finite and >= 0 (got {expected_gib!r})")
        is_ds41 = is_cpu and (ds41_named or val >= DS41_PRIVATE_RAM_THRESHOLD_GIB)
        return round(val, 4), is_ds41, "explicit"

    explicit_desc_ram = _descriptor_float(
        model_descriptor,
        "expected_footprint_gib",
        "expected_ram_gib",
        "private_ram_gib",
        "ram_gib",
    )
    if explicit_desc_ram is not None:
        total = explicit_desc_ram + (kv_cache_gib or 0.0)
        is_ds41 = is_cpu and (ds41_named or total >= DS41_PRIVATE_RAM_THRESHOLD_GIB)
        return round(total, 4), is_ds41, "model_descriptor"

    quant_text = ""
    if isinstance(model_descriptor, Mapping) and model_descriptor.get("quant"):
        quant_text = str(model_descriptor.get("quant"))
    is_mxfp4 = "mxfp4" in f"{effective_model or ''} {quant_text}".lower()

    disk_gib = file_size_gib
    if disk_gib is None and effective_model:
        disk_gib = measure_gguf_footprint_gib(Path(str(effective_model)))
    if disk_gib is None:
        disk_gib = _descriptor_float(model_descriptor, "size_gb", "size_gib", "weights_gib")

    if ds41_named:
        if disk_gib is not None:
            if mlock or no_mmap:
                base = max(DS41_MXFP4_REPACK_FLOOR_GIB, disk_gib * 1.0)
            else:
                base = max(
                    DS41_MXFP4_REPACK_FLOOR_GIB,
                    disk_gib * DS41_MXFP4_REPACK_MULTIPLIER,
                )
            source = "ds41_mxfp4_repack_gguf" if is_mxfp4 else "ds41_gguf_footprint"
        else:
            base = DS41_MXFP4_REPACK_FLOOR_GIB
            source = "ds41_mxfp4_repack_floor"
    elif disk_gib is not None:
        if not is_cpu and not mlock:
            base = max(2.0, disk_gib * 0.15)
            source = "gpu_host_overhead_from_gguf"
        elif is_mxfp4:
            mult = 1.05 if (mlock or no_mmap) else MXFP4_REPACK_MULTIPLIER
            base = disk_gib * mult
            source = "mxfp4_repack_gguf"
        else:
            base = disk_gib * DEFAULT_NON_DS41_MULTIPLIER
            source = "gguf_size_multiplier"
    elif effective_model:
        param_est = _estimate_from_param_count(str(effective_model))
        if param_est is not None:
            base = max(2.0, param_est * 0.15) if (not is_cpu and not mlock) else param_est
            source = "param_count_heuristic"
        else:
            base = 2.0 if not is_cpu else 8.0
            source = "default_fallback"
    else:
        base = 0.0
        source = "zero_unspecified"

    total = base + (kv_cache_gib or 0.0)
    is_ds41 = is_cpu and (ds41_named or total >= DS41_PRIVATE_RAM_THRESHOLD_GIB)
    return round(total, 4), is_ds41, source


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------


def evaluate_memory_preflight(
    model: str | None = None,
    *,
    expected_gib: float | None = None,
    model_descriptor: Mapping[str, Any] | None = None,
    device: str | None = None,
    no_mmap: bool = False,
    mlock: bool = False,
    kv_cache_gib: float | None = None,
    file_size_gib: float | None = None,
    floor_gib: float = DEFAULT_MEMORY_FLOOR_GIB,
    meminfo_path: Path | str = "/proc/meminfo",
    proc_root: Path | str = "/proc",
    exclude_pids: Iterable[int] = (),
    mem_available_gib: float | None = None,
    active_ds41_processes: Sequence[RunningDS41Process] | None = None,
) -> MemoryPreflightDecision:
    """Evaluate host memory headroom and DS41 single-server exclusivity (fail-closed)."""
    meminfo_src = str(meminfo_path) if mem_available_gib is None else "<injected>"
    try:
        estimated_gib, is_ds41_class, footprint_source = estimate_expected_footprint_gib(
            model,
            expected_gib=expected_gib,
            model_descriptor=model_descriptor,
            device=device,
            no_mmap=no_mmap,
            mlock=mlock,
            kv_cache_gib=kv_cache_gib,
            file_size_gib=file_size_gib,
        )
    except ValueError as exc:
        return MemoryPreflightDecision(
            allowed=False,
            reason_code="INVALID_EXPECTED_FOOTPRINT",
            mem_available_gib=None,
            expected_footprint_gib=0.0,
            projected_headroom_gib=None,
            floor_gib=floor_gib,
            active_ds41_pids=[],
            reason_detail=str(exc),
            model=model,
            is_ds41_class=False,
            footprint_source="invalid",
            meminfo_source=meminfo_src,
        )

    if not math.isfinite(floor_gib) or floor_gib < 0:
        return MemoryPreflightDecision(
            allowed=False,
            reason_code="INVALID_FLOOR",
            mem_available_gib=None,
            expected_footprint_gib=estimated_gib,
            projected_headroom_gib=None,
            floor_gib=floor_gib,
            active_ds41_pids=[],
            reason_detail=f"floor_gib must be finite and >= 0 (got {floor_gib!r})",
            model=model,
            is_ds41_class=is_ds41_class,
            footprint_source=footprint_source,
            meminfo_source=meminfo_src,
        )

    avail = mem_available_gib
    if avail is None:
        avail = read_mem_available_gib(meminfo_path)
    if avail is None or not math.isfinite(avail) or avail < 0:
        return MemoryPreflightDecision(
            allowed=False,
            reason_code="UNREADABLE_MEMINFO",
            mem_available_gib=None,
            expected_footprint_gib=estimated_gib,
            projected_headroom_gib=None,
            floor_gib=floor_gib,
            active_ds41_pids=[],
            reason_detail=(
                f"Cannot read valid MemAvailable from {meminfo_src}; failing closed."
            ),
            model=model,
            is_ds41_class=is_ds41_class,
            footprint_source=footprint_source,
            meminfo_source=meminfo_src,
        )

    avail_rounded = round(float(avail), 6)
    projected_headroom = round(avail_rounded - estimated_gib, 6)

    if active_ds41_processes is None:
        try:
            active_procs = detect_active_ds41_cpu_servers(
                proc_root=proc_root,
                exclude_pids=exclude_pids,
            )
        except ProcObservationError as exc:
            return MemoryPreflightDecision(
                allowed=False,
                reason_code="UNREADABLE_PROC",
                mem_available_gib=avail_rounded,
                expected_footprint_gib=estimated_gib,
                projected_headroom_gib=projected_headroom,
                floor_gib=floor_gib,
                active_ds41_pids=[],
                reason_detail=f"Cannot inspect {proc_root} for active DS41 servers: {exc}",
                model=model,
                is_ds41_class=is_ds41_class,
                footprint_source=footprint_source,
                meminfo_source=meminfo_src,
            )
    else:
        active_procs = list(active_ds41_processes)

    active_pids = [proc.pid for proc in active_procs]
    active_dicts = [proc.to_dict() for proc in active_procs]

    if is_ds41_class and active_pids:
        return MemoryPreflightDecision(
            allowed=False,
            reason_code="DS41_CONCURRENT_SERVER_ACTIVE",
            mem_available_gib=avail_rounded,
            expected_footprint_gib=estimated_gib,
            projected_headroom_gib=projected_headroom,
            floor_gib=floor_gib,
            active_ds41_pids=active_pids,
            reason_detail=(
                "At most ONE DS41-class CPU server (>=200 GiB private RAM) may run at once; "
                f"active DS41 PID(s): {active_pids}"
            ),
            model=model,
            is_ds41_class=is_ds41_class,
            footprint_source=footprint_source,
            active_ds41_processes=active_dicts,
            meminfo_source=meminfo_src,
        )

    if projected_headroom < floor_gib:
        return MemoryPreflightDecision(
            allowed=False,
            reason_code="INSUFFICIENT_HEADROOM",
            mem_available_gib=avail_rounded,
            expected_footprint_gib=estimated_gib,
            projected_headroom_gib=projected_headroom,
            floor_gib=floor_gib,
            active_ds41_pids=active_pids,
            reason_detail=(
                f"Projected MemAvailable ({projected_headroom:.2f} GiB) after "
                f"{estimated_gib:.2f} GiB load falls below {floor_gib:.2f} GiB safety floor."
            ),
            model=model,
            is_ds41_class=is_ds41_class,
            footprint_source=footprint_source,
            active_ds41_processes=active_dicts,
            meminfo_source=meminfo_src,
        )

    return MemoryPreflightDecision(
        allowed=True,
        reason_code="ALLOWED",
        mem_available_gib=avail_rounded,
        expected_footprint_gib=estimated_gib,
        projected_headroom_gib=projected_headroom,
        floor_gib=floor_gib,
        active_ds41_pids=active_pids,
        reason_detail="Host memory headroom and DS41 exclusivity checks satisfied.",
        model=model,
        is_ds41_class=is_ds41_class,
        footprint_source=footprint_source,
        active_ds41_processes=active_dicts,
        meminfo_source=meminfo_src,
    )


def enforce_memory_preflight(*args: Any, **kwargs: Any) -> MemoryPreflightDecision:
    """Evaluate memory preflight and raise HostMemoryPreflightRefusal if denied."""
    decision = evaluate_memory_preflight(*args, **kwargs)
    if not decision.allowed:
        raise HostMemoryPreflightRefusal(decision)
    return decision


def evaluate_cmdline_memory_preflight(
    cmd: Sequence[str],
    **kwargs: Any,
) -> MemoryPreflightDecision:
    """Evaluate host memory preflight for an assembled llama-server command argv."""
    model = kwargs.pop("model", None) or extract_model_arg(cmd)
    device = kwargs.pop("device", None)
    if device is None:
        device = extract_device_arg(cmd)
    no_mmap = kwargs.pop("no_mmap", False) or ("--no-mmap" in cmd)
    mlock = kwargs.pop("mlock", False) or ("--mlock" in cmd)
    return evaluate_memory_preflight(
        model,
        device=device,
        no_mmap=no_mmap,
        mlock=mlock,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Host memory & DS41 single-server preflight check "
            f"({RATIFICATION_ID})."
        )
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Target GGUF path or model name (e.g. DeepSeek-V4.1-Flash-1017-MXFP4)",
    )
    ap.add_argument(
        "--expected-gib",
        type=float,
        default=None,
        help="Explicit expected private-RAM footprint in GiB (overrides model heuristic)",
    )
    ap.add_argument(
        "--device",
        default=None,
        help="Target llama-server --device (default: CPU / none)",
    )
    ap.add_argument(
        "--no-mmap",
        action="store_true",
        help="Account for --no-mmap resident weight allocation",
    )
    ap.add_argument(
        "--mlock",
        action="store_true",
        help="Account for --mlock pinned RAM allocation",
    )
    ap.add_argument(
        "--kv-cache-gib",
        type=float,
        default=None,
        help="Optional additional KV-cache footprint in GiB",
    )
    ap.add_argument(
        "--floor-gib",
        type=float,
        default=DEFAULT_MEMORY_FLOOR_GIB,
        help=f"Minimum MemAvailable safety floor in GiB (default: {DEFAULT_MEMORY_FLOOR_GIB})",
    )
    ap.add_argument(
        "--meminfo-path",
        default="/proc/meminfo",
        help="Path to proc meminfo (default: /proc/meminfo)",
    )
    ap.add_argument(
        "--proc-root",
        default="/proc",
        help="Path to proc root (default: /proc)",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON decision",
    )
    args = ap.parse_args(argv)

    decision = evaluate_memory_preflight(
        args.model,
        expected_gib=args.expected_gib,
        device=args.device,
        no_mmap=args.no_mmap,
        mlock=args.mlock,
        kv_cache_gib=args.kv_cache_gib,
        floor_gib=args.floor_gib,
        meminfo_path=args.meminfo_path,
        proc_root=args.proc_root,
    )

    if args.json:
        print(json.dumps(decision.to_dict(), indent=2))
    else:
        print(decision.format_diagnostic())

    return 0 if decision.allowed else 2


if __name__ == "__main__":
    sys.exit(main())
