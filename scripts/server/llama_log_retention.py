#!/usr/bin/env python3
"""Bounded, zero-clobber log retention and audit for stack-managed llama-server logs.

Before a new ``llama-server`` starts on a port, :func:`rotate_before_launch`
atomically archives any existing non-empty ``<log_dir>/llama-server-<port>.log``
into ``<log_dir>/archive/llama-server-<port>.<UTC_YYYYMMDDTHHMMSSZ>[.<N>].log[.gz]``,
appends an integrity record to ``<log_dir>/archive/retention_manifest.jsonl``,
and prunes only archived generations for that log stem beyond
``max_retained_generations`` or ``max_total_bytes`` (oldest-first, always
preserving at least the newest archived generation).

Active logs of live processes are never deleted or truncated, and all rotation
errors fail open with a warning so server launch is never blocked by log
retention issues.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import errno
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETAINED_GENERATIONS = 14
DEFAULT_MAX_TOTAL_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_GAP_DAYS = 7
MANIFEST_FILENAME = "retention_manifest.jsonl"
MANIFEST_SCHEMA = "epyc.llama_log_retention.manifest.v1"
AUDIT_SCHEMA = "epyc.llama_log_retention.audit.v1"

_CHUNK_BYTES = 1024 * 1024
_PORT_SUFFIX_RE = re.compile(r"-(\d+)$")
_LLAMA_ACTIVE_LOG_RE = re.compile(r"^llama-server-(\d+)\.log$")
_ARCHIVE_NAME_RE = re.compile(
    r"^(?P<stem>.+)\.(?P<ts>\d{8}T\d{6}Z)(?:\.(?P<seq>\d+))?(?P<ext>\.log(?:\.gz)?)$"
)
_LAUNCH_BANNER_RE = re.compile(r"^=== launch (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)\b")


@dataclass(frozen=True)
class _ArchiveGeneration:
    path: Path
    stem: str
    ts_slug: str
    ts_utc: datetime
    seq: int
    size: int
    mtime: float
    compressed: bool


def _warn(message: str) -> None:
    line = f"[log-retention] {message}"
    print(line, file=sys.stderr)
    logger.warning(line)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(value: str) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_ts_slug(ts_slug: str) -> datetime:
    return datetime.strptime(ts_slug, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def _extract_port(stem: str) -> int | None:
    match = _PORT_SUFFIX_RE.search(stem)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _sha256_gzip_payload(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with gzip.open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _find_pids_with_log_open(log_path: Path) -> list[int]:
    """Return non-self live PIDs whose stdout/stderr points at ``log_path``."""
    try:
        target = log_path.resolve()
    except OSError:
        return []

    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []

    self_pid = os.getpid()
    owners: list[int] = []
    try:
        entries = list(os.scandir(proc_root))
    except OSError:
        return []

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == self_pid:
            continue
        for fd_name in ("1", "2"):
            fd_path = f"/proc/{pid}/fd/{fd_name}"
            try:
                resolved = Path(os.readlink(fd_path)).resolve()
            except OSError:
                continue
            if resolved == target:
                owners.append(pid)
                break
    return sorted(owners)


def _list_stem_generations(archive_dir: Path, stem: str) -> list[_ArchiveGeneration]:
    """Return archived generations for ``stem`` sorted oldest-first."""
    if not archive_dir.is_dir():
        return []
    generations: list[_ArchiveGeneration] = []
    for item in archive_dir.iterdir():
        if not item.is_file():
            continue
        match = _ARCHIVE_NAME_RE.match(item.name)
        if not match or match.group("stem") != stem:
            continue
        ts_slug = match.group("ts")
        seq = int(match.group("seq") or 0)
        ext = match.group("ext")
        try:
            st = item.stat()
            ts_utc = _parse_ts_slug(ts_slug)
        except (OSError, ValueError):
            continue
        generations.append(
            _ArchiveGeneration(
                path=item,
                stem=stem,
                ts_slug=ts_slug,
                ts_utc=ts_utc,
                seq=seq,
                size=st.st_size,
                mtime=st.st_mtime,
                compressed=(ext == ".log.gz"),
            )
        )
    generations.sort(key=lambda g: (g.ts_slug, g.seq, g.mtime, g.path.name))
    return generations


def _stage_archive_payload(
    log_path: Path,
    archive_dir: Path,
    *,
    compress: bool,
    source_mtime: float,
) -> tuple[Path, str, int, str, int]:
    """Copy or gzip ``log_path`` to a synced temp file inside ``archive_dir``."""
    raw_hash = hashlib.sha256()
    raw_bytes = 0
    fd, raw_tmp = tempfile.mkstemp(
        dir=str(archive_dir),
        prefix=f".{log_path.stem}.",
        suffix=".tmp",
    )
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as tmp_fh:
            with open(log_path, "rb") as src_fh:
                if compress:
                    with gzip.GzipFile(
                        fileobj=tmp_fh,
                        mode="wb",
                        mtime=int(source_mtime),
                    ) as gz_fh:
                        while True:
                            chunk = src_fh.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            raw_hash.update(chunk)
                            raw_bytes += len(chunk)
                            gz_fh.write(chunk)
                else:
                    while True:
                        chunk = src_fh.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        raw_hash.update(chunk)
                        raw_bytes += len(chunk)
                        tmp_fh.write(chunk)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        if compress:
            archive_sha256, archive_bytes = _sha256_file(tmp_path)
        else:
            archive_sha256, archive_bytes = raw_hash.hexdigest(), raw_bytes
        return tmp_path, archive_sha256, archive_bytes, raw_hash.hexdigest(), raw_bytes
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _place_collision_free(
    tmp_path: Path,
    archive_dir: Path,
    stem: str,
    ts_slug: str,
    *,
    compress: bool,
) -> Path:
    """Atomically place ``tmp_path`` into a unique timestamped archive slot."""
    ext = ".log.gz" if compress else ".log"
    seq = 0
    while True:
        seq_part = "" if seq == 0 else f".{seq}"
        conflict = any(
            (archive_dir / f"{stem}.{ts_slug}{seq_part}{cand_ext}").exists()
            for cand_ext in (".log", ".log.gz")
        )
        if conflict:
            seq += 1
            continue
        dest = archive_dir / f"{stem}.{ts_slug}{seq_part}{ext}"
        try:
            os.link(tmp_path, dest)
            tmp_path.unlink(missing_ok=True)
            return dest
        except FileExistsError:
            seq += 1
            continue
        except OSError as exc:
            if exc.errno in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EACCES):
                os.replace(tmp_path, dest)
                return dest
            raise


def _prune_old_generations(
    archive_dir: Path,
    stem: str,
    *,
    max_retained_generations: int,
    max_total_bytes: int,
) -> tuple[list[str], int, int]:
    """Prune oldest archived generations for ``stem`` while keeping newest >= 1."""
    generations = _list_stem_generations(archive_dir, stem)
    total_bytes = sum(g.size for g in generations)
    pruned: list[str] = []

    while len(generations) > 1 and (
        len(generations) > max_retained_generations or total_bytes > max_total_bytes
    ):
        oldest = generations.pop(0)
        try:
            oldest.path.unlink()
            total_bytes -= oldest.size
            pruned.append(str(oldest.path))
        except OSError as exc:
            _warn(f"failed to prune archive {oldest.path}: {exc!r}")
            break

    return pruned, len(generations), total_bytes


def rotate_before_launch(
    log_path: str | Path,
    *,
    max_retained_generations: int = DEFAULT_MAX_RETAINED_GENERATIONS,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    compress: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Atomically archive a non-empty ``llama-server`` log before a new launch.

    Args:
        log_path: Active log file path (typically ``logs/llama-server-<port>.log``).
        max_retained_generations: Max archived generations to retain per log stem.
        max_total_bytes: Max total archived bytes to retain per log stem.
        compress: Whether to gzip archived logs (``.log.gz`` vs ``.log``).
        now_utc: Optional timestamp override (UTC) for deterministic testing.

    Returns:
        Structured summary dictionary describing whether rotation occurred.
    """
    path = Path(log_path)
    try:
        if not path.exists():
            return {"rotated": False, "reason": "not_found", "log_path": str(path)}
        if not path.is_file():
            return {"rotated": False, "reason": "not_regular_file", "log_path": str(path)}
        st = path.stat()
    except OSError as exc:
        _warn(f"failed to stat {path}: {exc!r}")
        return {"rotated": False, "reason": "error", "error": repr(exc), "log_path": str(path)}

    if st.st_size == 0:
        return {"rotated": False, "reason": "empty", "log_path": str(path)}

    active_pids = _find_pids_with_log_open(path)
    if active_pids:
        _warn(f"refusing to rotate {path}: open by active pid(s) {active_pids}")
        return {
            "rotated": False,
            "reason": "live_process_active",
            "pids": active_pids,
            "log_path": str(path),
        }

    archive_dir = path.parent / "archive"
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    ts_slug = now.strftime("%Y%m%dT%H%M%SZ")
    rotated_at_utc = _format_utc(now)
    previous_mtime_utc = _format_utc(datetime.fromtimestamp(st.st_mtime, timezone.utc))
    stem = path.stem
    port = _extract_port(stem)

    tmp_path: Path | None = None
    dest: Path | None = None
    try:
        archive_dir.mkdir(parents=True, exist_ok=True)
        tmp_path, archive_sha256, archive_bytes, raw_sha256, raw_bytes = _stage_archive_payload(
            path,
            archive_dir,
            compress=compress,
            source_mtime=st.st_mtime,
        )
        dest = _place_collision_free(tmp_path, archive_dir, stem, ts_slug, compress=compress)
        tmp_path = None
        try:
            path.unlink()
        except OSError:
            # Do not leave an orphan archive if the active file could not be rotated out.
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    except OSError as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        _warn(f"fail-open rotation error for {path}: {exc!r}")
        return {"rotated": False, "reason": "error", "error": repr(exc), "log_path": str(path)}

    pruned, retained_generations, retained_bytes = _prune_old_generations(
        archive_dir,
        stem,
        max_retained_generations=max_retained_generations,
        max_total_bytes=max_total_bytes,
    )

    manifest_entry: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "port": port,
        "source_path": str(path),
        "archive_path": str(dest),
        "archive_name": dest.name,
        "sha256": archive_sha256,
        "bytes": archive_bytes,
        "raw_sha256": raw_sha256,
        "raw_bytes": raw_bytes,
        "compressed": bool(compress),
        "rotated_at_utc": rotated_at_utc,
        "previous_mtime_utc": previous_mtime_utc,
        "pruned_archives": pruned,
    }
    manifest_written = True
    manifest_path = archive_dir / MANIFEST_FILENAME
    try:
        with open(manifest_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(manifest_entry, sort_keys=True) + "\n")
            mf.flush()
            os.fsync(mf.fileno())
    except OSError as exc:
        manifest_written = False
        _warn(f"failed to append retention manifest {manifest_path}: {exc!r}")

    return {
        "rotated": True,
        "port": port,
        "log_path": str(path),
        "archive_path": str(dest),
        "sha256": archive_sha256,
        "bytes": archive_bytes,
        "raw_sha256": raw_sha256,
        "raw_bytes": raw_bytes,
        "compressed": bool(compress),
        "rotated_at_utc": rotated_at_utc,
        "previous_mtime_utc": previous_mtime_utc,
        "pruned": pruned,
        "retained_generations": retained_generations,
        "retained_bytes": retained_bytes,
        "manifest_written": manifest_written,
    }


def _scan_launch_banners(log_path: Path) -> tuple[int, datetime | None, datetime | None]:
    """Count ``=== launch <ISO> ... ===`` banners and return first/last UTC timestamps."""
    count = 0
    first_ts: datetime | None = None
    last_ts: datetime | None = None
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.startswith("=== launch "):
                    continue
                count += 1
                match = _LAUNCH_BANNER_RE.match(line)
                if match:
                    parsed = _parse_utc(match.group(1))
                    if parsed is not None:
                        if first_ts is None or parsed < first_ts:
                            first_ts = parsed
                        if last_ts is None or parsed > last_ts:
                            last_ts = parsed
    except OSError:
        pass
    return count, first_ts, last_ts


def _verify_manifest(
    archive_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Read and verify ``retention_manifest.jsonl`` without mutating anything."""
    manifest_path = archive_dir / MANIFEST_FILENAME
    summary: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "exists": manifest_path.is_file(),
        "entries_total": 0,
        "verified": 0,
        "pruned_expected": 0,
        "sha256_mismatches": [],
        "missing_unexpected": [],
        "malformed_lines": [],
    }
    by_archive_name: dict[str, dict[str, Any]] = {}
    if not manifest_path.is_file():
        return summary, by_archive_name

    entries: list[dict[str, Any]] = []
    known_pruned: set[str] = set()
    try:
        raw_lines = manifest_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        summary["malformed_lines"].append({"line": 0, "error": repr(exc)})
        return summary, by_archive_name

    for idx, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError as exc:
            summary["malformed_lines"].append({"line": idx, "error": str(exc)})
            continue
        if not isinstance(entry, dict):
            summary["malformed_lines"].append({"line": idx, "error": "expected JSON object"})
            continue
        entries.append(entry)
        for p in entry.get("pruned_archives") or ():
            known_pruned.add(str(p))
            known_pruned.add(Path(str(p)).name)
        name = entry.get("archive_name") or Path(str(entry.get("archive_path", ""))).name
        if name:
            by_archive_name[name] = entry

    summary["entries_total"] = len(entries)
    for entry in entries:
        raw_path = str(entry.get("archive_path") or "")
        name = str(entry.get("archive_name") or Path(raw_path).name)
        candidate = Path(raw_path)
        if not candidate.is_file() and name:
            alt = archive_dir / name
            if alt.is_file():
                candidate = alt

        if not candidate.is_file():
            if raw_path in known_pruned or name in known_pruned:
                summary["pruned_expected"] += 1
            else:
                summary["missing_unexpected"].append(
                    {"archive_path": raw_path, "port": entry.get("port")}
                )
            continue

        try:
            actual_sha, actual_bytes = _sha256_file(candidate)
        except OSError as exc:
            summary["sha256_mismatches"].append(
                {"archive_path": str(candidate), "error": repr(exc)}
            )
            continue

        expected_sha = entry.get("sha256")
        expected_bytes = entry.get("bytes")
        mismatch_reasons: list[str] = []
        if expected_sha and actual_sha != expected_sha:
            mismatch_reasons.append(f"sha256 {actual_sha} != {expected_sha}")
        if expected_bytes is not None and actual_bytes != expected_bytes:
            mismatch_reasons.append(f"bytes {actual_bytes} != {expected_bytes}")

        if entry.get("compressed") and entry.get("raw_sha256"):
            try:
                raw_sha, raw_bytes = _sha256_gzip_payload(candidate)
                if raw_sha != entry["raw_sha256"]:
                    mismatch_reasons.append(
                        f"raw_sha256 {raw_sha} != {entry['raw_sha256']}"
                    )
                if entry.get("raw_bytes") is not None and raw_bytes != entry["raw_bytes"]:
                    mismatch_reasons.append(
                        f"raw_bytes {raw_bytes} != {entry['raw_bytes']}"
                    )
            except (OSError, EOFError, gzip.BadGzipFile) as exc:
                mismatch_reasons.append(f"gzip_corrupt: {exc!r}")

        if mismatch_reasons:
            summary["sha256_mismatches"].append(
                {
                    "archive_path": str(candidate),
                    "port": entry.get("port"),
                    "reasons": mismatch_reasons,
                }
            )
        else:
            summary["verified"] += 1

    return summary, by_archive_name


def audit_log_retention(
    log_dir: str | Path,
    *,
    max_gap_days: int = DEFAULT_MAX_GAP_DAYS,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Scan ``log_dir`` and ``log_dir/archive`` (read-only) for retention health.

    Detects zero-byte active logs, missing-window gaps exceeding ``max_gap_days``,
    unrotated multi-launch active logs, and manifest SHA-256 integrity failures.
    """
    base_dir = Path(log_dir)
    archive_dir = base_dir / "archive"
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    max_gap = timedelta(days=max_gap_days)

    active_by_port: dict[int, Path] = {}
    if base_dir.is_dir():
        for item in sorted(base_dir.iterdir()):
            if not item.is_file():
                continue
            m = _LLAMA_ACTIVE_LOG_RE.match(item.name)
            if m:
                active_by_port[int(m.group(1))] = item

    archived_by_port: dict[int, list[_ArchiveGeneration]] = {}
    if archive_dir.is_dir():
        for item in sorted(archive_dir.iterdir()):
            if not item.is_file():
                continue
            m = _ARCHIVE_NAME_RE.match(item.name)
            if not m:
                continue
            active_match = re.match(r"^llama-server-(\d+)$", m.group("stem"))
            if not active_match:
                continue
            port = int(active_match.group(1))
            try:
                st = item.stat()
                ts_utc = _parse_ts_slug(m.group("ts"))
            except (OSError, ValueError):
                continue
            archived_by_port.setdefault(port, []).append(
                _ArchiveGeneration(
                    path=item,
                    stem=m.group("stem"),
                    ts_slug=m.group("ts"),
                    ts_utc=ts_utc,
                    seq=int(m.group("seq") or 0),
                    size=st.st_size,
                    mtime=st.st_mtime,
                    compressed=(m.group("ext") == ".log.gz"),
                )
            )
    for gens in archived_by_port.values():
        gens.sort(key=lambda g: (g.ts_slug, g.seq, g.mtime, g.path.name))

    manifest_summary, manifest_by_name = _verify_manifest(archive_dir)
    all_ports = sorted(set(active_by_port) | set(archived_by_port))

    zero_byte_logs: list[dict[str, Any]] = []
    missing_window_gaps: list[dict[str, Any]] = []
    ports_report: dict[str, Any] = {}
    total_active_bytes = 0
    total_archive_bytes = 0

    for port in all_ports:
        active_path = active_by_port.get(port)
        gens = archived_by_port.get(port, [])
        active_bytes = 0
        active_mtime_dt: datetime | None = None
        zero_byte = False
        banner_count = 0
        first_banner_dt: datetime | None = None
        last_banner_dt: datetime | None = None

        if active_path is not None:
            try:
                st = active_path.stat()
                active_bytes = st.st_size
                total_active_bytes += active_bytes
                active_mtime_dt = datetime.fromtimestamp(st.st_mtime, timezone.utc)
                zero_byte = active_bytes == 0
                if zero_byte:
                    zero_byte_logs.append({"port": port, "path": str(active_path)})
                elif active_bytes > 0:
                    banner_count, first_banner_dt, last_banner_dt = _scan_launch_banners(
                        active_path
                    )
            except OSError:
                pass

        archive_bytes = sum(g.size for g in gens)
        total_archive_bytes += archive_bytes

        timeline: list[datetime] = []
        for g in gens:
            timeline.append(g.ts_utc)
            m_entry = manifest_by_name.get(g.path.name)
            if m_entry:
                prev_dt = _parse_utc(str(m_entry.get("previous_mtime_utc") or ""))
                if prev_dt is not None:
                    timeline.append(prev_dt)
        if active_path is not None and not zero_byte:
            if first_banner_dt is not None:
                timeline.append(first_banner_dt)
            if last_banner_dt is not None:
                timeline.append(last_banner_dt)
            if active_mtime_dt is not None:
                timeline.append(active_mtime_dt)

        timeline = sorted(set(timeline))
        port_gaps: list[dict[str, Any]] = []
        for prev_dt, next_dt in zip(timeline, timeline[1:]):
            delta = next_dt - prev_dt
            if delta > max_gap:
                gap_rec = {
                    "port": port,
                    "gap_type": "inter_window_gap",
                    "gap_start_utc": _format_utc(prev_dt),
                    "gap_end_utc": _format_utc(next_dt),
                    "gap_days": round(delta.total_seconds() / 86400.0, 4),
                }
                port_gaps.append(gap_rec)
                missing_window_gaps.append(gap_rec)

        newest_dt = timeline[-1] if timeline else None
        oldest_dt = timeline[0] if timeline else None
        if newest_dt is not None and (now - newest_dt) > max_gap:
            tail_delta = now - newest_dt
            gap_rec = {
                "port": port,
                "gap_type": "stale_tail_gap",
                "gap_start_utc": _format_utc(newest_dt),
                "gap_end_utc": _format_utc(now),
                "gap_days": round(tail_delta.total_seconds() / 86400.0, 4),
            }
            port_gaps.append(gap_rec)
            missing_window_gaps.append(gap_rec)

        ports_report[str(port)] = {
            "port": port,
            "active_log": str(active_path) if active_path else None,
            "active_bytes": active_bytes,
            "active_mtime_utc": _format_utc(active_mtime_dt) if active_mtime_dt else None,
            "zero_byte_truncation": zero_byte,
            "launch_banner_count": banner_count,
            "unrotated_multi_launch": bool(banner_count > 1 and len(gens) == 0),
            "archive_generations": len(gens),
            "archive_bytes": archive_bytes,
            "oldest_observed_utc": _format_utc(oldest_dt) if oldest_dt else None,
            "newest_observed_utc": _format_utc(newest_dt) if newest_dt else None,
            "gaps": port_gaps,
        }

    healthy = (
        len(zero_byte_logs) == 0
        and len(missing_window_gaps) == 0
        and len(manifest_summary["sha256_mismatches"]) == 0
        and len(manifest_summary["missing_unexpected"]) == 0
        and len(manifest_summary["malformed_lines"]) == 0
    )

    return {
        "schema": AUDIT_SCHEMA,
        "audited_at_utc": _format_utc(now),
        "log_dir": str(base_dir),
        "archive_dir": str(archive_dir),
        "archive_dir_exists": archive_dir.is_dir(),
        "max_gap_days": max_gap_days,
        "ports_discovered": all_ports,
        "port_count": len(all_ports),
        "total_active_bytes": total_active_bytes,
        "total_archive_bytes": total_archive_bytes,
        "zero_byte_logs": zero_byte_logs,
        "missing_window_gaps": missing_window_gaps,
        "manifest_verification": manifest_summary,
        "ports": ports_report,
        "healthy": healthy,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-clobber llama-server log retention manager and read-only audit."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--audit",
        metavar="LOG_DIR",
        help="Read-only retention audit of LOG_DIR and LOG_DIR/archive.",
    )
    mode.add_argument(
        "--rotate",
        metavar="LOG_PATH",
        help="Atomically archive LOG_PATH before a new server launch.",
    )
    parser.add_argument(
        "--max-gap-days",
        type=int,
        default=DEFAULT_MAX_GAP_DAYS,
        help=f"Maximum allowed coverage gap in days for --audit (default: {DEFAULT_MAX_GAP_DAYS}).",
    )
    parser.add_argument(
        "--max-generations",
        type=int,
        default=DEFAULT_MAX_RETAINED_GENERATIONS,
        help=f"Max archived generations per log for --rotate (default: {DEFAULT_MAX_RETAINED_GENERATIONS}).",
    )
    parser.add_argument(
        "--max-total-bytes",
        type=int,
        default=DEFAULT_MAX_TOTAL_BYTES,
        help=f"Max total archived bytes per log for --rotate (default: {DEFAULT_MAX_TOTAL_BYTES}).",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Store uncompressed .log archives instead of .log.gz during --rotate.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if --audit reports unhealthy retention state.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.audit:
        report = audit_log_retention(args.audit, max_gap_days=args.max_gap_days)
        print(json.dumps(report, indent=2, sort_keys=True))
        if args.strict and not report["healthy"]:
            return 1
        return 0

    result = rotate_before_launch(
        args.rotate,
        max_retained_generations=args.max_generations,
        max_total_bytes=args.max_total_bytes,
        compress=not args.no_compress,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
