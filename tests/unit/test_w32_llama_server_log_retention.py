"""Unit tests for W-32 llama-server log retention, rotation, and audit."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import types

import pytest

from scripts.server import llama_log_retention as retention
from scripts.server import orchestrator_stack as osk


def _dt(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


def test_rotate_preserves_verbatim_content_gzip_and_uncompressed(tmp_path: Path) -> None:
    log_path = tmp_path / "llama-server-8070.log"
    payload_1 = "=== launch 2026-12-01T10:00:00Z ===\nline A\nline B\n"
    log_path.write_text(payload_1, encoding="utf-8")

    res_gz = retention.rotate_before_launch(
        log_path,
        compress=True,
        now_utc=_dt(2026, 12, 1, 10, 5, 0),
    )
    assert res_gz["rotated"] is True
    assert not log_path.exists()
    gz_path = Path(res_gz["archive_path"])
    assert gz_path.parent == tmp_path / "archive"
    assert gz_path.name == "llama-server-8070.20261201T100500Z.log.gz"
    assert gzip.decompress(gz_path.read_bytes()).decode("utf-8") == payload_1
    assert res_gz["raw_sha256"] == hashlib.sha256(payload_1.encode("utf-8")).hexdigest()
    assert res_gz["sha256"] == hashlib.sha256(gz_path.read_bytes()).hexdigest()

    payload_2 = "=== launch 2026-12-01T10:05:00Z ===\nline C\n"
    log_path.write_text(payload_2, encoding="utf-8")
    res_raw = retention.rotate_before_launch(
        log_path,
        compress=False,
        now_utc=_dt(2026, 12, 1, 10, 10, 0),
    )
    assert res_raw["rotated"] is True
    assert not log_path.exists()
    raw_path = Path(res_raw["archive_path"])
    assert raw_path.name == "llama-server-8070.20261201T101000Z.log"
    assert raw_path.read_text(encoding="utf-8") == payload_2
    assert res_raw["sha256"] == hashlib.sha256(payload_2.encode("utf-8")).hexdigest()


def test_same_second_restart_collision_safety(tmp_path: Path) -> None:
    log_path = tmp_path / "llama-server-8083.log"
    ts = _dt(2026, 12, 1, 12, 0, 0)
    archived_contents: list[tuple[Path, str]] = []

    for idx, compress in enumerate((True, True, False, True)):
        content = f"restart generation {idx}\n"
        log_path.write_text(content, encoding="utf-8")
        res = retention.rotate_before_launch(log_path, compress=compress, now_utc=ts)
        assert res["rotated"] is True
        archived_contents.append((Path(res["archive_path"]), content))

    names = [p.name for p, _ in archived_contents]
    assert names == [
        "llama-server-8083.20261201T120000Z.log.gz",
        "llama-server-8083.20261201T120000Z.1.log.gz",
        "llama-server-8083.20261201T120000Z.2.log",
        "llama-server-8083.20261201T120000Z.3.log.gz",
    ]
    assert len(set(names)) == 4
    for path, expected in archived_contents:
        if path.suffix == ".gz":
            assert gzip.decompress(path.read_bytes()).decode("utf-8") == expected
        else:
            assert path.read_text(encoding="utf-8") == expected


def test_bounded_pruning_by_generation_count_and_preserves_other_ports(tmp_path: Path) -> None:
    other_log = tmp_path / "llama-server-8083.log"
    other_log.write_text("other port log\n", encoding="utf-8")
    other_res = retention.rotate_before_launch(
        other_log, compress=False, now_utc=_dt(2026, 12, 1, 0, 0, 0)
    )
    other_archive = Path(other_res["archive_path"])

    log_path = tmp_path / "llama-server-8070.log"
    base = _dt(2026, 12, 1, 1, 0, 0)
    kept_names: list[str] = []
    for idx in range(5):
        log_path.write_text(f"gen-{idx}\n", encoding="utf-8")
        res = retention.rotate_before_launch(
            log_path,
            max_retained_generations=3,
            max_total_bytes=1024 * 1024,
            compress=False,
            now_utc=base + timedelta(minutes=idx),
        )
        assert res["rotated"] is True
        kept_names.append(Path(res["archive_path"]).name)

    remaining_8070 = sorted((tmp_path / "archive").glob("llama-server-8070.*.log"))
    assert [p.name for p in remaining_8070] == kept_names[-3:]
    assert other_archive.exists()

    # Even with max_retained_generations=0, the newest archived generation survives.
    log_path.write_text("gen-newest\n", encoding="utf-8")
    res_zero = retention.rotate_before_launch(
        log_path,
        max_retained_generations=0,
        max_total_bytes=1024 * 1024,
        compress=False,
        now_utc=base + timedelta(minutes=10),
    )
    assert res_zero["retained_generations"] == 1
    assert Path(res_zero["archive_path"]).exists()


def test_bounded_pruning_by_total_bytes_always_preserves_newest(tmp_path: Path) -> None:
    log_path = tmp_path / "llama-server-8074.log"
    base = _dt(2026, 12, 1, 2, 0, 0)
    payload_60 = "x" * 60

    for idx in range(4):
        log_path.write_text(f"{idx}:{payload_60}", encoding="utf-8")
        retention.rotate_before_launch(
            log_path,
            max_retained_generations=14,
            max_total_bytes=130,
            compress=False,
            now_utc=base + timedelta(seconds=idx),
        )
    remaining = sorted((tmp_path / "archive").glob("llama-server-8074.*.log"))
    assert len(remaining) == 2
    assert sum(p.stat().st_size for p in remaining) <= 130
    assert remaining[-1].read_text(encoding="utf-8").startswith("3:")

    # Even when a single newest archive exceeds max_total_bytes, it is preserved.
    big_payload = "z" * 500
    log_path.write_text(big_payload, encoding="utf-8")
    res_big = retention.rotate_before_launch(
        log_path,
        max_retained_generations=14,
        max_total_bytes=10,
        compress=False,
        now_utc=base + timedelta(seconds=10),
    )
    assert res_big["retained_generations"] == 1
    assert Path(res_big["archive_path"]).read_text(encoding="utf-8") == big_payload


def test_manifest_verification_and_audit_gap_detection(tmp_path: Path) -> None:
    log_8070 = tmp_path / "llama-server-8070.log"
    t0 = _dt(2026, 11, 1, 0, 0, 0)
    t1 = _dt(2026, 11, 20, 0, 0, 0)
    now = _dt(2026, 12, 1, 0, 0, 0)

    log_8070.write_text("window 1\n", encoding="utf-8")
    os.utime(log_8070, (t0.timestamp(), t0.timestamp()))
    res1 = retention.rotate_before_launch(log_8070, compress=True, now_utc=t0)
    log_8070.write_text("window 2\n", encoding="utf-8")
    os.utime(log_8070, (t1.timestamp(), t1.timestamp()))
    res2 = retention.rotate_before_launch(log_8070, compress=True, now_utc=t1)

    # Zero-byte active log on port 8080.
    zero_log = tmp_path / "llama-server-8080.log"
    zero_log.write_text("", encoding="utf-8")

    manifest_path = tmp_path / "archive" / "retention_manifest.jsonl"
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    for rec in records:
        assert rec["port"] == 8070
        assert Path(rec["archive_path"]).exists()
        assert rec["sha256"] == hashlib.sha256(Path(rec["archive_path"]).read_bytes()).hexdigest()
        assert rec["bytes"] == Path(rec["archive_path"]).stat().st_size
        assert rec["rotated_at_utc"]
        assert rec["previous_mtime_utc"]

    report = retention.audit_log_retention(tmp_path, max_gap_days=7, now_utc=now)
    assert report["healthy"] is False
    assert report["manifest_verification"]["verified"] == 2
    assert report["manifest_verification"]["sha256_mismatches"] == []
    assert [z["port"] for z in report["zero_byte_logs"]] == [8080]
    gap_types = {(g["port"], g["gap_type"]) for g in report["missing_window_gaps"]}
    assert (8070, "inter_window_gap") in gap_types
    assert (8070, "stale_tail_gap") in gap_types

    # Tamper with an archive file and ensure SHA-256 verification catches it.
    Path(res1["archive_path"]).write_bytes(b"corrupted bytes")
    tampered = retention.audit_log_retention(tmp_path, max_gap_days=7, now_utc=now)
    assert len(tampered["manifest_verification"]["sha256_mismatches"]) == 1
    assert tampered["manifest_verification"]["sha256_mismatches"][0]["archive_path"] == res1["archive_path"]
    assert Path(res2["archive_path"]).exists()


def test_audit_is_read_only_and_accepts_pruned_history(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty_logs = tmp_path / "readonly_probe"
    empty_logs.mkdir()
    (empty_logs / "llama-server-8070.log").write_text("healthy line\n", encoding="utf-8")

    rc = retention.main(["--audit", str(empty_logs), "--max-gap-days", "7"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["healthy"] is True
    assert payload["archive_dir_exists"] is False
    assert not (empty_logs / "archive").exists()

    # Rotate 3 times keeping max 1 generation; audit must stay healthy despite 2 pruned entries.
    log_path = tmp_path / "pruned_ok" / "llama-server-8070.log"
    log_path.parent.mkdir()
    t = _dt(2026, 12, 1, 18, 0, 0)
    for idx in range(3):
        log_path.write_text(f"segment {idx}\n", encoding="utf-8")
        retention.rotate_before_launch(
            log_path,
            max_retained_generations=1,
            compress=True,
            now_utc=t + timedelta(minutes=idx),
        )
    report = retention.audit_log_retention(log_path.parent, max_gap_days=7, now_utc=t + timedelta(hours=1))
    assert report["healthy"] is True
    assert report["manifest_verification"]["verified"] == 1
    assert report["manifest_verification"]["pruned_expected"] == 2
    assert report["manifest_verification"]["missing_unexpected"] == []


def test_never_rotates_active_log_held_by_live_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_path = tmp_path / "llama-server-8070.log"
    log_path.write_text("live process writing here\n", encoding="utf-8")
    monkeypatch.setattr(retention, "_find_pids_with_log_open", lambda _p: [987654])

    res = retention.rotate_before_launch(log_path)
    assert res["rotated"] is False
    assert res["reason"] == "live_process_active"
    assert res["pids"] == [987654]
    assert log_path.read_text(encoding="utf-8") == "live process writing here\n"
    assert not (tmp_path / "archive").exists()


def test_fail_open_on_unwritable_archive_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log_path = tmp_path / "llama-server-8070.log"
    original = "prior log bytes\n"
    log_path.write_text(original, encoding="utf-8")
    # Blocking archive path with a regular file simulates an unwritable archive dir
    # reliably even under container/root-like permissions.
    (tmp_path / "archive").write_text("not a directory", encoding="utf-8")

    res = retention.rotate_before_launch(log_path)
    assert res["rotated"] is False
    assert res["reason"] == "error"
    assert log_path.read_text(encoding="utf-8") == original
    assert "[log-retention]" in capsys.readouterr().err


def test_orchestrator_stack_wiring_rotates_before_reopening_llama_server_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn_events: list[tuple[str, bool]] = []
    log_file = tmp_path / "llama-server-8070.log"
    pre_restart_text = "=== launch old ===\nold llama output\n"
    log_file.write_text(pre_restart_text, encoding="utf-8")

    def fake_popen(argv, **kwargs):
        # By the time Popen runs, the previous log must already be archived.
        archived = list((tmp_path / "archive").glob("llama-server-8070.*.log.gz"))
        spawn_events.append((str(argv[0]), len(archived) == 1))
        log = kwargs["stdout"]
        log.write("new llama output\n")
        log.flush()
        return types.SimpleNamespace(pid=5151)

    monkeypatch.setattr(osk.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        osk,
        "build_server_command",
        lambda *a, **k: ["/k/bin/llama-server", "-m", "/m/fake.gguf", "--port", "8070"],
    )
    monkeypatch.setattr(osk, "_bench_guarded_numa_prefix", lambda *a, **k: ["numactl", "--interleave=all"])
    monkeypatch.setattr(osk, "_write_llama_marker", lambda *a, **k: None)
    monkeypatch.setattr(osk, "wait_for_health", lambda port, timeout=0: True)
    monkeypatch.setattr(osk, "_post_health_affinity_gate", lambda *a, **k: True)
    monkeypatch.setattr(osk, "pre_evict_nodes", lambda gib, **kw: (True, "faked"))
    monkeypatch.setattr(osk, "placement_summary", lambda pid: "faked")
    monkeypatch.setattr(osk, "LOG_DIR", tmp_path)
    monkeypatch.setattr(osk, "_stack_prior_runtime_overrides", lambda role: (None, []))
    monkeypatch.setattr(osk, "_stack_prior_launch", lambda role: ({"model_path": "/m/fake.gguf"}, {}))
    monkeypatch.setattr(osk, "_apply_runtime_requirements_env", lambda *a, **k: None)

    model = types.SimpleNamespace(name="fake-model", full_path="/m/fake.gguf")
    registry = types.SimpleNamespace(get_role=lambda r: types.SimpleNamespace(model=model, name=r))

    info = osk.start_server(8070, ["frontdoor"], registry, skip_memory_preflight=True)
    assert info is not None
    assert spawn_events == [("numactl", True)]

    archived = list((tmp_path / "archive").glob("llama-server-8070.*.log.gz"))
    assert len(archived) == 1
    assert gzip.decompress(archived[0].read_bytes()).decode("utf-8") == pre_restart_text
    active_text = log_file.read_text(encoding="utf-8")
    assert "new llama output" in active_text
    assert "old llama output" not in active_text


def test_orchestrator_stack_start_server_fails_open_if_rotation_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "llama-server-8070.log"
    log_file.write_text("existing bytes\n", encoding="utf-8")

    monkeypatch.setattr(
        retention,
        "rotate_before_launch",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("unexpected archive failure")),
    )
    monkeypatch.setattr(
        osk.subprocess,
        "Popen",
        lambda argv, **kwargs: (kwargs["stdout"].write("started anyway\n"), types.SimpleNamespace(pid=6161))[1],
    )
    monkeypatch.setattr(
        osk,
        "build_server_command",
        lambda *a, **k: ["/k/bin/llama-server", "-m", "/m/fake.gguf", "--port", "8070"],
    )
    monkeypatch.setattr(osk, "_bench_guarded_numa_prefix", lambda *a, **k: ["numactl", "--interleave=all"])
    monkeypatch.setattr(osk, "_write_llama_marker", lambda *a, **k: None)
    monkeypatch.setattr(osk, "wait_for_health", lambda port, timeout=0: True)
    monkeypatch.setattr(osk, "_post_health_affinity_gate", lambda *a, **k: True)
    monkeypatch.setattr(osk, "pre_evict_nodes", lambda gib, **kw: (True, "faked"))
    monkeypatch.setattr(osk, "placement_summary", lambda pid: "faked")
    monkeypatch.setattr(osk, "LOG_DIR", tmp_path)
    monkeypatch.setattr(osk, "_stack_prior_runtime_overrides", lambda role: (None, []))
    monkeypatch.setattr(osk, "_stack_prior_launch", lambda role: ({"model_path": "/m/fake.gguf"}, {}))
    monkeypatch.setattr(osk, "_apply_runtime_requirements_env", lambda *a, **k: None)

    model = types.SimpleNamespace(name="fake-model", full_path="/m/fake.gguf")
    registry = types.SimpleNamespace(get_role=lambda r: types.SimpleNamespace(model=model, name=r))

    info = osk.start_server(8070, ["frontdoor"], registry, skip_memory_preflight=True)
    assert info is not None
    assert "[WARN] Failed to rotate log" in capsys.readouterr().out
    text = log_file.read_text(encoding="utf-8")
    assert "existing bytes" in text
    assert "started anyway" in text
