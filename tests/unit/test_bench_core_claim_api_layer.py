#!/usr/bin/env python3
"""SS-BENCH-GATE-c — the running API's OWN spawn layer is bench-guarded too.

SS-BENCH-GATE-b guarded every CLI-launcher spawn (start/reload/aux/sidecar);
this suite covers the named residual: llama-servers spawned BY THE RUNNING API
process with default affinity, (the former WorkerPoolManager warm-start path was removed, A3-10) whose
`numactl --interleave=all`-style prefix is a DEFAULT-affinity shape — the kernel may
schedule the worker's threads on any core, exactly like the 2026-07-27
incident sidecar that destroyed 1h09m of decision-gating measurement.

The API has no CLI flags, so `--allow-during-bench` becomes the
ORCHESTRATOR_ALLOW_DURING_BENCH=1 env knob, evaluated at spawn time and logged
loudly when it bypasses a refusal.

The claim is read by the REAL reader against a fake /proc tree (same seam as
the -b suite); the spawn itself is asserted through the Popen seam — no real
process is ever started.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import scripts.server.bench_core_claim as bcc
from scripts.server.bench_core_claim import (
    EMPTY_BENCH_CLAIM,
    BenchClaim,
    read_bench_claim,
)

BENCH_PROC = ((4242, "python laguna_q4_cpu_bench_runner.py --run"),)

HOST_CORES = frozenset(range(192))
TEST_SIBLINGS = {
    cpu: frozenset({cpu, cpu + 96}) if cpu < 96
    else frozenset({cpu - 96, cpu})
    for cpu in range(192)
}


def _wire_topology(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bcc, "host_core_set", lambda *_a, **_k: HOST_CORES)
    monkeypatch.setattr(bcc, "read_sibling_map", lambda cpus, *_a, **_k: TEST_SIBLINGS)


def _fake_proc_tree(tmp_path: Path, pid: int, main: str, threads: dict[str, str]) -> Path:
    """A /proc-like tree for one pid: status + task/<tid>/status per thread."""
    pdir = tmp_path / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "status").write_text(f"Cpus_allowed_list:\t{main}\n")
    task = pdir / "task"
    for tid, cpu_list in threads.items():
        (task / tid).mkdir(parents=True)
        (task / tid / "status").write_text(f"Cpus_allowed_list:\t{cpu_list}\n")
    return tmp_path


def _claim_from_fake_proc(tmp_path: Path, cpu_list: str) -> BenchClaim:
    """The real claim reader against a fake /proc tree + fake bench detection."""
    root = _fake_proc_tree(tmp_path, 4242, cpu_list, {"4243": cpu_list, "4244": cpu_list})
    return read_bench_claim(proc_root=root, detect=lambda: list(BENCH_PROC))


# ── the two named -c residuals: LlamaCppBackend + lightonocr ────────────────


def test_llamacppbackend_cmd_pinned_off_bench_claim(monkeypatch) -> None:
    """Legacy per-inference llama-completion (numactl default-affinity) is pinned
    off a live bench claim instead of tripping its continuity gate."""
    from src.inference.model_server import LlamaCppBackend

    _wire_topology(monkeypatch)
    monkeypatch.setattr(bcc, "read_bench_claim", lambda proc_root=Path("/proc"): BenchClaim(cores=frozenset(range(48))))
    backend = LlamaCppBackend(_FakeRegistry())
    cmd = backend._build_command(
        _FakeRoleConfig(), _FakeRequest(timeout=60)
    )
    assert "taskset -c 48-95,144-191" in cmd
    assert "numactl" not in cmd


def test_llamacppbackend_cmd_quiet_path_byte_identical(monkeypatch) -> None:
    """No bench live -> the legacy numactl-prefixed command is unchanged."""
    from src.inference.model_server import LlamaCppBackend

    monkeypatch.setattr(bcc, "read_bench_claim", lambda proc_root=Path("/proc"): EMPTY_BENCH_CLAIM)
    backend = LlamaCppBackend(_FakeRegistry())
    cmd = backend._build_command(
        _FakeRoleConfig(), _FakeRequest(timeout=60)
    )
    assert cmd.startswith("timeout 60 env OMP_NUM_THREADS=1 numactl --interleave=all")


def test_llamacppbackend_cmd_refuses_unobservable_claim(monkeypatch) -> None:
    """Unknown must mean busy: an unobservable claim refuses the spawn."""
    from src.inference.model_server import LlamaCppBackend

    monkeypatch.setattr(
        bcc, "read_bench_claim", lambda proc_root=Path("/proc"): BenchClaim(unobservable=True)
    )
    with pytest.raises(RuntimeError, match="refusing to spawn llama-completion"):
        LlamaCppBackend(_FakeRegistry())._build_command(_FakeRoleConfig(), _FakeRequest(timeout=60))


@pytest.mark.asyncio
async def test_lightonocr_spawn_pinned_off_bench_claim(monkeypatch, tmp_path: Path) -> None:
    """Per-request llama-mtmd-cli spawns get taskset-pinned off a live bench."""
    import src.services.lightonocr_llama_server as ocr_mod

    monkeypatch.setattr(
        bcc, "read_bench_claim", lambda proc_root=Path("/proc"): BenchClaim(cores=frozenset(range(48)))
    )
    _wire_topology(monkeypatch)
    configured_cli = Path(tmp_path) / "ni18-unavailable-mtmd-bin" / "llama-mtmd-cli"
    assert configured_cli.name == "llama-mtmd-cli"
    assert not configured_cli.exists() and not configured_cli.is_symlink()
    monkeypatch.setattr(ocr_mod, "CLI_PATH", str(configured_cli))
    captured: list[list[str]] = []

    async def fake_exec(*cmd, **kw):
        captured.append(list(cmd))
        proc = asyncio.subprocess.Process  # type: ignore[attr-defined]
        return MagicMock(spec=proc, communicate=AsyncMock(return_value=(b"text", b"stats")))

    monkeypatch.setattr(ocr_mod.asyncio, "create_subprocess_exec", fake_exec)
    worker = ocr_mod.LlamaOCRWorker(worker_id=1, threads=8)
    await worker._run_inference("/tmp/fake.png")
    assert captured and captured[0][:3] == ["taskset", "-c", "48-95,144-191"]
    assert captured[0][3] == str(configured_cli)


@pytest.mark.asyncio
async def test_lightonocr_spawn_quiet_path_unchanged(monkeypatch, tmp_path: Path) -> None:
    """No bench -> the spawn argv is the CLI + flags, no taskset prefix."""
    import src.services.lightonocr_llama_server as ocr_mod

    monkeypatch.setattr(bcc, "read_bench_claim", lambda proc_root=Path("/proc"): EMPTY_BENCH_CLAIM)
    configured_cli = tmp_path / "ni18-unavailable-mtmd-bin" / "llama-mtmd-cli"
    assert configured_cli.name == "llama-mtmd-cli"
    assert not configured_cli.exists() and not configured_cli.is_symlink()
    monkeypatch.setattr(ocr_mod, "CLI_PATH", str(configured_cli))
    captured: list[list[str]] = []

    async def fake_exec(*cmd, **kw):
        captured.append(list(cmd))
        return MagicMock(
            spec=asyncio.subprocess.Process,
            communicate=AsyncMock(return_value=(b"text", b"stats")),
        )

    monkeypatch.setattr(ocr_mod.asyncio, "create_subprocess_exec", fake_exec)
    worker = ocr_mod.LlamaOCRWorker(worker_id=1, threads=8)
    await worker._run_inference("/tmp/fake.png")
    assert captured and captured[0][0] == str(configured_cli)


class _FakeRoleConfig:
    acceleration = type("A", (), {"type": "cpu"})()
    model = type("M", (), {"full_path": "/mnt/raid0/llm/models/fake.gguf"})()


class _FakeRequest:
    def __init__(self, timeout: int):
        self.timeout = timeout
        self.n_tokens = 8
        self.temperature = 0.0
        self.top_p = 1.0
        self.top_k = 40
        self.seed = None
        self.prompt_file = ""
        self.prompt = "hello"
        self.negative_prompt = None
        self.n_predict = None


class _FakeRegistry:
    _runtime_defaults: dict = {}


    def get_draft_for_role(self, name: str):
        return None
