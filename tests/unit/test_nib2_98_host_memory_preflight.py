"""Unit & integration tests for NIB2-98 host memory preflight (RATIFY-HOST-MEMORY-RULES-20261021)."""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.server import host_memory_preflight as hmp
from scripts.server import orchestrator_stack as osk
from scripts.server import preflight_gate as pg
from scripts.server import stack_commands

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "server" / "host_memory_preflight.py"


def _write_meminfo(path: Path, avail_gib: float) -> Path:
    avail_kb = int(round(avail_gib * hmp.KIB_PER_GIB))
    path.write_text(
        f"MemTotal:       1188473520 kB\n"
        f"MemFree:         200000000 kB\n"
        f"MemAvailable:   {avail_kb} kB\n",
        encoding="utf-8",
    )
    return path


def _make_fake_proc_pid(
    proc_root: Path,
    pid: int,
    cmdline: list[str],
    *,
    smaps_rollup: str | None = None,
    status: str | None = None,
) -> Path:
    pid_dir = proc_root / str(pid)
    pid_dir.mkdir(parents=True, exist_ok=True)
    (pid_dir / "cmdline").write_bytes(b"\0".join(tok.encode("utf-8") for tok in cmdline) + b"\0")
    if smaps_rollup is not None:
        (pid_dir / "smaps_rollup").write_text(smaps_rollup, encoding="utf-8")
    if status is not None:
        (pid_dir / "status").write_text(status, encoding="utf-8")
    return pid_dir


# ---------------------------------------------------------------------------
# 1. Headroom floor boundary (MemAvailable - expected < 100 GiB)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mem_avail", "expected", "want_allowed", "want_code"),
    [
        (199.9, 100.0, False, "INSUFFICIENT_HEADROOM"),
        (200.0, 100.0, True, "ALLOWED"),
        (375.9, 276.0, False, "INSUFFICIENT_HEADROOM"),
        (376.0, 276.0, True, "ALLOWED"),
        (99.9, 0.0, False, "INSUFFICIENT_HEADROOM"),
        (100.0, 0.0, True, "ALLOWED"),
    ],
)
def test_headroom_floor_boundary_100_gib(
    mem_avail: float, expected: float, want_allowed: bool, want_code: str
) -> None:
    decision = hmp.evaluate_memory_preflight(
        model="custom-model",
        expected_gib=expected,
        mem_available_gib=mem_avail,
        active_ds41_processes=[],
    )
    assert decision.allowed is want_allowed
    assert decision.reason_code == want_code
    assert decision.floor_gib == 100.0
    assert decision.ratification_id == "RATIFY-HOST-MEMORY-RULES-20261021"
    assert decision.projected_headroom_gib == pytest.approx(mem_avail - expected, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. Single DS41-class CPU server exclusivity
# ---------------------------------------------------------------------------


def test_second_ds41_cpu_server_refused_even_with_abundant_memory(tmp_path: Path) -> None:
    meminfo = _write_meminfo(tmp_path / "meminfo", 950.0)
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _make_fake_proc_pid(
        proc_root,
        424242,
        [
            "/mnt/raid0/llm/kernels/production/cpu/llama-server",
            "-m",
            "/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
            "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf",
            "--device",
            "none",
        ],
        status=f"VmRSS:\t774000000 kB\nRssAnon:\t{int(276 * hmp.KIB_PER_GIB)} kB\n",
    )

    decision = hmp.evaluate_memory_preflight(
        model="DeepSeek-V4.1-Flash-1017-MXFP4",
        meminfo_path=meminfo,
        proc_root=proc_root,
    )
    assert decision.allowed is False
    assert decision.reason_code == "DS41_CONCURRENT_SERVER_ACTIVE"
    assert decision.active_ds41_pids == [424242]
    assert decision.is_ds41_class is True
    assert decision.projected_headroom_gib is not None
    assert decision.projected_headroom_gib > 500.0  # Plenty of RAM, still refused!
    assert "RATIFY-HOST-MEMORY-RULES-20261021" in decision.format_diagnostic()


def test_ds41_detected_by_private_rss_threshold_alone(tmp_path: Path) -> None:
    meminfo = _write_meminfo(tmp_path / "meminfo", 900.0)
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _make_fake_proc_pid(
        proc_root,
        555001,
        ["numactl", "--interleave=all", "/opt/bin/llama-server", "-m", "/models/mystery.gguf"],
        smaps_rollup=(
            "Rss: 300000000 kB\n"
            f"Anonymous: {int(215 * hmp.KIB_PER_GIB)} kB\n"
            "Private_Clean: 1000 kB\n"
            f"Private_Dirty: {int(215 * hmp.KIB_PER_GIB)} kB\n"
        ),
    )

    decision = hmp.evaluate_memory_preflight(
        model="DS41-1017",
        meminfo_path=meminfo,
        proc_root=proc_root,
    )
    assert decision.allowed is False
    assert decision.reason_code == "DS41_CONCURRENT_SERVER_ACTIVE"
    assert decision.active_ds41_pids == [555001]
    assert decision.active_ds41_processes[0]["matched_by"] == ["private_rss"]


def test_non_ds41_servers_and_dspark_drafters_do_not_trigger_ds41_exclusivity(
    tmp_path: Path,
) -> None:
    meminfo = _write_meminfo(tmp_path / "meminfo", 900.0)
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    # Non-DS41 large-ish CPU server (high Private_Clean file mmap, low RssAnon)
    _make_fake_proc_pid(
        proc_root,
        1001,
        ["/bin/llama-server", "-m", "/models/Qwen3.8-Flash-Next-UD-IQ4_XS.gguf", "--device", "none"],
        smaps_rollup=(
            "Rss: 95582096 kB\n"
            "Private_Clean: 65078192 kB\n"
            "Private_Dirty: 30485896 kB\n"
            "Anonymous: 30485896 kB\n"
        ),
        status="VmRSS: 95583312 kB\nRssAnon: 30485896 kB\nRssFile: 65097416 kB\n",
    )
    # Standalone DSpark drafter should not count as a 276 GiB DS41 target
    _make_fake_proc_pid(
        proc_root,
        1002,
        ["/bin/llama-server", "-m", "/models/DeepSeek-V4.1-Flash-1017-DSpark.gguf"],
        status="VmRSS: 8000000 kB\nRssAnon: 2000000 kB\n",
    )
    # Unrelated python process mentioning DS41 in args should be ignored
    _make_fake_proc_pid(
        proc_root,
        1003,
        ["python3", "worker.py", "--note", "DeepSeek-V4.1-Flash-1017-MXFP4"],
        status=f"RssAnon: {int(250 * hmp.KIB_PER_GIB)} kB\n",
    )

    decision = hmp.evaluate_memory_preflight(
        model="DeepSeek-V4.1-Flash-1017-MXFP4",
        meminfo_path=meminfo,
        proc_root=proc_root,
    )
    assert decision.allowed is True
    assert decision.active_ds41_pids == []


def test_small_non_ds41_model_allowed_when_headroom_ok_even_with_active_ds41(
    tmp_path: Path,
) -> None:
    meminfo = _write_meminfo(tmp_path / "meminfo", 200.0)
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _make_fake_proc_pid(
        proc_root,
        7777,
        ["/bin/llama-server", "-m", "/models/DeepSeek-V4.1-Flash-1017-MXFP4.gguf"],
        status=f"RssAnon: {int(276 * hmp.KIB_PER_GIB)} kB\n",
    )

    small_model = tmp_path / "Qwen2.5-7B-Q4_K_M.gguf"
    small_model.write_bytes(b"0" * 1024)
    decision = hmp.evaluate_memory_preflight(
        model=str(small_model),
        expected_gib=10.0,
        meminfo_path=meminfo,
        proc_root=proc_root,
    )
    assert decision.allowed is True
    assert decision.is_ds41_class is False
    assert decision.active_ds41_pids == [7777]
    assert decision.projected_headroom_gib == pytest.approx(190.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 3. Fail-closed on unreadable / corrupt / missing /proc/meminfo & /proc
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        None,  # missing file
        "",
        "MemTotal: 1000 kB\nMemFree: 500 kB\n",  # missing MemAvailable
        "MemAvailable: not_a_number kB\n",
        "MemAvailable: -42 kB\n",
    ],
)
def test_fail_closed_on_missing_or_corrupt_meminfo(tmp_path: Path, content: str | None) -> None:
    meminfo = tmp_path / "meminfo"
    if content is not None:
        meminfo.write_text(content, encoding="utf-8")
    proc_root = tmp_path / "proc"
    proc_root.mkdir()

    decision = hmp.evaluate_memory_preflight(
        model="Qwen3-8B-Q8_0.gguf",
        meminfo_path=meminfo,
        proc_root=proc_root,
    )
    assert decision.allowed is False
    assert decision.reason_code == "UNREADABLE_MEMINFO"
    assert decision.mem_available_gib is None
    assert decision.projected_headroom_gib is None


def test_fail_closed_when_proc_root_unreadable(tmp_path: Path) -> None:
    meminfo = _write_meminfo(tmp_path / "meminfo", 800.0)
    missing_proc = tmp_path / "nonexistent_proc"

    decision = hmp.evaluate_memory_preflight(
        model="Qwen3-8B-Q8_0.gguf",
        meminfo_path=meminfo,
        proc_root=missing_proc,
    )
    assert decision.allowed is False
    assert decision.reason_code == "UNREADABLE_PROC"


def test_fail_closed_on_invalid_expected_gib(tmp_path: Path) -> None:
    meminfo = _write_meminfo(tmp_path / "meminfo", 800.0)
    decision = hmp.evaluate_memory_preflight(
        model="x",
        expected_gib=-5.0,
        meminfo_path=meminfo,
        active_ds41_processes=[],
    )
    assert decision.allowed is False
    assert decision.reason_code == "INVALID_EXPECTED_FOOTPRINT"


# ---------------------------------------------------------------------------
# 4. DS41 & GGUF footprint estimation
# ---------------------------------------------------------------------------


def test_ds41_footprint_estimation_floor_and_multishard_multiplier(tmp_path: Path) -> None:
    # Name-only DS41 MXFP4 falls back to 276 GiB floor
    est, is_ds41, src = hmp.estimate_expected_footprint_gib("DeepSeek-V4.1-Flash-1017-MXFP4")
    assert est == pytest.approx(276.0, abs=1e-4)
    assert is_ds41 is True
    assert src == "ds41_mxfp4_repack_floor"

    # Multi-shard GGUF sum via sparse files (480 GiB total -> 480 * 0.60 = 288 GiB)
    shard1 = tmp_path / "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00002.gguf"
    shard2 = tmp_path / "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00002-of-00002.gguf"
    with open(shard1, "wb") as fh:
        fh.truncate(240 * hmp.BYTES_PER_GIB)
    with open(shard2, "wb") as fh:
        fh.truncate(240 * hmp.BYTES_PER_GIB)

    est_shards, is_ds41_shards, src_shards = hmp.estimate_expected_footprint_gib(str(shard1))
    assert est_shards == pytest.approx(288.0, abs=1e-3)
    assert is_ds41_shards is True
    assert src_shards == "ds41_mxfp4_repack_gguf"

    # With --no-mmap, full file footprint is preserved (>= 480 GiB)
    est_nommap, _, _ = hmp.estimate_expected_footprint_gib(str(shard1), no_mmap=True)
    assert est_nommap == pytest.approx(480.0, abs=1e-3)


def test_non_ds41_gguf_and_descriptor_and_gpu_estimation(tmp_path: Path) -> None:
    gguf = tmp_path / "Qwen3.6-35B-Q8_0.gguf"
    with open(gguf, "wb") as fh:
        fh.truncate(30 * hmp.BYTES_PER_GIB)

    est_cpu, is_ds41_cpu, src_cpu = hmp.estimate_expected_footprint_gib(str(gguf))
    assert est_cpu == pytest.approx(33.0, abs=1e-3)
    assert is_ds41_cpu is False
    assert src_cpu == "gguf_size_multiplier"

    est_gpu, is_ds41_gpu, src_gpu = hmp.estimate_expected_footprint_gib(
        str(gguf), device="ROCm0"
    )
    assert est_gpu == pytest.approx(4.5, abs=1e-3)
    assert is_ds41_gpu is False
    assert src_gpu == "gpu_host_overhead_from_gguf"

    est_desc, _, src_desc = hmp.estimate_expected_footprint_gib(
        model_descriptor={"name": "custom", "ram_gib": 42.0, "kv_gib": 8.0}
    )
    assert est_desc == pytest.approx(50.0, abs=1e-4)
    assert src_desc == "model_descriptor"


# ---------------------------------------------------------------------------
# 5. Integration: preflight_gate, stack_commands, orchestrator_stack
# ---------------------------------------------------------------------------


def test_preflight_gate_integrates_host_memory_check(tmp_path: Path) -> None:
    meminfo = _write_meminfo(tmp_path / "meminfo", 150.0)
    proc_root = tmp_path / "proc"
    proc_root.mkdir()

    fail_check = pg.check_host_memory(
        model="DeepSeek-V4.1-Flash-1017-MXFP4",
        meminfo_path=meminfo,
        proc_root=proc_root,
    )
    assert fail_check["ok"] is False
    assert fail_check["host_memory_ok"] is False
    assert fail_check["reason_code"] == "INSUFFICIENT_HEADROOM"

    att = pg.attest(
        checks={
            "live_affinity": {"ok": True, "live_affinity_verified": True},
            "health": {"ok": True, "health_ok": True},
            "topology": {"ok": True, "topology_hash": "h", "registry_hash": "r"},
            "contention_matrix": {"ok": True, "contention_matrix_fresh": True},
            "host_memory": fail_check,
        }
    )
    assert att["overall"] == "FAIL"
    assert att["host_memory_ok"] is False
    assert any(r.startswith("host_memory:") for r in att["fail_reasons"])


def test_cmd_start_refuses_before_spawn_on_memory_breach(monkeypatch, capsys) -> None:
    spawn_calls: list[object] = []
    monkeypatch.setattr(stack_commands, "_validate_active_template_for_launch", lambda _a: True)
    monkeypatch.setattr(stack_commands, "_capacity_launch_gate", lambda: True)
    monkeypatch.setattr(stack_commands, "_start_registry_prelude", lambda *_a, **_k: 0)
    monkeypatch.setattr(stack_commands, "_run_stack_change_launch_gate", lambda _a: True)
    monkeypatch.setattr(stack_commands, "validate_model_paths", lambda: [])
    monkeypatch.setattr(stack_commands, "apply_host_prerequisites", lambda **_k: True)
    monkeypatch.setattr(stack_commands, "check_free_memory", lambda: 90)
    monkeypatch.setattr(
        stack_commands,
        "start_server",
        lambda *a, **k: spawn_calls.append((a, k)) or None,
    )
    monkeypatch.setattr(
        stack_commands,
        "_evaluate_host_memory_preflight",
        lambda *a, **k: hmp.MemoryPreflightDecision(
            allowed=False,
            reason_code="INSUFFICIENT_HEADROOM",
            mem_available_gib=90.0,
            expected_footprint_gib=0.0,
            projected_headroom_gib=90.0,
            reason_detail="below floor",
        ),
    )

    rc = stack_commands.cmd_start(Namespace(dev=False))
    assert rc == 2
    assert spawn_calls == []
    out = capsys.readouterr().out
    assert "RATIFY-HOST-MEMORY-RULES-20261021" in out
    assert "INSUFFICIENT_HEADROOM" in out


def test_cmd_start_refuses_second_ds41_server_before_start_server(monkeypatch, capsys) -> None:
    spawn_calls: list[object] = []
    monkeypatch.setattr(stack_commands, "_validate_active_template_for_launch", lambda _a: True)
    monkeypatch.setattr(stack_commands, "_capacity_launch_gate", lambda: True)
    monkeypatch.setattr(stack_commands, "_start_registry_prelude", lambda *_a, **_k: 0)
    monkeypatch.setattr(stack_commands, "_run_stack_change_launch_gate", lambda _a: True)
    monkeypatch.setattr(stack_commands, "validate_model_paths", lambda: [])
    monkeypatch.setattr(stack_commands, "apply_host_prerequisites", lambda **_k: True)
    monkeypatch.setattr(stack_commands, "check_free_memory", lambda: 800)
    monkeypatch.setattr(stack_commands, "RegistryLoader", lambda: SimpleNamespace())
    monkeypatch.setattr(stack_commands, "validate_against_registry", lambda: [])
    monkeypatch.setattr(stack_commands, "load_state", lambda: {})
    monkeypatch.setattr(stack_commands, "is_port_in_use", lambda _p: False)
    monkeypatch.setattr(stack_commands, "_prewarm_all", lambda *_a, **_k: None)
    monkeypatch.setattr(stack_commands, "_filter_by_numa_mode", lambda s, _m: s[:1])
    monkeypatch.setattr(
        stack_commands,
        "start_server",
        lambda *a, **k: spawn_calls.append((a, k)) or None,
    )

    def fake_eval(model=None, *, expected_gib=None, **_kwargs):
        if expected_gib == 0.0:
            return hmp.MemoryPreflightDecision(
                allowed=True,
                reason_code="ALLOWED",
                mem_available_gib=800.0,
                expected_footprint_gib=0.0,
                projected_headroom_gib=800.0,
            )
        return hmp.MemoryPreflightDecision(
            allowed=False,
            reason_code="DS41_CONCURRENT_SERVER_ACTIVE",
            mem_available_gib=800.0,
            expected_footprint_gib=276.0,
            projected_headroom_gib=524.0,
            active_ds41_pids=[99999],
            is_ds41_class=True,
            reason_detail="active DS41 pid 99999",
        )

    import scripts.maintenance.repair_episodic_embeddings as repair_emb

    monkeypatch.setattr(repair_emb, "diagnose", lambda *_a, **_k: SimpleNamespace(healthy=True))
    monkeypatch.setattr(repair_emb, "print_report", lambda *_a, **_k: None)
    monkeypatch.setattr(stack_commands, "_evaluate_host_memory_preflight", fake_eval)

    rc = stack_commands.cmd_start(
        Namespace(dev=False, only=None, include_warm=None, numa_mode="full")
    )
    assert rc == 2
    assert spawn_calls == []
    out = capsys.readouterr().out
    assert "DS41_CONCURRENT_SERVER_ACTIVE" in out
    assert "RATIFY-HOST-MEMORY-RULES-20261021" in out


def test_cmd_reload_refuses_before_killing_existing_server(monkeypatch, capsys) -> None:
    killed: list[int] = []
    started: list[object] = []
    seen_exclude: list[list[int]] = []

    monkeypatch.setattr(stack_commands, "_capacity_launch_gate", lambda: True)
    monkeypatch.setattr(stack_commands, "load_state", lambda: {})
    monkeypatch.setattr(stack_commands, "RegistryLoader", lambda: SimpleNamespace())
    monkeypatch.setattr(stack_commands, "_pids_on_port", lambda _p: [43210])
    monkeypatch.setattr(stack_commands, "kill_process", lambda pid: killed.append(pid) or True)
    monkeypatch.setattr(stack_commands, "start_server", lambda *a, **k: started.append((a, k)))
    monkeypatch.setattr(
        stack_commands,
        "_preflight_server_host_memory",
        lambda _spec, _reg, *, exclude_pids=(): (
            seen_exclude.append(list(exclude_pids))
            or hmp.MemoryPreflightDecision(
                allowed=False,
                reason_code="INSUFFICIENT_HEADROOM",
                mem_available_gib=120.0,
                expected_footprint_gib=40.0,
                projected_headroom_gib=80.0,
                reason_detail="headroom 80 < 100",
            )
        ),
    )

    rc = stack_commands.cmd_reload(Namespace(components=["frontdoor"]))
    assert rc == 2
    assert seen_exclude == [[43210]]
    assert killed == []
    assert started == []
    assert "RATIFY-HOST-MEMORY-RULES-20261021" in capsys.readouterr().out


def test_start_server_refuses_before_popen_when_memory_preflight_fails(
    monkeypatch, capsys
) -> None:
    popen_calls: list[object] = []
    pre_evict_calls: list[object] = []

    fake_role = SimpleNamespace(
        name="architect_general",
        acceleration="cpu",
        model=SimpleNamespace(
            name="DeepSeek-V4.1-Flash-1017-MXFP4",
            full_path="/models/DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf",
        ),
    )
    fake_registry = SimpleNamespace(get_role=lambda _r: fake_role)

    monkeypatch.setattr(osk, "validate_serving_shape_capacity", lambda: None)
    monkeypatch.setattr(osk, "_bench_guarded_numa_prefix", lambda *a, **k: [])
    monkeypatch.setattr(
        osk,
        "build_server_command",
        lambda *a, **k: [
            "/bin/llama-server",
            "-m",
            "/models/DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf",
            "--device",
            "none",
        ],
    )
    monkeypatch.setattr(osk, "pre_evict_gib_for_role", lambda _c: 40)
    monkeypatch.setattr(
        osk, "pre_evict_nodes", lambda g: pre_evict_calls.append(g) or (True, "ok")
    )
    monkeypatch.setattr(
        osk.subprocess,
        "Popen",
        lambda *a, **k: popen_calls.append((a, k))
        or (_ for _ in ()).throw(AssertionError("Popen reached")),
    )
    monkeypatch.setattr(
        hmp,
        "evaluate_cmdline_memory_preflight",
        lambda _cmd, **_kw: hmp.MemoryPreflightDecision(
            allowed=False,
            reason_code="DS41_CONCURRENT_SERVER_ACTIVE",
            mem_available_gib=700.0,
            expected_footprint_gib=276.0,
            projected_headroom_gib=424.0,
            active_ds41_pids=[88888],
            is_ds41_class=True,
            reason_detail="active DS41 pid 88888",
        ),
    )

    res = osk.start_server(8074, ["architect_general"], fake_registry)
    assert res is None
    assert popen_calls == []
    assert pre_evict_calls == []
    out = capsys.readouterr().out
    assert "[REFUSED] [host-memory-preflight]" in out
    assert "RATIFY-HOST-MEMORY-RULES-20261021" in out


# ---------------------------------------------------------------------------
# 6. Live read-only CLI invocation against current host /proc/meminfo
# ---------------------------------------------------------------------------


def test_live_readonly_cli_invocation_against_host_proc() -> None:
    allow_res = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--model", "Qwen3-8B-Q8_0.gguf", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert allow_res.returncode == 0, allow_res.stderr
    payload = json.loads(allow_res.stdout)
    assert payload["allowed"] is True
    assert payload["reason_code"] == "ALLOWED"
    assert payload["ratification_id"] == "RATIFY-HOST-MEMORY-RULES-20261021"
    assert payload["mem_available_gib"] > 100.0

    # Asking for more RAM than MemAvailable - 100 GiB must refuse with exit 2
    impossible_gib = payload["mem_available_gib"] - 50.0
    refuse_res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--model",
            "synthetic-oversized",
            "--expected-gib",
            f"{impossible_gib:.2f}",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert refuse_res.returncode == 2
    refused = json.loads(refuse_res.stdout)
    assert refused["allowed"] is False
    assert refused["reason_code"] == "INSUFFICIENT_HEADROOM"
