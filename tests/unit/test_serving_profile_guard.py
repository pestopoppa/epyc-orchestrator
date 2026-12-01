"""Tests for src/runtime/serving_profile_guard.py and its launcher/benchmark wiring.

Hermetic: no servers, no inference, no region-lock acquisition.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

from scripts.server import orchestrator_stack as stack
from scripts.server import preflight_gate as pg
from src.runtime import serving_profile_guard as g

REPO = Path(__file__).resolve().parents[2]
KSTORE = "/mnt/raid0/llm/kernels/production/gpu-x/bin/llama-server"
CPU_STORE = "/mnt/raid0/llm/kernels/production/cpu-x/bin/llama-server"
M27 = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
M35 = "/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf"
HAVE_RESEARCH = g.load_serving_profile() is not None
needs_research = pytest.mark.skipif(not HAVE_RESEARCH, reason="research serving_profile.py absent")


def code_of(**kw) -> str:
    with pytest.raises(g.ServingContractError) as ei:
        g.validate_server_launch_contract("r", **kw)
    return ei.value.code


# ------------------------------ GPU_ONLY_27B ------------------------------- #
@pytest.mark.parametrize(
    "extra",
    [["--device", "none"], ["-dev", "none"], ["--device=cpu"], ["-ngl", "0", "--device", "ROCm0"]],
)
def test_27b_on_cpu_rejected(extra):
    assert code_of(cmd=[KSTORE, "-m", M27, *extra]) == "GPU_ONLY_27B"


def test_27b_cpu_rejected_via_explicit_args():
    assert code_of(cmd=[KSTORE], device="none", model_name="Qwen3.8-27B") == "GPU_ONLY_27B"
    assert code_of(cmd=[KSTORE], device="none", model_path=M27) == "GPU_ONLY_27B"


def test_27b_on_gpu_ok_and_other_models_on_cpu_ok():
    assert (
        g.validate_server_launch_contract(
            "r", [KSTORE, "-m", M27, "--device", "ROCm0", "-ngl", "99"]
        )
        == []
    )
    assert g.validate_server_launch_contract("r", [CPU_STORE, "-m", M35, "--device", "none"]) == []


def test_27b_cpu_not_waivable():
    cmd = [KSTORE, "-m", M27, "--device", "none"]
    assert (
        code_of(cmd=cmd, allow_degraded=True, allow_variable_draft_graph_thrash=True)
        == "GPU_ONLY_27B"
    )


def test_draft_model_27b_name_does_not_trip_target_check():
    cmd = [CPU_STORE, "-m", M35, "-md", M27, "--device", "none"]
    assert g.validate_server_launch_contract("r", cmd) == []


# ------------------------ VARIABLE_DRAFT_GRAPH_THRASH ---------------------- #
@pytest.mark.parametrize("flag", ["--draft-p-min", "--spec-draft-p-min"])
@pytest.mark.parametrize("device", ["ROCm0", "HIP0", "CUDA0"])
def test_gpu_mtp_pmin_positive_rejected(flag, device):
    cmd = [KSTORE, "-m", M35, "--device", device, "--spec-type", "draft-mtp", flag, "0.75"]
    assert code_of(cmd=cmd) == "VARIABLE_DRAFT_GRAPH_THRASH"


def test_gpu_mtp_pmin_equals_form_rejected():
    cmd = [KSTORE, "--device", "ROCm0", "--spec-type=draft-mtp", "--draft-p-min=0.5"]
    assert code_of(cmd=cmd) == "VARIABLE_DRAFT_GRAPH_THRASH"


def test_gpu_mtp_pmin_zero_ok():
    cmd = [KSTORE, "--device", "ROCm0", "--spec-type", "draft-mtp", "--draft-p-min", "0.00"]
    assert g.validate_server_launch_contract("r", cmd) == []
    assert g.validate_server_launch_contract("r", cmd[:-2]) == []


def test_cpu_mtp_pmin_075_allowed():
    cmd = [CPU_STORE, "--device", "none", "--spec-type", "draft-mtp", "--draft-p-min", "0.75"]
    assert g.validate_server_launch_contract("r", cmd) == []


def test_gpu_non_mtp_pmin_allowed():
    cmd = [KSTORE, "--device", "ROCm0", "--spec-type", "ngram-simple", "--draft-p-min", "0.75"]
    assert g.validate_server_launch_contract("r", cmd) == []


def test_thrash_waivers(monkeypatch):
    cmd = [KSTORE, "--device", "ROCm0", "--spec-type", "draft-mtp", "--draft-p-min", "0.75"]
    for kw in ({"allow_variable_draft_graph_thrash": True}, {"allow_degraded": True}):
        warns = g.validate_server_launch_contract("r", cmd, **kw)
        assert warns and warns[0].startswith("DEGRADED(VARIABLE_DRAFT_GRAPH_THRASH)")
    monkeypatch.setenv(g.ALLOW_THRASH_ENV, "1")
    assert g.validate_server_launch_contract("r", cmd)


# ------------------------------- LEGACY_BIN_DIR ---------------------------- #
@pytest.mark.parametrize(
    "binary",
    [
        "/mnt/raid0/llm/llama.cpp/build/bin/llama-server",
        "/mnt/raid0/llm/llama.cpp/build-hip/bin/llama-server",
    ],
)
def test_legacy_bin_rejected(binary):
    assert code_of(cmd=[binary, "--port", "1"]) == "LEGACY_BIN_DIR"
    assert code_of(cmd=["numactl", "--interleave=all", binary]) == "LEGACY_BIN_DIR"


def test_legacy_ld_library_path_rejected_and_opt_out():
    env = {"LD_LIBRARY_PATH": "/mnt/raid0/llm/llama.cpp/build/bin:/opt/rocm/lib"}
    assert code_of(cmd=[KSTORE], env=env) == "LEGACY_BIN_DIR"
    assert g.validate_server_launch_contract("r", [KSTORE], env, check_legacy_bin=False) == []


def test_mock_and_store_paths_pass_and_string_cmd_accepted():
    assert (
        g.validate_server_launch_contract("r", ["/tmp/mock/llama-server", "-m", "/tmp/m.gguf"])
        == []
    )
    assert g.validate_server_launch_contract("r", f"{KSTORE} -m {M27} --device ROCm0") == []
    assert code_of(cmd=f"{KSTORE} -m {M27} --device none") == "GPU_ONLY_27B"


def test_error_message_names_role():
    with pytest.raises(g.ServingContractError, match="role='architect_general'"):
        g.validate_server_launch_contract("architect_general", [KSTORE, "-m", M27, "-dev", "none"])


# ----------------------------- research loading ---------------------------- #
def test_missing_research_path_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv(g.SERVING_PROFILE_PATH_ENV, str(tmp_path / "nope.py"))
    assert g.load_serving_profile() is None
    assert code_of(cmd=[KSTORE, "-m", M27, "--device", "none"]) == "GPU_ONLY_27B"


def test_broken_research_module_falls_back(monkeypatch, tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("raise RuntimeError('boom')\n")
    monkeypatch.setenv(g.SERVING_PROFILE_PATH_ENV, str(bad))
    assert g.load_serving_profile() is None


def test_local_health_fallback_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setenv(g.SERVING_PROFILE_PATH_ENV, str(tmp_path / "nope.py"))
    res = g.verify_post_launch_health(
        "x",
        measured_tps=10.0,
        min_tps_floor=50.0,
        log_text="HIP graphs disabled\n",
        required_witness_logs=["ok-line"],
    )
    assert not res["ok"]
    text = " | ".join(res["violations"])
    assert (
        "THROUGHPUT_REGRESSION" in text
        and "SILENT_DISABLE_DETECTED" in text
        and "MISSING_WITNESS_LOG" in text
    )


def test_local_slot_fallback_all_slots(monkeypatch, tmp_path):
    monkeypatch.setenv(g.SERVING_PROFILE_PATH_ENV, str(tmp_path / "nope.py"))
    assert g.wrap_command_with_region_lock(["x"], surface="MI210_100PCT_VRAM")[3] == "mi210-run"
    assert g.wrap_command_with_region_lock(["x"], surface="CPU_24T_LOCAL_QUARTER")[3] == "node1-24t"
    assert g.wrap_command_with_region_lock(["x"], surface="CPU_48T_HALF_SOCKET")[3] == "nodes23-48t"
    assert g.wrap_command_with_region_lock(["x"], surface="CPU_96T_FULL")[3] == "fullbox-96t"


# ------------------------------ post-launch health ------------------------- #
def test_health_ok():
    res = g.verify_post_launch_health(
        "x",
        measured_tps=60.0,
        min_tps_floor=58.0,
        log_text="ready\nwitness-A\n",
        required_witness_logs=["witness-A"],
    )
    assert res["ok"] and res["status"] == "OK" and res["violations"] == []


def test_health_min_tps_floor_violation():
    res = g.verify_post_launch_health("x", measured_tps=30.0, min_tps_floor=58.0)
    assert not res["ok"] and res["status"] == "CONFIG_REGRESSION"
    assert res["violations"][0].startswith("THROUGHPUT_REGRESSION")


def test_health_explicit_floor_without_measurement_fails_closed():
    res = g.verify_post_launch_health("x", min_tps_floor=58.0)
    assert not res["ok"] and any("MISSING_MEASUREMENT" in v for v in res["violations"])


def test_health_missing_required_witness_and_empty_log():
    res = g.verify_post_launch_health(
        "x", log_text="nothing\n", required_witness_logs=["spec-witness"]
    )
    assert any("MISSING_WITNESS_LOG" in v for v in res["violations"])
    empty = g.verify_post_launch_health("x", log_text="", required_witness_logs=["spec-witness"])
    assert not empty["ok"] and "no server log" in empty["violations"][0]


@pytest.mark.parametrize(
    "line", ["HIP graphs disabled", "falling back to CPU", "without LLAMA_LSA_CPU_MAP: disabled"]
)
def test_health_global_forbidden_logs(line):
    res = g.verify_post_launch_health("x", log_text=f"a\n{line}\nb\n")
    assert not res["ok"] and "SILENT_DISABLE_DETECTED" in res["violations"][0]


def test_health_custom_forbidden_log():
    res = g.verify_post_launch_health("x", log_text="MTP off", forbidden_witness_logs=["MTP off"])
    assert not res["ok"]


def test_require_post_launch_health_raises():
    with pytest.raises(g.ServingContractError) as ei:
        g.require_post_launch_health("x", measured_tps=1.0, min_tps_floor=50.0)
    assert ei.value.code == "CONFIG_REGRESSION"
    assert g.require_post_launch_health("x", measured_tps=60.0, min_tps_floor=50.0)["ok"]


@needs_research
def test_health_resolves_catalog_profile_floor():
    res = g.verify_post_launch_health("c27r5-27b-df2-mi210-vram", measured_tps=10.0)
    assert not res["ok"] and res["min_tps_floor"] == 58.0
    by_np = g.verify_post_launch_health("c27r5-27b-df2-mi210-vram", np=4, measured_tps=80.0)
    assert by_np["min_tps_floor"] == 90.0 and not by_np["ok"]
    # explicit override beats the catalog
    over = g.verify_post_launch_health(
        "c27r5-27b-df2-mi210-vram", measured_tps=10.0, min_tps_floor=5.0
    )
    assert not any("THROUGHPUT_REGRESSION" in v for v in over["violations"])


# -------------------------------- region lock ------------------------------ #
RL = g.REGION_LOCK_BIN


@needs_research
@pytest.mark.parametrize(
    ("surface", "numa", "threads", "slot"),
    [
        ("MI210_100PCT_VRAM", "", None, "mi210-run"),
        ("CPU_24T_LOCAL_QUARTER", "numactl --cpunodebind=1", 24, "node1-24t"),
        ("CPU_48T_HALF_SOCKET", "numactl --cpunodebind=2,3", 48, "nodes23-48t"),
        ("CPU_96T_FULL", "numactl --interleave=all", 96, "fullbox-96t"),
    ],
)
def test_wrap_delegates_for_each_slot(surface, numa, threads, slot):
    out = g.wrap_command_with_region_lock(
        ["bench", "-x"], surface=surface, numa_binding=numa, threads=threads
    )
    assert out == [RL, "run", "--slot", slot, "--pin", "--", "bench", "-x"]


def test_wrap_explicit_slots_including_orch_light_nopin_worktree():
    for slot in g.REGION_LOCK_SLOTS:
        assert g.wrap_command_with_region_lock(["c"], slot=slot, pin=False) == [
            RL,
            "run",
            "--slot",
            slot,
            "--",
            "c",
        ]
    out = g.wrap_command_with_region_lock(["c"], slot="orch-light", worktree="/w")
    assert out == [
        RL,
        "run",
        "--slot",
        "orch-light",
        "--pin",
        "--worktree",
        "/w",
        "--worktree-mode",
        "exec",
        "--",
        "c",
    ]


def test_wrap_unknown_slot_and_missing_surface():
    with pytest.raises(g.ServingContractError) as ei:
        g.wrap_command_with_region_lock(["c"], slot="bogus")
    assert ei.value.code == "UNKNOWN_SLOT"
    with pytest.raises(g.ServingContractError) as ei:
        g.wrap_command_with_region_lock(["c"])
    assert ei.value.code == "UNKNOWN_SLOT"
    with pytest.raises(g.ServingContractError) as ei:
        g.wrap_command_with_region_lock(["c"], surface="CPU_MYSTERY")
    assert ei.value.code == "UNKNOWN_SLOT"


@needs_research
def test_wrap_slot_from_profile_id():
    out = g.wrap_command_with_region_lock(["c"], profile_id="c27r5-27b-df2-mi210-vram")
    assert out[3] == "mi210-run"


def test_region_lock_binary_exists():
    assert Path(g.REGION_LOCK_BIN).is_file()


def test_region_lock_requested(monkeypatch):
    assert not g.region_lock_requested({})
    assert g.region_lock_requested({g.USE_REGION_LOCK_ENV: "1"})
    monkeypatch.setenv(g.USE_REGION_LOCK_ENV, "true")
    assert g.region_lock_requested()


def test_reexec_argv_guard():
    assert g.region_lock_reexec_argv(None, ["s.py"]) is None
    assert (
        g.region_lock_reexec_argv("node1-24t", ["s.py"], {g.REGION_LOCK_WRAPPED_ENV: "1"}) is None
    )
    out = g.region_lock_reexec_argv("node1-24t", ["s.py", "--a"], {})
    assert out == [RL, "run", "--slot", "node1-24t", "--pin", "--", sys.executable, "s.py", "--a"]


# --------------------------- orchestrator_stack wiring --------------------- #
@pytest.fixture
def dev_cmd(monkeypatch):
    """Route build_server_command's dev branch through a controllable argv."""
    holder: dict[str, list[str]] = {"cmd": []}
    monkeypatch.setattr(stack, "_build_dev_command", lambda port: list(holder["cmd"]))
    monkeypatch.setattr(stack, "_refuse_gpu_ubatch_above_mmid_ceiling", lambda *a, **k: None)
    monkeypatch.setenv("SERVING_GUARD_ENFORCE_IN_TESTS", "1")
    return holder


def test_stack_rejects_legacy_bin(dev_cmd):
    dev_cmd["cmd"] = ["/mnt/raid0/llm/llama.cpp/build-hip/bin/llama-server", "-m", M35]
    with pytest.raises(g.ServingContractError) as ei:
        stack.build_server_command(None, 18999, dev_mode=True)
    assert ei.value.code == "LEGACY_BIN_DIR"


def test_stack_rejects_27b_on_cpu(dev_cmd):
    dev_cmd["cmd"] = [
        KSTORE,
        "-m",
        M27,
    ]  # _append_device_args pins undeclared roles to `--device none`
    with pytest.raises(g.ServingContractError) as ei:
        stack.build_server_command(None, 18999, dev_mode=True)
    assert ei.value.code == "GPU_ONLY_27B"


def test_stack_rejects_gpu_mtp_pmin(dev_cmd, monkeypatch):
    # A role that declares ROCm0 gets `--device ROCm0` appended by _append_device_args.
    monkeypatch.setattr(
        stack, "_append_device_args", lambda cmd, flags=None: cmd.extend(["--device", "ROCm0"])
    )
    dev_cmd["cmd"] = [KSTORE, "-m", M35, "--spec-type", "draft-mtp", "--draft-p-min", "0.75"]
    with pytest.raises(g.ServingContractError) as ei:
        stack.build_server_command(None, 18999, dev_mode=True)
    assert ei.value.code == "VARIABLE_DRAFT_GRAPH_THRASH"


def test_stack_allows_cpu_pmin_075_and_mock_binary(dev_cmd):
    dev_cmd["cmd"] = [
        "/tmp/mock/llama-server",
        "-m",
        M35,
        "--spec-type",
        "draft-mtp",
        "--draft-p-min",
        "0.75",
    ]
    cmd = stack.build_server_command(None, 18999, dev_mode=True)
    assert cmd[0] == "/tmp/mock/llama-server" and "0.75" in cmd


def test_stack_legacy_unenforced_under_pytest_by_default(dev_cmd, monkeypatch):
    monkeypatch.delenv("SERVING_GUARD_ENFORCE_IN_TESTS")
    dev_cmd["cmd"] = ["/mnt/raid0/llm/llama.cpp/build-hip/bin/llama-server", "-m", M35]
    assert stack.build_server_command(None, 18999, dev_mode=True)[0].endswith(
        "build-hip/bin/llama-server"
    )


def test_stack_27b_still_enforced_when_legacy_unenforced(dev_cmd, monkeypatch):
    monkeypatch.delenv("SERVING_GUARD_ENFORCE_IN_TESTS")
    dev_cmd["cmd"] = [KSTORE, "-m", M27]
    with pytest.raises(g.ServingContractError):
        stack.build_server_command(None, 18999, dev_mode=True)


def test_stack_witness_log_hook(tmp_path, capsys):
    log = tmp_path / "s.log"
    log.write_text("loaded\nHIP graphs disabled\n")
    res = stack.verify_launch_witness_logs("unit_test_role", log, enforce=False)
    assert res is not None and not res["ok"]
    assert "witness check" in capsys.readouterr().out
    with pytest.raises(g.ServingContractError) as ei:
        stack.verify_launch_witness_logs("unit_test_role", log, enforce=True)
    assert ei.value.code == "CONFIG_REGRESSION"
    log.write_text("loaded\nready\n")
    assert stack.verify_launch_witness_logs("unit_test_role", log, enforce=True)["ok"]
    assert stack.verify_launch_witness_logs("unit_test_role", tmp_path / "missing.log") is None


def test_stack_witness_enforce_env(tmp_path, monkeypatch):
    log = tmp_path / "s.log"
    log.write_text("falling back to CPU\n")
    monkeypatch.setenv("EPYC_SERVING_WITNESS_ENFORCE", "1")
    with pytest.raises(g.ServingContractError):
        stack.verify_launch_witness_logs("unit_test_role", log)


def test_stack_region_lock_helper(monkeypatch):
    cmd = ["llama-server", "-m", "x"]
    monkeypatch.delenv(g.USE_REGION_LOCK_ENV, raising=False)
    assert stack.maybe_wrap_region_lock(cmd, surface="MI210_100PCT_VRAM") is cmd
    monkeypatch.setenv(g.USE_REGION_LOCK_ENV, "1")
    out = stack.maybe_wrap_region_lock(
        cmd, surface="CPU_24T_LOCAL_QUARTER", threads=24, numa_binding="--cpunodebind=1"
    )
    assert out[:5] == [RL, "run", "--slot", "node1-24t", "--pin"] and out[-3:] == cmd
    assert stack.maybe_wrap_region_lock(cmd, surface=None) is cmd


# ----------------------------- preflight_gate wiring ----------------------- #
def test_preflight_contract_check_passes_and_fails():
    ok = pg.check_serving_profile_contract(
        commands=[("a", [KSTORE, "-m", M27, "--device", "ROCm0"])]
    )
    assert ok["ok"] and ok["checked"] == 1 and ok["error"] is None
    bad = pg.check_serving_profile_contract(
        commands=[
            ("p1", ["/mnt/raid0/llm/llama.cpp/build/bin/llama-server"]),
            ("p2", [KSTORE, "-m", M27, "--device", "none"]),
            (
                "p3",
                [
                    KSTORE,
                    "--device",
                    "ROCm0",
                    "--spec-type",
                    "draft-mtp",
                    "--spec-draft-p-min",
                    "0.5",
                ],
            ),
            (
                "p4",
                [
                    CPU_STORE,
                    "--device",
                    "none",
                    "--spec-type",
                    "draft-mtp",
                    "--draft-p-min",
                    "0.75",
                ],
            ),
        ]
    )
    assert not bad["ok"]
    assert [v["code"] for v in bad["violations"]] == [
        "LEGACY_BIN_DIR",
        "GPU_ONLY_27B",
        "VARIABLE_DRAFT_GRAPH_THRASH",
    ]


def test_preflight_scans_proc_root(tmp_path):
    for pid, argv in (
        ("101", [KSTORE, "-m", M27, "--device", "none"]),
        ("102", ["python3", "x.py"]),
    ):
        d = tmp_path / pid
        d.mkdir()
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    res = pg.check_serving_profile_contract(proc_root=tmp_path)
    assert res["checked"] == 1 and res["violations"][0]["label"] == "pid:101"


def _passing_checks() -> dict:
    return {
        "live_affinity": {"ok": True, "live_affinity_verified": True},
        "health": {"ok": True, "health_ok": True},
        "topology": {"ok": True, "topology_hash": "a", "registry_hash": "b"},
        "contention_matrix": {"ok": True, "contention_matrix_fresh": True},
    }


def test_attest_gates_on_serving_profile_check():
    checks = _passing_checks()
    assert (
        pg.attest(checks=checks)["serving_profile_ok"] is None
    )  # absent => existing flow unchanged
    checks["serving_profile"] = pg.check_serving_profile_contract(
        commands=[("p", [KSTORE, "-m", M27, "--device", "none"])]
    )
    att = pg.attest(checks=checks)
    assert att["overall"] == "FAIL" and att["serving_profile_ok"] is False
    assert any(
        r.startswith("serving_profile:") and "GPU_ONLY_27B" in r for r in att["fail_reasons"]
    )


def test_attest_serving_profile_commands_injected(monkeypatch):
    for name, ret in (
        ("check_live_affinity", {"ok": True, "live_affinity_verified": True}),
        ("check_health", {"ok": True, "health_ok": True}),
        ("check_topology_hashes", {"ok": True, "topology_hash": "a", "registry_hash": "b"}),
        ("check_contention_matrix_fresh", {"ok": True, "contention_matrix_fresh": True}),
        ("check_host_memory", {"ok": True}),
    ):
        monkeypatch.setattr(pg, name, lambda *a, _r=ret, **k: _r)
    good = pg.attest(serving_profile_commands=[("p", [KSTORE, "--device", "ROCm0"])])
    assert good["overall"] == "PASS" and good["serving_profile_ok"] is True
    bad = pg.attest(
        serving_profile_commands=[("p", ["/mnt/raid0/llm/llama.cpp/build/bin/llama-server"])]
    )
    assert bad["overall"] == "FAIL" and "LEGACY_BIN_DIR" in " ".join(bad["fail_reasons"])


# ------------------------------ benchmark wiring --------------------------- #
def _load(name: str):
    path = REPO / "scripts" / "benchmark" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def probe(monkeypatch):
    mod = _load("eval_batch_serving_probe")

    def ok(url, body=None):
        return mod.HttpResult(url=url, status=200, ok=True, elapsed_s=0.01, json_body=body or {})

    monkeypatch.setattr(mod, "_active_autopilot", lambda: False)
    monkeypatch.setattr(mod, "_request_json", lambda method, url, **kw: ok(url, {"answer": "3"}))
    monkeypatch.setattr(
        mod,
        "_collect_config_attest",
        lambda *a, **k: [{"pid": 1, "flags": {"eval_batch_serving": True}, "sources": {}}],
    )
    monkeypatch.setattr(mod, "resolve_tap_events_path", lambda _e=None: Path("/nonexistent/tap"))
    monkeypatch.setattr(
        mod,
        "load_recent_tap_events",
        lambda _p, *, batch_id, max_bytes=0: [
            {
                "event": "timings",
                "batch_id": batch_id,
                "request_id": "r",
                "role": "frontdoor",
                "port": 18070,
                "tps": 41.0,
            }
        ],
    )
    return mod


def _smoke_args(tmp_path, *extra):
    return [
        "--smoke",
        "--confirm-clean-window",
        "--output-dir",
        str(tmp_path),
        "--summary-only",
        "--tap-grace-s",
        "0",
        *extra,
    ]


def test_probe_floor_pass(probe, tmp_path):
    rc = probe.main(_smoke_args(tmp_path, "--min-tps-floor", "30"))
    report = (tmp_path / "summary.json").read_text()
    assert rc == 0 and '"status": "smoke_passed"' in report and '"serving_health"' in report


def test_probe_floor_violation_blocks(probe, tmp_path):
    rc = probe.main(_smoke_args(tmp_path, "--min-tps-floor", "58"))
    report = (tmp_path / "summary.json").read_text()
    assert rc == 75 and "THROUGHPUT_REGRESSION" in report and '"decision_grade": false' in report


def test_probe_witness_log_checks(probe, tmp_path):
    log = tmp_path / "srv.log"
    log.write_text("started\nHIP graphs disabled\n")
    rc = probe.main(
        _smoke_args(tmp_path, "--witness-log-file", str(log), "--require-witness-log", "mtp-ok")
    )
    report = (tmp_path / "summary.json").read_text()
    assert rc == 75 and "SILENT_DISABLE_DETECTED" in report and "MISSING_WITNESS_LOG" in report


def test_probe_server_cmd_contract(probe, tmp_path):
    bad = f"{KSTORE} -m {M27} --device none"
    rc = probe.main(["--output-dir", str(tmp_path), "--summary-only", "--server-cmd", bad])
    assert rc == 75 and "GPU_ONLY_27B" in (tmp_path / "summary.json").read_text()
    rc = probe.main(
        [
            "--output-dir",
            str(tmp_path),
            "--summary-only",
            "--server-cmd",
            f"{KSTORE} -m {M27} --device ROCm0",
        ]
    )
    assert rc == 0


def test_probe_no_guard_flags_is_unchanged(probe, tmp_path):
    assert probe.main(_smoke_args(tmp_path)) == 0
    assert '"serving_health": null' in (tmp_path / "summary.json").read_text()


def test_probe_region_lock_slot_reexecs(probe, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.delenv(g.REGION_LOCK_WRAPPED_ENV, raising=False)
    monkeypatch.setattr(
        g.os,
        "execv",
        lambda path, argv: (
            seen.update(path=path, argv=argv) or (_ for _ in ()).throw(SystemExit(0))
        ),
    )
    with pytest.raises(SystemExit):
        probe.main(["--output-dir", str(tmp_path), "--region-lock-slot", "node1-24t"])
    assert seen["path"] == RL
    assert seen["argv"][:6] == [RL, "run", "--slot", "node1-24t", "--pin", "--"]
    assert "--region-lock-slot" in seen["argv"]
    g.os.environ.pop(g.REGION_LOCK_WRAPPED_ENV, None)


def test_bench_cache_dry_run_guards(tmp_path, capsys):
    bench = _load("bench_cache_performance")
    argv = ["bench", "--dry-run", "--queries", "2", "--rounds", "1"]
    old = sys.argv
    try:
        sys.argv = [*argv, "--min-tps-floor", "1e12"]
        assert bench.main() == 3
        assert "THROUGHPUT_REGRESSION" in capsys.readouterr().out
        sys.argv = [*argv, "--server-cmd", f"{KSTORE} -m {M27} -dev none"]
        assert bench.main() == 3
        assert "GPU_ONLY_27B" in capsys.readouterr().out
        sys.argv = [*argv, "--min-tps-floor", "0.0001"]
        assert bench.main() in (0, 1)  # hit-rate exit code, guards passed
        assert "SERVING-GUARD" not in capsys.readouterr().out
    finally:
        sys.argv = old
