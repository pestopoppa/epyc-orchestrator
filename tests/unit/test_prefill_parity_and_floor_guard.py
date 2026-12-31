"""Regression coverage for GPU serving shape and mixed prefill gates."""

import json

import pytest

from scripts.server import stack_drift_check as drift


@pytest.mark.parametrize(
    ("port", "layers", "healthy_shape", "old_shape", "old_flags"),
    [
        (
            8083,
            "all",
            ["-b", "2048", "-ub", "2048"],
            ["-b", "512", "-ub", "512"],
            {"-b", "-ub", drift.PREFILL_BUDGET},
        ),
        (8070, "99", ["-ub", "2048"], ["-ub", "2048"], {drift.PREFILL_BUDGET}),
    ],
)
def test_dflash_serving_shape(port, layers, healthy_shape, old_shape, old_flags):
    base = ["llama-server", "--port", str(port), "-ngl", layers, "--spec-type", "draft-dflash"]
    healthy = base + healthy_shape
    old = base + old_shape + ["--prefill-budget-target-ms", "150"]

    assert drift.check_serving_shape_parity(healthy, healthy)["ok"]
    result = drift.check_serving_shape_parity(healthy, old)
    assert not result["ok"]
    assert {issue["flag"] for issue in result["issues"]} == old_flags
    assert {row["flag"] for row in drift.compare_processes({1: old}, {port: healthy})} == old_flags

    matching_old = drift.check_serving_shape_parity(old, old)
    assert not matching_old["ok"]
    assert any("DFlash2" in issue["reason"] for issue in matching_old["issues"])


def test_batch_default_and_aliases():
    declared = ["llama-server", "-ub", "2048"]
    live = ["llama-server", "--gpu-layers=all", "--batch-size=2048", "--ubatch-size", "2048"]
    assert drift.check_serving_shape_parity(declared, live)["ok"]


def test_small_gpu_ubatch_requires_explicit_override():
    argv = ["llama-server", "--port", "8102", "-ngl", "99", "-ub", "512"]
    assert not drift.check_serving_shape_parity(argv, argv)["ok"]
    assert not drift.check_serving_shape_parity(argv, argv, override_reason="  ")["ok"]
    assert drift.check_serving_shape_parity(argv, argv, override_reason="1.2B fast worker")["ok"]
    assert drift.check_serving_shape_parity(argv, argv, allow_ubatch_below=True)["ok"]
    assert not drift.check_serving_shape_parity(
        argv, [*argv, "-b", "512"], override_reason="1.2B fast worker"
    )["ok"]
    assert not drift.check_serving_shape_parity(
        ["llama-server"], ["llama-server", "-ub", "2048", "--ubatch-size=2048"]
    )["ok"]


def test_small_batch_caps_larger_ubatch():
    argv = ["llama-server", "-ngl", "99", "-b", "512", "-ub", "2048"]
    result = drift.check_serving_shape_parity(argv, argv)
    assert not result["ok"]
    assert result["issues"][0]["actual"] == 512


def log_line(prompt, decode_rows=2):
    return (
        f" srv  update_slots: prefill-budget: iter 123: decode_rows = {decode_rows} "
        f"(slots 2), prompt = {prompt} (slots 1), budget = 64, target = 150.0 ms\n"
    )


@pytest.mark.parametrize(("clamped", "ok"), [(10, False), (2, True), (0, True)])
def test_floor_clamp_counts_only_mixed_iterations(clamped, ok):
    lines = [log_line(64)] * clamped + [log_line(1024)] * (10 - clamped)
    lines += [log_line(64, decode_rows=0), log_line(0), "unrelated log line"]
    result = drift.check_prefill_floor_clamp(lines)
    assert result["ok"] == ok
    assert result["mixed_iters"] == 10
    assert result["clamped_iters"] == clamped
    assert result["clamped_fraction"] == clamped / 10


def test_floor_clamp_requires_sufficient_mixed_samples():
    result = drift.check_prefill_floor_clamp(log_line(1024) * 9)
    assert not result["ok"]
    assert result["mixed_iters"] == 9
    assert "insufficient" in result["reason"]


@pytest.mark.parametrize(("measured", "ok"), [(425, False), (1017.4, True)])
def test_probe_tps(measured, ok):
    result = drift.check_prefill_probe_tps(measured, 1264)
    assert result["ok"] == ok
    assert result["ratio"] == pytest.approx(measured / 1264)


@pytest.mark.parametrize(("measured", "catalog"), [(1, 0), (float("nan"), 1264)])
def test_probe_rejects_invalid_throughput(measured, catalog):
    assert not drift.check_prefill_probe_tps(measured, catalog)["ok"]


def test_projected_shape_checks_registry_against_compiled_priors():
    manifest = {
        "port_map": {"frontdoor": 8070},
        "models": {},
        "role_launch_meta": {"frontdoor": {"mode": "default"}},
    }
    registry = {
        "server_mode": {"frontdoor": {"model_path": "model.gguf", "serving_shape": {"batch": 2048}}}
    }
    cache = {"batch": 2048, "ubatch": 2048}
    priors = {"roles": {"frontdoor": {"serving": {"launch": {"runtime": {"cache": cache}}}}}}
    commands = drift.projected_commands(manifest, registry, {}, {}, priors=priors)
    assert commands[8070][-4:] == ["-b", "2048", "-ub", "2048"]
    cache["batch"] = 512
    with pytest.raises(ValueError, match=":8070 serving shape batch disagrees"):
        drift.projected_commands(manifest, registry, {}, {}, priors=priors)


def test_cli_reports_benchmark_log_and_probe_failures(tmp_path, capsys):
    argv = ["llama-server", "--port", "8070", "-ngl", "all", "-ub", "2048"]
    log = tmp_path / "llama-server.log"
    log.write_text(log_line(64) * 10, encoding="utf-8")
    status = drift.main(
        [
            "--argv-only",
            "--json",
            "--benchmark-shape",
            "8070",
            "512",
            "2048",
            "--prefill-log",
            str(log),
            "--prefill-probe-tps",
            "425",
            "1264",
        ],
        process_provider=lambda: {1: argv},
        baseline_provider=lambda *_: ({8070: argv}, {}),
    )
    report = json.loads(capsys.readouterr().out)
    assert status == 1
    assert report["argv_drift"] == []
    assert [row["flag"] for row in report["benchmark_shape_drift"]] == ["-b"]
    assert [row["ok"] for row in report["prefill_checks"]] == [False, False]
