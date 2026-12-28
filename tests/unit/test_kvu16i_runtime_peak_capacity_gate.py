"""Runtime growth contributes to the declared GPU serving footprint."""

import pytest

from scripts.server import stack_manifest as manifest


def gpu_row(growth=None):
    row = {
        "role": "test_gpu",
        "port": 8083,
        "on_gpu": True,
        "device": "ROCm1",
        "vram_non_kv_gib": 38.03,
        "kv_gib": 13.69,
    }
    if growth is not None:
        row["vram_runtime_growth_gib"] = growth
    return row


def test_missing_growth_defaults_to_zero(monkeypatch):
    original = manifest.master_serving_shape

    def without_growth(role):
        shape, source = original(role)
        return {k: v for k, v in shape.items() if k != "vram_runtime_growth_gib"}, source

    monkeypatch.setattr(manifest, "master_serving_shape", without_growth)
    rows = manifest.serving_shape_instances()
    assert rows
    assert all(row["vram_runtime_growth_gib"] == 0.0 for row in rows)
    monkeypatch.setattr(manifest, "serving_shape_instances", lambda: [gpu_row()])
    assert manifest.serving_shape_capacity_report()["gpu"]["required_gib"] == pytest.approx(51.72)


def test_measured_runtime_peak(monkeypatch):
    monkeypatch.setattr(manifest, "serving_shape_instances", lambda: [gpu_row(8.08)])
    gpu = manifest.serving_shape_capacity_report()["gpu"]
    assert gpu["required_gib"] == pytest.approx(59.80)
    assert gpu["fit"].ok


def test_registry_runtime_growth_and_measured_peak(monkeypatch):
    critic = manifest._load_master_registry()["server_mode"]["architect_critic"]
    assert critic["port"] == 8083
    shape = critic["serving_shape"]
    assert shape["vram_runtime_growth_gib"] == 8.08
    assert shape["vram_runtime_growth_evidence"].strip()

    row = next(row for row in manifest.serving_shape_instances() if row["port"] == 8083)
    assert row["role"] == "architect_critic"
    assert row["on_gpu"]
    assert row["vram_runtime_growth_gib"] == 8.08
    manifest.validate_serving_shape_capacity()

    original = manifest.kv_gib_for

    def measured_kv_gib(role, n_ctx, kv_quant):
        if role == "architect_critic":
            return 13.69
        return original(role, n_ctx, kv_quant)

    monkeypatch.setattr(manifest, "kv_gib_for", measured_kv_gib)
    gpu = manifest.serving_shape_capacity_report()["gpu"]
    assert gpu["required_gib"] == pytest.approx(59.80)
    assert gpu["fit"].ok
    manifest.validate_serving_shape_capacity()


def test_runtime_growth_rejects_lineup_over_capacity(monkeypatch):
    row = gpu_row()
    monkeypatch.setattr(manifest, "serving_shape_instances", lambda: [row])
    manifest.validate_serving_shape_capacity()
    row["vram_runtime_growth_gib"] = 13.0
    assert manifest.serving_shape_capacity_report()["gpu"]["required_gib"] == pytest.approx(64.72)
    with pytest.raises(ValueError, match="GPU.*OVERSUBSCRIBED"):
        manifest.validate_serving_shape_capacity()


@pytest.mark.parametrize("growth", [-1, float("nan"), float("inf"), "8.08", True, None])
def test_invalid_growth_fails_closed(monkeypatch, growth):
    row = gpu_row()
    row["vram_runtime_growth_gib"] = growth
    monkeypatch.setattr(manifest, "serving_shape_instances", lambda: [row])
    with pytest.raises(ValueError, match="vram_runtime_growth_gib"):
        manifest.validate_serving_shape_capacity()
