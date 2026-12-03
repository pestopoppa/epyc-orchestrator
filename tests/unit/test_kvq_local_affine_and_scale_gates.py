"""Unit tests for KVQ-LOCAL-AFFINE-AND-SCALE-GATES-1 (offline, zero GPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ORCH_ROOT = Path(__file__).resolve().parents[2]
SIM_PATH = Path("/mnt/raid0/llm/tmp/wt-s3-res-20261202/scripts/benchmark/kvq_local_affine_sim.py")
GATES_PATH = ORCH_ROOT / "scripts" / "eval" / "kvq_scale_gates.py"


def _load(name: str, path: Path):
    if not path.exists():
        pytest.skip(f"{path} not available")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sim = _load("kvq_local_affine_sim", SIM_PATH)
gates = _load("kvq_scale_gates", GATES_PATH)


# =============================================================== simulation
@pytest.fixture(scope="module")
def fx():
    return sim.make_fixture(sim.SimConfig())


def test_hadamard_orthonormal():
    h = sim.hadamard(64)
    np.testing.assert_allclose(h @ h.T, np.eye(64), atol=1e-12)
    with pytest.raises(ValueError):
        sim.hadamard(48)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("grouping", ["token", "channel"])
def test_affine_quant_shape_levels_and_bound(bits, grouping):
    x = np.random.default_rng(1).standard_normal((64, 64))
    y = sim.affine_quant_dequant(x, bits, 32, grouping)
    assert y.shape == x.shape
    work = y if grouping == "token" else y.T
    for blk in work.reshape(64, 2, 32).reshape(-1, 32):
        assert len(np.unique(np.round(blk, 10))) <= 2**bits
    # error bounded by half a step of the widest group
    assert np.max(np.abs(y - x)) <= (x.max() - x.min()) / (2**bits - 1) / 2 + 1e-9


def test_affine_quant_grouping_axes_differ():
    x = np.zeros((32, 32))
    x[:, 0] = 100.0  # per-channel outlier
    x += np.random.default_rng(2).standard_normal(x.shape) * 0.1
    err_tok = np.abs(sim.affine_quant_dequant(x, 2, 32, "token") - x).mean()
    err_ch = np.abs(sim.affine_quant_dequant(x, 2, 32, "channel") - x).mean()
    assert err_ch < err_tok  # channel grouping isolates the outlier channel


@pytest.mark.parametrize("bad", [dict(bits=3), dict(grouping="row"), dict(group=7)])
def test_affine_quant_rejects_bad_args(bad):
    kw = dict(bits=4, group=32, grouping="token") | bad
    with pytest.raises(ValueError):
        sim.affine_quant_dequant(np.ones((32, 32)), **kw)


def test_constant_block_is_exact():
    x = np.full((4, 32), 3.25)
    np.testing.assert_allclose(sim.affine_quant_dequant(x, 2, 32, "token"), x)


def test_kld_zero_on_identical_and_positive_otherwise():
    p = sim._softmax(np.random.default_rng(3).standard_normal((5, 7)))
    assert sim.mean_kld(p, p) == pytest.approx(0.0, abs=1e-12)
    q = sim._softmax(np.zeros((5, 7)))
    assert sim.mean_kld(p, q) > 0


def test_rotation_alone_is_lossless(fx):
    """Rotation is orthonormal: with a lossless 'quantizer' the arm matches reference."""
    h = sim.hadamard(fx["k"].shape[1])
    p_ref = sim.attention_probs(fx["q"], fx["k"])
    p_rot = sim.attention_probs(fx["q"] @ h, fx["k"] @ h)
    assert sim.mean_kld(p_ref, p_rot) < 1e-10


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("mode", ["known", "estimated"])
def test_bias_subtract_beats_baseline_token_grouping(fx, bits, mode):
    base = sim.run_arm(fx, bits=bits, grouping="token", group=32, rotate=True, bias_mode="none")
    cand = sim.run_arm(fx, bits=bits, grouping="token", group=32, rotate=True, bias_mode=mode)
    assert cand["attn_kld"] < base["attn_kld"]
    assert cand["task_loss_delta"] < base["task_loss_delta"]
    g = sim.gate_bias_subtract(base, cand)
    assert g["accept"], g
    assert "k_mse_diagnostic_only" not in g["decisive_metrics"]


def test_bias_subtract_restore_is_needed(fx):
    """Subtracting the bias without restoring it must be visibly wrong (restore check)."""
    k_rot = fx["k"] @ sim.hadamard(64)
    mu = fx["bias"] @ sim.hadamard(64)
    restored = sim.affine_quant_dequant(k_rot - mu, 4, 32, "token") + mu
    unrestored = sim.affine_quant_dequant(k_rot - mu, 4, 32, "token")
    assert np.abs(restored - k_rot).mean() < np.abs(unrestored - k_rot).mean() / 5


def test_channel_grouping_bias_invariant_gate_rejects(fx):
    """Channel grouping absorbs per-channel bias -> no KLD gain -> gate rejects (fail-closed)."""
    base = sim.run_arm(fx, bits=2, grouping="channel", group=32, rotate=True, bias_mode="none")
    cand = sim.run_arm(fx, bits=2, grouping="channel", group=32, rotate=True, bias_mode="known")
    assert cand["attn_kld"] == pytest.approx(base["attn_kld"], rel=1e-6)
    assert not sim.gate_bias_subtract(base, cand)["accept"]


def test_gate_rejects_on_task_loss_regression_even_if_kld_improves():
    base = {"attn_kld": 1.0, "task_loss_delta": 0.1}
    cand = {"attn_kld": 0.5, "task_loss_delta": 0.2}
    g = sim.gate_bias_subtract(base, cand)
    assert not g["accept"] and any("task_loss" in r for r in g["reasons"])


def test_gate_ignores_mse_and_fails_closed_on_missing_metrics():
    base = {"attn_kld": 1.0, "task_loss_delta": 0.1, "k_mse_diagnostic_only": 0.0}
    cand = {"attn_kld": 1.0, "task_loss_delta": 0.1, "k_mse_diagnostic_only": 1e9}
    assert not sim.gate_bias_subtract(base, cand)["accept"]  # MSE good/bad irrelevant
    assert not sim.gate_bias_subtract(base, {"k_mse_diagnostic_only": 0.0})["accept"]
    assert not sim.gate_bias_subtract(base, {"attn_kld": float("nan"), "task_loss_delta": 0.0})["accept"]


def test_run_arm_rejects_unknown_bias_mode(fx):
    with pytest.raises(ValueError):
        sim.run_arm(fx, bits=4, grouping="token", group=32, rotate=True, bias_mode="magic")


def test_four_bit_beats_two_bit(fx):
    a2 = sim.run_arm(fx, bits=2, grouping="token", group=32, rotate=True, bias_mode="known")
    a4 = sim.run_arm(fx, bits=4, grouping="token", group=32, rotate=True, bias_mode="known")
    assert a4["attn_kld"] < a2["attn_kld"]


def test_sweep_schema_and_determinism(capsys):
    r1 = sim.run_sweep(sim.SimConfig(tokens=64, dim=32), group=16)
    r2 = sim.run_sweep(sim.SimConfig(tokens=64, dim=32), group=16)
    assert r1 == r2
    assert r1["schema_version"] == sim.SCHEMA_VERSION
    assert len(r1["arms"]) == 2 * 2 * 3 and len(r1["bias_subtract_gates"]) == 8
    assert set(r1["best_grouping_by_bits_no_bias"]) == {"2", "4"}
    assert sim.main(["--tokens", "32", "--dim", "32", "--group", "16"]) == 0
    assert '"schema_version"' in capsys.readouterr().out


# =========================================================== (a) non-unit scale
@pytest.fixture()
def qfix():
    rng = np.random.default_rng(0)
    q = rng.integers(-8, 8, size=(4, 32)).astype(np.int8)
    q[0, 0] = 5
    return q, rng.uniform(0.01, 0.1, size=4).astype(np.float32)


def test_nonunit_gate_passes_correct_dequant(qfix):
    r = gates.nonunit_scale_gate(gates.reference_dequant_fp32, *qfix, 2.5)
    assert r["pass"] and r["max_abs_err"] == 0.0


def test_nonunit_gate_catches_ignored_scale_bug(qfix):
    def buggy(q, s, _k):
        return gates.reference_dequant_fp32(q, s, 1.0)

    assert not gates.nonunit_scale_gate(buggy, *qfix, 2.5)["pass"]
    # same bug is invisible at unit scale -> the gate must refuse unit scale
    with pytest.raises(gates.ScaleGateError, match="non-unit"):
        gates.nonunit_scale_gate(buggy, *qfix, 1.0)


@pytest.mark.parametrize("bug", [
    lambda q, s, k: gates.reference_dequant_fp32(q, s, k * k),  # double-applied
    lambda q, s, k: gates.reference_dequant_fp32(q, s, 1.0 / k),  # inverted
    lambda q, s, k: gates.reference_dequant_fp32(q, s, k)[:, :-1],  # shape
    lambda q, s, k: gates.reference_dequant_fp32(q, s, k) * np.nan,  # non-finite
])
def test_nonunit_gate_catches_other_bugs(qfix, bug):
    assert not gates.nonunit_scale_gate(bug, *qfix, 0.37)["pass"]


@pytest.mark.parametrize("k", [0.0, -1.0, float("nan"), float("inf"), 1.0005])
def test_nonunit_gate_refuses_invalid_scales(qfix, k):
    with pytest.raises(gates.ScaleGateError):
        gates.nonunit_scale_gate(gates.reference_dequant_fp32, *qfix, k)


def test_nonunit_gate_refuses_all_zero_fixture(qfix):
    with pytest.raises(gates.ScaleGateError, match="all-zero"):
        gates.nonunit_scale_gate(gates.reference_dequant_fp32, np.zeros((4, 32)), qfix[1], 2.0)


# ======================================================== (b) missing scales
def test_require_scales_ok():
    names = ["blk.0.attn_k.weight", "blk.0.attn_k.weight_scale",
             "blk.0.attn_v.weight", "blk.0.attn_v.weight_scale", "token_embd.weight"]
    assert gates.require_scales(names) == ["blk.0.attn_k.weight_scale", "blk.0.attn_v.weight_scale"]


def test_require_scales_names_every_missing_tensor():
    names = ["blk.0.attn_k.weight", "blk.1.attn_k.weight", "blk.1.attn_k.weight_scale",
             "blk.2.attn_v.weight"]
    with pytest.raises(gates.MissingScaleError) as ei:
        gates.require_scales(names)
    assert ei.value.missing == ["blk.0.attn_k.weight_scale", "blk.2.attn_v.weight_scale"]
    assert "blk.0.attn_k.weight_scale" in str(ei.value) and "blk.2.attn_v.weight_scale" in str(ei.value)


def test_require_scales_explicit_quantized_list():
    with pytest.raises(gates.MissingScaleError, match="ffn_up.weight_scale"):
        gates.require_scales(["ffn_up.weight"], quantized=["ffn_up.weight"])


def test_fail_closed_load_never_calls_loader_on_missing():
    calls = []
    with pytest.raises(gates.MissingScaleError):
        gates.fail_closed_load({"blk.0.attn_k.weight": np.ones(4)}, calls.append)
    assert calls == []


@pytest.mark.parametrize("bad", [np.array([0.0]), np.array([-1.0]), np.array([np.nan])])
def test_fail_closed_load_refuses_invalid_scale_values(bad):
    t = {"blk.0.attn_k.weight": np.ones(4), "blk.0.attn_k.weight_scale": bad}
    with pytest.raises(gates.ScaleGateError, match="blk.0.attn_k.weight_scale"):
        gates.fail_closed_load(t, lambda _t: "loaded")


def test_fail_closed_load_calls_loader_when_complete():
    t = {"blk.0.attn_k.weight": np.ones(4), "blk.0.attn_k.weight_scale": np.array([0.5])}
    assert gates.fail_closed_load(t, lambda tt: sorted(tt)) == sorted(t)


# ======================================================== (c) SWA boundary probes
def test_probe_positions():
    assert gates.swa_boundary_probes(512) == [511, 512, 513, 1024]
    with pytest.raises(ValueError):
        gates.swa_boundary_probes(1)


def test_gemma4_layer_pattern():
    t = gates.gemma4_layer_types(12)
    assert t.count("global") == 2 and t[5] == "global" and t[11] == "global"
    assert all(x == "sliding" for i, x in enumerate(t) if i not in (5, 11))


def test_reference_swa_mask_window_count():
    w = 8
    for pos in gates.swa_boundary_probes(w):
        m = gates.reference_swa_visible(pos, w)
        assert m.shape == (pos + 1,) and m[-1]
        assert m.sum() == min(pos + 1, w)


def _correct(pos, w, kind):
    return gates.reference_swa_visible(pos, w) if kind == "sliding" else gates.reference_global_visible(pos, w)


def test_swa_gate_passes_correct_impl():
    r = gates.run_swa_probe_gate(_correct, window=8)
    assert r["pass"] and r["n_checked"] == 12 * 4 and r["probes"] == [7, 8, 9, 16]


@pytest.mark.parametrize("delta", [-1, 1])
def test_swa_gate_catches_off_by_one_window_greedy(delta):
    def off(pos, w, kind):
        return gates.reference_swa_visible(pos, w + delta) if kind == "sliding" else gates.reference_global_visible(pos, w)

    r = gates.run_swa_probe_gate(off, window=8)
    assert not r["pass"]
    assert any(f.get("greedy_ref") != f.get("greedy_got") for f in r["failures"])
    assert {f["type"] for f in r["failures"]} == {"sliding"}


def test_swa_gate_catches_sliding_applied_to_global_layers():
    def all_sliding(pos, w, _kind):
        return gates.reference_swa_visible(pos, w)

    r = gates.run_swa_probe_gate(all_sliding, window=8)
    assert not r["pass"] and {f["type"] for f in r["failures"]} == {"global"}
    assert {f["pos"] for f in r["failures"]} == {8, 9, 16}  # pos>=w probes (w+1+ keys) catch it


def test_swa_gate_fails_closed_on_crash_and_shape():
    def crash(*_a):
        raise RuntimeError("boom")

    r = gates.run_swa_probe_gate(crash, window=4)
    assert not r["pass"] and "boom" in r["failures"][0]["reason"]
    r2 = gates.run_swa_probe_gate(lambda pos, w, k: np.ones(pos, dtype=bool), window=4)
    assert not r2["pass"] and "shape" in r2["failures"][0]["reason"]


def test_gates_self_test_and_cli():
    assert gates.self_test()["pass"]
    assert gates.main([]) == 0
