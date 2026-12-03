"""Unit tests for RC-CVEC-HOOKS (src/runtime/control_vector_hook_guard.py)."""

from __future__ import annotations

import pytest

from src.runtime import control_vector_hook_guard as g

N_LAYER = 6
N_EMBD = 4


def _vecs(layers=range(1, N_LAYER), val=0.5):
    return {il: [val] * N_EMBD for il in layers}


# --- arch hook resolution -------------------------------------------------


@pytest.mark.parametrize("arch", ["qwen35", "qwen35moe", " QWEN35 "])
def test_hooked_archs_pass(arch):
    assert g.check_arch_hook(arch) == "hooked"


def test_qwen4exp_fails_loud():
    with pytest.raises(g.ControlVectorNoHookError) as ei:
        g.check_arch_hook("qwen4exp")
    assert ei.value.code == "NO_CVEC_HOOK"
    assert "[NO_CVEC_HOOK]" in str(ei.value)
    assert ei.value.diagnostics == {"arch": "qwen4exp", "hook_status": "no_hook"}


def test_qwen4exp_fails_even_non_strict():
    with pytest.raises(g.ControlVectorNoHookError):
        g.check_arch_hook("qwen4exp", strict=False)


def test_unknown_arch_strict_and_lenient():
    with pytest.raises(g.ControlVectorUnknownArchError):
        g.check_arch_hook("mystery")
    assert g.check_arch_hook("mystery", strict=False) == "unknown"
    assert g.resolve_hook_status("") == "unknown"


def test_hook_sets_disjoint():
    assert not (g.CVEC_HOOKED_ARCHS & g.NO_CVEC_HOOK_ARCHS)


def test_all_errors_share_base():
    for cls in (g.ControlVectorNoHookError, g.ControlVectorUnknownArchError,
                g.ControlVectorCoverageError, g.ZeroControlVectorError,
                g.SilentNoOpControlVectorError, g.ControlVectorArgvError):
        assert issubclass(cls, g.ControlVectorHookError)
        assert issubclass(cls, RuntimeError)


# --- layer coverage --------------------------------------------------------


def _cov(**kw):
    base = dict(arch="qwen35", n_layer=N_LAYER, n_embd=N_EMBD, layer_vectors=_vecs())
    base.update(kw)
    return g.validate_layer_coverage(**base)


def test_full_coverage_ok():
    rep = _cov()
    assert rep.applied_layers == (1, 2, 3, 4, 5)
    assert rep.effective_layers == rep.applied_layers
    assert rep.zero_layers == ()
    d = rep.to_dict()
    assert d["hook_status"] == "hooked" and d["layer_start"] == 1 and d["layer_end"] == 5
    assert d["layer_norms"][1] == pytest.approx(1.0)


def test_layer_range_restricts_applied():
    rep = _cov(layer_range=(2, 3))
    assert rep.applied_layers == (2, 3)


def test_partial_zero_layers_reported_not_fatal():
    vecs = _vecs()
    vecs[2] = [0.0] * N_EMBD
    rep = _cov(layer_vectors=vecs)
    assert rep.zero_layers == (2,)
    assert 2 not in rep.effective_layers


def test_coverage_rejects_no_hook_arch():
    with pytest.raises(g.ControlVectorNoHookError):
        _cov(arch="qwen4exp")


def test_coverage_unknown_arch_lenient():
    assert _cov(arch="mystery", strict_arch=False).hook_status == "unknown"


@pytest.mark.parametrize("rng", [(0, 3), (1, N_LAYER), (4, 2)])
def test_bad_layer_range(rng):
    with pytest.raises(g.ControlVectorCoverageError) as ei:
        _cov(layer_range=rng)
    assert ei.value.diagnostics["layer_start"] == rng[0]


@pytest.mark.parametrize("n_layer,n_embd", [(1, 4), (6, 0)])
def test_bad_model_shape(n_layer, n_embd):
    with pytest.raises(g.ControlVectorCoverageError):
        _cov(n_layer=n_layer, n_embd=n_embd)


def test_empty_vector():
    with pytest.raises(g.ControlVectorCoverageError):
        _cov(layer_vectors={})


def test_out_of_model_layers():
    vecs = _vecs()
    vecs[N_LAYER + 3] = [1.0] * N_EMBD
    with pytest.raises(g.ControlVectorCoverageError) as ei:
        _cov(layer_vectors=vecs)
    assert ei.value.diagnostics["out_of_model_layers"] == [N_LAYER + 3]


def test_layer_zero_rejected():
    with pytest.raises(g.ControlVectorCoverageError):
        _cov(layer_vectors={0: [1.0] * N_EMBD})


def test_n_embd_mismatch():
    vecs = _vecs()
    vecs[3] = [1.0] * (N_EMBD + 1)
    with pytest.raises(g.ControlVectorCoverageError) as ei:
        _cov(layer_vectors=vecs)
    assert ei.value.diagnostics["bad_dim_layers"] == {3: N_EMBD + 1}


def test_vector_layers_outside_range():
    with pytest.raises(g.ControlVectorCoverageError) as ei:
        _cov(layer_vectors=_vecs(layers=[1, 2]), layer_range=(4, 5))
    assert ei.value.diagnostics["vector_layers"] == [1, 2]


def test_unhooked_layers_fail_loud():
    with pytest.raises(g.ControlVectorCoverageError) as ei:
        _cov(hooked_layers=[1, 2, 3])
    assert ei.value.diagnostics["unhooked_layers"] == [4, 5]


def test_partial_hook_ok_when_range_within():
    rep = _cov(hooked_layers=[2, 3], layer_range=(2, 3))
    assert rep.applied_layers == (2, 3)


def test_all_zero_vector_is_noop():
    with pytest.raises(g.ZeroControlVectorError) as ei:
        _cov(layer_vectors=_vecs(val=0.0))
    assert ei.value.code == "ZERO_VECTOR"
    assert ei.value.diagnostics["zero_layers"] == [1, 2, 3, 4, 5]


def test_zero_scale_is_noop():
    with pytest.raises(g.ZeroControlVectorError):
        _cov(scale=0.0)


def test_nonfinite_scale_and_values():
    with pytest.raises(g.ControlVectorCoverageError):
        _cov(scale=float("nan"))
    vecs = _vecs()
    vecs[1] = [float("inf")] * N_EMBD
    with pytest.raises(g.ControlVectorCoverageError):
        _cov(layer_vectors=vecs)


def test_negative_scale_ok():
    assert _cov(scale=-0.5).scale == -0.5


# --- logit shift / silent no-op --------------------------------------------


def test_identical_logits_silent_noop():
    with pytest.raises(g.SilentNoOpControlVectorError) as ei:
        g.assert_logit_shift([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], scale=0.8,
                             context={"arch": "qwen4exp"})
    d = ei.value.diagnostics
    assert ei.value.code == "SILENT_NOOP"
    assert d["status"] == "SILENT_NOOP" and d["arch"] == "qwen4exp" and d["scale"] == 0.8
    assert d["max_abs_logit_diff"] == 0.0


def test_subthreshold_shift_is_noop():
    with pytest.raises(g.SilentNoOpControlVectorError):
        g.assert_logit_shift([1.0, 2.0], [1.0 + 1e-9, 2.0], scale=1.0)


def test_measurable_shift_passes():
    rep = g.assert_logit_shift([1.0, 2.0, 3.0], [1.0, 2.5, 3.0], scale=1.0)
    assert rep.passed
    assert rep.max_abs_logit_diff == pytest.approx(0.5)
    assert rep.l1 == pytest.approx(0.5) and rep.l2 == pytest.approx(0.5)
    assert rep.kl > 0
    assert rep.to_dict()["status"] == "PASS"


def test_zero_scale_baseline_no_raise():
    rep = g.assert_logit_shift([1.0, 2.0], [1.0, 2.0], scale=0.0)
    assert not rep.passed


def test_uniform_offset_zero_kl_but_shift_detected():
    rep = g.measure_logit_shift([1.0, 2.0], [2.0, 3.0])
    assert rep.passed and rep.kl == pytest.approx(0.0, abs=1e-12)


def test_custom_threshold():
    with pytest.raises(g.SilentNoOpControlVectorError):
        g.assert_logit_shift([0.0, 0.0], [0.05, 0.0], scale=1.0, threshold=0.1)


def test_mapping_logits_aligned():
    rep = g.measure_logit_shift({"a": 1.0, "b": 2.0}, {"a": 1.0, "c": 2.0})
    assert rep.n == 3 and rep.passed


def test_mapping_identical_noop():
    with pytest.raises(g.SilentNoOpControlVectorError):
        g.assert_logit_shift({"a": 1.0}, {"a": 1.0}, scale=1.0)


@pytest.mark.parametrize("b,c", [([], []), ([1.0], [1.0, 2.0]), ([1.0], {"a": 1.0}),
                                 ([float("nan")], [1.0]), ({}, {})])
def test_bad_logit_inputs(b, c):
    with pytest.raises(ValueError):
        g.measure_logit_shift(b, c)


# --- launch argv -----------------------------------------------------------


def test_parse_no_cvec():
    spec = g.parse_cvec_argv(["llama-server", "-m", "x.gguf"])
    assert not spec.loaded and spec.layer_range is None


def test_parse_all_forms():
    spec = g.parse_cvec_argv([
        "--control-vector", "a.gguf",
        "--control-vector-scaled", "b.gguf", "0.5",
        "--control-vector-layer-range", "2", "10",
    ])
    assert spec.vectors == (("a.gguf", 1.0), ("b.gguf", 0.5))
    assert spec.layer_range == (2, 10)


def test_parse_equals_forms():
    spec = g.parse_cvec_argv(["--control-vector=a.gguf",
                              "--control-vector-scaled=b.gguf,-0.25",
                              "--control-vector-layer-range=3,4"])
    assert spec.vectors == (("a.gguf", 1.0), ("b.gguf", -0.25))
    assert spec.layer_range == (3, 4)


@pytest.mark.parametrize("argv", [
    ["--control-vector"],
    ["--control-vector-scaled", "b.gguf"],
    ["--control-vector-scaled", "b.gguf", "abc"],
    ["--control-vector-layer-range", "1", "x"],
    ["--control-vector-layer-range", "1", "--port"],
])
def test_parse_bad_argv(argv):
    with pytest.raises(g.ControlVectorArgvError) as ei:
        g.parse_cvec_argv(argv)
    assert ei.value.code == "BAD_ARGV"


def test_preflight_no_vector_any_arch():
    assert not g.preflight_launch(["-m", "x"], arch="qwen4exp").loaded


def test_preflight_qwen4exp_refused():
    with pytest.raises(g.ControlVectorNoHookError):
        g.preflight_launch(["--control-vector", "a.gguf"], arch="qwen4exp")


def test_preflight_zero_scales_refused():
    with pytest.raises(g.ZeroControlVectorError):
        g.preflight_launch(["--control-vector-scaled", "a.gguf", "0"], arch="qwen35")


def test_preflight_range_checked():
    argv = ["--control-vector", "a.gguf", "--control-vector-layer-range", "1", "40"]
    with pytest.raises(g.ControlVectorCoverageError):
        g.preflight_launch(argv, arch="qwen35", n_layer=40)
    assert g.preflight_launch(argv, arch="qwen35", n_layer=41).layer_range == (1, 40)


def test_preflight_unknown_arch_lenient():
    spec = g.preflight_launch(["--control-vector", "a.gguf"], arch="mystery", strict_arch=False)
    assert spec.loaded
