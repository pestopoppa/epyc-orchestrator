import numpy as np
import pytest

from scripts.benchmark import ev_bregman_ref_calib_screen as screen


def test_projection_simplex_and_optimality():
    p = np.tile([[0.9, 0.1], [0.1, 0.9]], (40, 1))
    r = np.tile([[0.7, 0.3], [0.3, 0.7]], (40, 1))
    result = screen.project(p, r)
    assert result["success"] and result["residual"] < 1e-8
    for primary, reference in zip(p[:2], r[:2]):
        q = result["map"][tuple(screen.quantize(primary[None, :])[0])]
        assert np.all(q >= 0) and q.sum() == pytest.approx(1)
        assert q == pytest.approx(reference, abs=1e-7)
    expected = np.sum(r[0] * np.log(r[0] / p[0]))
    assert result["objective"] == pytest.approx(expected, abs=1e-7)


def test_solver_failure_refuses_exact_identity():
    p, r, _ = screen.fixture(1, 100)
    fit = screen.project(p, r)
    fit["residual"] = 1
    out, refused, _ = screen.apply_adapter(p, fit, True)
    assert refused and np.array_equal(out, p)
    fit["residual"] = 0
    fit["success"] = False
    assert screen.apply_adapter(p, fit, True)[1]


@pytest.mark.parametrize("kind", ["dummy", "shuffled"])
def test_bad_references_refuse(kind):
    p, r, y = screen.fixture(11)
    bad = (
        np.full_like(r, 0.5)
        if kind == "dummy"
        else r[np.random.default_rng(42).permutation(len(r))]
    )
    assert not screen.reference_gate(p, bad, y)
    out, refused, _ = screen.apply_adapter(p, screen.project(p, r), False)
    assert refused and np.array_equal(out, p)


def test_screen_baseline_metrics_and_controls():
    result = screen.run()
    assert not result["refused"]
    assert all(v["refused"] and v["identity"] for v in result["negative_controls"].values())
    for baseline in ("temperature_scaling", "daca_dirichlet_affine"):
        assert set(result["deltas_bregman_minus_baseline"][baseline]) == {
            "log_loss",
            "brier",
            "ece",
        }
        assert all(np.isfinite(v) for v in result["metrics"][baseline].values())
    assert result["metrics"]["bregman"]["log_loss"] < result["metrics"]["primary"]["log_loss"]
