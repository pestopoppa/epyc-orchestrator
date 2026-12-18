import numpy as np

from src.analysis import memrl_geometry_diag as g


def test_controls_geometry():
    c = g.make_controls(512, 64)
    assert set(c) == {"isotropic_gaussian", "constant", "rank_half", "rank_three_quarters"}
    nr = {k: g.sadl_metrics(v)["numerical_rank"] for k, v in c.items()}
    assert nr == {"isotropic_gaussian": 64, "constant": 0, "rank_half": 32, "rank_three_quarters": 48}
    iso, const = g.sadl_metrics(c["isotropic_gaussian"]), g.sadl_metrics(c["constant"])
    assert iso["effective_rank"] > 55 and const["effective_rank"] == 0.0
    assert np.isclose(g.sadl_metrics(c["rank_half"])["effective_rank"], 32, atol=3)
    assert np.array_equal(c["rank_half"], g.make_controls(512, 64)["rank_half"])


def test_sadl_fp64_math():
    x = np.zeros((4, 3))
    x[:, 0] = [1, -1, 1, -1]
    m = g.sadl_metrics(x)
    assert m["top1_energy"] == 1.0 and m["numerical_rank"] == 1
    assert np.isclose(m["effective_rank"], 1.0) and np.isclose(m["stable_rank"], 1.0)


def test_sigreg_detects_collapse():
    c = g.make_controls(512, 32)
    iso = g.sigreg_test(c["isotropic_gaussian"], n_null=30, n_proj=16)
    col = g.sigreg_test(c["rank_half"], n_null=30, n_proj=16)
    assert iso["p_value"] > 0.05 and abs(iso["z_score"]) < 4
    assert col["z_score"] > iso["z_score"] and col["p_value"] < 0.05


def test_whitening_train_only_no_leakage():
    rng = np.random.default_rng(0)
    tr = rng.standard_normal((200, 8)) + 5
    a = rng.standard_normal((20, 8))
    f1 = g.fit_transform("zca_whitened", tr)
    f2 = g.fit_transform("zca_whitened", tr)
    out = f1(a)
    assert np.allclose(out, f2(a)) and np.allclose(np.linalg.norm(out, axis=1), 1)
    # eval rows do not influence the fit: changing them leaves the train-fit transform unchanged
    assert np.allclose(f1(a[:5]), f1(a)[:5])
    assert np.allclose(g.fit_transform("mean_centered", tr)(tr).mean(0) @ np.ones(8), 0, atol=0.5)


def test_paired_regret_and_decision():
    base = {"_ok1": np.array([0, 0, 0, 1] * 50, bool), "_regret": np.array([.9, .9, .9, 0] * 50)}
    alt = {"_ok1": np.ones(200, bool), "_regret": np.zeros(200)}
    c = g.paired_compare(base, alt)
    assert c["regret_delta"] < 0 and c["ci95"][1] < 0 and c["significant_improvement"]
    assert g.decision({"x": c})["verdict"] != g.STOP
    same = g.paired_compare(base, base)
    assert same["regret_delta"] == 0 and not same["significant_improvement"]
    d = g.decision({"x": same})
    assert d["verdict"] == g.STOP and d["colab_p1_p3_g4_hours"] == 0


def test_ab_receipt_schema():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 400)
    X = rng.standard_normal((400, 16)) + np.eye(3)[y] @ rng.standard_normal((3, 16)) * 3
    r = g.run_ab(X, y, rng.uniform(0.5, 1, 400), rng.random(400) > 0.2, 3)
    assert set(r["transforms"]) == set(g.TRANSFORMS)
    assert set(r["contrasts"]) == {"mean_centered_minus_raw", "pca_whitened_minus_raw", "zca_whitened_minus_raw"}
    assert r["decision"]["colab_p1_p3_g4_hours"] == 0
    assert r["n_eval_total"] == r["n_eval_scored_success"] + r["n_eval_excluded_failure_outcome"]
    assert "_ok1" not in r["transforms"]["raw"]
