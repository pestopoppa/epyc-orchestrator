"""Numerical and strict-gate checks for the GDN inversion corpus."""

import numpy as np
import pytest

from scripts.benchmark import gdn_inv_regression_corpus as inv


@pytest.mark.parametrize("size", [16, 64])
@pytest.mark.parametrize("shape", ["baseline", "collinear", "rank_deficient"])
def test_solvers(size, shape):
    case = dict(c=size, shape=shape, beta=1.0, g=0.0, precision="fp16")
    a = inv.matrix(case)
    reference = inv.forward(a)
    for dtype, tol in ((np.float32, 0.002), (np.float16, 0.2)):
        assert inv.evaluate(a, inv.forward(a, dtype), reference, tol)["passed"]
    for block in (8, 16):
        for refinement in (0, 1):
            assert inv.evaluate(a, inv.mxr(a, block, refinement), reference, 0.002)["passed"]


def test_planted_failure_caught():
    a = inv.matrix(dict(c=64, shape="rank_deficient", beta=1.99, g=0.0, precision="fp32"))
    assert not inv.evaluate(a, inv.buggy_squaring(a), inv.forward(a), 0.002)["passed"]


def test_missing_case_invalidates():
    result = inv.gate(["a", "b"], [dict(id="a", passed=True)])
    assert not result["passed"]
    assert result["missing"] == ["b"]


def test_one_failure_cannot_be_averaged_away():
    rows = [dict(id=str(i), passed=i != 99) for i in range(100)]
    assert not inv.gate([str(i) for i in range(100)], rows)["passed"]


def test_corpus_coverage():
    cases = inv.corpus()
    assert len(cases) == 216
    assert {c["precision"] for c in cases} == {"fp16", "bf16", "fp32"}
    assert len({c["id"] for c in cases}) == len(cases)
