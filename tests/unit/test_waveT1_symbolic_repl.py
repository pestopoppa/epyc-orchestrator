"""Symbolic and numerical imports in the REPL."""

import pytest

from src.repl_environment import REPLEnvironment
from src.repl_environment.child_lane import close_lane


@pytest.mark.repl_in_process
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import sympy as s\nx = s.symbols('x')\nprint(s.solve(x**2 - 1, x))", "[-1, 1]"),
        ("import sympy as s\nx = s.symbols('x')\nprint(s.simplify(s.sin(x)**2 + s.cos(x)**2))", "1"),
        ("from sympy import Rational\nprint(Rational(1, 3) + Rational(1, 6))", "1/2"),
        ("import mpmath as m\nm.mp.dps = 40\nprint(m.sqrt(2))", "1.41421356237309504880168872420969807857"),
        ("import numpy as np\nprint(np.sum([1, 2, 3]))", "6"),
        ("from scipy.special import factorial\nprint(factorial(5))", "120.0"),
        ("from fractions import Fraction\nfrom decimal import Decimal\nimport cmath\nprint(Fraction(1, 2), Decimal('0.1'), cmath.sqrt(-1))", "1/2 0.1 1j"),
    ],
)
def test_computation(code, expected):
    result = REPLEnvironment(context="").execute(code)
    assert result.error is None, result.error
    assert result.output.strip() == expected


@pytest.mark.parametrize("module", ["os", "subprocess", "socket", "pathlib"])
def test_forbidden_imports(module):
    result = REPLEnvironment(context="").execute(f"import {module}\nprint({module})")
    assert result.error is not None


def test_child_does_not_inherit_site_packages(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_CHILD_LANE", "1")
    monkeypatch.setenv("ORCHESTRATOR_REPL_CHILD_CGROUP", "off")
    repl = REPLEnvironment(context="")
    try:
        result = repl.execute("from fractions import Fraction\nprint(Fraction(1, 2))")
        assert result.error is None, result.error
        assert result.output.strip() == "1/2"
        for module in ("sympy", "mpmath", "numpy", "scipy"):
            result = repl.execute(f"import {module} as package\nprint(package)")
            assert result.error and "No module named" in result.error
    finally:
        close_lane(repl)
