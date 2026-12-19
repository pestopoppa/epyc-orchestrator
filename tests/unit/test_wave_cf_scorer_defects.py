import pytest

from debug_scorer import ScoringUnavailableError, _score_substring

CODE = "class Solution:\n    def f(self, root):\n        return flowerbed + left=None, ri + more"


def S(ans, exp, **c):
    return _score_substring(ans, exp, c)


@pytest.mark.parametrize("tail", ["flowerb", "left=None, ri", "answer = ne"])
def test_truncated_prefix(tail):
    full = f"def solve(self, x):\n    y = x + 1\n    z = y * 2\n    {tail}"
    ans = full + "ed_more_stuff\n    return z"
    assert S(ans, full)


def test_code_ws():
    head = "void f(\n    int &s, int &k, long long total_value_here) {\n    run();\n}"
    needle = head.replace("int &s, int &k", "int &s , int &k")
    assert S(head, needle)


def test_short_partial_fails():
    assert not S("concatenate", "cat")
    assert not S("123", "12")


@pytest.mark.parametrize("exp,ans", [
    ("288 \\pi", "288\\pi"),
    ("$(0,2),(0,-2),(4,23),(4,-23)$", "\\boxed{(0,2),(0,-2),(4,23),(4,-23)}"),
    ("$k \\geqslant 2$", "Therefore k >= 2"),
    ("$18.8^{\\circ}$", "$$x \\approx 18.8°$$"),
])
def test_math_pass(exp, ans):
    assert S(ans, exp)


@pytest.mark.parametrize("exp,ans", [
    ("$k \\geqslant 2$", "k >= 20"),
    ("$k \\geqslant 2$", "ok >= 2"),
    ("288 \\pi", "1288\\pi"),
    ("$18.8^{\\circ}$", "18.85°"),
])
def test_math_guards(exp, ans):
    assert not S(ans, exp)


def test_prbt4():
    with pytest.raises(ScoringUnavailableError):
        S("def x", "def ", language="python")
