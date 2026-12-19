"""Tests for deterministic FINAL answer text cleanup."""

import json

import pytest

from src.repl_environment.context import _ContextMixin, _normalize_final_text
from src.security.tool_output_envelope import wrap_tool_output


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ordinary prose", "ordinary prose"),
        (r"$\boxed{320} + \frac{1}{2}$", r"$\boxed{320} + \frac{1}{2}$"),
        ("import sys\nprint(sys.version)\n", "import sys\nprint(sys.version)\n"),
        ("\x08oxed{320}", r"\boxed{320}"),
        ("\x0crac{1}{2}", r"\frac{1}{2}"),
        ("\x08oxed{1} \x0crac{1}{2} \x08oxed{2}", r"\boxed{1} \frac{1}{2} \boxed{2}"),
        ("a\tb\rc\n", "a\tb\rc\n"),
        (
            "python\nimport sys\ndef solve():\n    return 1\n",
            "import sys\ndef solve():\n    return 1\n",
        ),
        ("Python\nfrom collections import deque\n", "from collections import deque\n"),
        ("python\nis great", "python\nis great"),
        ("python\ndef broken(:\n", "python\ndef broken(:\n"),
        ("python", "python"),
        ("python\n# comment\n", "# comment\n"),
        ("python\nclass Example:\n    pass\n", "class Example:\n    pass\n"),
        ("python\n@decorator\ndef f():\n    pass\n", "@decorator\ndef f():\n    pass\n"),
        ("python\nimport x\n\x00", "python\nimport x\n\x00"),
    ],
)
def test_normalize_final_text(text, expected):
    assert _normalize_final_text(text) == expected


@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("\x08oxed{320} and \x0crac{1}{2}", r"\boxed{320} and \frac{1}{2}"),
        ("python\nimport sys\n", "import sys\n"),
    ],
)
def test_final_answer_normalizes_after_envelope_removal(body, expected, encoded):
    wrapped = wrap_tool_output(body, surface="tool", source="test", enabled=True)
    answer = json.dumps(wrapped) if encoded else wrapped
    assert _ContextMixin()._final_answer_text(answer) == expected
