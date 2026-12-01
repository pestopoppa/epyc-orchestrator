"""scripts/ must kill only PIDs it captured, never by name pattern or port.

Origin: INC-20260731-broad-process-pattern-kills (CLAUDE.md Process Management):
`pkill -f llama-server` also matches earlyoom's argv on the shared host.
"""

import ast
import re
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
NAME_PATTERN_KILL = re.compile(
    r"\bpkill\b|\bkillall\b|\bfuser\s+-k\b|\bpgrep\b[^\n|]*\|\s*(?:xargs\s+)?kill\b"
)
# Anti-pattern critic rubric fixture describes wildcard pkill as a planted flaw.
_EXEMPT_FIXTURE_FILES = frozenset({"scripts/benchmark/critic_suite.py"})


def _python_docstring_lines(text: str) -> set[int]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    lines: set[int] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list) or not body:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
            and first.end_lineno is not None
        ):
            lines.update(range(first.lineno, first.end_lineno + 1))
    return lines


def test_scripts_never_kill_by_name_pattern():
    hits: list[str] = []
    for path in sorted(SCRIPTS.rglob("*")):
        if path.suffix not in {".sh", ".py"} or not path.is_file():
            continue
        rel = path.relative_to(SCRIPTS.parent).as_posix()
        if rel in _EXEMPT_FIXTURE_FILES:
            continue
        text = path.read_text(errors="replace")
        docstring_lines = _python_docstring_lines(text) if path.suffix == ".py" else set()
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("#") or lineno in docstring_lines:
                continue
            if NAME_PATTERN_KILL.search(line):
                hits.append(f"{rel}:{lineno}: {line.strip()}")
    assert hits == []
