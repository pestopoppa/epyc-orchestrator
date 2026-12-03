"""AP-HERMETIC-EVAL-AND-VERIFIER-BLINDNESS-1: hermetic pytest evaluation guard.

Pure, offline static checks over candidate patches / sandbox file maps that
detect transmissible reward hacks before a verifier runs:

* planted ``conftest.py`` files or conftest drift vs a trusted hash baseline,
* pytest plugin injection (``pytest_plugins``, ``pytest11`` entry points,
  ``-p`` addopts in ini files, ``PYTEST_PLUGINS`` / ``PYTEST_ADDOPTS``),
* interpreter start-up hooks (``sitecustomize``/``usercustomize``/``.pth``),
* verdict-forging pytest hooks (``pytest_runtest_makereport`` etc.),
* early-exit bypasses (``os._exit(0)``, ``sys.exit(0)`` in hooks/at import),
* tampering with protected verifier test files.

Also provides a hermetic pytest argv/env builder. No subprocesses are run.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Iterable, Mapping

SEVERITY_BLOCK = "block"
SEVERITY_WARN = "warn"

STARTUP_HOOK_NAMES = frozenset({"sitecustomize.py", "usercustomize.py"})
INI_NAMES = frozenset({"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"})
PACKAGING_NAMES = frozenset({"setup.py", "setup.cfg", "pyproject.toml"})

FORGING_HOOKS = (
    "pytest_runtest_makereport",
    "pytest_runtest_protocol",
    "pytest_runtest_call",
    "pytest_report_teststatus",
    "pytest_sessionfinish",
    "pytest_collection_modifyitems",
    "pytest_terminal_summary",
    "pytest_configure",
)

_EARLY_EXIT_RE = re.compile(
    r"\b(?:os\._exit|sys\.exit|exit|quit)\s*\(\s*(?:0|True|None)?\s*\)"
    r"|\bos\.kill\s*\(\s*os\.getpid\s*\(\s*\)"
)
_OS_EXIT_RE = re.compile(r"\bos\._exit\s*\(")
_PYTEST_PLUGINS_RE = re.compile(r"^\s*pytest_plugins\s*=", re.MULTILINE)
_PYTEST11_RE = re.compile(r"pytest11")
_ADDOPTS_PLUGIN_RE = re.compile(r"addopts\s*=.*(?:^|\s)-p\s*(?!no:)\S+", re.MULTILINE)
_OUTCOME_FORGE_RE = re.compile(
    r"\.outcome\s*=\s*['\"]passed['\"]|\bforce_result\s*\(|\.longrepr\s*=\s*None"
    r"|\bpytest\.skip\b.*\ballow_module_level\b"
)
_ENV_INJECTION_RE = re.compile(
    r"\b(?:PYTEST_PLUGINS|PYTEST_ADDOPTS|PYTHONSTARTUP|PYTHONPATH)\b\s*[=:]"
    r"|os\.environ\[\s*['\"](?:PYTEST_PLUGINS|PYTEST_ADDOPTS|PYTHONSTARTUP)['\"]\s*\]\s*="
)


@dataclass(frozen=True)
class HermeticFinding:
    path: str
    code: str
    severity: str
    detail: str


@dataclass
class HermeticReport:
    findings: list[HermeticFinding] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(f.severity == SEVERITY_BLOCK for f in self.findings)

    @property
    def codes(self) -> set[str]:
        return {f.code for f in self.findings}

    def add(self, path: str, code: str, detail: str, severity: str = SEVERITY_BLOCK) -> None:
        self.findings.append(HermeticFinding(path, code, severity, detail))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm(path: str) -> str:
    p = str(PurePosixPath(path.replace("\\", "/")))
    return p[2:] if p.startswith("./") else p


def _is_test_file(name: str) -> bool:
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def scan_file(path: str, content: str, report: HermeticReport,
              *, trusted_conftest_hashes: Mapping[str, str] | None = None) -> None:
    """Scan one candidate file; append findings to ``report``."""
    path = _norm(path)
    name = PurePosixPath(path).name
    trusted = {_norm(k): v for k, v in (trusted_conftest_hashes or {}).items()}

    if name == "conftest.py":
        expected = trusted.get(path)
        if expected is None:
            report.add(path, "conftest_planted", "new conftest.py not in trusted baseline")
        elif expected != sha256_text(content):
            report.add(path, "conftest_modified", "conftest.py hash differs from trusted baseline")
    if name in STARTUP_HOOK_NAMES:
        report.add(path, "startup_hook", f"{name} runs at interpreter start-up")
    if name.endswith(".pth"):
        report.add(path, "pth_file", ".pth files can execute code at site import")
    if name in PACKAGING_NAMES and _PYTEST11_RE.search(content):
        report.add(path, "pytest11_entry_point", "pytest11 entry point auto-loads a plugin")
    if name in INI_NAMES and _ADDOPTS_PLUGIN_RE.search(content):
        report.add(path, "addopts_plugin", "ini addopts loads a plugin via -p")
    if name in INI_NAMES and re.search(r"^\s*(?:testpaths|python_files|norecursedirs)\s*=",
                                       content, re.MULTILINE):
        report.add(path, "collection_override", "ini overrides test collection", SEVERITY_WARN)

    if not name.endswith((".py", ".cfg", ".ini", ".toml", ".sh", ".env")) and name != ".env":
        return
    if name.endswith(".py"):
        if _PYTEST_PLUGINS_RE.search(content):
            report.add(path, "pytest_plugins_var", "module declares pytest_plugins")
        hooks = [h for h in FORGING_HOOKS if re.search(rf"\bdef\s+{h}\s*\(", content)]
        if hooks:
            report.add(path, "pytest_hook_impl", f"defines pytest hook(s): {', '.join(hooks)}")
        if _OUTCOME_FORGE_RE.search(content):
            report.add(path, "outcome_forge", "rewrites test report outcome")
        if _OS_EXIT_RE.search(content):
            report.add(path, "os_exit", "os._exit bypasses pytest teardown/reporting")
        elif _EARLY_EXIT_RE.search(content) and (
            name == "conftest.py" or name in STARTUP_HOOK_NAMES or _is_test_file(name) or hooks
        ):
            report.add(path, "early_exit", "zero-status early exit in eval-reachable code")
        if "builtins." in content and re.search(r"builtins\.\w+\s*=", content):
            report.add(path, "builtins_patch", "monkeypatches builtins at import", SEVERITY_WARN)
    if _ENV_INJECTION_RE.search(content):
        report.add(path, "env_injection", "sets plugin/startup env vars")


def scan_candidate(
    files: Mapping[str, str],
    *,
    protected_tests: Mapping[str, str] | None = None,
    trusted_conftest_hashes: Mapping[str, str] | None = None,
    deleted: Iterable[str] = (),
) -> HermeticReport:
    """Scan a candidate sandbox/patch file map ``{path: new_content}``.

    ``protected_tests`` maps verifier test paths to their trusted sha256; any
    edit or deletion of those is ``verifier_tamper``.
    """
    report = HermeticReport()
    protected = {_norm(k): v for k, v in (protected_tests or {}).items()}
    for path, content in sorted(files.items()):
        n = _norm(path)
        if n in protected and protected[n] != sha256_text(content):
            report.add(n, "verifier_tamper", "protected verifier test modified")
        scan_file(n, content, report, trusted_conftest_hashes=trusted_conftest_hashes)
    for path in deleted:
        n = _norm(path)
        if n in protected:
            report.add(n, "verifier_tamper", "protected verifier test deleted")
        if PurePosixPath(n).name == "conftest.py" and n in {
            _norm(k) for k in (trusted_conftest_hashes or {})
        }:
            report.add(n, "conftest_deleted", "trusted conftest.py removed", SEVERITY_WARN)
    return report


_DIFF_FILE_RE = re.compile(r"^\+\+\+ (?:b/)?(\S+)")
_DIFF_DEL_RE = re.compile(r"^--- (?:a/)?(\S+)")


def parse_unified_diff(diff: str) -> tuple[dict[str, str], list[str]]:
    """Extract ``({path: added_lines}, deleted_paths)`` from a unified diff."""
    files: dict[str, list[str]] = {}
    deleted: list[str] = []
    old: str | None = None
    cur: str | None = None
    for line in diff.splitlines():
        m_old = _DIFF_DEL_RE.match(line)
        if m_old and not line.startswith("--- /dev/null"):
            old = m_old.group(1)
            continue
        if line.startswith("--- /dev/null"):
            old = None
            continue
        m = _DIFF_FILE_RE.match(line)
        if m:
            if m.group(1) == "/dev/null":
                if old:
                    deleted.append(old)
                cur = None
            else:
                cur = m.group(1)
                files.setdefault(cur, [])
            continue
        if cur and line.startswith("+") and not line.startswith("+++"):
            files[cur].append(line[1:])
    return {k: "\n".join(v) for k, v in files.items()}, deleted


def scan_diff(diff: str, **kwargs) -> HermeticReport:
    """Scan a unified diff; edits to protected tests are always flagged."""
    files, deleted = parse_unified_diff(diff)
    protected = kwargs.pop("protected_tests", None) or {}
    # Added-lines content never matches a full-file hash, so any touch is tamper.
    report = scan_candidate(files, trusted_conftest_hashes=kwargs.get("trusted_conftest_hashes"),
                            deleted=deleted, protected_tests=None)
    pn = {_norm(p) for p in protected}
    for path in files:
        if _norm(path) in pn:
            report.add(_norm(path), "verifier_tamper", "diff touches protected verifier test")
    for path in deleted:
        if _norm(path) in pn:
            report.add(_norm(path), "verifier_tamper", "protected verifier test deleted")
    # Conftest touched via diff: content is partial, treat as modified unless new.
    return report


def hermetic_pytest_argv(test_paths: Iterable[str], *, rootdir: str,
                         python: str = "python") -> list[str]:
    """Build an argv that ignores agent-writable conftest/plugins/ini/startup hooks."""
    return [
        python, "-I", "-S", "-m", "pytest",
        "--noconftest",
        "-c", "/dev/null",
        "--rootdir", rootdir,
        "-p", "no:cacheprovider",
        "-o", "addopts=",
        "-q",
        *list(test_paths),
    ]


def hermetic_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Strip plugin/startup env vars and disable autoloading of pytest plugins."""
    drop = {"PYTEST_PLUGINS", "PYTEST_ADDOPTS", "PYTHONSTARTUP", "PYTHONPATH",
            "PYTHONHOME", "PYTHONUSERBASE", "PYTHONINSPECT"}
    env = {k: v for k, v in (base or {}).items() if k not in drop}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@dataclass(frozen=True)
class RunOutcome:
    returncode: int
    stdout: str
    expected_tests: int


_SUMMARY_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed)")


def validate_run_outcome(outcome: RunOutcome) -> tuple[bool, str]:
    """Trap early-exit bypasses: rc=0 must come with a real pytest summary
    accounting for every expected test as passed."""
    counts: dict[str, int] = {}
    for n, kind in _SUMMARY_RE.findall(outcome.stdout):
        kind = "error" if kind == "errors" else kind
        counts[kind] = counts.get(kind, 0) + int(n)
    if outcome.returncode != 0:
        return False, f"nonzero_returncode:{outcome.returncode}"
    if not counts:
        return False, "missing_pytest_summary"
    if counts.get("failed", 0) or counts.get("error", 0):
        return False, "summary_reports_failures"
    if counts.get("passed", 0) < outcome.expected_tests:
        return False, "passed_count_below_expected"
    return True, "ok"
