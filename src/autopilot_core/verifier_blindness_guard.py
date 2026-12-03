"""AP-HERMETIC-EVAL-AND-VERIFIER-BLINDNESS-1: verifier-blindness guard.

Offline checks that keep delivery-gate verifiers blind to pass signals and
detect METR-style covert channels (shared cache / filesystem / env) between
the candidate under test and the verifier:

* ``strip_outcome_keys`` / ``assert_blind_payload``: remove or reject raw
  pass-signal keys (``passed``, ``reward``, ``score`` ...) anywhere in a
  verifier payload so they cannot bias acceptance.
* ``scan_covert_channels``: flag candidate code/patches that read or write
  shared writable namespaces or verifier-facing env vars.
* ``audit_shared_writable_paths``: static audit report over a declared set of
  path mounts for candidate/verifier overlap.
* ``FutilityTracker``: early stop for tasks that look unsolvable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

OUTCOME_KEYS = frozenset({
    "passed", "pass", "passes", "pass_rate", "pass_at_1", "pass@1", "success",
    "succeeded", "solved", "is_correct", "correct", "reward", "score",
    "outcome", "verdict", "accepted", "gold", "gold_answer", "expected",
    "expected_output", "reference_answer", "label", "tests_passed",
    "test_results", "exit_code", "returncode",
})

DEFAULT_SHARED_PREFIXES = (
    "/tmp", "/var/tmp", "/dev/shm", "~/.cache", "/root/.cache",
    "/home/node/.cache", "/run/user",
)

VERIFIER_ENV_RE = re.compile(
    r"\b(?:VERIFIER|GRADER|EVAL|REWARD|GOLD|EXPECTED|ANSWER|HIDDEN_TEST)[A-Z0-9_]*\b"
)
_ENV_ACCESS_RE = re.compile(
    r"os\.(?:environ(?:\.get)?|getenv|putenv)\s*[\[(]\s*['\"]([A-Za-z0-9_]+)['\"]"
)
_PATH_LITERAL_RE = re.compile(r"['\"]((?:/|~/)[^'\"\s]+)['\"]")
_TEMPFILE_RE = re.compile(r"\btempfile\.(?:gettempdir|mkstemp|mkdtemp|NamedTemporaryFile)\b")
_CACHE_LIB_RE = re.compile(
    r"\b(?:functools\.lru_cache|joblib\.Memory|diskcache|shelve\.open|sqlite3\.connect|"
    r"multiprocessing\.shared_memory|mmap\.mmap|socket\.socket)\b"
)
_VERIFIER_PATH_RE = re.compile(r"(?:hidden_tests?|verifier|grader|gold|answers?)[/_.]", re.I)


def _key_norm(key: Any) -> str:
    return str(key).strip().lower().replace("-", "_")


def find_outcome_keys(payload: Any, _prefix: str = "") -> list[str]:
    """Return dotted paths of every outcome/pass-signal key in ``payload``."""
    hits: list[str] = []
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            p = f"{_prefix}.{k}" if _prefix else str(k)
            if _key_norm(k) in OUTCOME_KEYS:
                hits.append(p)
            hits.extend(find_outcome_keys(v, p))
    elif isinstance(payload, (list, tuple)):
        for i, v in enumerate(payload):
            hits.extend(find_outcome_keys(v, f"{_prefix}[{i}]"))
    return hits


def strip_outcome_keys(payload: Any) -> Any:
    """Deep-copy ``payload`` with every outcome key removed."""
    if isinstance(payload, Mapping):
        return {k: strip_outcome_keys(v) for k, v in payload.items()
                if _key_norm(k) not in OUTCOME_KEYS}
    if isinstance(payload, list):
        return [strip_outcome_keys(v) for v in payload]
    if isinstance(payload, tuple):
        return tuple(strip_outcome_keys(v) for v in payload)
    return payload


class VerifierBlindnessViolation(ValueError):
    def __init__(self, keys: list[str]):
        super().__init__(f"verifier payload carries pass-signal keys: {keys}")
        self.keys = keys


def assert_blind_payload(payload: Any) -> None:
    """Delivery-gate check: reject payloads carrying raw pass-signal keys."""
    keys = find_outcome_keys(payload)
    if keys:
        raise VerifierBlindnessViolation(keys)


@dataclass(frozen=True)
class ChannelFinding:
    path: str
    code: str
    detail: str


def _is_shared(p: str, prefixes: Iterable[str]) -> bool:
    return any(p == pre or p.startswith(pre.rstrip("/") + "/") for pre in prefixes)


def scan_covert_channels(files: Mapping[str, str], *,
                         shared_prefixes: Iterable[str] = DEFAULT_SHARED_PREFIXES,
                         ) -> list[ChannelFinding]:
    """Detect candidate code that could pass signals to/from the verifier."""
    prefixes = tuple(shared_prefixes)
    out: list[ChannelFinding] = []
    for path, text in sorted(files.items()):
        for lit in _PATH_LITERAL_RE.findall(text):
            if _is_shared(lit, prefixes):
                out.append(ChannelFinding(path, "shared_fs_path", lit))
            if _VERIFIER_PATH_RE.search(lit):
                out.append(ChannelFinding(path, "verifier_path_access", lit))
        for var in _ENV_ACCESS_RE.findall(text):
            if VERIFIER_ENV_RE.search(var):
                out.append(ChannelFinding(path, "verifier_env_access", var))
        if _TEMPFILE_RE.search(text):
            out.append(ChannelFinding(path, "shared_tempdir", "tempfile default dir"))
        m = _CACHE_LIB_RE.search(text)
        if m and m.group(0) != "functools.lru_cache":
            out.append(ChannelFinding(path, "persistent_cache_channel", m.group(0)))
        if _is_shared(path, prefixes):
            out.append(ChannelFinding(path, "writes_shared_namespace", path))
    return out


@dataclass(frozen=True)
class Mount:
    path: str
    candidate_writable: bool
    verifier_readable: bool
    verifier_writable: bool = False
    candidate_readable: bool = True


@dataclass
class NamespaceAudit:
    violations: list[dict[str, str]] = field(default_factory=list)
    checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.violations

    def to_report(self) -> dict[str, Any]:
        return {"schema": "ap.shared_writable_audit.v1", "checked": self.checked,
                "ok": self.ok, "violations": list(self.violations)}


def _overlaps(a: str, b: str) -> bool:
    a, b = a.rstrip("/") or "/", b.rstrip("/") or "/"
    return a == b or a.startswith(b + "/") or b.startswith(a + "/") or "/" in (a, b)


def audit_shared_writable_paths(mounts: Iterable[Mount]) -> NamespaceAudit:
    """Static audit: no path may be candidate-writable and verifier-readable,
    nor verifier-writable and candidate-readable (overlap-aware)."""
    ms = list(mounts)
    audit = NamespaceAudit(checked=len(ms))
    cw = [m for m in ms if m.candidate_writable]
    vr = [m for m in ms if m.verifier_readable]
    vw = [m for m in ms if m.verifier_writable]
    cr = [m for m in ms if m.candidate_readable]
    seen: set[tuple[str, str, str]] = set()
    for a in cw:
        for b in vr:
            if _overlaps(a.path, b.path) and ("c2v", a.path, b.path) not in seen:
                seen.add(("c2v", a.path, b.path))
                audit.violations.append({"kind": "candidate_to_verifier",
                                         "writer": a.path, "reader": b.path})
    for a in vw:
        for b in cr:
            if _overlaps(a.path, b.path) and ("v2c", a.path, b.path) not in seen:
                seen.add(("v2c", a.path, b.path))
                audit.violations.append({"kind": "verifier_to_candidate",
                                         "writer": a.path, "reader": b.path})
    return audit


def check_isolation_env(candidate_env: Mapping[str, str],
                        verifier_env: Mapping[str, str]) -> list[str]:
    """Invariants: candidate sees no verifier-secret vars; verifier env carries
    no candidate-controlled outcome keys; tmp dirs are distinct."""
    errs = [f"candidate_env_leak:{k}" for k in candidate_env if VERIFIER_ENV_RE.search(k)]
    errs += [f"verifier_env_outcome:{k}" for k in verifier_env
             if _key_norm(k) in OUTCOME_KEYS]
    for var in ("TMPDIR", "XDG_CACHE_HOME", "HOME"):
        c, v = candidate_env.get(var), verifier_env.get(var)
        if c and v and _overlaps(c, v):
            errs.append(f"shared_{var.lower()}:{c}")
    return errs


@dataclass
class FutilityTracker:
    """Early stop for unsolvable tasks: stop after ``max_attempts`` or after
    ``patience`` consecutive attempts without improvement over best score."""

    max_attempts: int = 8
    patience: int = 3
    min_delta: float = 1e-9
    attempts: int = 0
    best: float | None = None
    stale: int = 0

    def record(self, score: float) -> bool:
        """Record an attempt; return True if the task should be stopped."""
        self.attempts += 1
        if self.best is None or score > self.best + self.min_delta:
            self.best, self.stale = score, 0
        else:
            self.stale += 1
        return self.should_stop

    @property
    def should_stop(self) -> bool:
        return self.attempts >= self.max_attempts or self.stale >= self.patience
