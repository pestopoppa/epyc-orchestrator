"""WORKER-TASK-BRIEF: typed task brief contract, prefix-stable renderer, and acceptance runner.

Code-only, default-``False`` foundation (gated by ``features().worker_task_brief``)
mirroring taskflow's ``epyc.brief.v1`` schema (``scripts/coordination/taskflow/brief.py``
and ``docs/design/task-brief-layer.md``):

* ``WorkerTaskBrief``: frozen, fail-closed validated contract carrying ``where``
  (``repo:path`` or ``repo:path::symbol``, optional ``@rev`` / ``#L<a>-<b>``),
  ``approach`` (1..5 non-empty lines), ``acceptance`` (bare command, rejecting
  compound ``cd X && ...`` chains and shell metacharacters), ``non_goals``, and
  ``tier``.
* ``render_worker_task_brief_block`` & ``attach_worker_task_brief_to_prompt``:
  deterministic post-prefix rendering so the byte-stable system/worker prefix
  stays identical up to its exact end (preserving llama-server KV cache hit rate)
  and returning ``task_prompt`` byte-identically when the flag is ``False``.
* ``run_worker_brief_acceptance``: bounded, fail-closed ``subprocess.run(...,
  shell=False)`` runner returning structured ``AcceptanceCheckResult``.
"""

from __future__ import annotations

import math
import re
import shlex
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from src.security.control_tokens import neutralise_control_tokens

VALID_BRIEF_TIERS: tuple[str, ...] = ("local", "luna", "terra", "sol")
APPROACH_MAX_LINES: int = 5
DEFAULT_ACCEPTANCE_TIMEOUT_S: float = 30.0
MAX_ACCEPTANCE_TIMEOUT_S: float = 180.0
DEFAULT_OUTPUT_TAIL_CHARS: int = 2000

_WHERE_RE = re.compile(
    r"^(?P<repo>[A-Za-z0-9][A-Za-z0-9_.-]*):(?P<path>[^@:\s#]+?)"
    r"(?:@(?P<rev>[0-9A-Za-z_./-]+))?"
    r"(?:::(?P<sym>[A-Za-z_][A-Za-z0-9_.]*))?"
    r"(?:#L(?P<l0>\d+)(?:-(?P<l1>\d+))?)?$"
)

# Mirrors taskflow/brief.py rule (f): directory changes (`cd`, `pushd`, `popd`, `-C <repo path>`).
_CWD_CHANGE_RE = re.compile(
    r"(?:^|[;&|(]\s*|&&\s*)(?:cd|pushd|popd)(?:\s|$)"
    r"|\s-C\s*/(?:workspace|mnt/raid0/llm)/"
)

_UNQUOTED_SHELL_META = frozenset({";", "&", "|", ">", "<", "`", "(", ")", "{", "}"})
_DISALLOWED_BUILTINS = frozenset({"cd", "pushd", "popd", "eval", "exec", "source", "."})
_SHELL_BINARIES = frozenset({"sh", "bash", "dash", "zsh", "ksh", "fish"})


def validate_where_entry(entry: str) -> str:
    """Validate and normalize a single ``repo:path[::symbol]`` brief ``where`` target."""
    if not isinstance(entry, str):
        raise ValueError(f"where entry must be str, got {type(entry).__name__}")
    raw = entry.strip()
    if not raw or "\0" in raw or "\n" in raw or "\r" in raw:
        raise ValueError(f"malformed where entry: {entry!r}")
    match = _WHERE_RE.match(raw)
    if not match:
        raise ValueError(
            f"malformed where entry {entry!r}: expected 'repo:path' or 'repo:path::symbol'"
        )
    path_str = match.group("path")
    if path_str.startswith("/") or "\\" in path_str:
        raise ValueError(f"where path must be repo-relative: {entry!r}")
    posix_parts = PurePosixPath(path_str).parts
    if not posix_parts or ".." in posix_parts:
        raise ValueError(f"where path cannot traverse parent directories: {entry!r}")
    l0 = match.group("l0")
    l1 = match.group("l1")
    if l0 is not None and l1 is not None and int(l0) > int(l1):
        raise ValueError(f"where line range out of order: {entry!r}")
    return raw


def _scan_shell_metacharacters(command: str) -> str | None:
    """Return a refusal reason if ``command`` contains unquoted shell metacharacters."""
    in_single = False
    in_double = False
    escaped = False
    n = len(command)
    i = 0
    while i < n:
        ch = command[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue

        if not in_single and not in_double:
            if ch in _UNQUOTED_SHELL_META:
                return f"disallowed shell metacharacter {ch!r} in acceptance command"
            if command[i : i + 2] in ("$(", "${"):
                return f"disallowed shell expansion {command[i : i + 2]!r} in acceptance command"
        elif in_double:
            if ch == "`":
                return "disallowed backtick in acceptance command"
            if command[i : i + 2] in ("$(", "${"):
                return f"disallowed shell expansion {command[i : i + 2]!r} in acceptance command"
        i += 1
    return None


def validate_acceptance_command(command: str) -> list[str]:
    """Validate a bare acceptance command and return its parsed argv (fail-closed)."""
    if not isinstance(command, str):
        raise ValueError(f"acceptance must be str, got {type(command).__name__}")
    cleaned = command.strip()
    if not cleaned:
        raise ValueError("acceptance command must be non-empty")
    if "\0" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ValueError("acceptance command must be a single line without control characters")
    if _CWD_CHANGE_RE.search(cleaned):
        raise ValueError(
            "acceptance command must not change directory (cd/pushd/-C); run bare command in task lane"
        )
    meta_err = _scan_shell_metacharacters(cleaned)
    if meta_err is not None:
        raise ValueError(meta_err)
    try:
        argv = shlex.split(cleaned, posix=True)
    except ValueError as exc:
        raise ValueError(f"unparsable acceptance command: {exc}") from exc
    if not argv:
        raise ValueError("acceptance command produced empty argv")
    head = Path(argv[0]).name
    if argv[0] in _DISALLOWED_BUILTINS or head in _DISALLOWED_BUILTINS:
        raise ValueError(f"acceptance command cannot invoke shell builtin {argv[0]!r}")
    if head in _SHELL_BINARIES and any(
        arg in ("-c", "-lc", "-ic")
        or (arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:])
        for arg in argv[1:]
    ):
        raise ValueError(f"acceptance command cannot invoke shell wrapper {head!r} with -c")
    for idx, arg in enumerate(argv[:-1]):
        if arg == "-C" and argv[idx + 1].startswith(("/workspace/", "/mnt/raid0/llm/")):
            raise ValueError("acceptance command must not pass -C with repo path")
    return argv


@dataclass(frozen=True)
class WorkerTaskBrief:
    """Typed, fail-closed worker task brief mirroring ``epyc.brief.v1``."""

    where: list[str]
    approach: str
    acceptance: str
    non_goals: list[str] = field(default_factory=list)
    tier: str = "local"
    task_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.where, (str, bytes)) or not isinstance(self.where, Sequence):
            raise ValueError("`where` must be a non-empty list of 'repo:path[::symbol]' strings")
        normalized_where = [validate_where_entry(item) for item in self.where]
        if not normalized_where:
            raise ValueError("`where` must be non-empty")

        if not isinstance(self.approach, str):
            raise ValueError(f"`approach` must be str, got {type(self.approach).__name__}")
        if "\0" in self.approach:
            raise ValueError("`approach` must not contain NUL bytes")
        raw_lines = self.approach.strip().splitlines()
        non_empty_lines = [ln.strip() for ln in raw_lines if ln.strip()]
        if not non_empty_lines:
            raise ValueError("`approach` must be non-empty")
        if len(non_empty_lines) > APPROACH_MAX_LINES:
            raise ValueError(
                f"`approach` exceeds {APPROACH_MAX_LINES} non-empty lines (got {len(non_empty_lines)})"
            )
        normalized_approach = "\n".join(ln.rstrip() for ln in raw_lines)

        validate_acceptance_command(self.acceptance)
        normalized_acceptance = self.acceptance.strip()

        if isinstance(self.non_goals, (str, bytes)) or not isinstance(self.non_goals, Sequence):
            raise ValueError("`non_goals` must be a list of strings")
        normalized_non_goals: list[str] = []
        for item in self.non_goals:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("each entry in `non_goals` must be a non-empty string")
            normalized_non_goals.append(item.strip())

        if not isinstance(self.tier, str) or self.tier not in VALID_BRIEF_TIERS:
            raise ValueError(f"`tier` must be one of {VALID_BRIEF_TIERS}, got {self.tier!r}")

        normalized_task_id: str | None = None
        if self.task_id is not None:
            if not isinstance(self.task_id, str) or not self.task_id.strip():
                raise ValueError("`task_id` must be a non-empty string when provided")
            normalized_task_id = self.task_id.strip()

        object.__setattr__(self, "where", normalized_where)
        object.__setattr__(self, "approach", normalized_approach)
        object.__setattr__(self, "acceptance", normalized_acceptance)
        object.__setattr__(self, "non_goals", normalized_non_goals)
        object.__setattr__(self, "tier", self.tier)
        object.__setattr__(self, "task_id", normalized_task_id)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkerTaskBrief:
        """Build and validate a ``WorkerTaskBrief`` from a mapping (e.g. ``epyc.brief.v1``)."""
        if not isinstance(data, Mapping):
            raise ValueError(f"expected mapping for WorkerTaskBrief, got {type(data).__name__}")
        raw_where = data.get("where")
        raw_non_goals = data.get("non_goals", [])
        return cls(
            where=list(raw_where) if isinstance(raw_where, (list, tuple)) else raw_where,  # type: ignore[arg-type]
            approach=data.get("approach", ""),
            acceptance=data.get("acceptance", ""),
            non_goals=(
                list(raw_non_goals)
                if isinstance(raw_non_goals, (list, tuple))
                else raw_non_goals  # type: ignore[arg-type]
            ),
            tier=data.get("tier", "local"),
            task_id=data.get("id") or data.get("task_id"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a plain JSON-safe dictionary."""
        out: dict[str, Any] = {
            "where": list(self.where),
            "approach": self.approach,
            "acceptance": self.acceptance,
            "non_goals": list(self.non_goals),
            "tier": self.tier,
        }
        if self.task_id is not None:
            out["task_id"] = self.task_id
        return out


@dataclass(frozen=True)
class AcceptanceCheckResult:
    """Structured result of bounded, ``shell=False`` acceptance command execution."""

    passed: bool
    returncode: int | None
    duration_ms: float
    stdout_tail: str
    stderr_tail: str
    refusal_reason: str | None = None


def is_worker_task_brief_enabled() -> bool:
    """Return True iff the default-off ``worker_task_brief`` feature flag is active."""
    try:
        from src.features import features

        return bool(getattr(features(), "worker_task_brief", False))
    except Exception:
        return False


def render_worker_task_brief_block(brief: WorkerTaskBrief) -> str:
    """Deterministically render ``brief`` as a typed prompt suffix block.

    Always placed AFTER the byte-stable system/worker prefix so KV cache hits
    across tasks sharing the same worker prefix remain intact.
    """
    if not isinstance(brief, WorkerTaskBrief):
        raise TypeError(f"expected WorkerTaskBrief, got {type(brief).__name__}")
    where_lines = "\n".join(f"- {neutralise_control_tokens(item)}" for item in brief.where)
    approach_text = neutralise_control_tokens(brief.approach)
    acceptance_text = neutralise_control_tokens(brief.acceptance)
    non_goals_lines = (
        "\n".join(f"- {neutralise_control_tokens(item)}" for item in brief.non_goals)
        if brief.non_goals
        else "- (none)"
    )
    tier_text = neutralise_control_tokens(brief.tier)
    header = (
        f"## WORKER TASK BRIEF ({neutralise_control_tokens(brief.task_id)})"
        if brief.task_id
        else "## WORKER TASK BRIEF"
    )
    return (
        f"{header}\n"
        f"## WHERE\n{where_lines}\n\n"
        f"## APPROACH\n{approach_text}\n\n"
        f"## ACCEPTANCE\n{acceptance_text}\n\n"
        f"## NON-GOALS\n{non_goals_lines}\n\n"
        f"## TIER\n{tier_text}"
    )


def append_step_worker_task_brief(prompt: str, step: Mapping[str, Any]) -> str:
    """Validate the optional TaskIR brief and append it to the complete worker prompt."""
    raw_brief = step.get("worker_task_brief")
    if raw_brief is None or not is_worker_task_brief_enabled():
        return prompt
    try:
        brief = WorkerTaskBrief.from_dict(raw_brief)
    except ValueError:
        return prompt
    return attach_worker_task_brief_to_prompt(prompt, prompt, brief, enabled=True)


def attach_worker_task_brief_to_prompt(
    stable_prefix: str,
    task_prompt: str,
    brief: WorkerTaskBrief | None,
    *,
    enabled: bool | None = None,
) -> str:
    """Attach rendered ``brief`` strictly AFTER ``stable_prefix``.

    Returns ``task_prompt`` byte-identically when ``worker_task_brief`` is ``False``
    (default) or when ``brief`` is ``None``.
    """
    active = is_worker_task_brief_enabled() if enabled is None else bool(enabled)
    if not active or brief is None:
        return task_prompt

    block = render_worker_task_brief_block(brief)
    prefix = stable_prefix or ""
    body = task_prompt or ""

    if prefix and body.startswith(prefix):
        suffix = body[len(prefix) :].lstrip("\n")
        if suffix:
            return f"{prefix}\n\n{block}\n\n{suffix}"
        return f"{prefix}\n\n{block}"

    clean_body = body.lstrip("\n")
    if prefix:
        if clean_body:
            return f"{prefix}\n\n{block}\n\n{clean_body}"
        return f"{prefix}\n\n{block}"
    return f"{block}\n\n{clean_body}" if clean_body else block


def _tail_text(value: str | bytes | None, max_chars: int) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = value
    if max_chars <= 0:
        return ""
    return text[-max_chars:] if len(text) > max_chars else text


def run_worker_brief_acceptance(
    brief: WorkerTaskBrief | str,
    cwd: str | Path | None = None,
    timeout_s: float = DEFAULT_ACCEPTANCE_TIMEOUT_S,
    *,
    max_output_chars: int = DEFAULT_OUTPUT_TAIL_CHARS,
) -> AcceptanceCheckResult:
    """Execute ``brief.acceptance`` as bare argv with ``shell=False`` (fail-closed)."""
    if isinstance(brief, WorkerTaskBrief):
        cmd = brief.acceptance
    elif isinstance(brief, str):
        cmd = brief
    else:
        return AcceptanceCheckResult(
            passed=False,
            returncode=None,
            duration_ms=0.0,
            stdout_tail="",
            stderr_tail="",
            refusal_reason=f"expected WorkerTaskBrief or str, got {type(brief).__name__}",
        )

    if (
        not isinstance(timeout_s, (int, float))
        or isinstance(timeout_s, bool)
        or not math.isfinite(float(timeout_s))
        or float(timeout_s) <= 0.0
        or float(timeout_s) > MAX_ACCEPTANCE_TIMEOUT_S
    ):
        return AcceptanceCheckResult(
            passed=False,
            returncode=None,
            duration_ms=0.0,
            stdout_tail="",
            stderr_tail="",
            refusal_reason=(
                f"invalid timeout_s={timeout_s!r}: must be finite in (0, {MAX_ACCEPTANCE_TIMEOUT_S}]"
            ),
        )

    resolved_cwd: str | None = None
    if cwd is not None:
        cwd_path = Path(cwd)
        if not cwd_path.is_dir():
            return AcceptanceCheckResult(
                passed=False,
                returncode=None,
                duration_ms=0.0,
                stdout_tail="",
                stderr_tail="",
                refusal_reason=f"cwd is not an existing directory: {cwd}",
            )
        resolved_cwd = str(cwd_path)

    try:
        argv = validate_acceptance_command(cmd)
    except ValueError as exc:
        return AcceptanceCheckResult(
            passed=False,
            returncode=None,
            duration_ms=0.0,
            stdout_tail="",
            stderr_tail="",
            refusal_reason=str(exc),
        )

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            cwd=resolved_cwd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        duration_ms = round((time.monotonic() - t0) * 1000.0, 3)
        return AcceptanceCheckResult(
            passed=False,
            returncode=None,
            duration_ms=duration_ms,
            stdout_tail=_tail_text(exc.stdout, max_output_chars),
            stderr_tail=_tail_text(exc.stderr, max_output_chars),
            refusal_reason=f"acceptance command timed out after {float(timeout_s):g}s",
        )
    except OSError as exc:
        duration_ms = round((time.monotonic() - t0) * 1000.0, 3)
        return AcceptanceCheckResult(
            passed=False,
            returncode=None,
            duration_ms=duration_ms,
            stdout_tail="",
            stderr_tail="",
            refusal_reason=f"acceptance execution failed: {exc}",
        )

    duration_ms = round((time.monotonic() - t0) * 1000.0, 3)
    return AcceptanceCheckResult(
        passed=(proc.returncode == 0),
        returncode=proc.returncode,
        duration_ms=duration_ms,
        stdout_tail=_tail_text(proc.stdout, max_output_chars),
        stderr_tail=_tail_text(proc.stderr, max_output_chars),
        refusal_reason=None,
    )
