"""Default-OFF verified-command recall collector + offline 4-arm comparator.

Recall-only: hints are never executed. Enable with MUSE_ENGRAM_CMD_ENABLED=1.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

ALLOWLIST = frozenset({"pytest", "unittest", "ruff", "cargo", "npm", "go", "tsc"})
MAX_HINTS = 2
ENABLE_ENV = "MUSE_ENGRAM_CMD_ENABLED"
ARMS = ("empty", "exact_last_success", "skillbank", "catalogue")
_TOK = re.compile(r"[a-z0-9]+")


def is_enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "0") == "1"


def allowlisted_tool(command: str) -> Optional[str]:
    """Return the allowlisted tool name for a command, else None."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return None
    while parts and (parts[0] in ("python", "python3") and len(parts) > 2 and parts[1] == "-m"):
        parts = parts[2:]
    if not parts:
        return None
    tool = os.path.basename(parts[0])
    return tool if tool in ALLOWLIST else None


@dataclass(frozen=True)
class CmdEvent:
    command: str
    tool: str
    repo: str
    build_hash: str
    ts: float = 0.0


class CommandCollector:
    """Records foreground passing allowlisted invocations keyed by (repo, hash)."""

    def __init__(self) -> None:
        self._events: List[CmdEvent] = []

    def record(self, command: str, exit_code: int, repo: str, build_hash: str,
               foreground: bool = True, ts: float = 0.0) -> Optional[CmdEvent]:
        if not is_enabled() or exit_code != 0 or not foreground:
            return None
        tool = allowlisted_tool(command)
        if tool is None:
            return None
        ev = CmdEvent(command, tool, os.path.realpath(repo), build_hash, ts)
        self._events.append(ev)
        return ev

    def valid_events(self, repo: str, build_hash: str) -> List[CmdEvent]:
        """Events auto-invalidated unless repo and build hash both match."""
        r = os.path.realpath(repo)
        return [e for e in self._events if e.repo == r and e.build_hash == build_hash]

    def hints(self, query: str, repo: str, build_hash: str) -> List[str]:
        """Recall-only hints, capped at MAX_HINTS; never executed."""
        if not is_enabled():
            return []
        q = set(_TOK.findall(query.lower()))
        scored = []
        for i, e in enumerate(self.valid_events(repo, build_hash)):
            toks = set(_TOK.findall(e.command.lower())) | {e.tool}
            s = len(q & toks)
            if s:
                scored.append((s, i, e.command))
        scored.sort(key=lambda t: (-t[0], -t[1]))
        out: List[str] = []
        for _, _, c in scored:
            if c not in out:
                out.append(c)
        return out[:MAX_HINTS]


@dataclass
class TraceCase:
    kind: str  # paraphrased | absent | swapped | stale | changed_condition
    query: str
    repo: str
    build_hash: str
    expected: Optional[str]  # None => correct answer is no hint


@dataclass
class Trace:
    events: List[CmdEvent]
    cases: List[TraceCase] = field(default_factory=list)


def _tok(s: str) -> set:
    return set(_TOK.findall(s.lower()))


def _arm_empty(trace: Trace, case: TraceCase) -> List[str]:
    return []


def _arm_exact_last(trace: Trace, case: TraceCase) -> List[str]:
    ev = [e for e in trace.events if allowlisted_tool(e.command)]
    return [ev[-1].command] if ev else []


def _arm_catalogue(trace: Trace, case: TraceCase) -> List[str]:
    c = CommandCollector()
    c._events = [e for e in trace.events if allowlisted_tool(e.command)]
    q = _tok(case.query)
    scored = []
    for i, e in enumerate(c.valid_events(case.repo, case.build_hash)):
        s = len(q & (_tok(e.command) | {e.tool}))
        if s:
            scored.append((s, i, e.command))
    scored.sort(key=lambda t: (-t[0], -t[1]))
    seen: List[str] = []
    for _, _, cmd in scored:
        if cmd not in seen:
            seen.append(cmd)
    return seen[:MAX_HINTS]


def evaluate(trace: Trace, skillbank: Optional[Callable[[str], Sequence[str]]] = None,
             memap: Optional[Callable[[Trace, TraceCase], Sequence[str]]] = None) -> Dict[str, Dict[str, float]]:
    """Per-arm hit-rate per case kind; false-positive = hint when expected is None.

    ``memap`` (optional, default None) adds a fifth ``memap_lite`` arm.
    """
    sb = skillbank or (lambda q: [])
    arms: Dict[str, Callable[[Trace, TraceCase], List[str]]] = {
        "empty": _arm_empty,
        "exact_last_success": _arm_exact_last,
        "skillbank": lambda t, c: list(sb(c.query))[:MAX_HINTS],
        "catalogue": _arm_catalogue,
    }
    names = ARMS
    if memap is not None:
        arms["memap_lite"] = lambda t, c: list(memap(t, c))[:MAX_HINTS]
        names = ARMS + ("memap_lite",)
    result: Dict[str, Dict[str, float]] = {}
    for name in names:
        tally: Dict[str, List[int]] = {}
        for c in trace.cases:
            out = arms[name](trace, c)
            ok = (not out) if c.expected is None else (c.expected in out)
            tally.setdefault(c.kind, []).append(int(ok))
        row = {k: sum(v) / len(v) for k, v in tally.items()}
        allv = [x for v in tally.values() for x in v]
        row["overall"] = sum(allv) / len(allv) if allv else 0.0
        result[name] = row
    return result
