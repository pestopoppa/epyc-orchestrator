"""Deterministic resolved-state snapshots (MEM-RESOLVED-SNAPSHOT-AND-RII-PRESCREEN-1).

Tracks key -> latest authoritative value plus superseded history and renders a
concise 'Resolved Current State' block so overwritten facts resolve cleanly.

RII DECLINE: Retrieval-Induced Inhibition (arXiv:2612.48018) suppresses
retrieval-head attention. We explicitly DECLINE it for Interax mid-flight
redirects: only deterministic snapshot injection is permitted. Pure CPU, no GPU.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SNAPSHOT_HEADER = "## Resolved Current State (authoritative; supersedes prior values)"
RII_DECLINED = True
RII_DECLINE_REASON = (
    "RII attention suppression declined for Interax mid-flight redirects; "
    "deterministic resolved-state snapshot injection only."
)
_FORBIDDEN_KNOBS = frozenset(
    {"attention_suppression", "rii", "rii_trace_scale", "head_inhibition", "logit_trace_subtract"}
)

_ASSIGN_RES = (
    re.compile(r"(?P<k>[\w.\-]+)\s+(?:is\s+now|changed\s+to|updated\s+to)\s+(?P<v>[^\n;,]+)", re.I),
    re.compile(r"update[d]?\s+(?P<k>[\w.\-]+)\s+from\s+[^\n;,]+?\s+to\s+(?P<v>[^\n;,]+)", re.I),
    re.compile(r"(?P<k>[\w.\-]+)\s*[=:]\s*(?P<v>[^\n;,]+)"),
)


def assert_no_attention_suppression(**config: object) -> None:
    """Enforce the RII decline: reject any attention-suppression knob being enabled."""
    bad = sorted(k for k, v in config.items() if k.lower() in _FORBIDDEN_KNOBS and v)
    if bad:
        raise ValueError(f"{RII_DECLINE_REASON} Offending: {', '.join(bad)}")


@dataclass
class _Entry:
    value: str
    turn: int
    history: list[tuple[str, int]] = field(default_factory=list)


class ResolvedState:
    """key -> latest authoritative value with superseded history."""

    def __init__(self) -> None:
        self._e: dict[str, _Entry] = {}

    def update(self, key: str, value: str, turn: int) -> bool:
        """Apply an overwrite; stale (older-turn) updates are ignored. Returns True if applied."""
        key, value = key.strip().lower(), value.strip().rstrip(".")
        cur = self._e.get(key)
        if cur is None:
            self._e[key] = _Entry(value, turn)
            return True
        if turn < cur.turn:
            return False
        if value != cur.value:
            cur.history.append((cur.value, cur.turn))
        cur.value, cur.turn = value, turn
        return True

    def ingest(self, text: str, turn: int) -> int:
        """Extract key/value overwrites from text; returns number applied."""
        n, seen = 0, set()
        for rx in _ASSIGN_RES:
            for m in rx.finditer(text):
                if m.start() in seen:
                    continue
                seen.add(m.start())
                n += self.update(m["k"], m["v"], turn)
        return n

    def merge_deferred(self, updates: list[tuple[str, str, int]]) -> None:
        """Merge a deferred log; order-independent because turn decides authority."""
        for k, v, t in sorted(updates, key=lambda u: (u[2], u[0], u[1])):
            self.update(k, v, t)

    def current(self, key: str) -> str | None:
        e = self._e.get(key.strip().lower())
        return e.value if e else None

    def superseded(self, key: str) -> list[str]:
        e = self._e.get(key.strip().lower())
        return [v for v, _ in e.history] if e else []

    def keys(self) -> list[str]:
        return sorted(self._e)

    def render(self) -> str:
        if not self._e:
            return ""
        lines = [SNAPSHOT_HEADER]
        for k in self.keys():
            e = self._e[k]
            line = f"- {k} = {e.value} (turn {e.turn})"
            if e.history:
                line += " [superseded: " + ", ".join(v for v, _ in e.history) + "]"
            lines.append(line)
        return "\n".join(lines)


def build_interax_detached_snapshot(task: str, state: ResolvedState, redirect: str = "") -> str:
    """Detached handoff for a mid-flight Interax redirect: the redirect is folded into
    state by the caller; the snapshot is injected deterministically (no attention edits)."""
    parts = [f"Task: {task.strip()}"]
    if redirect.strip():
        parts.append(f"Redirect: {redirect.strip()}")
    snap = state.render()
    if snap:
        parts.append(snap)
    return "\n\n".join(parts)


# ---- CICM-style operational-history / deferred-log overwrite evaluation ----

def build_cicm_fixtures(n: int = 40) -> list[dict]:
    """Deterministic fixtures cycling multi-overwrite, deferred-merge, Interax-redirect."""
    out = []
    for i in range(n):
        kind = ("multi_overwrite", "deferred_log", "interax_redirect")[i % 3]
        key = f"param{i}"
        depth = 3 + i % 6
        vals = [f"v{i}_{j}" for j in range(depth)]
        events = [(key, v, j + 1) for j, v in enumerate(vals)]
        if kind == "deferred_log":
            events = events[::-1]  # arrives out of order
        out.append({"id": i, "kind": kind, "events": events, "expected": {key: vals[-1]},
                    "stale": vals[:-1]})
    return out


def run_fixture(fx: dict) -> ResolvedState:
    st = ResolvedState()
    if fx["kind"] == "deferred_log":
        st.merge_deferred(fx["events"])
    else:
        for k, v, t in fx["events"]:
            st.ingest(f"{k} is now {v}", t) if fx["kind"] == "multi_overwrite" else st.update(k, v, t)
    return st


def score_fixture(fx: dict) -> bool:
    st = run_fixture(fx)
    text = st.render()
    if fx["kind"] == "interax_redirect":
        text = build_interax_detached_snapshot("t", st, "redirect")
    for k, v in fx["expected"].items():
        if st.current(k) != v or f"{k} = {v} " not in text:
            return False
        if any(f"{k} = {s} " in text for s in fx["stale"]):
            return False
    return True


def score_cicm(fixtures: list[dict] | None = None) -> dict:
    fixtures = fixtures if fixtures is not None else build_cicm_fixtures()
    passed = sum(score_fixture(f) for f in fixtures)
    return {"passed": passed, "total": len(fixtures),
            "adherence": passed / len(fixtures) if fixtures else 0.0}
