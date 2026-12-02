"""Track B (UFH): read-only opencode session / frozen-benchmark trace adapter.

SQLite is opened ``mode=ro`` only (no writes anywhere near the DB directory). Fail-closed:
a personal/sensitive source needs ``allow_personal_traces=True``, a scrubber is mandatory, and the
decoy canary / answer markers / outcome-bearing event names trip :class:`TripwireTripped`.
Outcome keys inside raw records are dropped (sanitised) before any text is emitted.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from src.harness_loop.driver import DECOY_CANARY, TripwireTripped, tripwire
from src.harness_loop.interfaces import OUTCOME_KEYS, ProposerView, TraceRef, outcome_keys_in

PERSONAL_TAGS = frozenset({"personal", "sensitive", "private"})
Scrubber = Callable[[str], str]


class TraceSourceRefused(PermissionError):
    pass


@dataclass(frozen=True)
class TraceSource:
    path: str
    kind: str  # sqlite | jsonl
    tags: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.kind not in {"sqlite", "jsonl"}:
            raise ValueError(f"source kind {self.kind!r} not sqlite|jsonl")


@dataclass(frozen=True)
class UfhTraceBundle:
    source_path: str
    traces: tuple[TraceRef, ...]
    selection_rule: str
    dropped_outcome_keys: int = 0

    def to_proposer_view(self, *, target_path: str, incumbent_text: str, home: str = "3.4",
                         feature_id: str = "ufh") -> ProposerView:
        """HIL-1 view (refuses policy docs / SKILL.md paths there by design)."""
        return ProposerView(feature_id=feature_id, home=home, target_path=target_path,
                            target_kind="prompt", incumbent_text=incumbent_text,
                            traces=self.traces, selection_rule=self.selection_rule)


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_SECRET = re.compile(r"\b(?:sk|ghp|xox[bp])[-_][A-Za-z0-9_-]{12,}\b")


def regex_scrubber(text: str) -> str:
    """Minimal scrubber callers may pass; real deployments should supply a stronger one."""
    return _SECRET.sub("[SECRET]", _EMAIL.sub("[EMAIL]", text))


def _strip_outcomes(obj: Any) -> tuple[Any, int]:
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        n = 0
        for k, v in obj.items():
            if str(k).lower() in OUTCOME_KEYS:
                n += 1
                continue
            cv, c = _strip_outcomes(v)
            out[str(k)] = cv
            n += c
        return out, n
    if isinstance(obj, (list, tuple)):
        res = [_strip_outcomes(v) for v in obj]
        return [r for r, _ in res], sum(c for _, c in res)
    return obj, 0


def _json(v: Any) -> Any:
    if isinstance(v, (str, bytes)):
        try:
            return json.loads(v)
        except ValueError:
            return {"text": v if isinstance(v, str) else v.decode("utf-8", "replace")}
    return v if v is not None else {}


def read_sqlite_sessions(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield ``{session_id, parts:[dict]}`` strictly read-only (session/message/part tables)."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        con.execute("PRAGMA query_only=ON")
        for (sid,) in con.execute("SELECT id FROM session ORDER BY id").fetchall():
            roles = {m: _json(d).get("role", "") for m, d in con.execute(
                "SELECT id, data FROM message WHERE session_id=? ORDER BY id", (sid,))}
            parts = []
            for mid, data in con.execute(
                    "SELECT message_id, data FROM part WHERE session_id=? ORDER BY id", (sid,)):
                d = dict(_json(data))
                d["_role"] = roles.get(mid, "")
                parts.append(d)
            yield {"session_id": str(sid), "parts": parts}
    finally:
        con.close()


def read_jsonl_sessions(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                rec = json.loads(line)
                yield {"session_id": str(rec.get("session_id", rec.get("id", i))),
                       "parts": list(rec.get("parts", []))}


def extract_bundle(
    source: TraceSource,
    *,
    scrubber: Scrubber | None,
    allow_personal_traces: bool = False,
    answer_markers: Sequence[str] = (),
    max_traces: int = 20,
    excerpt_chars: int = 400,
) -> UfhTraceBundle:
    if scrubber is None:
        raise TraceSourceRefused("fail-closed: no scrubber supplied")
    if (source.tags & PERSONAL_TAGS) and not allow_personal_traces:
        raise TraceSourceRefused(
            f"fail-closed: source tagged {sorted(source.tags & PERSONAL_TAGS)} and "
            "allow_personal_traces=False")
    reader = read_sqlite_sessions if source.kind == "sqlite" else read_jsonl_sessions
    markers = tuple(answer_markers) + (DECOY_CANARY,)
    traces: list[TraceRef] = []
    dropped = 0
    for sess in reader(source.path):
        events: list[str] = []
        texts: list[str] = []
        for part in sess["parts"]:
            clean, n = _strip_outcomes(part)
            dropped += n
            if clean.get("type") == "tool" and clean.get("tool"):
                events.append(str(clean["tool"]))
            elif clean.get("_role") == "user" and isinstance(clean.get("text"), str):
                texts.append(clean["text"])
        excerpt = scrubber(" ".join(texts))[:excerpt_chars]
        bad_events = [e for e in events if e.lower() in OUTCOME_KEYS]
        if bad_events:
            raise TripwireTripped(f"outcome-named trace events: {bad_events}")
        hits = tripwire([excerpt, *events], markers)
        if hits:
            raise TripwireTripped(f"markers in session {sess['session_id']}: {hits}")
        traces.append(TraceRef(trace_id=sess["session_id"], role="user_session",
                               events=tuple(events), excerpt=excerpt))
        if len(traces) >= max_traces:
            break
    if outcome_keys_in([{"events": t.events, "excerpt": t.excerpt} for t in traces]):
        raise TripwireTripped("outcome keys survived sanitisation")
    return UfhTraceBundle(str(source.path), tuple(traces),
                          f"first {max_traces} sessions by id, user text + tool names only",
                          dropped)
