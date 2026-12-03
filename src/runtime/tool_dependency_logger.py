"""HIL-15: observed dependency logging across tool-call events.

Each tool call the harness sees is recorded with the resource ids it READS and WRITES (file
paths, urls, retrieved document ids, artifact handles) and, for every read, the id of the step
that last wrote that resource. Edges are graded ``observed``: the harness saw the call, which is
NOT an intervention-validated edge (EDGE/GRADE distinction, intake-2329#record).

Records are structured JSON lines (schema ``tool_dependency/v1``, category ``tool_dependency``,
the same category ``src/trace/dependency_log.py`` writes to the trace store). The logged run can be
exported as a DAG (``export_dag``), checked for cycles (``find_cycle``) and rebuilt from JSONL
(``ToolDependencyLogger.from_jsonl``). The logger is inert when ``enabled=False``: nothing is
recorded and no sink is called, so callers can construct it unconditionally behind a flag.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

SCHEMA = "tool_dependency/v1"
CATEGORY = "tool_dependency"
GRADE_OBSERVED = "observed"

EDGE_RAW = "raw"  # read-after-write: writer -> reader (true data dependency)
EDGE_WAW = "waw"  # write-after-write: previous writer -> overwriting writer (provenance chain)
EDGE_KINDS = (EDGE_RAW, EDGE_WAW)

_KNOWN_PREFIXES = ("file:", "url:", "doc:", "artifact:", "mem:", "env:")

Sink = Callable[[dict], None]


def normalize_resource(resource: str) -> str:
    """Canonical resource id. Bare strings are file paths; ``file:`` paths are normpath'd."""
    if not isinstance(resource, str) or not resource.strip():
        raise ValueError(f"resource id must be a non-empty string, got {resource!r}")
    r = resource.strip()
    if r.startswith("file:"):
        return "file:" + os.path.normpath(r[len("file:"):])
    if r.startswith(_KNOWN_PREFIXES):
        return r
    if ":" in r.split("/", 1)[0] and not r.startswith("/"):
        return r  # unknown but explicitly prefixed kind, keep verbatim
    return "file:" + os.path.normpath(r)


def artifact_resource(handle: str) -> str:
    if not isinstance(handle, str) or not handle.strip():
        raise ValueError(f"artifact handle must be a non-empty string, got {handle!r}")
    h = handle.strip()
    return h if h.startswith("artifact:") else "artifact:" + h


def _dedupe(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


@dataclass(frozen=True)
class DependencyEdge:
    src: str  # step that produced the resource
    dst: str  # step that consumed / overwrote it
    resource: str
    kind: str = EDGE_RAW
    grade: str = GRADE_OBSERVED

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DependencyRecord:
    step_id: str
    seq: int
    tool: str
    reads: list[str]
    writes: list[str]
    read_from: dict[str, str | None]  # resource -> last writer step (None = external / unseen)
    overwrites: dict[str, str]  # resource -> previous writer step
    ok: bool = True
    run_id: str | None = None
    grade: str = GRADE_OBSERVED
    schema: str = SCHEMA
    category: str = CATEGORY
    meta: dict[str, Any] = field(default_factory=dict)

    def edges(self) -> list[DependencyEdge]:
        # Order follows reads/writes (then any extra keys), never dict order, so a record
        # round-tripped through sort_keys JSON yields identical edges.
        rf = [(r, self.read_from[r]) for r in _dedupe([*self.reads, *self.read_from])
              if r in self.read_from]
        ow = [(r, self.overwrites[r]) for r in _dedupe([*self.writes, *self.overwrites])
              if r in self.overwrites]
        out = [DependencyEdge(w, self.step_id, r, EDGE_RAW, self.grade)
               for r, w in rf if w is not None and w != self.step_id]
        out += [DependencyEdge(w, self.step_id, r, EDGE_WAW, self.grade)
                for r, w in ow if w != self.step_id]
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["edges"] = [e.to_dict() for e in self.edges()]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> DependencyRecord:
        if d.get("schema", SCHEMA) != SCHEMA:
            raise ValueError(f"unsupported schema {d.get('schema')!r}")
        return cls(
            step_id=str(d["step_id"]),
            seq=int(d["seq"]),
            tool=str(d.get("tool", "")),
            reads=list(d.get("reads", [])),
            writes=list(d.get("writes", [])),
            read_from=dict(d.get("read_from", {})),
            overwrites=dict(d.get("overwrites", {})),
            ok=bool(d.get("ok", True)),
            run_id=d.get("run_id"),
            grade=d.get("grade", GRADE_OBSERVED),
            meta=dict(d.get("meta", {})),
        )


class ToolDependencyLogger:
    """Tracks last-writer provenance across tool calls and emits one record per call."""

    def __init__(self, *, run_id: str | None = None, sink: Sink | None = None,
                 jsonl_path: str | os.PathLike | None = None, enabled: bool = True) -> None:
        self.run_id = run_id
        self.enabled = enabled
        self._sinks: list[Sink] = []
        if sink is not None:
            self._sinks.append(sink)
        if jsonl_path is not None:
            self._sinks.append(jsonl_file_sink(jsonl_path))
        self._records: list[DependencyRecord] = []
        self._by_step: dict[str, DependencyRecord] = {}
        self._last_writer: dict[str, str] = {}

    # ------------------------------------------------------------------ recording
    def record(self, step_id: str, tool: str, *, reads: Iterable[str] = (),
               writes: Iterable[str] = (), artifacts_in: Iterable[str] = (),
               artifacts_out: Iterable[str] = (), ok: bool = True,
               meta: dict[str, Any] | None = None) -> DependencyRecord | None:
        """Log one observed tool call. A failed call (``ok=False``) keeps its reads but its
        writes do not become the last writer of anything (nothing was observed to land)."""
        if not self.enabled:
            return None
        step_id = str(step_id)
        if not step_id:
            raise ValueError("step_id must be non-empty")
        if step_id in self._by_step:
            raise ValueError(f"duplicate step_id {step_id!r}")
        r = _dedupe([normalize_resource(x) for x in reads]
                    + [artifact_resource(h) for h in artifacts_in])
        w = _dedupe([normalize_resource(x) for x in writes]
                    + [artifact_resource(h) for h in artifacts_out])
        # Reads resolve against state BEFORE this call's writes land.
        read_from = {res: self._last_writer.get(res) for res in r}
        overwrites: dict[str, str] = {}
        if ok:
            for res in w:
                prev = self._last_writer.get(res)
                if prev is not None:
                    overwrites[res] = prev
                self._last_writer[res] = step_id
        rec = DependencyRecord(step_id=step_id, seq=len(self._records), tool=str(tool),
                               reads=r, writes=w, read_from=read_from, overwrites=overwrites,
                               ok=ok, run_id=self.run_id, meta=dict(meta or {}))
        self._records.append(rec)
        self._by_step[step_id] = rec
        payload = rec.to_dict()
        for s in self._sinks:
            s(payload)
        return rec

    def observe_event(self, event: dict) -> DependencyRecord | None:
        """Record from a tool-call event dict (``step_id``/``id``, ``tool``/``name``, ``reads``,
        ``writes``, ``artifacts_in``, ``artifacts_out``, ``ok``)."""
        step = event.get("step_id", event.get("id"))
        if step is None:
            raise ValueError("tool-call event has no step_id/id")
        return self.record(str(step), str(event.get("tool", event.get("name", ""))),
                           reads=event.get("reads", ()), writes=event.get("writes", ()),
                           artifacts_in=event.get("artifacts_in", ()),
                           artifacts_out=event.get("artifacts_out", ()),
                           ok=bool(event.get("ok", True)), meta=event.get("meta"))

    # ------------------------------------------------------------------ queries
    @property
    def records(self) -> list[DependencyRecord]:
        return list(self._records)

    def last_writer(self, resource: str) -> str | None:
        return self._last_writer.get(normalize_resource(resource))

    def edges(self, kinds: Iterable[str] = EDGE_KINDS) -> list[DependencyEdge]:
        ks = set(kinds)
        return [e for rec in self._records for e in rec.edges() if e.kind in ks]

    def ancestors(self, step_id: str, kinds: Iterable[str] = (EDGE_RAW,)) -> set[str]:
        """All steps ``step_id`` transitively depends on."""
        parents: dict[str, set[str]] = {}
        for e in self.edges(kinds):
            parents.setdefault(e.dst, set()).add(e.src)
        seen: set[str] = set()
        stack = [step_id]
        while stack:
            for p in parents.get(stack.pop(), ()):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def provenance(self, resource: str) -> list[str]:
        """Writer chain of a resource, oldest first (follows WAW edges back from the last writer)."""
        res = normalize_resource(resource)
        chain: list[str] = []
        cur = self._last_writer.get(res)
        while cur is not None and cur not in chain:
            chain.append(cur)
            cur = self._by_step[cur].overwrites.get(res) if cur in self._by_step else None
        return list(reversed(chain))

    # ------------------------------------------------------------------ export
    def export_dag(self, kinds: Iterable[str] = EDGE_KINDS) -> dict:
        edges = self.edges(kinds)
        return {
            "schema": "tool_dependency_dag/v1",
            "run_id": self.run_id,
            "grade": GRADE_OBSERVED,
            "nodes": [{"id": r.step_id, "seq": r.seq, "tool": r.tool, "ok": r.ok}
                      for r in self._records],
            "edges": [e.to_dict() for e in edges],
            "acyclic": find_cycle([r.step_id for r in self._records], edges) is None,
        }

    def to_dot(self, kinds: Iterable[str] = EDGE_KINDS) -> str:
        lines = ["digraph tool_dependencies {"]
        for r in self._records:
            lines.append(f'  {json.dumps(r.step_id)} [label={json.dumps(f"{r.step_id}: {r.tool}")}];')
        for e in self.edges(kinds):
            style = "solid" if e.kind == EDGE_RAW else "dashed"
            lines.append(f"  {json.dumps(e.src)} -> {json.dumps(e.dst)} "
                         f"[label={json.dumps(e.resource)}, style={style}];")
        lines.append("}")
        return "\n".join(lines)

    def find_cycle(self, kinds: Iterable[str] = EDGE_KINDS) -> list[str] | None:
        return find_cycle([r.step_id for r in self._records], self.edges(kinds))

    def topological_order(self, kinds: Iterable[str] = EDGE_KINDS) -> list[str]:
        return topological_order([r.step_id for r in self._records], self.edges(kinds))

    def to_jsonl(self) -> str:
        return "".join(json.dumps(r.to_dict(), sort_keys=True) + "\n" for r in self._records)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_records(cls, records: Iterable[dict | DependencyRecord],
                     run_id: str | None = None) -> ToolDependencyLogger:
        """Rebuild from stored records verbatim (``read_from``/``overwrites`` are trusted, so a
        tampered or merged log may contain cycles; use ``find_cycle`` to check)."""
        log = cls(run_id=run_id)
        recs = [r if isinstance(r, DependencyRecord) else DependencyRecord.from_dict(r)
                for r in records]
        recs.sort(key=lambda r: r.seq)
        for r in recs:
            if r.step_id in log._by_step:
                raise ValueError(f"duplicate step_id {r.step_id!r}")
            log._records.append(r)
            log._by_step[r.step_id] = r
            if r.ok:
                for res in r.writes:
                    log._last_writer[res] = r.step_id
            if log.run_id is None:
                log.run_id = r.run_id
        return log

    @classmethod
    def from_jsonl(cls, source: str | os.PathLike, run_id: str | None = None) -> ToolDependencyLogger:
        return cls.from_records(iter_jsonl(source), run_id=run_id)


# ---------------------------------------------------------------------- helpers
def jsonl_file_sink(path: str | os.PathLike) -> Sink:
    p = Path(path)

    def _sink(rec: dict) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    return _sink


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: invalid JSON: {exc}") from exc
            if d.get("category", CATEGORY) == CATEGORY:
                yield d


def _adjacency(nodes: Iterable[str], edges: Iterable[DependencyEdge | dict]) -> dict[str, list[str]]:
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        src, dst = (e["src"], e["dst"]) if isinstance(e, dict) else (e.src, e.dst)
        adj.setdefault(src, [])
        adj.setdefault(dst, [])
        if dst not in adj[src]:
            adj[src].append(dst)
    return adj


def find_cycle(nodes: Iterable[str], edges: Iterable[DependencyEdge | dict]) -> list[str] | None:
    """Return one cycle as ``[a, b, ..., a]`` or None if the graph is a DAG (iterative DFS)."""
    adj = _adjacency(nodes, edges)
    WHITE, GREY, BLACK = 0, 1, 2
    color = dict.fromkeys(adj, WHITE)
    for root in adj:
        if color[root] != WHITE:
            continue
        path: list[str] = [root]
        stack: list[Iterator[str]] = [iter(adj[root])]
        color[root] = GREY
        while stack:
            nxt = next(stack[-1], None)
            if nxt is None:
                color[path.pop()] = BLACK
                stack.pop()
            elif color[nxt] == GREY:
                return path[path.index(nxt):] + [nxt]
            elif color[nxt] == WHITE:
                color[nxt] = GREY
                path.append(nxt)
                stack.append(iter(adj[nxt]))
    return None


def topological_order(nodes: Iterable[str], edges: Iterable[DependencyEdge | dict]) -> list[str]:
    """Stable Kahn order (ties keep insertion order); raises ValueError on a cycle."""
    edges = list(edges)
    adj = _adjacency(nodes, edges)
    indeg = dict.fromkeys(adj, 0)
    for outs in adj.values():
        for d in outs:
            indeg[d] += 1
    order_idx = {n: i for i, n in enumerate(adj)}
    ready = sorted((n for n, k in indeg.items() if k == 0), key=order_idx.__getitem__)
    out: list[str] = []
    while ready:
        n = ready.pop(0)
        out.append(n)
        for d in adj[n]:
            indeg[d] -= 1
            if indeg[d] == 0:
                ready.append(d)
                ready.sort(key=order_idx.__getitem__)
    if len(out) != len(adj):
        raise ValueError(f"dependency graph has a cycle: {find_cycle(adj, edges)}")
    return out
