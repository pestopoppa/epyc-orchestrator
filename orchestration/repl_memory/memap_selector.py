"""MemAP-lite: default-OFF host-side executable action controller.

Memory affects behaviour through *fixed* executable functions over validated
records (never generated code). Five stages per decision:

    propose -> score -> ground -> verify -> record/log

* Admissibility is candidate-level and context-scoped: a failed action excludes
  a candidate only under an *identical* symbolic context (repo, build, typed
  entities, task predicates). Failures elsewhere only lower value.
* Retrieval is structural: transfer weight compares entity *types* and
  predicate names, not surface values, so distractors that merely share
  identifiers do not crowd out a transferable precedent.
* Value = mean(sim * return) over matching retrieved records (denominator =
  record count); novelty = -mean(sim); unsupported actions score (0, 0).
  Exploit when best admissible value >= threshold, else explore by novelty.
* All-filtered triggers bounded re-proposal, then an explicit abstention.
* Every rejected candidate keeps provenance (stage, reason, record ids).

Gated by ``ORCHESTRATOR_MEMAP_SELECTOR=1`` (default OFF). When disabled,
:meth:`MemAPSelector.select` is a pass-through returning the incumbent order.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

ENABLE_ENV = "ORCHESTRATOR_MEMAP_SELECTOR"
DEFAULT_MIN_TRANSFER = 0.5
DEFAULT_EXPLOIT_THRESHOLD = 0.3
DEFAULT_MAX_REPROPOSALS = 2
MAX_LOG = 1000

_HEX = re.compile(r"\b[0-9a-f]{8,}\b")
_TMP = re.compile(r"/tmp/[^\s]+")
_PID = re.compile(r"\b(pid|port|fd)=\d+\b")
_WS = re.compile(r"\s+")


def memap_enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def canonical_action(action: str) -> str:
    """Normalise an action signature; transient handles never define identity."""
    a = _WS.sub(" ", action.strip())
    a = _TMP.sub("<tmp>", a)
    a = _PID.sub(lambda m: f"{m.group(1)}=<n>", a)
    return _HEX.sub("<h>", a)


@dataclass(frozen=True)
class Context:
    """Typed decision context: entities are (type, value); predicates are names."""

    repo: str = ""
    build_hash: str = ""
    entities: FrozenSet[Tuple[str, str]] = frozenset()
    predicates: FrozenSet[str] = frozenset()

    @classmethod
    def make(cls, repo: str = "", build_hash: str = "",
             entities: Iterable[Tuple[str, str]] = (), predicates: Iterable[str] = ()) -> "Context":
        return cls(repo, build_hash, frozenset(entities), frozenset(predicates))

    def key(self) -> str:
        """Exact symbolic context identity (used for admissibility scoping)."""
        blob = repr((self.repo, self.build_hash, sorted(self.entities), sorted(self.predicates)))
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]

    def structure(self) -> FrozenSet[str]:
        """Surface-free structural features: entity types + predicate names."""
        return frozenset({f"t:{t}" for t, _ in self.entities} | {f"p:{p}" for p in self.predicates})


@dataclass(frozen=True)
class Record:
    record_id: str
    context: Context
    action: str
    ret: float
    admissible: bool
    source: str = ""


@dataclass
class Receipt:
    """Per-candidate provenance across stages."""

    action: str
    stage: str  # proposed | filtered | scored | ungrounded | unverified | chosen | unchosen
    reason: str = ""
    record_ids: Tuple[str, ...] = ()
    value: float = 0.0
    novelty: float = 0.0
    grounded: Optional[str] = None


@dataclass
class Decision:
    enabled: bool
    chosen: Optional[str]
    grounded: Optional[str] = None
    mode: str = "passthrough"  # passthrough | exploit | explore | abstain
    outcome: str = "ok"  # ok | all_filtered | none_verified | no_candidates
    context_key: str = ""
    receipts: List[Receipt] = field(default_factory=list)
    order: List[str] = field(default_factory=list)
    rounds: int = 0

    def rejected(self) -> List[Receipt]:
        return [r for r in self.receipts if r.stage in ("filtered", "ungrounded", "unverified")]


Proposer = Callable[[Context, int, FrozenSet[str]], Sequence[str]]
Grounder = Callable[[str, Context], Optional[str]]
Verifier = Callable[[str, Context], bool]


class TransferTable:
    """Directed structural transfer weights; identical features transfer at 1.0."""

    def __init__(self, weights: Optional[Mapping[Tuple[str, str], float]] = None) -> None:
        self.weights: Dict[Tuple[str, str], float] = dict(weights or {})

    def similarity(self, src: Context, dst: Context) -> float:
        s, d = src.structure(), dst.structure()
        if not s and not d:
            return 1.0
        union = s | d
        score = 0.0
        for f in d:
            if f in s:
                score += 1.0
            else:
                score += max((self.weights.get((g, f), 0.0) for g in s - d), default=0.0)
        return max(0.0, min(1.0, score / len(union)))


class MemAPSelector:
    def __init__(self, *, transfer: Optional[TransferTable] = None,
                 min_transfer: float = DEFAULT_MIN_TRANSFER,
                 exploit_threshold: float = DEFAULT_EXPLOIT_THRESHOLD,
                 max_reproposals: int = DEFAULT_MAX_REPROPOSALS,
                 enabled: Optional[bool] = None) -> None:
        self.records: List[Record] = []
        self.transfer = transfer or TransferTable()
        self.min_transfer = min_transfer
        self.exploit_threshold = exploit_threshold
        self.max_reproposals = max(0, int(max_reproposals))
        self._enabled = enabled
        self.log: Deque[Decision] = deque(maxlen=MAX_LOG)
        self.rules: Optional[object] = None  # NSI WorkflowGraph accepted via merge gate

    @property
    def enabled(self) -> bool:
        return memap_enabled() if self._enabled is None else self._enabled

    # ---- record -------------------------------------------------------
    def add_record(self, context: Context, action: str, ret: float, admissible: bool,
                   source: str = "", record_id: Optional[str] = None) -> Record:
        rid = record_id or f"r{len(self.records):05d}"
        rec = Record(rid, context, canonical_action(action), float(ret), bool(admissible), source)
        self.records.append(rec)
        return rec

    def relabel(self, record_id: str, admissible: bool) -> bool:
        """Reversible admissibility repair (provenance kept via record id)."""
        for i, r in enumerate(self.records):
            if r.record_id == record_id:
                self.records[i] = Record(r.record_id, r.context, r.action, r.ret, admissible, r.source)
                return True
        return False

    # ---- retrieval / constraint / scoring (fixed functions) ----------
    def retrieve(self, ctx: Context) -> List[Tuple[float, Record]]:
        out = []
        for r in self.records:
            if (r.context.repo, r.context.build_hash) != (ctx.repo, ctx.build_hash):
                continue  # stale/foreign build: never eligible
            sim = self.transfer.similarity(r.context, ctx)
            if sim >= self.min_transfer:
                out.append((sim, r))
        out.sort(key=lambda t: (-t[0], t[1].record_id))
        return out

    def blockers(self, ctx: Context, action: str) -> List[Record]:
        key, a = ctx.key(), canonical_action(action)
        return [r for r in self.records if not r.admissible and r.action == a and r.context.key() == key]

    @staticmethod
    def score(action: str, retrieved: Sequence[Tuple[float, Record]]) -> Tuple[float, float, Tuple[str, ...]]:
        a = canonical_action(action)
        m = [(s, r) for s, r in retrieved if r.action == a]
        if not m:
            return 0.0, 0.0, ()
        value = sum(s * r.ret for s, r in m) / len(m)
        novelty = -sum(s for s, _ in m) / len(m)
        return value, novelty, tuple(r.record_id for _, r in m)

    def rule_proposals(self, facts: Iterable[tuple]) -> List[str]:
        if self.rules is None:
            return []
        from .nsi_workflow_graph import first_primitive

        act = first_primitive(self.rules, facts)  # type: ignore[arg-type]
        return [act] if act else []

    # ---- pipeline -----------------------------------------------------
    def select(self, ctx: Context, candidates: Sequence[str] = (), *,
               proposer: Optional[Proposer] = None, grounder: Optional[Grounder] = None,
               verifier: Optional[Verifier] = None) -> Decision:
        base = list(candidates)
        if not self.enabled:
            return Decision(False, base[0] if base else None, base[0] if base else None,
                            order=base, outcome="ok" if base else "no_candidates")
        dec = Decision(True, None, mode="abstain", context_key=ctx.key())
        seen: set = set()
        pool = base or (list(proposer(ctx, 0, frozenset())) if proposer else [])
        retrieved = self.retrieve(ctx)
        for rnd in range(self.max_reproposals + 1):
            dec.rounds = rnd + 1
            admissible: List[Receipt] = []
            for raw in pool:  # propose
                a = canonical_action(raw)
                if a in seen:
                    continue
                seen.add(a)
                blk = self.blockers(ctx, a)  # constraint (exact context only)
                if blk:
                    dec.receipts.append(Receipt(raw, "filtered", "inadmissible_in_context",
                                                tuple(r.record_id for r in blk)))
                    continue
                v, n, ids = self.score(a, retrieved)  # score
                rc = Receipt(raw, "scored", "", ids, v, n)
                admissible.append(rc)
                dec.receipts.append(rc)
            if admissible:
                best_v = max(r.value for r in admissible)
                exploit = best_v >= self.exploit_threshold
                key = (lambda r: (-r.value, r.action)) if exploit else (lambda r: (-r.novelty, r.action))
                ranked = sorted(admissible, key=key)
                dec.order = [r.action for r in ranked]
                for rc in ranked:  # ground -> verify
                    g = grounder(rc.action, ctx) if grounder else rc.action
                    if g is None:
                        rc.stage, rc.reason = "ungrounded", "ground_failed"
                        continue
                    rc.grounded = g
                    if verifier is not None and not verifier(g, ctx):
                        rc.stage, rc.reason = "unverified", "verify_failed"
                        continue
                    rc.stage = "chosen"
                    dec.chosen, dec.grounded = rc.action, g
                    dec.mode = "exploit" if exploit else "explore"
                    break
                for rc in ranked:
                    if rc.stage == "scored":
                        rc.stage = "unchosen"
                if dec.chosen is not None:
                    dec.outcome = "ok"
                    break
                dec.outcome = "none_verified"
            else:
                dec.outcome = "all_filtered" if seen else "no_candidates"
            if proposer is None or rnd == self.max_reproposals:
                break
            pool = list(proposer(ctx, rnd + 1, frozenset(seen)))
        self.log.append(dec)  # record/log
        return dec

    def record_outcome(self, ctx: Context, dec: Decision, ret: float, admissible: bool) -> Optional[Record]:
        if not self.enabled or dec.chosen is None:
            return None
        return self.add_record(ctx, dec.chosen, ret, admissible, source=f"decision:{dec.context_key}")


# ---- offline comparator arm (Muse-Engram trace format) -------------------
_TOK = re.compile(r"[a-z0-9]+")


def make_muse_arm(failures: Sequence[Tuple[str, str, str, str]] = (), *, exploit_threshold: float = 0.25,
                  max_hints: int = 2) -> Callable:
    """Build a MemAP-lite arm for ``muse_engram_cmd_recall.evaluate(memap=...)``.

    ``failures`` are (command, repo, build_hash, query) negative records.
    Recall-only: only exploit-mode, admissible candidates become hints.
    """

    def ctx_for(repo: str, build_hash: str, tool: str, text: str) -> Context:
        toks = set(_TOK.findall(text.lower()))
        return Context.make(os.path.realpath(repo), build_hash, [("tool", tool)], toks)

    def arm(trace, case) -> List[str]:
        from .muse_engram_cmd_recall import allowlisted_tool

        sel = MemAPSelector(enabled=True, min_transfer=0.0, exploit_threshold=exploit_threshold,
                            max_reproposals=0)
        qtoks = set(_TOK.findall(case.query.lower()))
        for e in trace.events:
            tool = allowlisted_tool(e.command)
            if tool:
                sel.add_record(ctx_for(e.repo, e.build_hash, tool, e.command), e.command, 1.0, True)
        for cmd, repo, bh, q in failures:
            tool = allowlisted_tool(cmd) or ""
            sel.add_record(Context.make(os.path.realpath(repo), bh, [("tool", tool)],
                                        set(_TOK.findall(q.lower()))), cmd, 0.0, False)
        scored: Dict[str, float] = {}
        cands = list(dict.fromkeys(e.command for e in trace.events if allowlisted_tool(e.command)))
        for c in cands:
            tool = allowlisted_tool(c) or ""
            ctx = Context.make(os.path.realpath(case.repo), case.build_hash, [("tool", tool)], qtoks)
            dec = sel.select(ctx, [c])
            if dec.mode == "exploit" and dec.chosen is not None:
                scored[c] = max(r.value for r in dec.receipts if r.stage == "chosen")
        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], cands.index(kv[0])))
        return [c for c, _ in ranked][:max_hints]

    return arm
