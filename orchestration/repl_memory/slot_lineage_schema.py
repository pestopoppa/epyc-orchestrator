# ruff: noqa: E701,E702
"""P9a: declared slot registry, ProvGauge write-side metrics, check_before_act, Vayl Table 5/6 replay.

Offline / deterministic / optional. Undeclared slots stay open-world (identical to legacy behaviour).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Mapping, Optional

Cardinality = Literal["single", "multi"]


def _n(v: Any) -> str:
    return " ".join(str(v).strip().lower().split())


@dataclass(frozen=True)
class DeclaredSlotSpec:
    canonical_predicate: str
    aliases: tuple[str, ...] = ()
    cardinality: Literal["single", "multi"] = "single"

    def __post_init__(self) -> None:
        if self.cardinality not in ("single", "multi"):
            raise ValueError("cardinality must be 'single' or 'multi'")
        if not self.canonical_predicate:
            raise ValueError("canonical_predicate required")


class DeclaredSlotRegistry:
    def __init__(self, specs: Iterable[DeclaredSlotSpec] = ()):
        self._by_name: dict[str, DeclaredSlotSpec] = {}
        for s in specs:
            self.register(s)

    def register(self, spec: DeclaredSlotSpec) -> None:
        for name in (spec.canonical_predicate, *spec.aliases):
            k = _n(name)
            if k in self._by_name and self._by_name[k] != spec:
                raise ValueError(f"predicate {name!r} already declared by another spec")
            self._by_name[k] = spec

    def spec_for(self, predicate: str) -> Optional[DeclaredSlotSpec]:
        return self._by_name.get(_n(predicate))

    def is_declared(self, predicate: str) -> bool:
        return _n(predicate) in self._by_name

    def resolve(self, predicate: str) -> tuple[str, Optional[DeclaredSlotSpec]]:
        spec = self.spec_for(predicate)
        return (_n(spec.canonical_predicate), spec) if spec else (_n(predicate), None)


# ---------------------------------------------------------------- ProvGauge
def _facts(store_or_records: Any) -> list[Any]:
    return list(getattr(store_or_records, "facts", store_or_records))


@dataclass(frozen=True)
class ProvGaugeSnapshot:
    total_records: int
    declared_slot_share: float
    distinct_subjects: int
    lost_list_count: int
    stale_single_count: int


def compute_prov_gauge_metrics(store_or_records: Any, registry: Optional[DeclaredSlotRegistry] = None) -> ProvGaugeSnapshot:
    """Records need .entity/.predicate/.value/.superseded_by (tmem Facts or equivalents)."""
    facts = _facts(store_or_records)
    registry = registry or getattr(store_or_records, "registry", None)
    declared = lost = stale = 0
    subjects: set[str] = set()
    live_single: dict[tuple, set[str]] = {}
    for f in facts:
        subjects.add(_n(f.entity))
        pred, spec = registry.resolve(f.predicate) if registry else (_n(f.predicate), None)
        if spec is None:
            continue
        declared += 1
        if spec.cardinality == "multi" and getattr(f, "superseded_by", None) is not None:
            lost += 1  # list value overwritten
        if spec.cardinality == "single" and getattr(f, "superseded_by", None) is None:
            live_single.setdefault((_n(f.entity), pred, _n(getattr(f, "scope", "global"))), set()).add(f.value)
    stale = sum(1 for v in live_single.values() if len(v) > 1)
    return ProvGaugeSnapshot(len(facts), declared / len(facts) if facts else 0.0, len(subjects), lost, stale)


@dataclass(frozen=True)
class CheckBeforeActResult:
    allowed: bool
    blocked_reasons: tuple[str, ...]
    disputed_keys: tuple[str, ...]
    rollback_pointers: dict[str, Any]


def check_before_act(fact_refs: Iterable[Any], store_or_facts: Any, *, session_id: Optional[str] = None,
                     disputed_predicates: Optional[Iterable[str]] = None,
                     registry: Optional[DeclaredSlotRegistry] = None) -> CheckBeforeActResult:
    """fact_refs: fact ids, or (entity, predicate) pairs. Blocks on disputed / stale / in-session-changed facts."""
    facts = _facts(store_or_facts)
    by_id = {f.fact_id: f for f in facts}
    disputed = {_n(p) for p in (disputed_predicates or ())}
    registry = registry or getattr(store_or_facts, "registry", None)
    if registry:
        disputed |= {registry.resolve(p)[0] for p in disputed}
    reasons: list[str] = []
    keys: list[str] = []
    ptrs: dict[str, Any] = {}
    for ref in fact_refs:
        if isinstance(ref, str):
            f = by_id.get(ref)
            if f is None:
                reasons.append(f"unknown_fact:{ref}")
                keys.append(ref)
                continue
            ent, pred = f.entity, f.predicate
            cited = f
        else:
            ent, pred = ref
            cited = None
        cpred = registry.resolve(pred)[0] if registry else _n(pred)
        key = f"{_n(ent)}|{cpred}"
        hist = [h for h in facts if _n(h.entity) == _n(ent)
                and (registry.resolve(h.predicate)[0] if registry else _n(h.predicate)) == cpred]
        live = [h for h in hist if getattr(h, "superseded_by", None) is None]
        blocked = False
        if cpred in disputed or _n(pred) in disputed:
            reasons.append(f"disputed:{key}"); blocked = True
        if cited is not None and getattr(cited, "superseded_by", None) is not None:
            reasons.append(f"stale:{key}"); blocked = True
            nxt = by_id.get(cited.superseded_by)
            ptrs[key] = {"record_id": cited.fact_id, "prior_value": cited.value,
                         "superseded_by": cited.superseded_by,
                         "current_value": nxt.value if nxt else None}
        spec = registry.spec_for(pred) if registry else None
        if spec is not None and spec.cardinality == "single" and len({h.value for h in live}) > 1:
            reasons.append(f"unresolved_conflict:{key}"); blocked = True
        if session_id is not None:
            changed = [h for h in hist if getattr(h, "session_id", None) == session_id
                       and getattr(h, "superseded_by", None) is not None]
            if changed:
                h = changed[-1]
                reasons.append(f"changed_in_session:{key}"); blocked = True
                ptrs.setdefault(key, {"record_id": h.fact_id, "prior_value": h.value,
                                      "superseded_by": h.superseded_by})
        if blocked:
            keys.append(key)
    return CheckBeforeActResult(not reasons, tuple(reasons), tuple(dict.fromkeys(keys)), ptrs)


# ---------------------------------------------------------------- Vayl replay
RULES = ("same_slot", "links_only", "keep_all", "newer_wins_on_flag")
ABSTAIN_STATES = ("abstain_conflict", "abstain_ambiguous", "accept", "supersede", "link_only", "keep_both")


@dataclass(frozen=True)
class ConflictReviewRecord:
    proposal_id: str
    prior_record_id: Optional[str]
    slot: str
    state: str
    rule: str
    prior_value: Optional[str] = None
    new_value: Optional[str] = None


@dataclass(frozen=True)
class DuplicateReviewRecord:
    proposal_id: str
    duplicate_of: str
    slot: str
    state: str
    rule: str


@dataclass
class ReplayResult:
    rule: str
    records: list[Any] = field(default_factory=list)
    active_ids: list[str] = field(default_factory=list)
    stale_count: int = 0
    lost_count: int = 0


def _g(p: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        v = p.get(n) if isinstance(p, Mapping) else getattr(p, n, None)
        if v is not None:
            return v
    return default


def replay_memory_proposals(proposals: Iterable[Any], *, rule: Literal["same_slot", "links_only", "keep_all", "newer_wins_on_flag"],
                            registry: Optional[DeclaredSlotRegistry] = None) -> ReplayResult:
    """Proposals (dict/obj): id|op_id, entity|subject, predicate, value, scope, supersedes (model link), flag (bool)."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    res = ReplayResult(rule)
    active: dict[str, dict[str, Any]] = {}  # proposal id -> info
    for p in proposals:
        pid = str(_g(p, "id", "op_id", "proposal_id"))
        pred_raw = str(_g(p, "predicate", "key", default=""))
        pred, spec = registry.resolve(pred_raw) if registry else (_n(pred_raw), None)
        slot = "|".join((_n(_g(p, "entity", "subject", "subject_id", default="")), pred, _n(_g(p, "scope", default="global"))))
        val = str(_g(p, "value", default=""))
        link = _g(p, "supersedes", "link")
        flag = bool(_g(p, "flag", "flagged", default=False))
        same = [(i, a) for i, a in active.items() if a["slot"] == slot]
        dup = next((i for i, a in same if _n(a["value"]) == _n(val)), None)
        if dup is not None:
            res.records.append(DuplicateReviewRecord(pid, dup, slot, "accept", rule))
            continue
        multi = spec is not None and spec.cardinality == "multi"
        entry = {"slot": slot, "value": val}
        if not same or multi:
            state = "accept" if not same else "keep_both"
            res.records.append(ConflictReviewRecord(pid, None, slot, state, rule, None, val))
            active[pid] = entry
            continue
        prior_id, prior = same[-1]
        if rule == "keep_all":
            state = "keep_both"; active[pid] = entry
        elif rule == "links_only":
            if link is not None and str(link) in active:
                state = "supersede"; prior_id = str(link); prior = active.pop(prior_id); active[pid] = entry
            else:
                state = "abstain_ambiguous" if link is None else "link_only"; active[pid] = entry
        elif rule == "same_slot":
            if spec is None:
                state = "abstain_ambiguous"; active[pid] = entry  # undeclared: open-world, never auto-supersede
            else:
                state = "supersede"; active.pop(prior_id); active[pid] = entry
        else:  # newer_wins_on_flag
            if spec is not None or flag:
                state = "supersede"; active.pop(prior_id); active[pid] = entry
            else:
                state = "abstain_conflict"; active[pid] = entry
        res.records.append(ConflictReviewRecord(pid, prior_id, slot, state, rule, prior["value"], val))
    res.active_ids = list(active)
    by_slot: dict[str, int] = {}
    for a in active.values():
        by_slot[a["slot"]] = by_slot.get(a["slot"], 0) + 1
    res.stale_count = sum(1 for slot, c in by_slot.items()
                          if c > 1 and not (registry and _slot_multi(registry, slot)))
    res.lost_count = sum(1 for r in res.records if isinstance(r, ConflictReviewRecord) and r.state == "supersede"
                         and registry and _slot_multi(registry, r.slot))
    return res


def _slot_multi(registry: DeclaredSlotRegistry, slot: str) -> bool:
    spec = registry.spec_for(slot.split("|")[1])
    return bool(spec and spec.cardinality == "multi")


def compare_vayl_rules(proposals: Iterable[Any], registry: Optional[DeclaredSlotRegistry] = None) -> dict[str, ReplayResult]:
    props = list(proposals)
    return {r: replay_memory_proposals(props, rule=r, registry=registry) for r in RULES}  # type: ignore[arg-type]
