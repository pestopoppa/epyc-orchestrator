"""TMEM scoped slot-lineage, claim-family validity sidecar, 4-factor confidence.

Offline/deterministic. Facts are keyed by (entity, predicate, fact_type,
validity_scope[, window]); updates yield typed links: confirm / coexist /
supersede. Only same-slot + same-scope + open-window + conflicting value
supersedes; history is never deleted (superseded_by link preserved).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

CONFIRM, COEXIST, SUPERSEDE = "confirm", "coexist", "supersede"
DEFAULT_WEIGHTS = {
    "evidence_support": 0.40,
    "recency_decay": 0.15,
    "scope_specificity": 0.15,
    "lineage_consistency": 0.30,
}


def tmem_supersession_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_TMEM_SUPERSESSION", "").strip().lower() not in (
        "0", "false", "off", "no"
    )


@dataclass
class Fact:
    fact_id: str
    entity: str
    predicate: str
    fact_type: str
    scope: str
    value: str
    valid_from: Optional[float]
    valid_to: Optional[float]
    step: int
    superseded_by: Optional[str] = None
    confirmations: int = 0
    cardinality: Optional[str] = None  # None=undeclared (open-world); 'single'|'multi' if declared
    session_id: Optional[str] = None


@dataclass
class Link:
    kind: str
    fact_id: str
    prior_id: Optional[str] = None


def _norm(v: Any) -> str:
    return " ".join(str(v).strip().lower().split())


def _disjoint(a: Fact, b: Fact) -> bool:
    if a.valid_to is not None and b.valid_from is not None and a.valid_to <= b.valid_from:
        return True
    return b.valid_to is not None and a.valid_from is not None and b.valid_to <= a.valid_from


class ScopedSlotLineageStore:
    """Wraps a CompressiveRuleStore; the wrapped store holds the live text rules."""

    def __init__(self, rule_store: Any = None, byte_budget: int = 1 << 20, registry: Any = None):
        # registry: optional DeclaredSlotRegistry (duck-typed .resolve(pred)->(canonical, spec|None)).
        self.registry = registry
        if rule_store is None:
            from orchestration.repl_memory.skill_evolution import CompressiveRuleStore

            rule_store = CompressiveRuleStore(byte_budget)
        self.rule_store = rule_store
        self.facts: list[Fact] = []  # immutable history (never removed)
        self.links: list[Link] = []
        self._n = 0

    @staticmethod
    def slot_key(entity: str, predicate: str, fact_type: str, scope: str, window: str = "open") -> str:
        return "|".join((_norm(entity), _norm(predicate), _norm(fact_type), _norm(scope), window))

    def observe(
        self,
        entity: str,
        predicate: str,
        value: Any,
        fact_type: str = "state",
        scope: str = "global",
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
        step: int = 0,
        compatible: Optional[Callable[[str, str], bool]] = None,
        session_id: Optional[str] = None,
    ) -> Link:
        val = _norm(value)
        card: Optional[str] = None
        if self.registry is not None:
            predicate, spec = self.registry.resolve(predicate)
            card = spec.cardinality if spec is not None else None
        self._n += 1
        new = Fact(f"f{self._n}", _norm(entity), _norm(predicate), _norm(fact_type),
                   _norm(scope), val, valid_from, valid_to, step, cardinality=card, session_id=session_id)
        same_slot = [f for f in self.facts if (f.entity, f.predicate, f.fact_type) == (
            new.entity, new.predicate, new.fact_type)]
        for f in same_slot:
            if f.scope == new.scope and (f.valid_from, f.valid_to) == (new.valid_from, new.valid_to) \
                    and f.superseded_by is None and (f.value == val or (compatible and compatible(f.value, val))):
                f.confirmations += 1
                self._n -= 1
                lk = Link(CONFIRM, f.fact_id)
                self.links.append(lk)
                return lk
        if card == "multi":  # declared list slot: distinct values coexist, never overwritten
            self.facts.append(new)
            window = "open" if valid_to is None else f"{valid_from}-{valid_to}"
            self.rule_store.update(self.slot_key(new.entity, new.predicate, new.fact_type, new.scope, window)
                                   + "|" + val, val, step)
            lk = Link(COEXIST, new.fact_id, None)
            self.links.append(lk)
            return lk
        live = next((f for f in reversed(same_slot)
                     if f.scope == new.scope and f.superseded_by is None
                     and f.valid_to is None and not _disjoint(f, new)), None)
        window = "open" if valid_to is None else f"{valid_from}-{valid_to}"
        key = self.slot_key(new.entity, new.predicate, new.fact_type, new.scope, window)
        historical = (valid_to is not None) or (
            live is not None and valid_from is not None and live.valid_from is not None
            and valid_from < live.valid_from)
        if live is None or historical or live.value == val:
            self.facts.append(new)
            if not historical:
                self.rule_store.update(key, val, step)
            lk = Link(COEXIST, new.fact_id, live.fact_id if live else None)
            self.links.append(lk)
            return lk
        live.superseded_by = new.fact_id
        self.facts.append(new)
        self.rule_store.update(key, val, step)
        lk = Link(SUPERSEDE, new.fact_id, live.fact_id)
        self.links.append(lk)
        return lk

    def live_facts(self, entity: str, predicate: str) -> list[Fact]:
        e, p = _norm(entity), _norm(predicate)
        return [f for f in self.facts if f.entity == e and f.predicate == p and f.superseded_by is None]

    def history(self, entity: str, predicate: str) -> list[Fact]:
        e, p = _norm(entity), _norm(predicate)
        return [f for f in self.facts if f.entity == e and f.predicate == p]

    def get(self, fact_id: str) -> Optional[Fact]:
        return next((f for f in self.facts if f.fact_id == fact_id), None)


class ClaimFamilyValiditySidecar:
    """Maps retrieval sources (file paths) to claim families; newer same-scope
    claims invalidate older sources of the family. Never mutates the index."""

    def __init__(self, store: Optional[ScopedSlotLineageStore] = None):
        self.store = store or ScopedSlotLineageStore()
        self._src: dict[str, tuple[str, str, str]] = {}  # source -> (family, scope, fact_id)

    def register(self, source: str, family: str, scope: str = "global", step: int = 0,
                 valid_from: Optional[float] = None, valid_to: Optional[float] = None) -> Link:
        lk = self.store.observe(family, "claim", source, "claim", scope, valid_from, valid_to, step)
        self._src[source] = (_norm(family), _norm(scope), lk.fact_id)
        return lk

    def has_claims(self) -> bool:
        return bool(self._src)

    def is_valid(self, source: str) -> bool:
        info = self._src.get(source)
        if info is None:
            return True  # unregistered sources are unaffected
        f = self.store.get(info[2])
        return f is not None and f.superseded_by is None

    def lineage_state(self, source: str) -> str:
        info = self._src.get(source)
        if info is None:
            return "unknown"
        f = self.store.get(info[2])
        if f is None or f.superseded_by is not None:
            return "superseded"
        return "live"

    def scope_of(self, source: str) -> str:
        info = self._src.get(source)
        return info[1] if info else "global"

    def filter(self, results: Iterable[dict], key: str = "file") -> list[dict]:
        return [r for r in results if self.is_valid(r.get(key, ""))]


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


class FourFactorConfidenceScorer:
    """confidence = sum_i w_i * factor_i over evidence_support, recency_decay,
    scope_specificity, lineage_consistency (each in [0,1]). The scalar is
    directly usable as a JEPA candidate-ranking prior."""

    FACTORS = tuple(DEFAULT_WEIGHTS)

    def __init__(self, weights: Optional[dict[str, float]] = None, half_life_days: float = 90.0):
        w = dict(weights or DEFAULT_WEIGHTS)
        tot = sum(max(0.0, w.get(k, 0.0)) for k in self.FACTORS) or 1.0
        self.weights = {k: max(0.0, w.get(k, 0.0)) / tot for k in self.FACTORS}
        self.half_life_days = half_life_days

    def factors(self, evidence: float, age_days: float = 0.0, scope: str = "global",
                query_scope: Optional[str] = None, lineage: str = "unknown") -> dict[str, float]:
        spec = 0.3 if _norm(scope) == "global" else 0.7
        if query_scope is not None:
            spec = 1.0 if _norm(scope) == _norm(query_scope) else (0.5 if _norm(scope) == "global" else 0.1)
        return {
            "evidence_support": _clamp(evidence),
            "recency_decay": _clamp(math.exp(-math.log(2) * max(0.0, age_days) / self.half_life_days)),
            "scope_specificity": spec,
            "lineage_consistency": {"live": 1.0, "unknown": 0.6, "superseded": 0.0}.get(lineage, 0.6),
        }

    def score(self, **kw: Any) -> tuple[float, dict[str, float]]:
        f = self.factors(**kw)
        return round(sum(self.weights[k] * f[k] for k in self.FACTORS), 6), f

    def calibrate(self, dev: list[tuple[dict[str, float], int]]) -> "FourFactorConfidenceScorer":
        """Dev-set calibration: weight ∝ max(0, mean factor | positive - | negative)."""
        pos = [f for f, y in dev if y]
        neg = [f for f, y in dev if not y]
        if not pos or not neg:
            return self
        gap = {k: max(0.0, sum(f[k] for f in pos) / len(pos) - sum(f[k] for f in neg) / len(neg))
               for k in self.FACTORS}
        if sum(gap.values()) <= 0:
            return self
        return FourFactorConfidenceScorer(gap, self.half_life_days)

    def annotate(self, results: list[dict], sidecar: Optional[ClaimFamilyValiditySidecar] = None,
                 query_scope: Optional[str] = None, now: Optional[float] = None,
                 sort: bool = True) -> list[dict]:
        out = []
        for r in results:
            src = r.get("file", "")
            age = 0.0
            if now is not None and r.get("mtime") is not None:
                age = max(0.0, (now - float(r["mtime"])) / 86400.0)
            c, f = self.score(
                evidence=r.get("score", 0.0), age_days=age,
                scope=sidecar.scope_of(src) if sidecar else "global",
                query_scope=query_scope,
                lineage=sidecar.lineage_state(src) if sidecar else "unknown")
            r = dict(r, confidence=c, confidence_factors=f)
            out.append(r)
        if sort:
            out.sort(key=lambda x: x["confidence"], reverse=True)
        return out
