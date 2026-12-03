"""BSV-3: conflict-aware acceptance (offline, pure).

WHY
---
Two mutations can each pass the accept gate on their own and still conflict
once both are applied. Each was scored against a baseline that did not contain
the other. Typical cases: prompt + routing, two prompt edits, prompt + tool
policy, context packer + batch editor. Composing them blindly hides a semantic
conflict that neither trial measured.

WHAT
----
Each accepted mutation is described by a :class:`MutationFootprint`: subsystem,
files, symbols (``path::Qualname``), prompt sections, feature flags,
``parent_trial`` and an optional per-sentinel score delta. Use
:func:`detect_conflicts` to compare a candidate with the mutations already
accepted. It returns :class:`Conflict` rows, each with a kind and a severity.
:func:`decide` turns those rows into an :class:`AcceptDecision`:

* ``reject`` — hard conflict. Same symbol, same prompt section, the same
  feature flag set to a different value, or sentinel deltas moving in opposite
  directions on surfaces that overlap.
* ``serialize`` — soft conflict. Same file (different symbols), same
  subsystem, coupled subsystems, or the same flag set to the same value. The
  candidate must be rebased onto the listed blockers and re-evaluated before
  it can compose.
* ``accept`` — the footprints do not overlap.

A candidate whose ancestry (``parent_trial`` chain) already contains the
earlier mutation was evaluated on top of it. It is not in conflict with that
mutation.

:class:`ConflictAwareAcceptor` replays a stream of footprints in a
deterministic order (``sequence``, then ``mutation_id``). Only ``accept``
outcomes join the accepted set. :func:`build_report` / :meth:`to_json` emit a
canonical, sorted report with a sha256 digest, so the same input always gives
the same bytes.

Pure: no I/O, no inference, no clock.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

ACCEPT = "accept"
SERIALIZE = "serialize"
REJECT = "reject"

SOFT = "soft"
HARD = "hard"

# Conflict kinds.
SAME_SYMBOL = "same_symbol"
SAME_PROMPT_SECTION = "same_prompt_section"
FLAG_VALUE_CLASH = "flag_value_clash"
OPPOSING_SENTINELS = "opposing_sentinels"
SAME_FILE = "same_file"
SAME_SUBSYSTEM = "same_subsystem"
COUPLED_SUBSYSTEMS = "coupled_subsystems"
SHARED_FLAG = "shared_flag"

HARD_KINDS = frozenset({SAME_SYMBOL, SAME_PROMPT_SECTION, FLAG_VALUE_CLASH, OPPOSING_SENTINELS})
SOFT_KINDS = frozenset({SAME_FILE, SAME_SUBSYSTEM, COUPLED_SUBSYSTEMS, SHARED_FLAG})

DEFAULT_COUPLED_SUBSYSTEMS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"prompt", "routing"}),
        frozenset({"prompt", "tool_policy"}),
        frozenset({"context_packer", "batch_editor"}),
    }
)

REPORT_SCHEMA = "bsv3_conflict_report.v1"


def _norm_path(path: str) -> str:
    p = str(path).strip().replace("\\", "/")
    if not p:
        return ""
    p = posixpath.normpath(p)
    while p.startswith("./"):
        p = p[2:]
    return "" if p == "." else p


def _norm_symbol(symbol: str) -> str:
    s = str(symbol).strip()
    if "::" in s:
        path, _, name = s.partition("::")
        return f"{_norm_path(path)}::{name.strip()}"
    return s


def _norm_set(values: Iterable[str] | None, fn=lambda v: str(v).strip()) -> frozenset[str]:
    if not values:
        return frozenset()
    if isinstance(values, str):
        values = [values]
    return frozenset(x for x in (fn(v) for v in values) if x)


def _canon_value(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


@dataclass(frozen=True)
class MutationFootprint:
    """Normalized description of what a mutation touches."""

    mutation_id: str
    subsystem: str = ""
    files_touched: frozenset[str] = frozenset()
    symbols_touched: frozenset[str] = frozenset()
    prompt_sections_touched: frozenset[str] = frozenset()
    feature_flags: tuple[tuple[str, str], ...] = ()
    parent_trial: str | None = None
    sentinel_delta: tuple[tuple[str, float], ...] = ()
    sequence: int = 0

    @classmethod
    def build(
        cls,
        mutation_id: str,
        *,
        subsystem: str = "",
        files_touched: Iterable[str] | None = None,
        symbols_touched: Iterable[str] | None = None,
        prompt_sections_touched: Iterable[str] | None = None,
        feature_flags: Mapping[str, Any] | None = None,
        parent_trial: str | None = None,
        sentinel_delta: Mapping[str, float] | None = None,
        sequence: int = 0,
    ) -> "MutationFootprint":
        mid = str(mutation_id).strip()
        if not mid:
            raise ValueError("mutation_id must be non-empty")
        flags = tuple(
            sorted((str(k).strip(), _canon_value(v)) for k, v in (feature_flags or {}).items() if str(k).strip())
        )
        deltas = tuple(sorted((str(k).strip(), float(v)) for k, v in (sentinel_delta or {}).items() if str(k).strip()))
        parent = str(parent_trial).strip() if parent_trial is not None else None
        return cls(
            mutation_id=mid,
            subsystem=str(subsystem or "").strip().lower(),
            files_touched=_norm_set(files_touched, _norm_path),
            symbols_touched=_norm_set(symbols_touched, _norm_symbol),
            prompt_sections_touched=_norm_set(prompt_sections_touched),
            feature_flags=flags,
            parent_trial=parent or None,
            sentinel_delta=deltas,
            sequence=int(sequence),
        )

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "MutationFootprint":
        """Build from a ledger row (e.g. ``bsv_mutation_dependency_ledger``)."""
        mid = row.get("mutation_id") or row.get("trial_id") or row.get("id")
        if mid is None:
            raise ValueError("row has no mutation_id/trial_id/id")
        return cls.build(
            str(mid),
            subsystem=row.get("subsystem") or "",
            files_touched=row.get("files_touched"),
            symbols_touched=row.get("symbols_touched"),
            prompt_sections_touched=row.get("prompt_sections_touched"),
            feature_flags=row.get("feature_flags"),
            parent_trial=row.get("parent_trial"),
            sentinel_delta=row.get("sentinel_delta"),
            sequence=int(row.get("sequence", 0) or 0),
        )

    @property
    def flags(self) -> dict[str, str]:
        return dict(self.feature_flags)

    @property
    def deltas(self) -> dict[str, float]:
        return dict(self.sentinel_delta)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutation_id": self.mutation_id,
            "subsystem": self.subsystem,
            "files_touched": sorted(self.files_touched),
            "symbols_touched": sorted(self.symbols_touched),
            "prompt_sections_touched": sorted(self.prompt_sections_touched),
            "feature_flags": {k: json.loads(v) for k, v in self.feature_flags},
            "parent_trial": self.parent_trial,
            "sentinel_delta": dict(self.sentinel_delta),
            "sequence": self.sequence,
        }


@dataclass(frozen=True)
class ConflictConfig:
    coupled_subsystems: frozenset[frozenset[str]] = DEFAULT_COUPLED_SUBSYSTEMS
    # Deltas smaller than this (absolute) count as no movement.
    sentinel_epsilon: float = 0.01
    # Opposing sentinel movement is only a hard conflict if the footprints
    # also overlap somewhere. Set False to flag it for any pair.
    opposing_requires_overlap: bool = True


@dataclass(frozen=True)
class Conflict:
    candidate_id: str
    accepted_id: str
    kind: str
    severity: str
    detail: tuple[str, ...] = ()

    def sort_key(self) -> tuple:
        return (self.candidate_id, self.accepted_id, 0 if self.severity == HARD else 1, self.kind, self.detail)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "accepted_id": self.accepted_id,
            "kind": self.kind,
            "severity": self.severity,
            "detail": list(self.detail),
        }


@dataclass(frozen=True)
class AcceptDecision:
    mutation_id: str
    outcome: str
    conflicts: tuple[Conflict, ...] = ()
    serialize_after: tuple[str, ...] = ()
    rejected_by: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutation_id": self.mutation_id,
            "outcome": self.outcome,
            "serialize_after": list(self.serialize_after),
            "rejected_by": list(self.rejected_by),
            "conflicts": [c.to_dict() for c in self.conflicts],
        }


def _ancestry(fp: MutationFootprint, index: Mapping[str, MutationFootprint]) -> frozenset[str]:
    seen: set[str] = set()
    cur = fp.parent_trial
    while cur and cur not in seen:
        seen.add(cur)
        parent = index.get(cur)
        cur = parent.parent_trial if parent else None
    return frozenset(seen)


def _pair_conflicts(
    cand: MutationFootprint, prior: MutationFootprint, cfg: ConflictConfig
) -> list[Conflict]:
    out: list[Conflict] = []

    def add(kind: str, detail: Iterable[str] = ()) -> None:
        sev = HARD if kind in HARD_KINDS else SOFT
        out.append(Conflict(cand.mutation_id, prior.mutation_id, kind, sev, tuple(sorted(detail))))

    symbols = cand.symbols_touched & prior.symbols_touched
    if symbols:
        add(SAME_SYMBOL, symbols)
    sections = cand.prompt_sections_touched & prior.prompt_sections_touched
    if sections:
        add(SAME_PROMPT_SECTION, sections)

    cflags, pflags = cand.flags, prior.flags
    shared_flags = set(cflags) & set(pflags)
    clash = sorted(k for k in shared_flags if cflags[k] != pflags[k])
    same = sorted(k for k in shared_flags if cflags[k] == pflags[k])
    if clash:
        add(FLAG_VALUE_CLASH, clash)
    if same:
        add(SHARED_FLAG, same)

    files = cand.files_touched & prior.files_touched
    if files:
        add(SAME_FILE, files)
    if cand.subsystem and cand.subsystem == prior.subsystem:
        add(SAME_SUBSYSTEM, [cand.subsystem])
    elif cand.subsystem and prior.subsystem:
        if frozenset({cand.subsystem, prior.subsystem}) in cfg.coupled_subsystems:
            add(COUPLED_SUBSYSTEMS, [cand.subsystem, prior.subsystem])

    cd, pd = cand.deltas, prior.deltas
    eps = abs(cfg.sentinel_epsilon)
    opposed = sorted(
        k
        for k in set(cd) & set(pd)
        if abs(cd[k]) >= eps and abs(pd[k]) >= eps and (cd[k] > 0) != (pd[k] > 0)
    )
    if opposed and (out or not cfg.opposing_requires_overlap):
        add(OPPOSING_SENTINELS, opposed)

    return out


def detect_conflicts(
    candidate: MutationFootprint,
    accepted: Iterable[MutationFootprint],
    config: ConflictConfig | None = None,
    *,
    known: Mapping[str, MutationFootprint] | None = None,
) -> list[Conflict]:
    """Return sorted conflicts between ``candidate`` and each accepted mutation.

    ``known`` maps ids to footprints and is used to walk the candidate's
    ``parent_trial`` chain. Defaults to the accepted set.
    """
    cfg = config or ConflictConfig()
    accepted = list(accepted)
    index = dict(known) if known is not None else {fp.mutation_id: fp for fp in accepted}
    ancestors = _ancestry(candidate, index)
    out: list[Conflict] = []
    for prior in accepted:
        if prior.mutation_id == candidate.mutation_id or prior.mutation_id in ancestors:
            continue
        out.extend(_pair_conflicts(candidate, prior, cfg))
    return sorted(out, key=Conflict.sort_key)


def decide(
    candidate: MutationFootprint,
    accepted: Iterable[MutationFootprint],
    config: ConflictConfig | None = None,
    *,
    known: Mapping[str, MutationFootprint] | None = None,
) -> AcceptDecision:
    conflicts = detect_conflicts(candidate, accepted, config, known=known)
    hard = sorted({c.accepted_id for c in conflicts if c.severity == HARD})
    soft = sorted({c.accepted_id for c in conflicts if c.severity == SOFT} - set(hard))
    if hard:
        outcome = REJECT
    elif soft:
        outcome = SERIALIZE
    else:
        outcome = ACCEPT
    return AcceptDecision(
        mutation_id=candidate.mutation_id,
        outcome=outcome,
        conflicts=tuple(conflicts),
        serialize_after=tuple(soft) if outcome == SERIALIZE else (),
        rejected_by=tuple(hard),
    )


@dataclass
class ConflictAwareAcceptor:
    """Stateful accept path. Only ``accept`` outcomes join the accepted set."""

    config: ConflictConfig = field(default_factory=ConflictConfig)
    accepted: list[MutationFootprint] = field(default_factory=list)
    decisions: list[AcceptDecision] = field(default_factory=list)
    _known: dict[str, MutationFootprint] = field(default_factory=dict)

    def submit(self, candidate: MutationFootprint) -> AcceptDecision:
        if any(d.mutation_id == candidate.mutation_id for d in self.decisions):
            raise ValueError(f"duplicate mutation_id: {candidate.mutation_id}")
        self._known[candidate.mutation_id] = candidate
        decision = decide(candidate, self.accepted, self.config, known=self._known)
        if decision.outcome == ACCEPT:
            self.accepted.append(candidate)
        self.decisions.append(decision)
        return decision

    def submit_all(self, candidates: Iterable[MutationFootprint]) -> list[AcceptDecision]:
        ordered = sorted(candidates, key=lambda fp: (fp.sequence, fp.mutation_id))
        return [self.submit(fp) for fp in ordered]

    def report(self) -> dict[str, Any]:
        return build_report(self.decisions, self.accepted)


def build_report(
    decisions: Iterable[AcceptDecision], accepted: Iterable[MutationFootprint] = ()
) -> dict[str, Any]:
    """Canonical conflict report with a content digest. Decision order is kept."""
    decisions = list(decisions)
    counts = {ACCEPT: 0, SERIALIZE: 0, REJECT: 0}
    for d in decisions:
        counts[d.outcome] = counts.get(d.outcome, 0) + 1
    all_conflicts = sorted((c for d in decisions for c in d.conflicts), key=Conflict.sort_key)
    body = {
        "schema": REPORT_SCHEMA,
        "counts": counts,
        "accepted_ids": sorted(fp.mutation_id for fp in accepted),
        "decisions": [d.to_dict() for d in decisions],
        "conflicts": [c.to_dict() for c in all_conflicts],
    }
    body["digest"] = hashlib.sha256(_dumps(body).encode("utf-8")).hexdigest()
    return body


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def to_json(report: Mapping[str, Any]) -> str:
    return _dumps(report)
