#!/usr/bin/env python3
"""AP-DGM-PROV: Deterministic, fail-closed trial-lineage provenance archive.

Provides Darwin-Godel Machine / AutoPilot trial genealogy tracking over a
parent-child DAG:

* ``TrialNode``: validated trial record with explicit/legacy parent provenance
  and canonical mutation signature.
* ``LineageArchive``: fail-closed DAG container rejecting duplicate trial IDs,
  orphan parents, self-loops, and multi-node cycles; supports ancestor chain
  reconstruction, descendant counts, clade statistics, novel-mutation lineage
  tracking, archive diversity metrics, and deterministic JSONL persistence.
* Read-only ``audit_journal_paths`` / ``--audit-journal`` replay over real
  AutoPilot JSONL shards, plus ``--self-test`` CLI emitting hygiene-clean JSON.

No inference, no live server calls, and no mutation of live journal files.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

if __package__ in (None, ""):
    _HERE = Path(__file__).resolve().parent
    for _p in (_HERE, _HERE.parents[1]):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

try:
    from scripts.autopilot.journal_shards import journal_shards, resolve_journal_paths
except ModuleNotFoundError:  # pragma: no cover - bare-module import context
    from journal_shards import journal_shards, resolve_journal_paths

SCHEMA_VERSION = "epyc.ap_dgm_provenance.v1"
DEFAULT_JOURNAL_PATH = Path(__file__).resolve().parents[2] / "orchestration" / "autopilot_journal.jsonl"

_LEDGER_EVENT_TYPES = frozenset(
    {
        "supersession",
        "baseline_promotion",
        "speed_axis_reseed",
        "journal_snapshot",
        "role_restart_boundary",
        "exogenous_role_restart",
    }
)


class ProvenanceError(ValueError):
    """Base error for fail-closed lineage provenance validation failures."""


class DuplicateTrialError(ProvenanceError):
    """Raised when a trial_id is registered more than once."""


class OrphanParentError(ProvenanceError):
    """Raised when a trial references a parent_id absent from the archive."""


class LineageCycleError(ProvenanceError):
    """Raised when parent-child edges contain a self-loop or cycle."""


class CorruptProvenanceError(ProvenanceError):
    """Raised when serialized provenance JSON/JSONL or node fields are malformed."""


def _round6(value: float) -> float:
    """Round a finite float to at most 6 decimal places (normalized -0.0 -> 0.0)."""
    rounded = round(float(value), 6)
    return 0.0 if rounded == 0.0 else rounded


def _canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically; fail closed on NaN/Inf."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_trial_id(value: Any, *, field_name: str = "trial_id") -> int | str:
    """Validate a trial identifier (non-negative int or non-empty str; never bool)."""
    if isinstance(value, bool) or value is None:
        raise CorruptProvenanceError(f"{field_name} must be an int or non-empty str, got {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise CorruptProvenanceError(f"{field_name} integer must be >= 0, got {value}")
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped != value:
            raise CorruptProvenanceError(
                f"{field_name} string must be non-empty without outer whitespace, got {value!r}"
            )
        return value
    raise CorruptProvenanceError(
        f"{field_name} must be an int or str, got {type(value).__name__}"
    )


def _validate_optional_trial_id(value: Any, *, field_name: str = "parent_id") -> int | str | None:
    if value is None:
        return None
    return _validate_trial_id(value, field_name=field_name)


def _validate_finite_float(value: Any, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CorruptProvenanceError(
            f"{field_name} must be finite numeric or None, got {type(value).__name__}"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise CorruptProvenanceError(f"{field_name} must be finite, got {value!r}")
    return fval


def _node_sort_key(trial_id: int | str) -> tuple[int, int | str]:
    """Deterministic total order over mixed int/str trial IDs."""
    if isinstance(trial_id, int):
        return (0, trial_id)
    return (1, trial_id)


def compute_mutation_signature(
    *,
    species: str = "",
    action_type: str = "",
    config_diff: dict[str, Any] | None = None,
    explicit: str = "",
) -> str:
    """Return explicit mutation signature or derive a canonical deterministic one."""
    if explicit:
        cleaned = explicit.strip()
        if cleaned:
            return cleaned
    if config_diff:
        payload = {
            "species": species,
            "action_type": action_type,
            "config_diff": config_diff,
        }
        return f"diff:{_sha256_hex(_canonical_json_bytes(payload))[:16]}"
    if species or action_type:
        return f"op:{species or 'unknown'}:{action_type or 'unknown'}"
    return "op:unknown"


def resolve_journal_row_parent(row: dict[str, Any]) -> tuple[int | str | None, str]:
    """Resolve parent ID from a journal row with explicit-first AP-63 precedence.

    Precedence:
    1. ``row["parent_id"]``
    2. ``row["lineage"]["parent_trial_id"]``
    3. ``row["parent_trial"]`` (legacy same-species heuristic)
    4. ``None`` (root)
    """
    raw_pid = row.get("parent_id")
    if raw_pid is not None:
        return _validate_trial_id(raw_pid, field_name="parent_id"), "explicit_parent_id"

    lineage = row.get("lineage")
    if isinstance(lineage, dict):
        lin_pid = lineage.get("parent_trial_id")
        if lin_pid is not None:
            return (
                _validate_trial_id(lin_pid, field_name="lineage.parent_trial_id"),
                "lineage_parent_trial_id",
            )

    legacy_pt = row.get("parent_trial")
    if legacy_pt is not None:
        return _validate_trial_id(legacy_pt, field_name="parent_trial"), "legacy_parent_trial"

    return None, "root"


@dataclass(frozen=True)
class TrialNode:
    """Immutable, validated trial node in the AP-DGM-PROV lineage DAG."""

    trial_id: int | str
    parent_id: int | str | None = None
    species: str = ""
    action_type: str = ""
    mutation_signature: str = ""
    quality: float | None = None
    speed: float | None = None
    cost: float | None = None
    reliability: float | None = None
    keep_revert_decision: str = ""
    outcome_status: str = "ok"
    bug_corrupted_by: str = ""
    timestamp: str = ""
    parent_source: str = ""
    selector_rule: str = ""
    decoding_id: str | None = None
    holdout_id: str | None = None
    run_manifest_sha256: str = ""
    config_diff: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        tid = _validate_trial_id(self.trial_id, field_name="trial_id")
        pid = _validate_optional_trial_id(self.parent_id, field_name="parent_id")
        if pid is not None and pid == tid:
            raise LineageCycleError(f"Self-loop detected: trial {tid!r} cannot be its own parent")

        if not isinstance(self.config_diff, dict):
            raise CorruptProvenanceError("config_diff must be a dict")
        if not isinstance(self.metadata, dict):
            raise CorruptProvenanceError("metadata must be a dict")

        object.__setattr__(self, "trial_id", tid)
        object.__setattr__(self, "parent_id", pid)
        object.__setattr__(self, "species", str(self.species or ""))
        object.__setattr__(self, "action_type", str(self.action_type or ""))
        object.__setattr__(self, "mutation_signature", str(self.mutation_signature or ""))
        object.__setattr__(self, "quality", _validate_finite_float(self.quality, field_name="quality"))
        object.__setattr__(self, "speed", _validate_finite_float(self.speed, field_name="speed"))
        object.__setattr__(self, "cost", _validate_finite_float(self.cost, field_name="cost"))
        object.__setattr__(
            self,
            "reliability",
            _validate_finite_float(self.reliability, field_name="reliability"),
        )
        object.__setattr__(self, "keep_revert_decision", str(self.keep_revert_decision or ""))
        object.__setattr__(self, "outcome_status", str(self.outcome_status or "ok"))
        object.__setattr__(self, "bug_corrupted_by", str(self.bug_corrupted_by or ""))
        object.__setattr__(self, "timestamp", str(self.timestamp or ""))
        default_source = "root" if pid is None else "explicit"
        object.__setattr__(self, "parent_source", str(self.parent_source or default_source))
        object.__setattr__(self, "selector_rule", str(self.selector_rule or ""))
        object.__setattr__(
            self,
            "decoding_id",
            None if self.decoding_id is None else str(self.decoding_id),
        )
        object.__setattr__(
            self,
            "holdout_id",
            None if self.holdout_id is None else str(self.holdout_id),
        )
        object.__setattr__(self, "run_manifest_sha256", str(self.run_manifest_sha256 or ""))
        object.__setattr__(
            self,
            "config_diff",
            json.loads(_canonical_json_bytes(self.config_diff).decode("utf-8")),
        )
        object.__setattr__(
            self,
            "metadata",
            json.loads(_canonical_json_bytes(self.metadata).decode("utf-8")),
        )

    @property
    def is_valid_child(self) -> bool:
        """True when trial completed normally and is not marked bug-corrupted."""
        return self.outcome_status == "ok" and not self.bug_corrupted_by

    @property
    def is_kept(self) -> bool:
        """True when trial is a valid, kept outcome."""
        return self.keep_revert_decision == "keep" and self.is_valid_child

    def effective_mutation_signature(self) -> str:
        """Return explicit mutation signature or canonical deterministic fallback."""
        return compute_mutation_signature(
            species=self.species,
            action_type=self.action_type,
            config_diff=self.config_diff,
            explicit=self.mutation_signature,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize node to a deterministic JSON-compatible dict."""
        return {
            "schema_version": SCHEMA_VERSION,
            "trial_id": self.trial_id,
            "parent_id": self.parent_id,
            "species": self.species,
            "action_type": self.action_type,
            "mutation_signature": self.mutation_signature,
            "quality": self.quality,
            "speed": self.speed,
            "cost": self.cost,
            "reliability": self.reliability,
            "keep_revert_decision": self.keep_revert_decision,
            "outcome_status": self.outcome_status,
            "bug_corrupted_by": self.bug_corrupted_by,
            "timestamp": self.timestamp,
            "parent_source": self.parent_source,
            "selector_rule": self.selector_rule,
            "decoding_id": self.decoding_id,
            "holdout_id": self.holdout_id,
            "run_manifest_sha256": self.run_manifest_sha256,
            "config_diff": self.config_diff,
            "metadata": self.metadata,
        }

    def digest(self) -> str:
        """Return canonical SHA-256 hex digest of this node."""
        return _sha256_hex(_canonical_json_bytes(self.to_dict()))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrialNode:
        """Strictly construct a TrialNode from a serialized dictionary."""
        if not isinstance(data, dict):
            raise CorruptProvenanceError(f"Expected dict for TrialNode, got {type(data).__name__}")
        if "trial_id" not in data:
            raise CorruptProvenanceError("Missing required field 'trial_id' in TrialNode")
        schema = data.get("schema_version")
        if schema is not None and schema != SCHEMA_VERSION:
            raise CorruptProvenanceError(
                f"Unsupported schema_version {schema!r}, expected {SCHEMA_VERSION!r}"
            )
        return cls(
            trial_id=data["trial_id"],
            parent_id=data.get("parent_id"),
            species=data.get("species", ""),
            action_type=data.get("action_type", ""),
            mutation_signature=data.get("mutation_signature", ""),
            quality=data.get("quality"),
            speed=data.get("speed"),
            cost=data.get("cost"),
            reliability=data.get("reliability"),
            keep_revert_decision=data.get("keep_revert_decision", ""),
            outcome_status=data.get("outcome_status", "ok"),
            bug_corrupted_by=data.get("bug_corrupted_by", ""),
            timestamp=data.get("timestamp", ""),
            parent_source=data.get("parent_source", ""),
            selector_rule=data.get("selector_rule", ""),
            decoding_id=data.get("decoding_id"),
            holdout_id=data.get("holdout_id"),
            run_manifest_sha256=data.get("run_manifest_sha256", ""),
            config_diff=data.get("config_diff") if data.get("config_diff") is not None else {},
            metadata=data.get("metadata") if data.get("metadata") is not None else {},
        )

    @classmethod
    def from_journal_row(cls, row: dict[str, Any]) -> TrialNode:
        """Construct a TrialNode from an AutoPilot ``ExperimentJournal`` JSONL row."""
        if not isinstance(row, dict):
            raise CorruptProvenanceError(f"Expected dict journal row, got {type(row).__name__}")
        if "trial_id" not in row or row.get("trial_id") is None:
            raise CorruptProvenanceError("Journal row missing non-null 'trial_id'")

        parent_id, parent_source = resolve_journal_row_parent(row)
        lineage = row.get("lineage") if isinstance(row.get("lineage"), dict) else {}
        sel_menu = lineage.get("selection_menu") if isinstance(lineage.get("selection_menu"), dict) else {}
        prop_menu = (
            lineage.get("planner_proposal_menu")
            if isinstance(lineage.get("planner_proposal_menu"), dict)
            else {}
        )

        decoding_id = sel_menu.get("decoding_id") or prop_menu.get("decoding_id")
        holdout_info = sel_menu.get("holdout") if isinstance(sel_menu.get("holdout"), dict) else {}
        holdout_id = holdout_info.get("holdout_id") if holdout_info.get("declared") else None

        run_manifest = row.get("run_manifest") if isinstance(row.get("run_manifest"), dict) else {}
        manifest_sha = str(
            row.get("run_manifest_sha256") or run_manifest.get("manifest_sha256") or ""
        )
        config_diff = row.get("config_diff") if isinstance(row.get("config_diff"), dict) else {}

        return cls(
            trial_id=row["trial_id"],
            parent_id=parent_id,
            species=str(row.get("species") or ""),
            action_type=str(row.get("action_type") or ""),
            mutation_signature=str(row.get("mutation_signature") or ""),
            quality=row.get("quality"),
            speed=row.get("speed"),
            cost=row.get("cost"),
            reliability=row.get("reliability"),
            keep_revert_decision=str(row.get("keep_revert_decision") or ""),
            outcome_status=str(row.get("outcome_status") or "ok"),
            bug_corrupted_by=str(row.get("bug_corrupted_by") or ""),
            timestamp=str(row.get("timestamp") or ""),
            parent_source=parent_source,
            selector_rule=str(lineage.get("rule") or ""),
            decoding_id=None if decoding_id is None else str(decoding_id),
            holdout_id=None if holdout_id is None else str(holdout_id),
            run_manifest_sha256=manifest_sha,
            config_diff=config_diff,
        )


def _shannon_entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log(p)
    return _round6(ent)


def _find_cycle_witness(
    by_id: dict[int | str, TrialNode],
) -> list[int | str] | None:
    """Return a concrete cycle path if the parent graph contains a cycle, else None."""
    state: dict[int | str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
    for start_id in sorted(by_id, key=_node_sort_key):
        if state.get(start_id, 0) != 0:
            continue
        trail: list[int | str] = []
        pos: dict[int | str, int] = {}
        cur: int | str | None = start_id
        while cur is not None and cur in by_id:
            st = state.get(cur, 0)
            if st == 2:
                break
            if st == 1:
                idx = pos[cur]
                return trail[idx:] + [cur]
            state[cur] = 1
            pos[cur] = len(trail)
            trail.append(cur)
            cur = by_id[cur].parent_id
        for nid in trail:
            state[nid] = 2
    return None


class LineageArchive:
    """Fail-closed parent-child DAG archive for trial provenance and genealogy."""

    def __init__(self) -> None:
        self._nodes: dict[int | str, TrialNode] = {}
        self._children: dict[int | str, list[int | str]] = {}

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, trial_id: object) -> bool:
        return trial_id in self._nodes

    def get(self, trial_id: int | str) -> TrialNode:
        if trial_id not in self._nodes:
            raise KeyError(f"Unknown trial_id: {trial_id!r}")
        return self._nodes[trial_id]

    def add(self, node: TrialNode) -> TrialNode:
        """Insert a TrialNode incrementally; fail closed on duplicate/orphan/self-loop."""
        if not isinstance(node, TrialNode):
            raise CorruptProvenanceError(f"Expected TrialNode, got {type(node).__name__}")
        if node.trial_id in self._nodes:
            raise DuplicateTrialError(f"Duplicate trial_id: {node.trial_id!r}")
        if node.parent_id == node.trial_id:
            raise LineageCycleError(f"Self-loop detected on trial_id {node.trial_id!r}")
        if node.parent_id is not None and node.parent_id not in self._nodes:
            raise OrphanParentError(
                f"Orphan parent_id {node.parent_id!r} for trial_id {node.trial_id!r}"
            )
        self._nodes[node.trial_id] = node
        self._children.setdefault(node.trial_id, [])
        if node.parent_id is not None:
            self._children.setdefault(node.parent_id, []).append(node.trial_id)
        return node

    @classmethod
    def from_nodes(cls, nodes: Iterable[TrialNode]) -> LineageArchive:
        """Build a LineageArchive from an arbitrary-order node iterable, fail-closed.

        Validates:
        1. No duplicate ``trial_id`` values.
        2. No self-loops and no missing (orphan) ``parent_id`` references.
        3. Zero cycles across the full parent-child graph.
        Inserts nodes in deterministic topological order ``(depth, sort_key(trial_id))``.
        """
        by_id: dict[int | str, TrialNode] = {}
        for node in nodes:
            if not isinstance(node, TrialNode):
                raise CorruptProvenanceError(f"Expected TrialNode, got {type(node).__name__}")
            if node.trial_id in by_id:
                raise DuplicateTrialError(f"Duplicate trial_id: {node.trial_id!r}")
            by_id[node.trial_id] = node

        for tid in sorted(by_id, key=_node_sort_key):
            node = by_id[tid]
            if node.parent_id == tid:
                raise LineageCycleError(f"Self-loop detected on trial_id {tid!r}")
            if node.parent_id is not None and node.parent_id not in by_id:
                raise OrphanParentError(
                    f"Orphan parent_id {node.parent_id!r} for trial_id {tid!r}"
                )

        cycle = _find_cycle_witness(by_id)
        if cycle is not None:
            raise LineageCycleError(
                "Cycle detected in lineage parent pointers: "
                + " -> ".join(repr(x) for x in cycle)
            )

        depths: dict[int | str, int] = {}

        def _compute_depth(tid: int | str) -> int:
            if tid in depths:
                return depths[tid]
            chain: list[int | str] = []
            cur: int | str | None = tid
            while cur is not None and cur not in depths:
                chain.append(cur)
                cur = by_id[cur].parent_id
            base = depths[cur] + 1 if cur is not None else 0
            for idx, node_id in enumerate(reversed(chain)):
                depths[node_id] = base + idx
            return depths[tid]

        for tid in by_id:
            _compute_depth(tid)

        ordered_ids = sorted(by_id, key=lambda tid: (depths[tid], _node_sort_key(tid)))
        archive = cls()
        for tid in ordered_ids:
            archive.add(by_id[tid])
        return archive

    def validate_dag(self) -> dict[str, Any]:
        """Re-verify DAG invariants (no orphans, no cycles) and return summary."""
        for tid, node in self._nodes.items():
            if node.parent_id == tid:
                raise LineageCycleError(f"Self-loop detected on trial_id {tid!r}")
            if node.parent_id is not None and node.parent_id not in self._nodes:
                raise OrphanParentError(
                    f"Orphan parent_id {node.parent_id!r} for trial_id {tid!r}"
                )
        cycle = _find_cycle_witness(self._nodes)
        if cycle is not None:
            raise LineageCycleError(
                "Cycle detected in lineage parent pointers: "
                + " -> ".join(repr(x) for x in cycle)
            )
        max_d = max((self.depth(tid) for tid in self._nodes), default=0)
        return {
            "valid": True,
            "node_count": len(self._nodes),
            "root_count": len(self.roots()),
            "leaf_count": len(self.leaves()),
            "max_depth": max_d,
        }

    def nodes(self) -> list[TrialNode]:
        """Return all nodes in deterministic topological order ``(depth, trial_id)``."""
        if not self._nodes:
            return []
        ordered = sorted(
            self._nodes.keys(),
            key=lambda tid: (self.depth(tid), _node_sort_key(tid)),
        )
        return [self._nodes[tid] for tid in ordered]

    def roots(self) -> list[TrialNode]:
        return [
            self._nodes[tid]
            for tid in sorted(
                (t for t, n in self._nodes.items() if n.parent_id is None),
                key=_node_sort_key,
            )
        ]

    def leaves(self) -> list[TrialNode]:
        return [
            self._nodes[tid]
            for tid in sorted(
                (t for t in self._nodes if not self._children.get(t)),
                key=_node_sort_key,
            )
        ]

    def children_of(self, trial_id: int | str, *, valid_only: bool = False) -> list[TrialNode]:
        if trial_id not in self._nodes:
            raise KeyError(f"Unknown trial_id: {trial_id!r}")
        cids = sorted(self._children.get(trial_id, []), key=_node_sort_key)
        nodes = [self._nodes[cid] for cid in cids]
        if valid_only:
            return [n for n in nodes if n.is_valid_child]
        return nodes

    def ancestors(self, trial_id: int | str, *, include_self: bool = True) -> list[TrialNode]:
        """Reconstruct root-to-node ancestor chain with cycle and orphan guards."""
        if trial_id not in self._nodes:
            raise KeyError(f"Unknown trial_id: {trial_id!r}")
        chain: list[TrialNode] = []
        seen: set[int | str] = set()
        cur: int | str | None = trial_id
        while cur is not None:
            if cur in seen:
                raise LineageCycleError(f"Cycle detected while walking ancestors of {trial_id!r}")
            seen.add(cur)
            if cur not in self._nodes:
                raise OrphanParentError(f"Orphan ancestor {cur!r} for trial_id {trial_id!r}")
            node = self._nodes[cur]
            if cur != trial_id or include_self:
                chain.append(node)
            cur = node.parent_id
        chain.reverse()
        return chain

    def ancestor_ids(self, trial_id: int | str, *, include_self: bool = True) -> list[int | str]:
        return [n.trial_id for n in self.ancestors(trial_id, include_self=include_self)]

    def depth(self, trial_id: int | str) -> int:
        return len(self.ancestors(trial_id, include_self=False))

    def root_of(self, trial_id: int | str) -> TrialNode:
        return self.ancestors(trial_id, include_self=True)[0]

    def descendants(
        self,
        trial_id: int | str,
        *,
        include_self: bool = False,
        valid_only: bool = False,
    ) -> list[TrialNode]:
        """Return descendants in deterministic BFS order."""
        if trial_id not in self._nodes:
            raise KeyError(f"Unknown trial_id: {trial_id!r}")
        out: list[TrialNode] = []
        visited: set[int | str] = {trial_id}
        queue: deque[int | str] = deque([trial_id])
        while queue:
            cur = queue.popleft()
            node = self._nodes[cur]
            if cur != trial_id or include_self:
                if not valid_only or node.is_valid_child:
                    out.append(node)
            for cid in sorted(self._children.get(cur, []), key=_node_sort_key):
                if cid in visited:
                    raise LineageCycleError(f"Cycle detected in descendants of {trial_id!r}")
                visited.add(cid)
                queue.append(cid)
        return out

    def descendant_count(self, trial_id: int | str, *, valid_only: bool = False) -> int:
        return len(self.descendants(trial_id, include_self=False, valid_only=valid_only))

    def direct_child_count(self, trial_id: int | str, *, valid_only: bool = False) -> int:
        return len(self.children_of(trial_id, valid_only=valid_only))

    def clade_stats(self, trial_id: int | str) -> dict[str, Any]:
        """Summarize subtree/clade genealogy statistics rooted at ``trial_id``."""
        node = self.get(trial_id)
        desc = self.descendants(trial_id, include_self=False)
        valid_desc = [d for d in desc if d.is_valid_child]
        kept_desc = [d for d in desc if d.is_kept]
        subtree_nodes = [node] + desc
        qualities = [n.quality for n in subtree_nodes if n.quality is not None]
        max_subtree_depth = max(self.depth(n.trial_id) - self.depth(trial_id) for n in subtree_nodes)
        species_set = sorted({n.species for n in subtree_nodes if n.species})
        return {
            "trial_id": trial_id,
            "root_id": self.root_of(trial_id).trial_id,
            "depth": self.depth(trial_id),
            "direct_children": self.direct_child_count(trial_id, valid_only=False),
            "valid_direct_children": self.direct_child_count(trial_id, valid_only=True),
            "total_descendants": len(desc),
            "valid_descendants": len(valid_desc),
            "kept_descendants": len(kept_desc),
            "max_subtree_depth": max_subtree_depth,
            "best_quality": _round6(max(qualities)) if qualities else None,
            "species_set": species_set,
        }

    def is_novel_mutation_in_lineage(self, trial_id: int | str) -> bool:
        """True if this trial's mutation signature has not appeared in any strict ancestor."""
        node = self.get(trial_id)
        sig = node.effective_mutation_signature()
        strict_ancestors = self.ancestors(trial_id, include_self=False)
        return all(anc.effective_mutation_signature() != sig for anc in strict_ancestors)

    def is_novel_mutation_in_archive(self, trial_id: int | str) -> bool:
        """True if this trial introduces a mutation signature unseen earlier in canonical order."""
        target = self.get(trial_id)
        seen: set[str] = set()
        for node in self.nodes():
            sig = node.effective_mutation_signature()
            if node.trial_id == target.trial_id:
                return sig not in seen
            seen.add(sig)
        return False  # pragma: no cover

    def novel_mutation_lineage(self, trial_id: int | str) -> dict[str, Any]:
        """Reconstruct root-to-node chain annotated with mutation novelty metrics."""
        chain = self.ancestors(trial_id, include_self=True)
        seen_counts: Counter[str] = Counter()
        steps: list[dict[str, Any]] = []
        prev_sig: str | None = None
        novel_steps = 0
        for depth_idx, node in enumerate(chain):
            sig = node.effective_mutation_signature()
            prior_count = seen_counts[sig]
            novel_in_lineage = prior_count == 0
            if novel_in_lineage:
                novel_steps += 1
            seen_counts[sig] += 1
            steps.append(
                {
                    "trial_id": node.trial_id,
                    "depth": depth_idx,
                    "mutation_signature": sig,
                    "novel_in_lineage": novel_in_lineage,
                    "prior_occurrences_in_lineage": prior_count,
                    "consecutively_repeated": prev_sig == sig,
                    "keep_revert_decision": node.keep_revert_decision,
                }
            )
            prev_sig = sig
        total = len(steps)
        return {
            "trial_id": trial_id,
            "total_steps": total,
            "novel_steps": novel_steps,
            "unique_mutations_in_chain": len(seen_counts),
            "novelty_ratio": _round6(novel_steps / total) if total > 0 else 0.0,
            "steps": steps,
        }

    def novel_mutation_trials(self, *, scope: str = "lineage") -> list[TrialNode]:
        """Return trials introducing a novel mutation under ``scope`` ('lineage' or 'archive')."""
        if scope not in ("lineage", "archive"):
            raise ValueError(f"scope must be 'lineage' or 'archive', got {scope!r}")
        if scope == "lineage":
            return [n for n in self.nodes() if self.is_novel_mutation_in_lineage(n.trial_id)]
        seen: set[str] = set()
        out: list[TrialNode] = []
        for node in self.nodes():
            sig = node.effective_mutation_signature()
            if sig not in seen:
                seen.add(sig)
                out.append(node)
        return out

    def diversity_metrics(self) -> dict[str, Any]:
        """Compute deterministic genealogy, clade-balance, and mutation-novelty metrics."""
        ordered = self.nodes()
        total = len(ordered)
        if total == 0:
            return {
                "schema_version": SCHEMA_VERSION,
                "total_nodes": 0,
                "valid_nodes": 0,
                "kept_nodes": 0,
                "root_count": 0,
                "leaf_count": 0,
                "max_depth": 0,
                "mean_depth": 0.0,
                "branching_factor_mean": 0.0,
                "root_clade_sizes": {},
                "root_clade_shannon_entropy": 0.0,
                "root_clade_normalized_entropy": 0.0,
                "effective_clades_simpson": 0.0,
                "species_counts": {},
                "species_shannon_entropy": 0.0,
                "unique_mutation_signatures": 0,
                "archive_unique_mutation_ratio": 0.0,
                "lineage_novel_mutation_count": 0,
                "lineage_novel_mutation_rate": 0.0,
                "archive_digest": self.archive_digest(),
            }

        depths = [self.depth(n.trial_id) for n in ordered]
        non_leaf_outdegrees = [
            len(self._children.get(n.trial_id, []))
            for n in ordered
            if self._children.get(n.trial_id)
        ]

        roots = self.roots()
        root_clade_sizes = {
            str(r.trial_id): 1 + self.descendant_count(r.trial_id, valid_only=False)
            for r in roots
        }
        clade_counts = list(root_clade_sizes.values())
        clade_ent = _shannon_entropy(clade_counts)
        clade_norm_ent = (
            _round6(clade_ent / math.log(len(roots))) if len(roots) > 1 else 0.0
        )
        sum_p2 = sum((c / total) ** 2 for c in clade_counts)
        eff_simpson = _round6(1.0 / sum_p2) if sum_p2 > 0 else 0.0

        species_counter = Counter(n.species or "(unspecified)" for n in ordered)
        species_counts = {k: species_counter[k] for k in sorted(species_counter)}
        species_ent = _shannon_entropy(list(species_counts.values()))

        mut_sigs = {n.effective_mutation_signature() for n in ordered}
        lineage_novel_count = sum(
            1 for n in ordered if self.is_novel_mutation_in_lineage(n.trial_id)
        )

        return {
            "schema_version": SCHEMA_VERSION,
            "total_nodes": total,
            "valid_nodes": sum(1 for n in ordered if n.is_valid_child),
            "kept_nodes": sum(1 for n in ordered if n.is_kept),
            "root_count": len(roots),
            "leaf_count": len(self.leaves()),
            "max_depth": max(depths),
            "mean_depth": _round6(sum(depths) / total),
            "branching_factor_mean": (
                _round6(sum(non_leaf_outdegrees) / len(non_leaf_outdegrees))
                if non_leaf_outdegrees
                else 0.0
            ),
            "root_clade_sizes": root_clade_sizes,
            "root_clade_shannon_entropy": clade_ent,
            "root_clade_normalized_entropy": clade_norm_ent,
            "effective_clades_simpson": eff_simpson,
            "species_counts": species_counts,
            "species_shannon_entropy": species_ent,
            "unique_mutation_signatures": len(mut_sigs),
            "archive_unique_mutation_ratio": _round6(len(mut_sigs) / total),
            "lineage_novel_mutation_count": lineage_novel_count,
            "lineage_novel_mutation_rate": _round6(lineage_novel_count / total),
            "archive_digest": self.archive_digest(),
        }

    def to_jsonl_lines(self) -> list[str]:
        """Serialize nodes to deterministic canonical JSONL lines (parents before children)."""
        return [
            _canonical_json_bytes(node.to_dict()).decode("utf-8")
            for node in self.nodes()
        ]

    def archive_digest(self) -> str:
        """Compute deterministic SHA-256 digest over canonical JSONL representation."""
        lines = self.to_jsonl_lines()
        payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        return _sha256_hex(payload)

    def save_jsonl(self, path: Path | str) -> str:
        """Persist archive atomically as deterministic JSONL; return SHA-256 digest."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = self.to_jsonl_lines()
        payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        digest = _sha256_hex(payload)
        tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}"
        try:
            tmp_path.write_bytes(payload)
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return digest

    @classmethod
    def load_jsonl(cls, path: Path | str) -> LineageArchive:
        """Load and strictly validate a JSONL provenance archive (fail-closed)."""
        src = Path(path)
        if not src.is_file():
            raise CorruptProvenanceError(f"Provenance JSONL file not found: {src}")
        nodes: list[TrialNode] = []
        with src.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise CorruptProvenanceError(
                        f"Malformed JSON on line {line_no} of {src.name}: {exc}"
                    ) from exc
                if not isinstance(obj, dict):
                    raise CorruptProvenanceError(
                        f"Expected JSON object on line {line_no} of {src.name}, got {type(obj).__name__}"
                    )
                nodes.append(TrialNode.from_dict(obj))
        return cls.from_nodes(nodes)


def discover_journal_paths(path_or_dir: Path | str) -> list[Path]:
    """Resolve AutoPilot journal shards read-only in numeric batch order."""
    target = Path(path_or_dir)
    if target.is_dir():
        return journal_shards(target)
    if target.is_file():
        return resolve_journal_paths(target)
    return []


def _is_ledger_event(row: dict[str, Any]) -> bool:
    rtype = row.get("type")
    if isinstance(rtype, str) and (rtype in _LEDGER_EVENT_TYPES or "trial_id" not in row):
        return True
    return False


def audit_journal_paths(paths: Sequence[Path | str]) -> dict[str, Any]:
    """Read-only provenance audit over one or more AutoPilot JSONL journal shards.

    Reports strict DAG validation outcome alongside exact provenance counts,
    parent-source breakdown, AP-DGM-PROV capture readiness, and a quarantined
    clean-subgraph diversity summary when legacy anomalies exist.
    """
    resolved = [Path(p) for p in paths]
    existing = [p for p in resolved if p.is_file()]
    missing = [p.name for p in resolved if not p.is_file()]

    ledger_events: Counter[str] = Counter()
    corrupt_lines: list[dict[str, Any]] = []
    trial_rows: list[tuple[str, int, dict[str, Any]]] = []
    shard_digests: list[dict[str, Any]] = []

    for shard in existing:
        raw_bytes = shard.read_bytes()
        shard_digests.append(
            {
                "file": shard.name,
                "bytes": len(raw_bytes),
                "sha256": _sha256_hex(raw_bytes),
            }
        )
        for line_no, line in enumerate(raw_bytes.decode("utf-8", errors="replace").splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                corrupt_lines.append(
                    {"file": shard.name, "line": line_no, "error": f"JSONDecodeError: {exc.msg}"}
                )
                continue
            if not isinstance(obj, dict):
                corrupt_lines.append(
                    {
                        "file": shard.name,
                        "line": line_no,
                        "error": f"Expected dict, got {type(obj).__name__}",
                    }
                )
                continue
            if _is_ledger_event(obj):
                ledger_events[str(obj.get("type") or "unknown")] += 1
                continue
            trial_rows.append((shard.name, line_no, obj))

    parsed_nodes: list[TrialNode] = []
    parse_errors: list[dict[str, Any]] = []
    parent_source_counts: Counter[str] = Counter()
    explicit_lineage_count = 0
    selection_menu_captured = 0
    planner_proposal_menu_captured = 0
    decoding_declared_count = 0
    holdout_declared_count = 0

    for fname, line_no, row in trial_rows:
        try:
            node = TrialNode.from_journal_row(row)
        except ProvenanceError as exc:
            parse_errors.append({"file": fname, "line": line_no, "error": str(exc)})
            continue
        parsed_nodes.append(node)
        parent_source_counts[node.parent_source] += 1
        lineage = row.get("lineage")
        if isinstance(lineage, dict) and lineage:
            explicit_lineage_count += 1
            if "selection_menu" in lineage:
                selection_menu_captured += 1
            if "planner_proposal_menu" in lineage:
                planner_proposal_menu_captured += 1
        if node.decoding_id is not None:
            decoding_declared_count += 1
        if node.holdout_id is not None:
            holdout_declared_count += 1

    # Detect duplicate, orphan, self-loop, forward-parent, and cycle anomalies
    seen_ids: dict[int | str, TrialNode] = {}
    duplicate_ids: list[int | str] = []
    for node in parsed_nodes:
        if node.trial_id in seen_ids:
            duplicate_ids.append(node.trial_id)
        else:
            seen_ids[node.trial_id] = node

    orphan_edges: list[dict[str, Any]] = []
    forward_parent_edges: list[dict[str, Any]] = []
    for tid, node in seen_ids.items():
        if node.parent_id is not None:
            if node.parent_id not in seen_ids:
                orphan_edges.append(
                    {
                        "trial_id": tid,
                        "parent_id": node.parent_id,
                        "parent_source": node.parent_source,
                    }
                )
            elif (
                isinstance(tid, int)
                and isinstance(node.parent_id, int)
                and node.parent_id > tid
            ):
                forward_parent_edges.append(
                    {"trial_id": tid, "parent_id": node.parent_id}
                )

    cycle_witness = _find_cycle_witness(seen_ids)

    strict_dag_valid = False
    strict_dag_error: str | None = None
    if corrupt_lines or parse_errors:
        strict_dag_error = (
            f"corrupt_lines={len(corrupt_lines)}, parse_errors={len(parse_errors)}"
        )
    else:
        try:
            strict_archive = LineageArchive.from_nodes(parsed_nodes)
            strict_dag_valid = True
            clean_archive = strict_archive
        except ProvenanceError as exc:
            strict_dag_error = f"{type(exc).__name__}: {exc}"

    if not strict_dag_valid:
        # Build quarantined read-only view (detach orphan/cycle-forming parent pointers)
        quarantined_nodes: dict[int | str, TrialNode] = {}
        orphan_ids = {e["trial_id"] for e in orphan_edges}
        for tid, node in seen_ids.items():
            if tid in orphan_ids:
                quarantined_nodes[tid] = TrialNode(
                    **{
                        **{
                            f: getattr(node, f)
                            for f in TrialNode.__dataclass_fields__
                        },
                        "parent_id": None,
                        "parent_source": "quarantined_orphan",
                    }
                )
            else:
                quarantined_nodes[tid] = node
        # Break any remaining cycle deterministically for metrics only
        while True:
            cw = _find_cycle_witness(quarantined_nodes)
            if cw is None:
                break
            break_id = cw[0]
            bnode = quarantined_nodes[break_id]
            quarantined_nodes[break_id] = TrialNode(
                **{
                    **{f: getattr(bnode, f) for f in TrialNode.__dataclass_fields__},
                    "parent_id": None,
                    "parent_source": "quarantined_cycle",
                }
            )
        clean_archive = LineageArchive.from_nodes(quarantined_nodes.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "audit_journal",
        "read_only": True,
        "shards": shard_digests,
        "missing_shards": missing,
        "ledger_event_counts": {k: ledger_events[k] for k in sorted(ledger_events)},
        "total_trial_rows": len(trial_rows),
        "parsed_trial_nodes": len(parsed_nodes),
        "corrupt_line_count": len(corrupt_lines),
        "parse_error_count": len(parse_errors),
        "strict_dag_valid": strict_dag_valid,
        "strict_dag_error": strict_dag_error,
        "anomalies": {
            "duplicate_trial_ids": duplicate_ids,
            "orphan_parent_count": len(orphan_edges),
            "orphan_parent_edges": orphan_edges[:20],
            "forward_parent_count": len(forward_parent_edges),
            "forward_parent_edges": forward_parent_edges[:20],
            "cycle_detected": cycle_witness is not None,
            "cycle_witness": cycle_witness,
        },
        "provenance_capture_readiness": {
            "parent_source_counts": {
                k: parent_source_counts[k] for k in sorted(parent_source_counts)
            },
            "explicit_lineage_rows": explicit_lineage_count,
            "selection_menu_captured_rows": selection_menu_captured,
            "planner_proposal_menu_captured_rows": planner_proposal_menu_captured,
            "decoding_declared_rows": decoding_declared_count,
            "holdout_declared_rows": holdout_declared_count,
        },
        "clean_subgraph_metrics": clean_archive.diversity_metrics(),
    }


def run_self_test() -> dict[str, Any]:
    """Run deterministic in-memory self-tests of DAG provenance & fail-closed checks."""
    sample_nodes = [
        TrialNode(
            trial_id=0,
            parent_id=None,
            species="seeder",
            action_type="seed_batch",
            mutation_signature="root_seed",
            quality=1.0,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=1,
            parent_id=0,
            species="seeder",
            action_type="prompt_edit",
            mutation_signature="mut_alpha",
            quality=1.15,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=2,
            parent_id=1,
            species="seeder",
            action_type="prompt_edit",
            mutation_signature="mut_alpha",
            quality=1.12,
            keep_revert_decision="revert",
        ),
        TrialNode(
            trial_id=3,
            parent_id=1,
            species="numeric_swarm",
            action_type="numeric_trial",
            mutation_signature="mut_beta",
            quality=1.28,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=4,
            parent_id=None,
            species="gepa_optimizer",
            action_type="gepa_step",
            mutation_signature="root_gepa",
            quality=1.05,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=5,
            parent_id=3,
            species="numeric_swarm",
            action_type="numeric_trial",
            mutation_signature="mut_gamma",
            quality=1.35,
            keep_revert_decision="keep",
            outcome_status="invalid",
        ),
    ]

    # Build out-of-order to verify topological ordering and determinism
    archive_fwd = LineageArchive.from_nodes(sample_nodes)
    archive_rev = LineageArchive.from_nodes(reversed(sample_nodes))
    assert archive_fwd.archive_digest() == archive_rev.archive_digest()

    # In-memory JSONL round-trip
    jsonl_lines = archive_fwd.to_jsonl_lines()
    reloaded = LineageArchive.from_nodes(
        TrialNode.from_dict(json.loads(ln)) for ln in jsonl_lines
    )
    assert reloaded.archive_digest() == archive_fwd.archive_digest()

    # Ancestor / descendant / novelty checks
    anc_ids = archive_fwd.ancestor_ids(5)
    assert anc_ids == [0, 1, 3, 5]
    assert archive_fwd.descendant_count(1, valid_only=False) == 3
    assert archive_fwd.descendant_count(1, valid_only=True) == 2
    assert archive_fwd.is_novel_mutation_in_lineage(2) is False
    assert archive_fwd.is_novel_mutation_in_lineage(3) is True

    # Fail-closed checks
    rejected: dict[str, bool] = {
        "duplicate_id": False,
        "orphan_parent": False,
        "self_loop": False,
        "two_node_cycle": False,
        "non_finite_metric": False,
    }
    try:
        archive_fwd.add(TrialNode(trial_id=1, parent_id=0))
    except DuplicateTrialError:
        rejected["duplicate_id"] = True

    try:
        archive_fwd.add(TrialNode(trial_id=99, parent_id=888))
    except OrphanParentError:
        rejected["orphan_parent"] = True

    try:
        TrialNode(trial_id=10, parent_id=10)
    except LineageCycleError:
        rejected["self_loop"] = True

    try:
        LineageArchive.from_nodes(
            [TrialNode(trial_id="a", parent_id="b"), TrialNode(trial_id="b", parent_id="a")]
        )
    except LineageCycleError:
        rejected["two_node_cycle"] = True

    try:
        TrialNode(trial_id=11, parent_id=None, quality=float("nan"))
    except CorruptProvenanceError:
        rejected["non_finite_metric"] = True

    assert all(rejected.values()), f"Self-test fail-closed check failed: {rejected}"

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "self_test",
        "passed": True,
        "order_invariant_digest": True,
        "jsonl_roundtrip_digest_match": True,
        "ancestor_chain_trial_5": anc_ids,
        "fail_closed_rejections": rejected,
        "diversity_metrics": archive_fwd.diversity_metrics(),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp.write_text(raw, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AP-DGM-PROV deterministic trial-lineage provenance archive CLI"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic in-memory self-tests and emit hygiene-clean JSON.",
    )
    parser.add_argument(
        "--audit-journal",
        nargs="?",
        const=str(DEFAULT_JOURNAL_PATH),
        default=None,
        help="Read-only provenance audit of AutoPilot JSONL journal shards.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to atomically write JSON result.",
    )
    args = parser.parse_args(argv)

    if not args.self_test and args.audit_journal is None:
        parser.error("Specify --self-test and/or --audit-journal")

    result: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
    if args.self_test and args.audit_journal is not None:
        shards = discover_journal_paths(args.audit_journal)
        result["self_test"] = run_self_test()
        result["audit_journal"] = audit_journal_paths(shards)
    elif args.self_test:
        result = run_self_test()
    else:
        shards = discover_journal_paths(args.audit_journal)
        if not shards:
            print(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "mode": "audit_journal",
                        "error": f"No journal files found at {args.audit_journal}",
                    }
                )
            )
            return 2
        result = audit_journal_paths(shards)

    if args.out is not None:
        _atomic_write_json(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
