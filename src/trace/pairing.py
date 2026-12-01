"""UTM-P1a.3 — Corpus/live pairing key bridge and normalization helpers.

Bridges live orchestrator TaskIR rows (which carry request/UUID ``task_id``s)
with offline replay corpus rows (which carry pinned ``rr50-NNN`` IDs) via:

1. Explicit ``corpus_item_id`` pass-through when present on a TaskIR, sanitized
   CandidatePackage view, or trace event ``detail_json``.
2. Deterministic normalized prompt/objective digest (``task_fingerprint``),
   computed over whitespace-normalized, case-folded objective text (bounded to
   ``TASK_IR_OBJECTIVE_LEN``).

Exact ``Event.task_key`` matching remains primary and invariant; bridging is
additive and opt-in at query time (``paired_runs(..., bridge=True)``).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.constants import TASK_IR_OBJECTIVE_LEN

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_PATH = _REPO_ROOT / "data" / "trace" / "review_replay_50.json"

_FINGERPRINT_PREFIX = "fp:"
_CORPUS_ID_KEYS = ("corpus_item_id", "corpus_id")


def normalize_task_text(text: Any | None, *, max_len: int = TASK_IR_OBJECTIVE_LEN) -> str:
    """Normalize task objective/prompt text for deterministic fingerprinting."""
    if text is None:
        return ""
    collapsed = re.sub(r"\s+", " ", str(text)).strip()
    if max_len > 0:
        collapsed = collapsed[:max_len].strip()
    return collapsed.lower()


def task_fingerprint(
    objective: Any | None,
    *,
    max_len: int = TASK_IR_OBJECTIVE_LEN,
) -> str | None:
    """Return a deterministic ``fp:<sha256[:16]>`` digest of normalized text."""
    norm = normalize_task_text(objective, max_len=max_len)
    if not norm:
        return None
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"{_FINGERPRINT_PREFIX}{digest}"


def extract_corpus_item_id(mapping: Mapping[str, Any] | None) -> str | None:
    """Extract an explicit canonical corpus item id (e.g. ``rr50-001``) if present."""
    if not isinstance(mapping, Mapping):
        return None
    for key in _CORPUS_ID_KEYS:
        val = mapping.get(key)
        if val is None:
            continue
        cleaned = str(val).strip()
        if cleaned:
            return cleaned
    return None


@dataclass(frozen=True)
class CorpusBridge:
    """Bidirectional mapping between pinned corpus item IDs and task fingerprints."""

    by_item_id: dict[str, str]
    by_fingerprint: dict[str, tuple[str, ...]]
    known_item_ids: frozenset[str]

    @classmethod
    def empty(cls) -> "CorpusBridge":
        return cls(by_item_id={}, by_fingerprint={}, known_item_ids=frozenset())

    @classmethod
    def from_questions(cls, questions: Iterable[Mapping[str, Any]]) -> "CorpusBridge":
        by_item_id: dict[str, str] = {}
        fp_to_ids: dict[str, list[str]] = {}
        known: set[str] = set()
        for q in questions:
            if not isinstance(q, Mapping):
                continue
            item_id = extract_corpus_item_id(q) or str(q.get("task_id") or "").strip() or None
            if not item_id:
                continue
            known.add(item_id)
            fp = task_fingerprint(q.get("objective") or q.get("prompt"))
            if fp:
                by_item_id[item_id] = fp
                ids = fp_to_ids.setdefault(fp, [])
                if item_id not in ids:
                    ids.append(item_id)
        by_fp = {fp: tuple(ids) for fp, ids in fp_to_ids.items()}
        return cls(
            by_item_id=by_item_id,
            by_fingerprint=by_fp,
            known_item_ids=frozenset(known),
        )

    def fingerprint_for_item(self, item_id: str | None) -> str | None:
        if not item_id:
            return None
        return self.by_item_id.get(item_id)

    def item_ids_for_fingerprint(self, fp: str | None) -> tuple[str, ...]:
        if not fp:
            return ()
        return self.by_fingerprint.get(fp, ())

    def resolve_item_id(self, objective: Any | None) -> str | None:
        """Resolve an objective string to a unique corpus item id, if any."""
        fp = task_fingerprint(objective)
        if not fp:
            return None
        matches = self.item_ids_for_fingerprint(fp)
        return matches[0] if len(matches) == 1 else None


def load_corpus_bridge(corpus_path: Path | str | None = None) -> CorpusBridge:
    """Load a ``CorpusBridge`` from a replay question-set JSON file."""
    path = Path(corpus_path) if corpus_path is not None else DEFAULT_CORPUS_PATH
    if not path.exists():
        return CorpusBridge.empty()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return CorpusBridge.empty()
    tasks = data.get("tasks") if isinstance(data, Mapping) else None
    if not isinstance(tasks, list):
        return CorpusBridge.empty()
    return CorpusBridge.from_questions(tasks)


def row_detail_dict(row: Mapping[str, Any]) -> dict[str, Any]:
    """Safely parse ``row['detail_json']`` as a dict."""
    raw = row.get("detail_json")
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def row_matches_bridge(
    row: Mapping[str, Any],
    *,
    target_key: str,
    target_corpus_ids: set[str],
    target_fingerprints: set[str],
    known_corpus_ids: frozenset[str],
) -> bool:
    """Return True if ``row`` belongs to the bridged equivalence class for ``target_key``.

    Never collapses two distinct corpus item IDs onto each other even if they
    happen to share text.
    """
    row_task_key = row.get("task_key")
    if row_task_key == target_key:
        return True

    detail = row_detail_dict(row)
    row_corpus_id = extract_corpus_item_id(detail)

    conflicting_corpus_ids = known_corpus_ids - target_corpus_ids
    if row_task_key and row_task_key in conflicting_corpus_ids:
        return False
    if row_corpus_id and row_corpus_id in conflicting_corpus_ids:
        return False

    if row_corpus_id and row_corpus_id in target_corpus_ids:
        return True

    row_fp = detail.get("task_fingerprint")
    if isinstance(row_fp, str) and row_fp in target_fingerprints:
        return True

    return False
