"""EPD-3: one canonical embedding-text convention so the vector cannot leak the writer path.

The episodic embedding index mixes (at least) three writer conventions
(``handoffs/active/routing-program.md`` EPD-3):

* task writer:  ``type:{t} | objective:{o[:200]} | priority:{p}``
* chat writer:  ``type:chat | objective:{p[:200]}``
* FAISS repair: raw <=450-char text with no prefix at all

A probe reads the writer path straight off those vectors (ROW-AUC 0.906/0.940).
This module is pure (no I/O, no inference, no flag reads): it parses any of
those conventions, strips writer-path prefixes/markers and drifted segments,
and re-emits the single canonical form used by
``orchestration.repl_memory.memory_record.canonical_embedding_text``::

    type:{task_type} | objective:{objective}      (or ``objective:{objective}``)

It also ships a zero-inference leakage detector: given ``(text, writer_path)``
rows it measures how well the *structural signature* of the text (segment
keys, leftover markers, legacy truncation) predicts the writer path, as a
one-vs-rest Mann-Whitney AUC. After normalization that AUC must be ~0.5.

Deployment constraint (EPD-3-R1): wiring this into live writers changes the
embedding recipe, so it lands only with the EG2 re-embed run, never earlier.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping

EMBED_TEXT_MAX_CHARS = 2000
EMBED_SEGMENT_SEPARATOR = " | "
LEGACY_OBJECTIVE_TRUNCATION = 200
RAW_REPAIR_MAX_CHARS = 450
DEFAULT_LEAK_AUC_THRESHOLD = 0.6

#: Segment keys that are writer-path metadata, never task content.
DROPPED_SEGMENT_KEYS: frozenset[str] = frozenset(
    {"priority", "constraints", "input_types", "source", "writer", "path", "role"}
)
#: Segment keys understood by the parser (canonical + droppable).
KNOWN_SEGMENT_KEYS: frozenset[str] = frozenset({"type", "objective"}) | DROPPED_SEGMENT_KEYS

#: Leading bracketed writer markers, e.g. ``[repair] ``, ``[seed]``, ``[autopilot] ``.
WRITER_MARKERS: frozenset[str] = frozenset(
    {
        "repair",
        "rebuild",
        "faiss",
        "faiss_rebuild",
        "seed",
        "chat",
        "task",
        "autopilot",
        "distill",
        "distillation",
        "frontdoor",
        "worker",
        "reembed",
        "backfill",
        "legacy",
    }
)
_MARKER_RE = re.compile(r"^\s*\[([A-Za-z0-9_\-:]+)\]\s*")
_SEGMENT_SPLIT_RE = re.compile(r"\s\|\s")
_SEGMENT_KEY_RE = re.compile(r"^([a-z_]+):(.*)$", re.DOTALL)
_CANONICAL_RE = re.compile(r"^(?:type:[^|\n]+ \| )?objective:")
_DROPPED_SEGMENT_RE = re.compile(
    r"(?:^|\s\|\s)(?:" + "|".join(sorted(DROPPED_SEGMENT_KEYS)) + r"):"
)


class WriterConvention(str, Enum):
    """Which writer convention a stored embedding text follows."""

    CANONICAL = "canonical"  # [type:t | ]objective:o, nothing else
    TASK_WITH_PRIORITY = "task_with_priority"  # type | objective | priority
    DRIFTED_SEGMENTS = "drifted_segments"  # constraints:/input_types:/other metadata
    RAW_TEXT = "raw_text"  # no key:value prefix (FAISS repair rebuild)
    MARKED = "marked"  # leading [writer] marker
    EMPTY = "empty"


@dataclass(frozen=True)
class ParsedEmbeddingText:
    task_type: str | None
    objective: str
    convention: WriterConvention
    dropped_segments: tuple[str, ...] = ()
    stripped_markers: tuple[str, ...] = ()


def _strip_markers(text: str) -> tuple[str, tuple[str, ...]]:
    stripped: list[str] = []
    while True:
        m = _MARKER_RE.match(text)
        if not m or m.group(1).lower() not in WRITER_MARKERS:
            return text, tuple(stripped)
        stripped.append(m.group(1).lower())
        text = text[m.end():]


def _split_segments(text: str) -> list[tuple[str, str]] | None:
    """Split ``key:value | key:value``; None if the text is not key:value shaped.

    ``objective`` swallows everything up to the next *known* key so a literal
    `` | `` inside the objective does not break the parse.
    """
    first = _SEGMENT_KEY_RE.match(text)
    if not first or first.group(1) not in KNOWN_SEGMENT_KEYS:
        return None
    segments: list[tuple[str, str]] = []
    for piece in _SEGMENT_SPLIT_RE.split(text):
        m = _SEGMENT_KEY_RE.match(piece)
        if m and m.group(1) in KNOWN_SEGMENT_KEYS:
            segments.append((m.group(1), m.group(2)))
        elif segments:
            key, value = segments[-1]
            segments[-1] = (key, value + EMBED_SEGMENT_SEPARATOR + piece)
        else:  # pragma: no cover - first piece already validated above
            return None
    return segments


def parse_embedding_text(text: str | None) -> ParsedEmbeddingText:
    """Parse any known writer convention into (task_type, objective)."""
    raw = "" if text is None else str(text)
    body, markers = _strip_markers(raw)
    body = body.strip()
    if not body:
        return ParsedEmbeddingText(None, "", WriterConvention.EMPTY, (), markers)

    segments = _split_segments(body)
    if segments is None:
        conv = WriterConvention.MARKED if markers else WriterConvention.RAW_TEXT
        return ParsedEmbeddingText(None, body, conv, (), markers)

    task_type: str | None = None
    objective_parts: list[str] = []
    dropped: list[str] = []
    for key, value in segments:
        if key == "type":
            task_type = value.strip() or task_type
        elif key == "objective":
            objective_parts.append(value)
        else:
            dropped.append(key)
    objective = EMBED_SEGMENT_SEPARATOR.join(objective_parts).strip()

    if markers:
        conv = WriterConvention.MARKED
    elif dropped == ["priority"]:
        conv = WriterConvention.TASK_WITH_PRIORITY
    elif dropped:
        conv = WriterConvention.DRIFTED_SEGMENTS
    else:
        conv = WriterConvention.CANONICAL
    return ParsedEmbeddingText(task_type, objective, conv, tuple(dropped), markers)


def detect_convention(text: str | None) -> WriterConvention:
    return parse_embedding_text(text).convention


def canonical_text(
    objective: str | None,
    task_type: str | None = None,
    *,
    max_chars: int = EMBED_TEXT_MAX_CHARS,
) -> str:
    """Byte-identical to ``memory_record.canonical_embedding_text(objective, task_type)``."""
    clean_type = (str(task_type).strip() if task_type is not None else "") or None
    clean_obj = (str(objective) if objective is not None else "").strip()
    parts = [f"{k}:{v}" for k, v in (("type", clean_type), ("objective", clean_obj)) if v is not None]
    return EMBED_SEGMENT_SEPARATOR.join(parts)[:max_chars]


def normalize_embedding_text(
    text: str | None,
    *,
    default_task_type: str | None = None,
    override_task_type: str | None = None,
    writer_marker_types: Iterable[str] = (),
    objective_max_chars: int | None = None,
    max_chars: int = EMBED_TEXT_MAX_CHARS,
) -> str:
    """Re-emit any stored embedding text in the single canonical convention.

    * strips leading ``[writer]`` markers and ``priority:``/drifted segments;
    * ``override_task_type`` replaces any parsed type; ``default_task_type``
      fills it only when the text has none (raw repair rows);
    * ``writer_marker_types`` (e.g. ``{"chat"}``) are task types that only
      identify a writer path; they are treated as absent before defaulting;
    * ``objective_max_chars`` applies one shared objective cap to every writer
      (e.g. 200 to equalize legacy ``o[:200]`` truncation with raw <=450 rows).
    """
    parsed = parse_embedding_text(text)
    task_type = parsed.task_type
    marker_types = {t.strip().lower() for t in writer_marker_types}
    if task_type is not None and task_type.lower() in marker_types:
        task_type = None
    if override_task_type is not None:
        task_type = override_task_type
    elif task_type is None:
        task_type = default_task_type
    objective = parsed.objective
    if objective_max_chars is not None:
        objective = objective[:objective_max_chars].rstrip()
    return canonical_text(objective, task_type, max_chars=max_chars)


def is_canonical(text: str | None) -> bool:
    """True iff ``text`` is already canonical and contains no writer marker/segment."""
    if not isinstance(text, str) or not text:
        return False
    if not _CANONICAL_RE.match(text) or _DROPPED_SEGMENT_RE.search(text):
        return False
    return parse_embedding_text(text).convention is WriterConvention.CANONICAL


def is_idempotent(text: str | None, **kwargs: Any) -> bool:
    once = normalize_embedding_text(text, **kwargs)
    return normalize_embedding_text(once, **kwargs) == once


# ---------------------------------------------------------------------------
# Leakage detector
# ---------------------------------------------------------------------------


def structural_signature(text: str | None) -> tuple[Any, ...]:
    """Content-free surface features that could reveal the writer path."""
    parsed = parse_embedding_text(text)
    obj_len = len(parsed.objective)
    return (
        parsed.convention.value,
        parsed.task_type is not None,
        (parsed.task_type or "").strip().lower() == "chat",
        parsed.dropped_segments,
        parsed.stripped_markers,
        obj_len == LEGACY_OBJECTIVE_TRUNCATION,
        obj_len == RAW_REPAIR_MAX_CHARS,
    )


def _mann_whitney_auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.5
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum = 0.0
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if ranked[k][1] == 1)
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


@dataclass(frozen=True)
class LeakageReport:
    n_rows: int
    writer_paths: tuple[str, ...]
    per_path_auc: Mapping[str, float]
    max_auc: float
    threshold: float
    convention_counts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    @property
    def leaks(self) -> bool:
        return self.max_auc >= self.threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "writer_paths": list(self.writer_paths),
            "per_path_auc": dict(self.per_path_auc),
            "max_auc": self.max_auc,
            "threshold": self.threshold,
            "leaks": self.leaks,
            "convention_counts": {k: dict(v) for k, v in self.convention_counts.items()},
        }


class WriterPathLeakageError(ValueError):
    pass


def detect_writer_path_leakage(
    rows: Iterable[tuple[str, str]],
    *,
    threshold: float = DEFAULT_LEAK_AUC_THRESHOLD,
) -> LeakageReport:
    """One-vs-rest AUC of predicting ``writer_path`` from the text's structural signature.

    Score per row = P(path | signature) estimated from the rows themselves
    (an in-sample upper bound, which is what a fail-closed gate wants).
    The AUC is symmetrised (``max(auc, 1-auc)``) so an inverted predictor counts.
    """
    if not 0.5 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0.5, 1.0], got {threshold}")
    data = [(structural_signature(t), str(p)) for t, p in rows]
    paths = tuple(sorted({p for _, p in data}))
    sig_counts: Counter[tuple[Any, ...]] = Counter(s for s, _ in data)
    sig_path_counts: Counter[tuple[tuple[Any, ...], str]] = Counter(data)
    conv_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for sig, path in data:
        conv_counts[path][sig[0]] += 1

    per_path: dict[str, float] = {}
    if len(paths) >= 2:
        for path in paths:
            pos: list[float] = []
            neg: list[float] = []
            for sig, p in data:
                score = sig_path_counts[(sig, path)] / sig_counts[sig]
                (pos if p == path else neg).append(score)
            auc = _mann_whitney_auc(pos, neg)
            per_path[path] = round(max(auc, 1.0 - auc), 6)
    max_auc = max(per_path.values(), default=0.5)
    return LeakageReport(
        n_rows=len(data),
        writer_paths=paths,
        per_path_auc=per_path,
        max_auc=max_auc,
        threshold=threshold,
        convention_counts={k: dict(v) for k, v in conv_counts.items()},
    )


def assert_no_writer_path_leakage(
    rows: Iterable[tuple[str, str]],
    *,
    threshold: float = DEFAULT_LEAK_AUC_THRESHOLD,
) -> LeakageReport:
    """Fail closed if the writer path is readable off the text structure."""
    report = detect_writer_path_leakage(rows, threshold=threshold)
    if report.leaks:
        raise WriterPathLeakageError(
            f"writer path leaks through embedding text structure: max AUC "
            f"{report.max_auc:.3f} >= {threshold:.3f} ({dict(report.per_path_auc)})"
        )
    return report


def normalize_rows(
    rows: Iterable[tuple[str, str]],
    **kwargs: Any,
) -> list[tuple[str, str]]:
    """Normalize ``(text, writer_path)`` rows, keeping the label for leak checks."""
    return [(normalize_embedding_text(t, **kwargs), p) for t, p in rows]


__all__ = [
    "DEFAULT_LEAK_AUC_THRESHOLD",
    "DROPPED_SEGMENT_KEYS",
    "EMBED_TEXT_MAX_CHARS",
    "LeakageReport",
    "ParsedEmbeddingText",
    "WRITER_MARKERS",
    "WriterConvention",
    "WriterPathLeakageError",
    "assert_no_writer_path_leakage",
    "canonical_text",
    "detect_convention",
    "detect_writer_path_leakage",
    "is_canonical",
    "is_idempotent",
    "normalize_embedding_text",
    "normalize_rows",
    "parse_embedding_text",
    "structural_signature",
]
