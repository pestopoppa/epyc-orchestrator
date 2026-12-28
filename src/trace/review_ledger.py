"""Reviewer FA/FR calibration ledger — append-only writer + sequential monitor (H4).

This module is the write/read/monitor surface over the ``review_ledger`` table
whose DDL lives in :mod:`src.trace.store` (additive, idempotent). It implements:

  * **RC-1** — an append-only writer (``insert_review_ledger_row``) keyed on
    ``decision_id`` (``INSERT OR IGNORE`` — re-emitting the same decision is a
    no-op, matching the store's append-only event semantics) with provenance
    links back to the trace ``event`` rows.
  * **RA-10** — every ledger row carries a ``schema_version`` stamp threaded
    through from the review-artifact schema (``review_decision.schema.json``,
    whose ``schema_version`` is optional-on-emission and stamped by *this*
    emission layer). The default stamp is ``REVIEW_DECISION_SCHEMA_VERSION``.
  * **RC-5** — a symmetric FA-tolerance AND FR-tolerance sequential monitor
    (:class:`ReviewerDemotionMonitor`) built on the pure e-process primitives in
    :mod:`src.autopilot_core.sequential_verdict`. It consumes ledger rows in
    order and yields demote-to-shadow verdicts on *either*-side breach. Library
    only — NOT wired to any live control plane (the shadow plane is not live).
  * **RC-9** — ``review_ledger.v2`` rubric persistence: nullable canonical-JSON
    ``rubric_json`` (the full rubric applied) and ``per_item_grades_json`` (the
    per-item grades behind the decision). Writers pass Python objects on
    :class:`ReviewLedgerRow` (``rubric`` / ``per_item_grades``); readers keep the
    raw forensic columns and add decoded ``rubric`` / ``per_item_grades``
    aliases. v1 rows read back with both NULL (no back-fill).
  * **RC-7** — evidence-plane alignment. A review **decision ≈ a per-question
    ledger row** (``evidence-plane-ledger-and-sequential-verdicts.md`` W1: a
    compact ``question_results`` row keyed by ``qid`` with ``correct`` +
    latency/token columns). ``to_question_ledger_row`` adapts a review-ledger
    row into that shape. The e-process is updated per DECISION here (each review
    decision is an independent draw), the analogue of the evidence plane's
    "update per trial, never per within-trial question" rule.

FA/FR polarity (the load-bearing convention — intake-836):
  * A **false-accept (FA)** is an accept-like verdict on an actually-BAD
    candidate — *lower is better*.
  * A **false-reject (FR)** is a reject-like verdict on an actually-GOOD
    candidate — *lower is better*. Overcorrection dominates (FR ≫ FA,
    10:1–440:1), which is exactly why the monitor watches both sides.

All numbers derived here are **observation-grade** until MEASUREMENT protocol
P-REV-1 is merged; nothing in this module gates a keep/revert/deploy/promote.

NO inference happens here — pure functions over ledger data.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.autopilot_core.sequential_verdict import (
    DEFAULT_POLICY,
    STATE_CONFIRMED,
    EProcessState,
    SequentialPolicy,
)
from src.trace.store import (
    Event,
    EventCategory,
    EventSource,
    decision_envelope_rows_as_of,
    detail_to_json,
    ensure_decision_envelope_schema,
    ensure_review_ledger_schema,
)
from src.trace.validity_filter import Timestamp, validity_filter_enabled

# --------------------------------------------------------------------------- #
# Versioning / RA-10 stamp
# --------------------------------------------------------------------------- #
#: Default review-artifact schema_version stamped onto every ledger row (RA-10).
#: The ReviewDecision schema (orchestration/review_decision.schema.json) declares
#: ``schema_version`` as optional-on-emission — the trace-store emission layer
#: (this module) stamps it. Bump when review_decision.schema.json's contract
#: version changes.
REVIEW_DECISION_SCHEMA_VERSION = "1.0.0"

#: Ledger DDL revision — bumped only on additive column changes to the table in
#: store.py. Recorded for provenance; not a per-row column.
#: v1 → v2 (RC-9): + ``rubric_json`` / ``per_item_grades_json`` (nullable).
LEDGER_DDL_VERSION = "review_ledger.v2"

#: Raw JSON columns (RC-9) and the decoded alias each is exposed under on read.
RUBRIC_JSON_COLUMNS: dict[str, str] = {
    "rubric_json": "rubric",
    "per_item_grades_json": "per_item_grades",
}

# --------------------------------------------------------------------------- #
# Decision / gold vocabularies (mirror the schemas)
# --------------------------------------------------------------------------- #
# Terminal accept-like verdicts (the reviewer let the candidate through).
ACCEPT_LIKE = frozenset({"approve"})
# Terminal reject-like verdicts (the reviewer bounced / discarded the candidate).
REJECT_LIKE = frozenset({"reject", "reject_to_empty", "request_changes"})
# Non-terminal verdicts (withheld / deferred) — excluded from FA/FR denominators
# but counted toward request-evidence yield / escalation precision.
NON_TERMINAL = frozenset({"request_evidence", "escalate"})

# Gold labels that mean the candidate is actually GOOD vs actually BAD.
GOLD_GOOD = frozenset({"accept", "pass"})
GOLD_BAD = frozenset({"reject", "fail"})

# Sentinel decision values that denote a reviewer parse/format failure (RC-4
# parse-failure rate). A null/empty decision is also a parse failure.
PARSE_FAILURE_DECISIONS = frozenset({"parse_error", "parse_failure", "unparseable"})


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_int_bool(value: Any) -> int | None:
    if value is None:
        return None
    return int(bool(value))


def canonical_json(value: Any) -> str | None:
    """Canonical JSON text for an RC-9 snapshot column, or ``None``.

    Sorted keys, compact separators, UTF-8 preserved, NaN/Infinity refused (they
    are not JSON and would not round-trip). A ``str`` is taken as JSON text
    already and re-canonicalised, so a malformed string fails HERE, at write
    time, rather than landing as an undecodable forensic blob. Anything that is
    not JSON-serialisable raises ``TypeError`` — no ``default=str`` coercion,
    because a stringified object is not the snapshot it claims to be.
    """
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        value = json.loads(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        value = value.to_dict()
    elif isinstance(value, (list, tuple)):
        value = [v.to_dict() if hasattr(v, "to_dict") and callable(v.to_dict) else v for v in value]
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _decode_json_column(raw: Any) -> Any:
    """Decode a stored snapshot column; ``None`` when absent/NULL/undecodable."""
    if raw in (None, ""):
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None


def decode_review_ledger_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return a ledger row dict with RC-9 decoded aliases added.

    Raw ``rubric_json`` / ``per_item_grades_json`` are kept verbatim (forensic);
    ``rubric`` / ``per_item_grades`` carry the decoded values. A v1 row (columns
    absent) gets both raw keys as ``None`` so every reader sees one shape.
    """
    out = dict(raw)
    for col, alias in RUBRIC_JSON_COLUMNS.items():
        out.setdefault(col, None)
        out[alias] = _decode_json_column(out[col])
    return out


# --------------------------------------------------------------------------- #
# Row model (RC-1)
# --------------------------------------------------------------------------- #
@dataclass
class ReviewLedgerRow:
    """One reviewer decision as recorded in ``review_ledger``.

    Column list is exactly the RC-1 spec plus provenance links
    (``event_source_path`` / ``event_id``) and the RA-10 ``schema_version``
    stamp. ``rationale_cause_match``/``tripwire``/``family_match_flag`` are
    tri-state (``None`` = unknown/unrecorded) stored as INTEGER 0/1/NULL.
    """

    decision_id: str
    ts: str | None = None
    reviewer_model_quant: str | None = None
    grading_model: str | None = None
    rubric_version: str | None = None
    corpus_id: str | None = None
    candidate_id: str | None = None
    domain: str | None = None
    decision: str | None = None
    tripwire: bool | None = None
    confidence: float | None = None
    gold_label: str | None = None
    gold_source: str | None = None
    gold_instrument_version: str | None = None
    rationale_cause_match: bool | None = None
    latency_ms: float | None = None
    tokens: int | None = None
    family_match_flag: bool | None = None
    era: str | None = None
    # Provenance link back to the trace `event` row (RC-1).
    event_source_path: str | None = None
    event_id: int | None = None
    # RA-10 stamp.
    schema_version: str = REVIEW_DECISION_SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)
    # RC-9 (review_ledger.v2): the full rubric applied and the per-item grades
    # behind the decision, as JSON-serialisable objects. Stored canonicalised in
    # ``rubric_json`` / ``per_item_grades_json``; ``None`` = not captured.
    rubric: Any = None
    per_item_grades: Any = None

    def __post_init__(self) -> None:
        if not self.ts:
            self.ts = self.created_ts_utc


_LEDGER_COLUMNS = (
    "decision_id",
    "ts",
    "reviewer_model_quant",
    "grading_model",
    "rubric_version",
    "corpus_id",
    "candidate_id",
    "domain",
    "decision",
    "tripwire",
    "confidence",
    "gold_label",
    "gold_source",
    "gold_instrument_version",
    "rationale_cause_match",
    "latency_ms",
    "tokens",
    "family_match_flag",
    "era",
    "event_source_path",
    "event_id",
    "schema_version",
    "created_ts_utc",
    "rubric_json",
    "per_item_grades_json",
)


def insert_review_ledger_row(conn: sqlite3.Connection, row: ReviewLedgerRow) -> tuple[int, int]:
    """Append one ledger row. Returns ``(inserted, skipped_dup)``.

    Append-only: ``INSERT OR IGNORE`` honors the ``UNIQUE(decision_id)``
    constraint, so re-inserting the same decision is a no-op (idempotent, like
    the event store). ``schema_version`` defaults to the RA-10 stamp.
    ``rubric`` / ``per_item_grades`` (RC-9) are canonicalised into the v2 JSON
    columns; a non-serialisable snapshot raises before anything is written.
    """
    ensure_review_ledger_schema(conn)
    values = [
        row.decision_id,
        row.ts,
        row.reviewer_model_quant,
        row.grading_model,
        row.rubric_version,
        row.corpus_id,
        row.candidate_id,
        row.domain,
        row.decision,
        _as_int_bool(row.tripwire),
        row.confidence,
        row.gold_label,
        row.gold_source,
        row.gold_instrument_version,
        _as_int_bool(row.rationale_cause_match),
        row.latency_ms,
        row.tokens,
        _as_int_bool(row.family_match_flag),
        row.era,
        row.event_source_path,
        row.event_id,
        row.schema_version or REVIEW_DECISION_SCHEMA_VERSION,
        row.created_ts_utc,
        canonical_json(row.rubric),
        canonical_json(row.per_item_grades),
    ]
    placeholders = ", ".join("?" for _ in _LEDGER_COLUMNS)
    cur = conn.execute(
        f"INSERT OR IGNORE INTO review_ledger ({', '.join(_LEDGER_COLUMNS)}) "
        f"VALUES ({placeholders})",
        values,
    )
    conn.commit()
    inserted = 1 if cur.rowcount == 1 else 0
    return inserted, 1 - inserted


def insert_review_ledger_rows(
    conn: sqlite3.Connection, rows: Iterable[ReviewLedgerRow]
) -> tuple[int, int]:
    """Batch-append ledger rows. Returns ``(inserted, skipped_dup)``."""
    inserted = skipped = 0
    for r in rows:
        i, s = insert_review_ledger_row(conn, r)
        inserted += i
        skipped += s
    return inserted, skipped


def _synth_decision_id(obj: Mapping[str, Any], source: str | None, role: str | None) -> str:
    """Deterministic decision_id when a ReviewDecision carries none of its own.

    Content-addressed over the decision payload + provenance so re-recording the
    same decision is an ``INSERT OR IGNORE`` no-op (idempotent, like every other
    ledger write). Stable across processes.
    """
    blob = json.dumps({"obj": obj, "source": source, "role": role}, sort_keys=True, default=str)
    return "revdec-" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def rubric_version_from_ref(rubric_ref: Any) -> str | None:
    """``rubric_id@version`` -> ``version`` (the ledger group key); else the ref.

    A ref without ``@`` is returned whole rather than dropped — it still names
    the rubric, which is what the ``rubric_version`` group key is for.
    """
    if not isinstance(rubric_ref, str) or not rubric_ref.strip():
        return None
    ref = rubric_ref.strip()
    _, sep, version = ref.rpartition("@")
    return version if sep and version else ref


def _grade_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    if hasattr(result, "to_dict") and callable(result.to_dict):
        return result.to_dict()
    raise TypeError(f"expected a GradeResult or its to_dict() mapping, got {type(result).__name__}")


def grade_result_to_ledger_row(
    result: Any,
    *,
    decision_id: str,
    reviewer_model_quant: str | None = None,
    grading_model: str | None = None,
    corpus_id: str | None = None,
    candidate_id: str | None = None,
    domain: str | None = None,
    ts: str | None = None,
    latency_ms: float | None = None,
    tokens: int | None = None,
    era: str | None = None,
    **extra: Any,
) -> ReviewLedgerRow:
    """Map an RD-2 two-turn rubric ``GradeResult`` (or its ``to_dict()``) to a row.

    This is the RC-9 writer for the one producer that holds both snapshots:
    ``rubric_review.grade_candidate`` returns the full rubric and the per-item
    grades and deliberately does not write the ledger itself. Duck-typed so this
    module does not import ``src.proactive_delegation``.

    ``per_item_grades`` is the per-item list of the pass the aggregate decision
    was taken from (``GradeResult.per_item``). The majority-of-k audit trail
    (``passes``) is not a per-item grade of the decision and is not stored here.
    ``rubric_version`` is the rubric's own version; ``domain`` falls back to the
    rubric's domain. ``extra`` passes any other ``ReviewLedgerRow`` field through
    (gold fields, provenance links, ...).
    """
    payload = _grade_payload(result)
    rubric = payload.get("rubric")
    if domain is None and isinstance(rubric, Mapping):
        domain = rubric.get("domain")
    return ReviewLedgerRow(
        decision_id=decision_id,
        ts=ts,
        reviewer_model_quant=reviewer_model_quant,
        grading_model=grading_model,
        rubric_version=payload.get("rubric_version")
        or rubric_version_from_ref(payload.get("rubric_ref")),
        corpus_id=corpus_id,
        candidate_id=candidate_id,
        domain=domain,
        decision=payload.get("decision"),
        confidence=payload.get("confidence"),
        latency_ms=latency_ms,
        tokens=tokens,
        era=era,
        rubric=rubric,
        per_item_grades=payload.get("per_item"),
        **extra,
    )


def review_decision_to_ledger_row(
    obj: Mapping[str, Any],
    *,
    source: str | None = None,
    role: str | None = None,
    rubric: Any = None,
    per_item_grades: Any = None,
) -> ReviewLedgerRow:
    """Map a schema-valid ``ReviewDecision`` dict (review_decision.schema.json) to a
    :class:`ReviewLedgerRow`.

    Reads the blocking/advisory/telemetry/provenance channels of the artifact:
      * ``decision`` / ``confidence`` (top-level required fields)
      * ``blocking.tripwire`` -> ``tripwire``
      * ``telemetry.wall_ms`` / ``telemetry.tokens_out`` -> ``latency_ms`` / ``tokens``
      * ``provenance.{model,quant,role,instrument_era}`` -> ``reviewer_model_quant`` / ``era``
      * ``subtask_id`` (or ``candidate_ref``) -> ``candidate_id``
      * ``rubric_ref`` (``rubric_id@version``) -> ``rubric_version``
    ``source`` (planner provider) and ``role`` are provenance hints; ``role`` is
    the ``reviewer_model_quant`` fallback when provenance carries no model/quant.

    RC-9: a ``ReviewDecision`` carries only ``rubric_ref``, never the rubric body
    or per-item grades (the schema is ``additionalProperties: false``). A caller
    holding them (e.g. from a ``GradeResult``) passes ``rubric`` /
    ``per_item_grades``; otherwise both columns stay NULL.
    """
    blocking = obj.get("blocking") or {}
    telemetry = obj.get("telemetry") or {}
    provenance = obj.get("provenance") or {}
    model = provenance.get("model")
    quant = provenance.get("quant")
    if model and quant:
        reviewer_mq: str | None = f"{model}/{quant}"
    else:
        reviewer_mq = model or provenance.get("role") or role
    return ReviewLedgerRow(
        decision_id=obj.get("decision_id") or _synth_decision_id(obj, source, role),
        ts=obj.get("reviewed_at"),
        reviewer_model_quant=reviewer_mq,
        candidate_id=obj.get("subtask_id") or obj.get("candidate_ref"),
        decision=obj.get("decision"),
        tripwire=blocking.get("tripwire"),
        confidence=obj.get("confidence"),
        latency_ms=telemetry.get("wall_ms"),
        tokens=telemetry.get("tokens_out"),
        era=provenance.get("instrument_era"),
        rubric_version=rubric_version_from_ref(obj.get("rubric_ref")),
        schema_version=obj.get("schema_version") or REVIEW_DECISION_SCHEMA_VERSION,
        rubric=rubric,
        per_item_grades=per_item_grades,
    )


def record_review_decision(
    obj: Mapping[str, Any],
    *,
    source: str | None = None,
    role: str | None = None,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
    rubric: Any = None,
    per_item_grades: Any = None,
) -> tuple[int, int] | None:
    """Convenience sink: map a ``ReviewDecision`` dict to a ledger row and insert it.

    This is the safe writer the AP-6 dogfood seam
    (``scripts/autopilot/planner_providers._route_review_decision_to_ledger``)
    imports; its mere EXISTENCE is what un-deads that seam (previously the import
    failed, so the except-guard swallowed the call forever).

    Zero-live-write by default (enabling the planner's live write path is a parked
    operator decision — feedback_use_orchestrator_stack / RCP): a call with NEITHER
    ``conn`` NOR ``db_path`` performs NO write and returns ``None`` — which is
    exactly the passive planner call ``record_review_decision(obj, source=…,
    role=…)``. Supply ``conn`` (an open store) or ``db_path`` (an explicit ledger
    file — operator-configured, or a test) to actually persist. Returns
    ``(inserted, skipped_dup)`` when a write target is given, else ``None``.
    """
    if not isinstance(obj, Mapping):
        return None
    row = review_decision_to_ledger_row(
        obj, source=source, role=role, rubric=rubric, per_item_grades=per_item_grades
    )
    if conn is not None:
        return insert_review_ledger_row(conn, row)
    if db_path is not None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(path))
        try:
            return insert_review_ledger_row(c, row)
        finally:
            c.close()
    return None


def iter_review_ledger_rows(
    conn: sqlite3.Connection,
    *,
    corpus_id: str | None = None,
    reviewer_model_quant: str | None = None,
    order_by: str = "ts",
) -> Iterator[dict[str, Any]]:
    """Yield ledger rows as dicts, optionally filtered, ordered by ``order_by``.

    Each row carries the raw RC-9 JSON columns plus decoded ``rubric`` /
    ``per_item_grades`` aliases (``None`` on v1 rows).
    """
    ensure_review_ledger_schema(conn)
    clauses: list[str] = []
    params: list[Any] = []
    if corpus_id is not None:
        clauses.append("corpus_id = ?")
        params.append(corpus_id)
    if reviewer_model_quant is not None:
        clauses.append("reviewer_model_quant = ?")
        params.append(reviewer_model_quant)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_order = order_by if order_by in _LEDGER_COLUMNS or order_by == "id" else "ts"
    cur = conn.execute(f"SELECT * FROM review_ledger {where} ORDER BY {safe_order}, id", params)
    cols = [d[0] for d in cur.description]
    for raw in cur.fetchall():
        yield decode_review_ledger_row(dict(zip(cols, raw)))


def review_ledger_count(conn: sqlite3.Connection) -> int:
    ensure_review_ledger_schema(conn)
    return conn.execute("SELECT COUNT(*) FROM review_ledger").fetchone()[0]


# --------------------------------------------------------------------------- #
# FA / FR classification (the shared polarity convention)
# --------------------------------------------------------------------------- #
def _decision_of(row: Mapping[str, Any]) -> str | None:
    d = row.get("decision")
    return str(d).strip().lower() if d not in (None, "") else None


def _gold_of(row: Mapping[str, Any]) -> str | None:
    g = row.get("gold_label")
    return str(g).strip().lower() if g not in (None, "") else None


def is_accept_like(row: Mapping[str, Any]) -> bool:
    return _decision_of(row) in ACCEPT_LIKE


def is_reject_like(row: Mapping[str, Any]) -> bool:
    return _decision_of(row) in REJECT_LIKE


def is_terminal(row: Mapping[str, Any]) -> bool:
    """A verdict that actually let the candidate through or bounced it."""
    return is_accept_like(row) or is_reject_like(row)


def is_parse_failure(row: Mapping[str, Any]) -> bool:
    d = _decision_of(row)
    return d is None or d in PARSE_FAILURE_DECISIONS


def gold_is_good(row: Mapping[str, Any]) -> bool:
    return _gold_of(row) in GOLD_GOOD


def gold_is_bad(row: Mapping[str, Any]) -> bool:
    return _gold_of(row) in GOLD_BAD


def has_gold(row: Mapping[str, Any]) -> bool:
    return _gold_of(row) in (GOLD_GOOD | GOLD_BAD)


def is_false_accept(row: Mapping[str, Any]) -> bool:
    """Accept-like verdict on an actually-bad candidate (lower-better)."""
    return is_accept_like(row) and gold_is_bad(row)


def is_false_reject(row: Mapping[str, Any]) -> bool:
    """Reject-like verdict on an actually-good candidate (lower-better)."""
    return is_reject_like(row) and gold_is_good(row)


def decision_correct(row: Mapping[str, Any]) -> bool | None:
    """Did the terminal verdict match gold? ``None`` if non-terminal or no gold."""
    if not is_terminal(row) or not has_gold(row):
        return None
    if is_accept_like(row):
        return gold_is_good(row)
    return gold_is_bad(row)


# --------------------------------------------------------------------------- #
# AP-8 — digest-facing calibration summary
# --------------------------------------------------------------------------- #
#: Default review-ledger DB path — co-located with the trace store's
#: ``events.sqlite`` under ``data/trace/`` (gitignored). This is the exact file
#: the events→ledger materializer (``scripts/analysis/reviewer_events_to_ledger``
#: ``write_ledger_sqlite`` -> ``<dir>/review_ledger.sqlite``) writes, so the
#: digest refresh + this summary agree on one location.
DEFAULT_REVIEW_LEDGER_PATH = Path(__file__).resolve().parents[2] / "data" / "trace" / "review_ledger.sqlite"


def _fa_fr_rates(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[float | None, float | None, float | None]:
    """FA rate, FR rate, FA/FR ratio over ledger rows.

    Mirrors ``reviewer_calibration_report.compute_group_metrics`` FA/FR block
    exactly, but built from THIS module's polarity primitives (``is_false_accept``
    / ``is_false_reject`` / ``is_terminal`` / ``has_gold`` / ``gold_is_bad``) —
    the single polarity source of truth the report itself imports — so the two
    paths cannot diverge. FA rate = false-accepts / actually-bad golded-terminal;
    FR rate = false-rejects / actually-good golded-terminal (both lower-better).
    """
    terminal = [r for r in rows if is_terminal(r)]
    golded = [r for r in terminal if has_gold(r)]
    n_bad = sum(1 for r in golded if gold_is_bad(r))
    n_good = sum(1 for r in golded if gold_is_good(r))
    fa = sum(1 for r in golded if is_false_accept(r))
    fr = sum(1 for r in golded if is_false_reject(r))
    fa_rate = (fa / n_bad) if n_bad else None
    fr_rate = (fr / n_good) if n_good else None
    if fa_rate is not None and fr_rate not in (None, 0.0):
        ratio: float | None = fa_rate / fr_rate
    else:
        ratio = None
    return fa_rate, fr_rate, ratio


def calibration_summary(
    db_path: str | Path | None = None, *, conn: sqlite3.Connection | None = None
) -> dict[str, Any]:
    """Compact reviewer FA/FR calibration summary for the autopilot digest (AP-8).

    Returns ``{n_decisions, reviewer_fa_rate, reviewer_fr_rate,
    reviewer_fa_fr_ratio, review_decision_latency_ms}`` computed over a
    ``review_ledger`` table. FA/FR reuse the shared polarity primitives (see
    :func:`_fa_fr_rates`); latency is the mean of populated ``latency_ms``.

    Reads ``conn`` if given, else opens ``db_path`` (default
    :data:`DEFAULT_REVIEW_LEDGER_PATH`). Empty/missing ledger → ``{}`` (a clean
    "no data" signal the digest renders as "no reviewer-calibration data yet");
    rates whose denominator is zero come back ``None``. NEVER raises on a missing
    file or absent table. Observation-grade (pre-P-REV-1); never decision-gating.
    """
    own_conn: sqlite3.Connection | None = None
    if conn is None:
        path = Path(db_path) if db_path is not None else DEFAULT_REVIEW_LEDGER_PATH
        if not path.exists():
            return {}
        own_conn = conn = sqlite3.connect(str(path))
    try:
        rows = list(iter_review_ledger_rows(conn))
    except sqlite3.Error:
        return {}
    finally:
        if own_conn is not None:
            own_conn.close()
    if not rows:
        return {}
    fa_rate, fr_rate, ratio = _fa_fr_rates(rows)
    latencies = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    mean_latency = (sum(latencies) / len(latencies)) if latencies else None
    return {
        "n_decisions": len(rows),
        "reviewer_fa_rate": fa_rate,
        "reviewer_fr_rate": fr_rate,
        "reviewer_fa_fr_ratio": ratio,
        "review_decision_latency_ms": mean_latency,
    }


# --------------------------------------------------------------------------- #
# RC-7 — evidence-plane per-question-ledger adapter (stub)
# --------------------------------------------------------------------------- #
def to_question_ledger_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt a review-ledger row into the evidence-plane per-question-ledger shape.

    RC-7 alignment: a review *decision* ≈ a *question* result. The evidence
    plane's compact per-question row (eval_tower ``_compact_question_result``,
    W1) is keyed by ``qid`` with a boolean ``correct`` and latency/token columns;
    the e-process folds those per trial. Here each decision is one such draw:

        qid            <- decision_id            (stable per-decision key)
        suite          <- domain                 (the calibration bucket)
        correct        <- decision_correct(row)  (verdict matched gold?)
        confidence     <- reviewer verdict confidence
        latency_ms     <- latency_ms
        tokens_generated <- tokens

    STATUS: **stub** — the mapping is intentionally minimal and one-directional
    (review → question). It is the reconciliation seam RC-7 owns; if the
    evidence-plane per-question schema evolves
    (``evidence-plane-ledger-and-sequential-verdicts.md``), update this adapter
    rather than the ledger DDL. Rows whose verdict is non-terminal or ungolded
    carry ``correct=None`` (evidence-plane consumers treat that as "no scored
    outcome", matched to their partial-row tolerance).
    """
    correct = decision_correct(row)
    return {
        "qid": row.get("decision_id"),
        "suite": row.get("domain"),
        "partition": "review",
        "correct": correct,
        "confidence": row.get("confidence"),
        "latency_ms": row.get("latency_ms"),
        "tokens_generated": row.get("tokens"),
        "scoring_method": "reviewer_decision_vs_gold",
        # Provenance passthrough so an evidence-plane row can still resolve back.
        "decision": _decision_of(row),
        "gold_label": _gold_of(row),
        "_adapter": "review_ledger.to_question_ledger_row/stub",
    }


# --------------------------------------------------------------------------- #
# RC-5 — symmetric FA/FR sequential demotion monitor
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ReviewerToleranceConfig:
    """Placeholder tolerances for the FA/FR demotion e-processes.

    THESE DEFAULTS ARE PLACEHOLDERS pending MEASUREMENT protocol **P-REV-1**
    operator sign-off (RC-6a). They encode the intake-836 prior that
    overcorrection dominates — the tolerated FR rate is set well above the
    tolerated FA rate — but no threshold here gates any live decision until
    P-REV-1 is merged and the shadow plane is live.

    Semantics: each e-process tests the null H0 "the reviewer's <axis> rate is
    within tolerance". The per-decision statistic has NON-POSITIVE expectation
    under H0; wealth grows (→ CONFIRMED) only when the observed rate persistently
    EXCEEDS tolerance. A CONFIRMED e-process on either axis = a breach = a
    demote-to-shadow verdict. ``confirm_e`` (from the reused ``SequentialPolicy``,
    default 20.0) is the anytime-valid α≈1/20=0.05 wealth threshold.
    """

    fa_tolerance: float = 0.05  # tolerated false-accept rate (lower-better axis)
    fr_tolerance: float = 0.25  # tolerated false-reject rate (higher by FR≫FA prior)
    policy: SequentialPolicy = DEFAULT_POLICY

    def __post_init__(self) -> None:
        for name, v in (("fa_tolerance", self.fa_tolerance), ("fr_tolerance", self.fr_tolerance)):
            if not 0.0 < v < 1.0:
                raise ValueError(f"{name} must be in (0, 1); got {v}")


DEFAULT_TOLERANCE = ReviewerToleranceConfig()


@dataclass(frozen=True)
class DemotionVerdict:
    """Per-row audit record from the sequential monitor."""

    decision_id: str | None
    axis: str | None  # "fa" | "fr" | None (row contributed to neither axis)
    fa_wealth: float
    fr_wealth: float
    fa_state: str
    fr_state: str
    breached: bool  # either axis CONFIRMED at/after this row
    breach_axis: str | None  # which axis first breached ("fa" | "fr" | None)
    k_fa: int
    k_fr: int


class ReviewerDemotionMonitor:
    """Fold ledger rows into symmetric FA/FR tolerance e-processes (RC-5).

    Reuses the pure primitives in ``sequential_verdict`` (``EProcessState`` /
    ``SequentialPolicy``) — this is enforcement, not new decision theory. Each
    terminal, golded decision updates exactly one axis:

      * an actually-BAD candidate contributes an FA observation
        (``x=1`` iff false-accept), statistic ``z = x - fa_tolerance``;
      * an actually-GOOD candidate contributes an FR observation
        (``x=1`` iff false-reject), statistic ``z = x - fr_tolerance``.

    Under H0 the statistic has non-positive expectation, so wealth only grows
    when the observed rate exceeds tolerance. ``breached`` latches once either
    axis reaches ``CONFIRMED``; downstream (once the shadow plane is live) that
    latch would trigger demote-to-shadow. NOT wired to production.
    """

    def __init__(self, config: ReviewerToleranceConfig = DEFAULT_TOLERANCE) -> None:
        self.config = config
        self.fa_state = EProcessState()
        self.fr_state = EProcessState()
        self._breached = False
        self._breach_axis: str | None = None

    @property
    def breached(self) -> bool:
        return self._breached

    @property
    def breach_axis(self) -> str | None:
        return self._breach_axis

    def observe(self, row: Mapping[str, Any]) -> DemotionVerdict:
        """Update the relevant e-process from one ledger row; return an audit verdict."""
        policy = self.config.policy
        axis: str | None = None
        # Only terminal, golded decisions carry FA/FR signal.
        if is_terminal(row) and has_gold(row):
            if gold_is_bad(row):
                axis = "fa"
                x = 1.0 if is_false_accept(row) else 0.0
                z = x - self.config.fa_tolerance
                self.fa_state, upd = self.fa_state.update(z, policy=policy)
                if upd.state == STATE_CONFIRMED and not self._breached:
                    self._breached = True
                    self._breach_axis = "fa"
            elif gold_is_good(row):
                axis = "fr"
                x = 1.0 if is_false_reject(row) else 0.0
                z = x - self.config.fr_tolerance
                self.fr_state, upd = self.fr_state.update(z, policy=policy)
                if upd.state == STATE_CONFIRMED and not self._breached:
                    self._breached = True
                    self._breach_axis = "fr"
        return DemotionVerdict(
            decision_id=row.get("decision_id"),
            axis=axis,
            fa_wealth=self.fa_state.wealth,
            fr_wealth=self.fr_state.wealth,
            fa_state=self.fa_state.state_name(policy),
            fr_state=self.fr_state.state_name(policy),
            breached=self._breached,
            breach_axis=self._breach_axis,
            k_fa=self.fa_state.k,
            k_fr=self.fr_state.k,
        )

    def run(self, rows: Iterable[Mapping[str, Any]]) -> Iterator[DemotionVerdict]:
        """Consume rows in order, yielding a verdict per row (breach latches)."""
        for row in rows:
            yield self.observe(row)

    def summary(self) -> dict[str, Any]:
        """Terminal monitor state (for reports/tests)."""
        policy = self.config.policy
        return {
            "breached": self._breached,
            "breach_axis": self._breach_axis,
            "fa": {
                "wealth": self.fa_state.wealth,
                "k": self.fa_state.k,
                "mean_z": self.fa_state.mean_z,
                "state": self.fa_state.state_name(policy),
                "tolerance": self.config.fa_tolerance,
            },
            "fr": {
                "wealth": self.fr_state.wealth,
                "k": self.fr_state.k,
                "mean_z": self.fr_state.mean_z,
                "state": self.fr_state.state_name(policy),
                "tolerance": self.config.fr_tolerance,
            },
            "confirm_e": policy.confirm_e,
            "thresholds_are_placeholders": True,
            "pending_protocol": "P-REV-1 (draft; observation-grade)",
        }


# =========================================================================== #
# CP2 — DecisionEnvelope ledger + hash-bound automatic invalidation + replay
# (spec §6.6 / §12). Additive: co-located in the same store, disjoint from the
# review_ledger table, written by the deterministic reducer (CP1), never mutated.
# =========================================================================== #

#: Default DecisionEnvelope schema_version stamp (decision_envelope.schema.json).
DECISION_ENVELOPE_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class MaterialInputs:
    """The material inputs a decision is valid for (spec §12.3).

    A DecisionEnvelope is valid ONLY for the exact artifact, task, plan, profile,
    policy, rubric, verifier set, environment, reviewer model, prompt, decoding
    parameters, retrieved evidence, security policy, and evidence assumptions
    recorded here (§2.1 goal 8). A change to ANY field yields a different
    ``material_hash`` (:meth:`hash`), which is how automatic invalidation (§12.3)
    detects that a prior decision no longer holds. Every field is a content
    address (hash string) or ``None`` when not applicable.
    """

    artifact_hash: str | None = None
    specification_hash: str | None = None
    plan_hash: str | None = None
    assurance_profile_hash: str | None = None
    policy_hash: str | None = None
    rubric_hash: str | None = None
    verifier_registry_hash: str | None = None
    environment_hash: str | None = None
    reviewer_model_hash: str | None = None
    prompt_hash: str | None = None
    decoding_parameters_hash: str | None = None
    retrieved_evidence_hash: str | None = None
    security_policy_hash: str | None = None
    evidence_assumptions_hash: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        return compute_material_hash(self)


#: Ordered material-input field names (the §12.3 invalidation primitives).
MATERIAL_INPUT_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(MaterialInputs))


def _canonical_hash(obj: Any) -> str:
    """sha256 over canonical (sorted-key) JSON. ``sha256:<hex>``."""
    blob = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def compute_material_hash(material: MaterialInputs | Mapping[str, Any]) -> str:
    """Deterministic content hash over ALL §12.3 material-input fields.

    Two decisions with byte-identical material inputs share this hash (so they
    are idempotent — §20.1.7); any material change flips it (so invalidation
    fires — §12.3). All declared fields are included in fixed order (including
    ``None``) so the hash is stable across callers.
    """
    if isinstance(material, MaterialInputs):
        ordered = material.as_dict()
    else:
        ordered = {name: material.get(name) for name in MATERIAL_INPUT_FIELDS}
    return _canonical_hash(ordered)


def detect_material_change(
    old: MaterialInputs | Mapping[str, Any],
    new: MaterialInputs | Mapping[str, Any],
) -> list[str]:
    """Return the material-input field names whose value differs old→new.

    This is the audit trail behind an invalidation: *which* input changed
    (§12.4 "audit which input change invalidated approval"). Empty list == no
    material change == the prior decision still holds.
    """
    def _get(src: Any, name: str) -> Any:
        return getattr(src, name) if isinstance(src, MaterialInputs) else src.get(name)

    return [name for name in MATERIAL_INPUT_FIELDS if _get(old, name) != _get(new, name)]


# --------------------------------------------------------------------------- #
# DecisionEnvelope row model (mirrors the store.py DDL column order)
# --------------------------------------------------------------------------- #
@dataclass
class DecisionEnvelopeRow:
    """One immutable policy decision as recorded in ``decision_envelope``.

    ``material`` carries the §12.3 primitives; ``material_hash`` /
    ``idempotency_key`` default to ``material.hash()`` so re-recording an
    identical decision is an ``INSERT OR IGNORE`` no-op. If ``material`` is left
    default-empty it is auto-derived from the overlapping subject/governance
    hashes, so a caller that only sets those still gets meaningful invalidation.
    """

    decision_event_id: str
    idempotency_key: str | None = None
    sequence_no: int | None = None
    created_at: str | None = None
    # subject
    task_id: str | None = None
    artifact_hash: str | None = None
    specification_hash: str | None = None
    candidate_package_hash: str | None = None
    # governance
    assurance_profile_hash: str | None = None
    policy_hash: str | None = None
    rubric_hash: str | None = None
    verifier_registry_hash: str | None = None
    # inputs
    review_decision_hash: str | None = None
    verification_report_hash: str | None = None
    # calibration
    cohort_id: str | None = None
    sample_count: int | None = None
    estimated_error_rate: float | None = None
    upper_risk_bound: float | None = None
    # policy_result
    action: str | None = None
    blocking_reason_codes: list[str] = field(default_factory=list)
    # validity lineage (write-time only; never back-edited — §5.5)
    supersedes: str | None = None
    invalidated_by: str | None = None
    valid_until_material_change: bool | None = True
    # material invalidation key + payload
    material: MaterialInputs = field(default_factory=MaterialInputs)
    material_hash: str | None = None
    envelope_json: str | None = None
    schema_version: str = DECISION_ENVELOPE_SCHEMA_VERSION
    created_ts_utc: str = field(default_factory=_now_iso)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = self.created_ts_utc
        # Auto-derive material from overlapping flat hashes if caller left it empty.
        if self.material == MaterialInputs():
            self.material = MaterialInputs(
                artifact_hash=self.artifact_hash,
                specification_hash=self.specification_hash,
                assurance_profile_hash=self.assurance_profile_hash,
                policy_hash=self.policy_hash,
                rubric_hash=self.rubric_hash,
                verifier_registry_hash=self.verifier_registry_hash,
            )
        if self.material_hash is None:
            self.material_hash = self.material.hash()
        if self.idempotency_key is None:
            self.idempotency_key = self.material_hash

    def to_envelope(self) -> dict[str, Any]:
        """The schema-valid DecisionEnvelope artifact (decision_envelope.schema.json)."""
        return {
            "schema_version": self.schema_version,
            "decision_event_id": self.decision_event_id,
            "sequence_no": self.sequence_no,
            "created_at": self.created_at,
            "idempotency_key": self.idempotency_key,
            "subject": {
                "task_id": self.task_id,
                "artifact_hash": self.artifact_hash,
                "specification_hash": self.specification_hash,
                "candidate_package_hash": self.candidate_package_hash,
            },
            "governance": {
                "assurance_profile_hash": self.assurance_profile_hash,
                "policy_hash": self.policy_hash,
                "rubric_hash": self.rubric_hash,
                "verifier_registry_hash": self.verifier_registry_hash,
            },
            "inputs": {
                "review_decision_hash": self.review_decision_hash,
                "verification_report_hash": self.verification_report_hash,
            },
            "calibration": {
                "cohort_id": self.cohort_id,
                "sample_count": self.sample_count,
                "estimated_error_rate": self.estimated_error_rate,
                "upper_risk_bound": self.upper_risk_bound,
            },
            "policy_result": {
                "action": self.action,
                "blocking_reason_codes": list(self.blocking_reason_codes),
            },
            "validity": {
                "supersedes": self.supersedes,
                "invalidated_by": self.invalidated_by,
                "valid_until_material_change": self.valid_until_material_change,
            },
        }


_ENVELOPE_COLUMNS = (
    "decision_event_id",
    "sequence_no",
    "created_at",
    "idempotency_key",
    "task_id",
    "artifact_hash",
    "specification_hash",
    "candidate_package_hash",
    "assurance_profile_hash",
    "policy_hash",
    "rubric_hash",
    "verifier_registry_hash",
    "review_decision_hash",
    "verification_report_hash",
    "cohort_id",
    "sample_count",
    "estimated_error_rate",
    "upper_risk_bound",
    "action",
    "blocking_reason_codes",
    "supersedes",
    "invalidated_by",
    "valid_until_material_change",
    "material_hash",
    "envelope_json",
    "schema_version",
    "created_ts_utc",
)


def next_sequence_no(conn: sqlite3.Connection) -> int:
    """Next monotonic ``sequence_no`` for the append-only envelope ledger."""
    ensure_decision_envelope_schema(conn)
    row = conn.execute("SELECT COALESCE(MAX(sequence_no), -1) FROM decision_envelope").fetchone()
    return int(row[0]) + 1


def record_decision_envelope(
    conn: sqlite3.Connection, row: DecisionEnvelopeRow
) -> tuple[int, int]:
    """Append one DecisionEnvelope. Returns ``(inserted, skipped_dup)``.

    Append-only + idempotent: ``INSERT OR IGNORE`` on ``UNIQUE(idempotency_key)``
    makes re-recording an identical decision a no-op (§20.1.7). ``sequence_no``
    is auto-assigned if absent. The stored ``envelope_json`` carries the
    schema-valid envelope plus the material-input payload for replay/invalidation.
    """
    ensure_decision_envelope_schema(conn)
    if row.sequence_no is None:
        row.sequence_no = next_sequence_no(conn)
    if row.envelope_json is None:
        row.envelope_json = json.dumps(
            {
                "envelope": row.to_envelope(),
                "material": row.material.as_dict(),
                "material_hash": row.material_hash,
            },
            sort_keys=True,
            default=str,
        )
    values = [
        row.decision_event_id,
        row.sequence_no,
        row.created_at,
        row.idempotency_key,
        row.task_id,
        row.artifact_hash,
        row.specification_hash,
        row.candidate_package_hash,
        row.assurance_profile_hash,
        row.policy_hash,
        row.rubric_hash,
        row.verifier_registry_hash,
        row.review_decision_hash,
        row.verification_report_hash,
        row.cohort_id,
        row.sample_count,
        row.estimated_error_rate,
        row.upper_risk_bound,
        row.action,
        json.dumps(list(row.blocking_reason_codes)),
        row.supersedes,
        row.invalidated_by,
        _as_int_bool(row.valid_until_material_change),
        row.material_hash,
        row.envelope_json,
        row.schema_version or DECISION_ENVELOPE_SCHEMA_VERSION,
        row.created_ts_utc,
    ]
    placeholders = ", ".join("?" for _ in _ENVELOPE_COLUMNS)
    cur = conn.execute(
        f"INSERT OR IGNORE INTO decision_envelope ({', '.join(_ENVELOPE_COLUMNS)}) "
        f"VALUES ({placeholders})",
        values,
    )
    conn.commit()
    inserted = 1 if cur.rowcount == 1 else 0
    return inserted, 1 - inserted


def _decode_envelope_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Decode a stored envelope row: parse JSON columns + recover material."""
    out = dict(raw)
    try:
        out["blocking_reason_codes"] = json.loads(raw.get("blocking_reason_codes") or "[]")
    except (json.JSONDecodeError, TypeError):
        out["blocking_reason_codes"] = []
    if raw.get("valid_until_material_change") is not None:
        out["valid_until_material_change"] = bool(raw["valid_until_material_change"])
    payload: dict[str, Any] = {}
    if raw.get("envelope_json"):
        try:
            payload = json.loads(raw["envelope_json"])
        except json.JSONDecodeError:
            payload = {}
    out["envelope"] = payload.get("envelope", {})
    out["material"] = payload.get("material", {})
    return out


def get_decision_envelope(
    conn: sqlite3.Connection,
    decision_event_id: str,
    *,
    as_of_ts: Timestamp | None = None,
    validity_filter: bool | None = None,
) -> dict[str, Any] | None:
    """Fetch the latest envelope for a decision ID, optionally active as of a cutoff."""
    ensure_decision_envelope_schema(conn)
    if as_of_ts is not None and validity_filter_enabled(validity_filter):
        for row in reversed(decision_envelope_rows_as_of(conn, as_of_ts, validity_filter=True)):
            if row["decision_event_id"] == decision_event_id:
                return _decode_envelope_row(row)
        return None
    cur = conn.execute(
        "SELECT * FROM decision_envelope WHERE decision_event_id = ? "
        "ORDER BY sequence_no DESC, id DESC LIMIT 1",
        (decision_event_id,),
    )
    cols = [d[0] for d in cur.description]
    hit = cur.fetchone()
    return _decode_envelope_row(dict(zip(cols, hit))) if hit else None


def iter_decision_envelopes(
    conn: sqlite3.Connection,
    *,
    task_id: str | None = None,
    order_by: str = "sequence_no",
    as_of_ts: Timestamp | None = None,
    validity_filter: bool | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield decoded envelope rows, optionally scoped by task and validity cutoff."""
    ensure_decision_envelope_schema(conn)
    safe_order = order_by if order_by in _ENVELOPE_COLUMNS or order_by == "id" else "sequence_no"
    if as_of_ts is not None and validity_filter_enabled(validity_filter):
        for row in decision_envelope_rows_as_of(
            conn, as_of_ts, order_by=safe_order, validity_filter=True
        ):
            if task_id is None or row["task_id"] == task_id:
                yield _decode_envelope_row(row)
        return
    clauses: list[str] = []
    params: list[Any] = []
    if task_id is not None:
        clauses.append("task_id = ?")
        params.append(task_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    cur = conn.execute(
        f"SELECT * FROM decision_envelope {where} ORDER BY {safe_order}, id", params
    )
    cols = [d[0] for d in cur.description]
    for raw in cur.fetchall():
        yield _decode_envelope_row(dict(zip(cols, raw)))


def decision_envelope_count(conn: sqlite3.Connection) -> int:
    ensure_decision_envelope_schema(conn)
    return conn.execute("SELECT COUNT(*) FROM decision_envelope").fetchone()[0]


def _material_from_stored(env: Mapping[str, Any]) -> MaterialInputs:
    """Recover a MaterialInputs from a decoded envelope row's material payload."""
    m = env.get("material") or {}
    return MaterialInputs(**{k: m.get(k) for k in MATERIAL_INPUT_FIELDS})


# --------------------------------------------------------------------------- #
# Automatic invalidation (§12.3) — append DECISION_INVALIDATED, never rewrite.
# --------------------------------------------------------------------------- #
def invalidate_decision(
    conn: sqlite3.Connection,
    superseded_decision_event_id: str,
    *,
    changed_inputs: Iterable[str] | None = None,
    old_material_hash: str | None = None,
    new_material_hash: str | None = None,
    new_decision_event_id: str | None = None,
    reason: str | None = None,
    session_id: str | None = None,
    trial_id: int | None = None,
    ts: str | None = None,
) -> dict[str, Any]:
    """Append a ``DECISION_INVALIDATED`` event referencing a superseded decision.

    Realizes the immutable-decision invariant (§5.5): NEVER rewrites the envelope
    row — the invalidation is a new append-only event in the ``event`` table
    (§12.3). Idempotent: the synthetic source key is derived from
    ``(superseded_id, new_material_hash)`` so re-invalidating on the same new
    state is a no-op. Returns the invalidation record (with the event key).
    """
    # Local import avoids any import-time coupling with the emit push layer.
    from src.trace.emit import emit, synthetic_source_path

    changed = list(changed_inputs) if changed_inputs is not None else []
    detail = {
        "superseded_decision_event_id": superseded_decision_event_id,
        "changed_inputs": changed,
        "old_material_hash": old_material_hash,
        "new_material_hash": new_material_hash,
        "new_decision_event_id": new_decision_event_id,
        "reason": reason,
    }
    key = synthetic_source_path(
        EventSource.REVIEW_PLANE,
        "invalidation",
        superseded_decision_event_id,
        new_material_hash or _canonical_hash(detail),
    )
    ev = Event(
        ts_utc=ts or _now_iso(),
        source=EventSource.REVIEW_PLANE,
        source_path=key,
        source_line=0,
        session_id=session_id,
        trial_id=trial_id,
        category=EventCategory.DECISION_INVALIDATED,
        status="invalidated",
        summary=(
            f"decision {superseded_decision_event_id} invalidated"
            + (f" ({', '.join(changed)})" if changed else "")
        ),
        detail_json=detail_to_json(detail),
    )
    inserted, skipped = emit(ev, conn=conn)
    return {**detail, "event_source_path": key, "inserted": inserted, "skipped": skipped}


def invalidate_on_material_change(
    conn: sqlite3.Connection,
    superseded_decision_event_id: str,
    new_material: MaterialInputs | Mapping[str, Any],
    *,
    new_decision_event_id: str | None = None,
    reason: str | None = None,
    session_id: str | None = None,
    trial_id: int | None = None,
) -> dict[str, Any] | None:
    """Invalidate a decision IFF a material input actually changed (§12.3).

    Diffs the stored material inputs against ``new_material``; if identical,
    returns ``None`` (the decision still holds). Otherwise appends a
    DECISION_INVALIDATED event recording exactly which fields changed.
    """
    env = get_decision_envelope(conn, superseded_decision_event_id)
    if env is None:
        raise KeyError(f"no decision_envelope for {superseded_decision_event_id!r}")
    old_material = _material_from_stored(env)
    old_hash = env.get("material_hash")
    new_hash = compute_material_hash(new_material)
    if new_hash == old_hash:
        return None
    changed = detect_material_change(old_material, new_material)
    return invalidate_decision(
        conn,
        superseded_decision_event_id,
        changed_inputs=changed,
        old_material_hash=old_hash,
        new_material_hash=new_hash,
        new_decision_event_id=new_decision_event_id,
        reason=reason,
        session_id=session_id,
        trial_id=trial_id,
    )


def invalidations_for(
    conn: sqlite3.Connection, decision_event_id: str
) -> list[dict[str, Any]]:
    """All DECISION_INVALIDATED events referencing ``decision_event_id`` (ts order)."""
    cur = conn.execute(
        "SELECT ts_utc, source_path, detail_json FROM event "
        "WHERE category = ? ORDER BY ts_utc, id",
        (EventCategory.DECISION_INVALIDATED,),
    )
    out: list[dict[str, Any]] = []
    for ts_utc, source_path, detail_json in cur.fetchall():
        try:
            detail = json.loads(detail_json or "{}")
        except json.JSONDecodeError:
            continue
        if detail.get("superseded_decision_event_id") == decision_event_id:
            out.append({**detail, "ts_utc": ts_utc, "event_source_path": source_path})
    return out


def is_decision_valid(conn: sqlite3.Connection, decision_event_id: str) -> bool:
    """True iff no DECISION_INVALIDATED event references this decision (§12.3)."""
    return not invalidations_for(conn, decision_event_id)


# --------------------------------------------------------------------------- #
# Replay (§12.4) — reconstruct the reviewed package from content-addressed refs.
# --------------------------------------------------------------------------- #
def replay_review_package(
    conn: sqlite3.Connection,
    decision_event_id: str,
    *,
    blob_resolver: Callable[[str], Any] | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconstruct everything needed to replay a decision (spec §12.4).

    Given a decision envelope + a content-addressed blob resolver, returns the
    pieces to (a) reconstruct the exact package shown to the reviewer,
    (b) rerun deterministic reduction (``reduction_inputs``), (c) audit which
    input change invalidated approval (``invalidations`` + ``valid``), and
    (d) compute counterfactual model tournaments. ``blob_resolver`` may be a
    mapping ``{hash: content}`` or a callable ``hash -> content``; absent, refs
    are returned unresolved (ref-only replay).
    """
    env = get_decision_envelope(conn, decision_event_id)
    if env is None:
        raise KeyError(f"no decision_envelope for {decision_event_id!r}")

    # The content-addressed refs needed to rebuild the reviewed package.
    content_addressed_refs = {
        "candidate_package_hash": env.get("candidate_package_hash"),
        "artifact_hash": env.get("artifact_hash"),
        "specification_hash": env.get("specification_hash"),
        "review_decision_hash": env.get("review_decision_hash"),
        "verification_report_hash": env.get("verification_report_hash"),
        "assurance_profile_hash": env.get("assurance_profile_hash"),
        "policy_hash": env.get("policy_hash"),
        "rubric_hash": env.get("rubric_hash"),
        "verifier_registry_hash": env.get("verifier_registry_hash"),
    }

    def _resolve(h: str) -> Any:
        if blob_resolver is None:
            return None
        if isinstance(blob_resolver, Mapping):
            return blob_resolver.get(h)
        return blob_resolver(h)

    resolved = {
        name: _resolve(h)
        for name, h in content_addressed_refs.items()
        if h is not None and _resolve(h) is not None
    }

    invalids = invalidations_for(conn, decision_event_id)
    return {
        "decision_event_id": decision_event_id,
        "sequence_no": env.get("sequence_no"),
        "envelope": env.get("envelope", {}),
        "content_addressed_refs": content_addressed_refs,
        "resolved": resolved,
        # The exact inputs to rerun the pure reducer (§8) for this decision.
        "reduction_inputs": {
            "candidate_package_hash": env.get("candidate_package_hash"),
            "review_decision_hash": env.get("review_decision_hash"),
            "verification_report_hash": env.get("verification_report_hash"),
            "assurance_profile_hash": env.get("assurance_profile_hash"),
            "policy_hash": env.get("policy_hash"),
        },
        "material_inputs": env.get("material", {}),
        "material_hash": env.get("material_hash"),
        "valid": not invalids,
        "invalidations": invalids,
    }
