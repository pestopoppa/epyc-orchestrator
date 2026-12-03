"""AKX Arbor receipt schema v2 + validator (``AKX-ARBOR-RECEIPT-AND-ATTRIBUTION-1``).

Pure offline schema/validator for AutoKernel (AKX) candidate receipts. It never
launches kernels or search loops (``op-ak-hold launch_only: true`` compliant).

Three upgrades over the v1 receipt:

1. **Arbor outcomes:** ``WIN`` / ``LOSS`` / ``NEUTRAL`` / ``NOT_MEASURED``.
   ``NOT_MEASURED`` separates infrastructure failures from candidate performance:
   it must carry no performance metrics and is *neutral* to bandit scoring.
   Measured outcomes need a ``falsification_experiment``. A microbench-only
   ``WIN`` is locked ``provisional`` until an E2E receipt on the same stack pin
   confirms it.
2. **Hyperloom attribution:** 4-way ``failure_attribution``
   (``candidate|env|harness|unknown``), a mandatory ``measured_against_stack``
   pin, and a merged-only evidence-ledger filter (also dropping quarantined
   intake sources such as ``intake-3369``).
3. **Mandatory disclosure:** ``prefill_vs_decode``, ``kv_precision``,
   ``acceptance_source`` (MTP vs ngram), ``concurrency``,
   ``cadence_per_request_regression_rate``.

Stdlib only. No I/O, no network, no inference.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

SCHEMA_ID = "akx.arbor_receipt.v2"

OUTCOME_WIN = "WIN"
OUTCOME_LOSS = "LOSS"
OUTCOME_NEUTRAL = "NEUTRAL"
OUTCOME_NOT_MEASURED = "NOT_MEASURED"
OUTCOMES = frozenset({OUTCOME_WIN, OUTCOME_LOSS, OUTCOME_NEUTRAL, OUTCOME_NOT_MEASURED})
MEASURED_OUTCOMES = frozenset({OUTCOME_WIN, OUTCOME_LOSS, OUTCOME_NEUTRAL})

ATTR_CANDIDATE = "candidate"
ATTR_ENV = "env"
ATTR_HARNESS = "harness"
ATTR_UNKNOWN = "unknown"
ATTRIBUTIONS = frozenset({ATTR_CANDIDATE, ATTR_ENV, ATTR_HARNESS, ATTR_UNKNOWN})
# Anything not provably the candidate's fault must not score against it.
NON_CANDIDATE_ATTRIBUTIONS = frozenset({ATTR_ENV, ATTR_HARNESS, ATTR_UNKNOWN})

SCOPE_MICROBENCH = "microbench"
SCOPE_E2E = "e2e"
EVIDENCE_SCOPES = frozenset({SCOPE_MICROBENCH, SCOPE_E2E})

PROMO_NONE = "none"
PROMO_PROVISIONAL = "provisional"
PROMO_CONFIRMED = "confirmed"
PROMOTION_STATUSES = frozenset({PROMO_NONE, PROMO_PROVISIONAL, PROMO_CONFIRMED})

PREFILL_VS_DECODE = frozenset({"prefill", "decode", "mixed"})
KV_PRECISIONS = frozenset({"f32", "f16", "bf16", "fp8", "q8_0", "q5_0", "q5_1", "q4_0", "q4_1", "iq4_nl"})
ACCEPTANCE_SOURCES = frozenset({"mtp", "ngram", "draft_model", "none"})
DISCLOSURE_FIELDS = (
    "prefill_vs_decode",
    "kv_precision",
    "acceptance_source",
    "concurrency",
    "cadence_per_request_regression_rate",
)
FALSIFICATION_FIELDS = ("hypothesis", "probe", "expected_if_false")
STACK_PIN_FIELDS = ("repo", "commit", "merged")

QUARANTINED_SOURCES = frozenset({"intake-3369"})

_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")


class ReceiptValidationError(ValueError):
    """Raised by :func:`parse_receipt` when a receipt fails validation."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = list(errors)


@dataclass(frozen=True)
class StackPin:
    repo: str
    commit: str
    merged: bool
    branch: str | None = None


@dataclass(frozen=True)
class FalsificationExperiment:
    hypothesis: str
    probe: str
    expected_if_false: str


@dataclass(frozen=True)
class Disclosure:
    prefill_vs_decode: str
    kv_precision: str
    acceptance_source: str
    concurrency: int
    cadence_per_request_regression_rate: float


@dataclass(frozen=True)
class E2EConfirmation:
    receipt_id: str
    outcome: str
    stack_commit: str


@dataclass(frozen=True)
class ArborReceipt:
    receipt_id: str
    candidate_id: str
    outcome: str
    failure_attribution: str | None
    measured_against_stack: StackPin
    falsification_experiment: FalsificationExperiment | None
    evidence_scope: str
    promotion_status: str
    disclosure: Disclosure
    e2e_confirmation: E2EConfirmation | None = None
    failure_detail: str | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)
    source_refs: tuple[str, ...] = ()
    schema: str = SCHEMA_ID

    @property
    def is_measured(self) -> bool:
        return self.outcome in MEASURED_OUTCOMES

    @property
    def is_quarantined(self) -> bool:
        return any(ref in QUARANTINED_SOURCES for ref in self.source_refs)


# --------------------------------------------------------------------------- helpers


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_stack(raw: Any, errors: list[str]) -> None:
    if not isinstance(raw, Mapping):
        errors.append("measured_against_stack: required mapping (stack pin) missing")
        return
    for key in STACK_PIN_FIELDS:
        if key not in raw:
            errors.append(f"measured_against_stack.{key}: required")
    if "repo" in raw and not _nonempty_str(raw["repo"]):
        errors.append("measured_against_stack.repo: must be a non-empty string")
    if "commit" in raw and not (isinstance(raw["commit"], str) and _COMMIT_RE.match(raw["commit"])):
        errors.append("measured_against_stack.commit: must be a 7-40 char lowercase hex sha")
    if "merged" in raw and not isinstance(raw["merged"], bool):
        errors.append("measured_against_stack.merged: must be a bool")


def _validate_falsification(raw: Any, required: bool, errors: list[str]) -> None:
    if raw is None:
        if required:
            errors.append("falsification_experiment: required for measured outcomes")
        return
    if not isinstance(raw, Mapping):
        errors.append("falsification_experiment: must be a mapping")
        return
    for key in FALSIFICATION_FIELDS:
        if not _nonempty_str(raw.get(key)):
            errors.append(f"falsification_experiment.{key}: required non-empty string")


def _validate_disclosure(raw: Any, errors: list[str]) -> None:
    if not isinstance(raw, Mapping):
        errors.append("disclosure: required mapping missing")
        return
    for key in DISCLOSURE_FIELDS:
        if key not in raw or raw[key] is None:
            errors.append(f"disclosure.{key}: mandatory disclosure field missing")
    pvd = raw.get("prefill_vs_decode")
    if pvd is not None and pvd not in PREFILL_VS_DECODE:
        errors.append(f"disclosure.prefill_vs_decode: {pvd!r} not in {sorted(PREFILL_VS_DECODE)}")
    kv = raw.get("kv_precision")
    if kv is not None and kv not in KV_PRECISIONS:
        errors.append(f"disclosure.kv_precision: {kv!r} not in {sorted(KV_PRECISIONS)}")
    acc = raw.get("acceptance_source")
    if acc is not None and acc not in ACCEPTANCE_SOURCES:
        errors.append(f"disclosure.acceptance_source: {acc!r} not in {sorted(ACCEPTANCE_SOURCES)}")
    conc = raw.get("concurrency")
    if conc is not None and (not isinstance(conc, int) or isinstance(conc, bool) or conc < 1):
        errors.append("disclosure.concurrency: must be an int >= 1")
    rate = raw.get("cadence_per_request_regression_rate")
    if rate is not None and (not _is_number(rate) or not 0.0 <= float(rate) <= 1.0):
        errors.append("disclosure.cadence_per_request_regression_rate: must be a number in [0, 1]")


def _validate_e2e(raw: Any, stack: Any, errors: list[str]) -> bool:
    """Validate an attached E2E confirmation; return True if it confirms the WIN."""
    if raw is None:
        return False
    if not isinstance(raw, Mapping):
        errors.append("e2e_confirmation: must be a mapping")
        return False
    ok = True
    if not _nonempty_str(raw.get("receipt_id")):
        errors.append("e2e_confirmation.receipt_id: required non-empty string")
        ok = False
    if raw.get("outcome") not in OUTCOMES:
        errors.append("e2e_confirmation.outcome: must be a valid outcome")
        ok = False
    pinned = stack.get("commit") if isinstance(stack, Mapping) else None
    if raw.get("stack_commit") != pinned:
        errors.append("e2e_confirmation.stack_commit: must equal measured_against_stack.commit")
        ok = False
    return ok and raw.get("outcome") == OUTCOME_WIN


# --------------------------------------------------------------------------- validator


def validate_receipt(raw: Mapping[str, Any]) -> list[str]:
    """Return a list of validation errors (empty list == valid)."""
    errors: list[str] = []
    if not isinstance(raw, Mapping):
        return ["receipt: must be a mapping"]

    if raw.get("schema", SCHEMA_ID) != SCHEMA_ID:
        errors.append(f"schema: expected {SCHEMA_ID!r}, got {raw.get('schema')!r}")
    for key in ("receipt_id", "candidate_id"):
        if not _nonempty_str(raw.get(key)):
            errors.append(f"{key}: required non-empty string")

    outcome = raw.get("outcome")
    if outcome not in OUTCOMES:
        errors.append(f"outcome: {outcome!r} not in {sorted(OUTCOMES)}")

    # (2) 4-way attribution: mandatory key, value constrained by outcome.
    if "failure_attribution" not in raw:
        errors.append("failure_attribution: required field (use null for WIN/NEUTRAL)")
    attr = raw.get("failure_attribution")
    if attr is not None and attr not in ATTRIBUTIONS:
        errors.append(f"failure_attribution: {attr!r} not in {sorted(ATTRIBUTIONS)}")
    elif outcome == OUTCOME_NOT_MEASURED:
        if attr not in NON_CANDIDATE_ATTRIBUTIONS:
            errors.append(
                "failure_attribution: NOT_MEASURED requires env|harness|unknown "
                "(a candidate-attributed failure is a LOSS)"
            )
    elif outcome == OUTCOME_LOSS:
        if attr != ATTR_CANDIDATE:
            errors.append(
                "failure_attribution: LOSS requires 'candidate' "
                "(env/harness/unknown failures must be NOT_MEASURED)"
            )
    elif outcome in (OUTCOME_WIN, OUTCOME_NEUTRAL) and attr is not None:
        errors.append(f"failure_attribution: must be null for {outcome}")

    # (1) NOT_MEASURED carries no candidate-performance numbers.
    metrics = raw.get("metrics") or {}
    if not isinstance(metrics, Mapping) or not all(_is_number(v) for v in metrics.values()):
        errors.append("metrics: must be a mapping of name -> number")
    elif outcome == OUTCOME_NOT_MEASURED and metrics:
        errors.append("metrics: NOT_MEASURED receipts must not report candidate performance metrics")

    stack = raw.get("measured_against_stack")
    _validate_stack(stack, errors)
    _validate_falsification(raw.get("falsification_experiment"), outcome in MEASURED_OUTCOMES, errors)
    _validate_disclosure(raw.get("disclosure"), errors)

    # (1) provisional-until-E2E promotion rule.
    scope = raw.get("evidence_scope")
    if scope not in EVIDENCE_SCOPES:
        errors.append(f"evidence_scope: {scope!r} not in {sorted(EVIDENCE_SCOPES)}")
    promo = raw.get("promotion_status")
    e2e_confirms = _validate_e2e(raw.get("e2e_confirmation"), stack, errors)
    if promo not in PROMOTION_STATUSES:
        errors.append(f"promotion_status: {promo!r} not in {sorted(PROMOTION_STATUSES)}")
    elif outcome != OUTCOME_WIN:
        if promo != PROMO_NONE:
            errors.append(f"promotion_status: non-WIN outcome {outcome!r} must be 'none'")
    else:
        if promo == PROMO_NONE:
            errors.append("promotion_status: WIN must be 'provisional' or 'confirmed'")
        elif promo == PROMO_CONFIRMED and not (scope == SCOPE_E2E or e2e_confirms):
            errors.append(
                "promotion_status: microbench-only WIN is provisional until an E2E "
                "WIN on the same stack pin confirms it"
            )

    refs = raw.get("source_refs", [])
    if not isinstance(refs, (list, tuple)) or not all(isinstance(r, str) for r in refs):
        errors.append("source_refs: must be a list of strings")
    return errors


def parse_receipt(raw: Mapping[str, Any]) -> ArborReceipt:
    """Validate and build an :class:`ArborReceipt`; raise on any error."""
    errors = validate_receipt(raw)
    if errors:
        raise ReceiptValidationError(errors)
    stack = raw["measured_against_stack"]
    fals = raw.get("falsification_experiment")
    disc = raw["disclosure"]
    e2e = raw.get("e2e_confirmation")
    return ArborReceipt(
        receipt_id=raw["receipt_id"],
        candidate_id=raw["candidate_id"],
        outcome=raw["outcome"],
        failure_attribution=raw["failure_attribution"],
        measured_against_stack=StackPin(
            repo=stack["repo"], commit=stack["commit"], merged=stack["merged"], branch=stack.get("branch")
        ),
        falsification_experiment=(
            FalsificationExperiment(**{k: fals[k] for k in FALSIFICATION_FIELDS}) if fals else None
        ),
        evidence_scope=raw["evidence_scope"],
        promotion_status=raw["promotion_status"],
        disclosure=Disclosure(
            prefill_vs_decode=disc["prefill_vs_decode"],
            kv_precision=disc["kv_precision"],
            acceptance_source=disc["acceptance_source"],
            concurrency=disc["concurrency"],
            cadence_per_request_regression_rate=float(disc["cadence_per_request_regression_rate"]),
        ),
        e2e_confirmation=(
            E2EConfirmation(receipt_id=e2e["receipt_id"], outcome=e2e["outcome"], stack_commit=e2e["stack_commit"])
            if e2e
            else None
        ),
        failure_detail=raw.get("failure_detail"),
        metrics=dict(raw.get("metrics") or {}),
        source_refs=tuple(raw.get("source_refs", ())),
    )


# --------------------------------------------------------------------------- promotion


def confirm_with_e2e(micro: ArborReceipt, e2e: ArborReceipt) -> ArborReceipt:
    """Promote a provisional microbench WIN using an E2E WIN on the same merged stack pin."""
    problems = []
    if micro.outcome != OUTCOME_WIN or micro.promotion_status != PROMO_PROVISIONAL:
        problems.append("micro: must be a provisional WIN")
    if e2e.outcome != OUTCOME_WIN or e2e.evidence_scope != SCOPE_E2E:
        problems.append("e2e: must be an e2e-scope WIN")
    if micro.candidate_id != e2e.candidate_id:
        problems.append("e2e: candidate_id mismatch")
    if micro.measured_against_stack.commit != e2e.measured_against_stack.commit:
        problems.append("e2e: stack pin mismatch")
    if not e2e.measured_against_stack.merged:
        problems.append("e2e: stack pin must be merged")
    if problems:
        raise ReceiptValidationError(problems)
    return replace(
        micro,
        promotion_status=PROMO_CONFIRMED,
        e2e_confirmation=E2EConfirmation(
            receipt_id=e2e.receipt_id, outcome=e2e.outcome, stack_commit=e2e.measured_against_stack.commit
        ),
    )


def is_promotable(receipt: ArborReceipt) -> bool:
    """Only E2E-confirmed WINs on merged stacks may be promoted."""
    return (
        receipt.outcome == OUTCOME_WIN
        and receipt.promotion_status == PROMO_CONFIRMED
        and receipt.measured_against_stack.merged
        and not receipt.is_quarantined
    )


# --------------------------------------------------------------------------- ledger / bandit


def merged_only_evidence(receipts: Iterable[ArborReceipt]) -> list[ArborReceipt]:
    """Evidence-ledger filter: measured, merged-stack, non-quarantined receipts only."""
    return [
        r for r in receipts if r.is_measured and r.measured_against_stack.merged and not r.is_quarantined
    ]


@dataclass(frozen=True)
class BanditArm:
    """Beta-Bernoulli arm stats. ``not_measured`` is diagnostic only (never scored)."""

    wins: int = 0
    losses: int = 0
    neutrals: int = 0
    not_measured: int = 0

    @property
    def n_measured(self) -> int:
        return self.wins + self.losses + self.neutrals

    @property
    def score(self) -> float:
        """Posterior mean with a uniform prior; neutrals count as half-win."""
        return (self.wins + 0.5 * self.neutrals + 1.0) / (self.n_measured + 2.0)


def bandit_update(arm: BanditArm, receipt: ArborReceipt) -> BanditArm:
    """Apply a receipt to an arm. NOT_MEASURED is neutral: score is unchanged."""
    if receipt.outcome == OUTCOME_WIN:
        return replace(arm, wins=arm.wins + 1)
    if receipt.outcome == OUTCOME_LOSS:
        return replace(arm, losses=arm.losses + 1)
    if receipt.outcome == OUTCOME_NEUTRAL:
        return replace(arm, neutrals=arm.neutrals + 1)
    return replace(arm, not_measured=arm.not_measured + 1)


__all__ = [
    "ACCEPTANCE_SOURCES",
    "ATTRIBUTIONS",
    "DISCLOSURE_FIELDS",
    "KV_PRECISIONS",
    "OUTCOMES",
    "PREFILL_VS_DECODE",
    "QUARANTINED_SOURCES",
    "SCHEMA_ID",
    "ArborReceipt",
    "BanditArm",
    "Disclosure",
    "E2EConfirmation",
    "FalsificationExperiment",
    "ReceiptValidationError",
    "StackPin",
    "bandit_update",
    "confirm_with_e2e",
    "is_promotable",
    "merged_only_evidence",
    "parse_receipt",
    "validate_receipt",
]
