"""Offline strict-native phase coverage and independent E2E accuracy checks."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite


class SupportStatus(StrEnum):
    PASS = "PASS"
    DATA_MISSING = "data-missing"
    SDK_UNREPRESENTABLE = "SDK_UNREPRESENTABLE"


class AccuracyStatus(StrEnum):
    PASS = "PASS"
    DATA_MISSING = "data-missing"
    OUT_OF_TOLERANCE = "out-of-tolerance"


class Phase(StrEnum):
    PREFILL = "prefill"
    DECODE_START = "decode-start"
    DECODE_END = "decode-end"
    MIXED = "mixed"


class ServingRole(StrEnum):
    AGGREGATED = "agg"
    PREFILL = "prefill"
    DECODE = "decode"


_REQUIRED_PHASES = {
    ServingRole.AGGREGATED: tuple(Phase),
    ServingRole.PREFILL: (Phase.PREFILL,),
    ServingRole.DECODE: (Phase.DECODE_START, Phase.DECODE_END),
}


@dataclass(frozen=True)
class CellKey:
    """Use versioned model/backend and exact topology and workload identifiers."""

    model: str
    backend: str
    hardware: str
    topology: str
    workload: str
    concurrency: int
    role: ServingRole = ServingRole.AGGREGATED

    def __post_init__(self) -> None:
        identities = (self.model, self.backend, self.hardware, self.topology, self.workload)
        if any(not value.strip() for value in identities) or self.concurrency < 1:
            raise ValueError("An exact cell identity and positive concurrency are required")
        if self.role not in _REQUIRED_PHASES:
            raise ValueError("Unknown serving role")


@dataclass(frozen=True)
class Provenance:
    source_revision: str
    reproducer: str

    @property
    def complete(self) -> bool:
        return bool(self.source_revision.strip() and self.reproducer.strip())


@dataclass(frozen=True)
class PhaseProbe:
    elapsed_ms: float
    provenance: Provenance
    strict_native_op_level: bool

    @property
    def usable(self) -> bool:
        return (
            self.strict_native_op_level is True
            and self.provenance.complete
            and isfinite(self.elapsed_ms)
            and self.elapsed_ms > 0
        )


@dataclass(frozen=True)
class ServingMetrics:
    ttft_ms: float
    tpot_ms: float
    throughput_tokens_per_second: float

    def values(self) -> tuple[float, float, float]:
        return (self.ttft_ms, self.tpot_ms, self.throughput_tokens_per_second)


@dataclass(frozen=True)
class AccuracyPoint:
    trace_id: str
    measured: ServingMetrics
    predicted: ServingMetrics
    provenance: Provenance


@dataclass(frozen=True)
class CellEvidence:
    probes: Mapping[Phase, PhaseProbe] = field(default_factory=dict)
    sdk_unrepresentable: Provenance | None = None
    accuracy_points: tuple[AccuracyPoint, ...] = ()
    calibration_trace_ids: frozenset[str] | None = None


@dataclass(frozen=True)
class CellResult:
    support: SupportStatus
    missing_phases: tuple[Phase, ...]
    accuracy: AccuracyStatus
    max_relative_error: ServingMetrics | None = None

    @property
    def usable_for_prediction(self) -> bool:
        return self.support is SupportStatus.PASS and self.accuracy is AccuracyStatus.PASS


def _accuracy_errors(evidence: CellEvidence) -> ServingMetrics | None:
    if not evidence.accuracy_points or evidence.calibration_trace_ids is None:
        return None
    worst_errors = [0.0, 0.0, 0.0]
    trace_ids = set(evidence.calibration_trace_ids)
    for point in evidence.accuracy_points:
        if (
            not point.trace_id.strip()
            or point.trace_id in trace_ids
            or not point.provenance.complete
        ):
            return None
        trace_ids.add(point.trace_id)
        for index, (observed, predicted) in enumerate(
            zip(point.measured.values(), point.predicted.values(), strict=True)
        ):
            if not all(isfinite(value) and value > 0 for value in (observed, predicted)):
                return None
            worst_errors[index] = max(worst_errors[index], abs(predicted - observed) / observed)
    return ServingMetrics(*worst_errors)


def validate_matrix(
    cells: Iterable[CellKey],
    evidence: Mapping[CellKey, CellEvidence],
    *,
    max_relative_error: float,
) -> dict[CellKey, CellResult]:
    """Classify every requested cell using exact matches and a declared error tolerance."""
    if not isfinite(max_relative_error) or max_relative_error < 0:
        raise ValueError("Accuracy tolerance must be finite and nonnegative")
    results = {}
    for cell in cells:
        cell_evidence = evidence.get(cell, CellEvidence())
        missing = tuple(
            phase
            for phase in _REQUIRED_PHASES[cell.role]
            if phase not in cell_evidence.probes or not cell_evidence.probes[phase].usable
        )
        sdk_limit = cell_evidence.sdk_unrepresentable
        if sdk_limit is not None:
            support = (
                SupportStatus.SDK_UNREPRESENTABLE
                if sdk_limit.complete
                else SupportStatus.DATA_MISSING
            )
        else:
            support = SupportStatus.DATA_MISSING if missing else SupportStatus.PASS
        errors = _accuracy_errors(cell_evidence)
        accuracy = AccuracyStatus.DATA_MISSING
        if errors is not None:
            accuracy = (
                AccuracyStatus.PASS
                if max(errors.values()) <= max_relative_error
                else AccuracyStatus.OUT_OF_TOLERANCE
            )
        results[cell] = CellResult(support, missing, accuracy, errors)
    return results


# Intake 4524/4526/4552 define local target probes, with measurements deferred.
EPYC_MI210_PROBE_CELLS = tuple(
    CellKey(model, backend, hardware, topology, "phase-coverage (planned)", concurrency=1)
    for model in ("Qwen3.5-9B", "Qwen3.5-27B")
    for backend, hardware, topology in (
        ("llama-server CPU (planned)", "EPYC 9655", "NPS4, DDR5-5600"),
        ("llama-server HIP (planned)", "MI210 gfx90a", "2 devices, per-device KV allocation"),
    )
)
