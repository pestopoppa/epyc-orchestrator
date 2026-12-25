"""DFly2.1 shared sparse-KV + selected-index drafter ownership/rollback spec.

Target exclusively owns committed sparse-KV pages and top-k index buffers; the
drafter reads them and writes only ephemeral scratch. Also holds the Strata
#7120 FMA-contraction parity guard. Original implementation; no third-party code.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field

import numpy as np

SPARSE_KEY_WINDOW = 2048


class SharedKVInvariantError(RuntimeError):
    """Fail-closed violation of shared-KV ownership/rollback invariants."""


class SharedSparseKVSpecStateMachine:
    def __init__(self, window: int = SPARSE_KEY_WINDOW) -> None:
        self.window = window
        self.committed_pages: list[int] = []
        self.committed_topk: list[tuple[int, ...]] = []
        self._scratch: list[tuple[int, tuple[int, ...]]] | None = None

    def snapshot(self) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
        return tuple(self.committed_pages), tuple(self.committed_topk)

    @property
    def scratch_len(self) -> int:
        return 0 if self._scratch is None else len(self._scratch)

    def drafter_write_committed(self, *_a: object) -> None:
        raise SharedKVInvariantError("drafter may not write committed sparse-KV/top-k")

    def begin_draft(self) -> None:
        if self._scratch is not None:
            raise SharedKVInvariantError("leaked scratch: previous draft unresolved")
        self._scratch = []

    def draft_step(self, page: int, topk: tuple[int, ...]) -> None:
        if self._scratch is None:
            raise SharedKVInvariantError("draft_step without begin_draft")
        if len(self._scratch) >= self.window:
            raise SharedKVInvariantError("scratch exceeds constant sparse-key window")
        self._scratch.append((page, tuple(topk)))

    def commit(self, accepted: int) -> int:
        """Atomically commit prefix [0..accepted); rest rolled back. 0 == full reject."""
        if self._scratch is None:
            raise SharedKVInvariantError("commit without draft")
        n = len(self._scratch)
        if not 0 <= accepted <= n:
            raise SharedKVInvariantError(f"non-contiguous/out-of-range accept {accepted} of {n}")
        prefix = self._scratch[:accepted]
        self.committed_pages.extend(p for p, _ in prefix)
        self.committed_topk.extend(t for _, t in prefix)
        self._scratch = None
        return accepted

    def rollback(self) -> None:
        if self._scratch is None:
            raise SharedKVInvariantError("rollback without draft")
        self._scratch = None

    def assert_no_leak(self) -> None:
        if self._scratch is not None:
            raise SharedKVInvariantError("leaked scratch")
        if len(self.committed_pages) != len(self.committed_topk):
            raise SharedKVInvariantError("page/index length divergence")


# --- Strata #7120: fma(a,b,c) != fl(fl(a*b)+c) logit divergence (1263/1263 vs 1150/1263) ---

def fma_f32(a: float, b: float, c: float) -> np.float32:
    """Exactly-rounded float32 fma (float64 product is exact for f32 inputs)."""
    exact = float(np.float32(a)) * float(np.float32(b))  # 48-bit mantissa: exact in f64
    return np.float32(exact + float(np.float32(c)))


def separate_mul_add_f32(a: float, b: float, c: float) -> np.float32:
    return np.float32(np.float32(np.float32(a) * np.float32(b)) + np.float32(c))


def check_fma_contraction_parity(cases: list[tuple[float, float, float]]) -> int:
    """Return count of diverging cases; raise if any (fail-closed)."""
    bad = [x for x in cases if struct.pack("f", fma_f32(*x)) != struct.pack("f", separate_mul_add_f32(*x))]
    if bad:
        raise SharedKVInvariantError(f"FMA vs mul+add divergence in {len(bad)}/{len(cases)} cases")
    return 0


_FP_FAST = re.compile(r"-ffp-contract=fast")
_FP_OFF = re.compile(r"-ffp-contract=(off|on)")
_FMAF = re.compile(r"\bfmaf?\s*\(")
_MULADD = re.compile(r"[\w\)\]]\s*\*\s*[\w\(\[.]+\s*\+\s*[\w\(]")


@dataclass
class FMAAudit:
    findings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings


def audit_fma_mul_add_source(source: str, compile_flags: str = "") -> FMAAudit:
    """Flag unguarded -ffp-contract=fast and mixed fmaf vs separate `*`+`+`."""
    a = FMAAudit()
    if _FP_FAST.search(compile_flags) or _FP_FAST.search(source):
        a.findings.append("unguarded -ffp-contract=fast")
    elif not _FP_OFF.search(compile_flags) and not _FP_OFF.search(source) and "FP_CONTRACT OFF" not in source:
        pass  # default contraction policy is compiler dependent; only 'fast' is flagged
    if _FMAF.search(source) and _MULADD.search(source):
        a.findings.append("mixed fmaf and separate mul+add")
    return a
