"""Fail-closed typed-decision Jev adapter + advisory standing-filter shadow monitor.

Advisory only: the monitor never returns routing actions. Any malformed, partial,
identity-mismatched or out-of-order record yields a rejection (fail closed).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

POLARITIES = ("higher_is_alert", "lower_is_alert")


@dataclass(frozen=True)
class TypedDecision:
    seq: int
    frame_id: str
    model_id: str
    checkpoint: str
    scores: dict[str, float]


@dataclass(frozen=True)
class Rejection:
    reason: str
    raw_seq: Any = None


class JevAdapter:
    def __init__(self, model_id: str, checkpoint: str, candidates: tuple[str, ...], polarity: str):
        if polarity not in POLARITIES:
            raise ValueError("unknown polarity")
        self.model_id, self.checkpoint = model_id, checkpoint
        self.candidates, self.polarity = tuple(candidates), polarity

    def parse(self, raw: str | bytes | dict) -> TypedDecision | Rejection:
        try:
            rec = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        except (ValueError, UnicodeDecodeError):
            return Rejection("malformed_json")
        if not isinstance(rec, dict):
            return Rejection("not_object")
        seq = rec.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            return Rejection("bad_seq")
        if rec.get("model_id") != self.model_id or rec.get("checkpoint") != self.checkpoint:
            return Rejection("identity_mismatch", seq)
        if rec.get("polarity") != self.polarity:
            return Rejection("polarity_mismatch", seq)
        part = rec.get("part")  # partial-frame protocol: {"idx":i,"total":n}
        if part is not None:
            return Rejection("partial_frame", seq)
        fid, scores = rec.get("frame_id"), rec.get("scores")
        if not isinstance(fid, str) or not fid or not isinstance(scores, dict):
            return Rejection("missing_fields", seq)
        if set(scores) != set(self.candidates):
            return Rejection("candidate_mismatch", seq)
        clean: dict[str, float] = {}
        for k, v in scores.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                return Rejection("bad_score", seq)
            clean[k] = float(v)
        return TypedDecision(seq, fid, self.model_id, self.checkpoint, clean)


@dataclass
class StandingFilterMonitor:
    adapter: JevAdapter
    candidate: str
    threshold: float
    cursor: int = -1  # last committed seq
    alerts: list[int] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)
    halted: bool = False
    advisory: bool = True

    def _alert(self, d: TypedDecision) -> bool:
        s = d.scores[self.candidate]
        return s >= self.threshold if self.adapter.polarity == "higher_is_alert" else s <= self.threshold

    def feed(self, raw: Any) -> None:
        if self.halted:
            return
        d = self.adapter.parse(raw)
        if isinstance(d, Rejection):
            self.rejections.append(d)
            self.halted = True  # fail closed: stop emitting until operator reset
            return
        if d.seq <= self.cursor:  # crash-replay duplicate: idempotent skip
            return
        if d.seq != self.cursor + 1:
            self.rejections.append(Rejection("seq_gap", d.seq))
            self.halted = True
            return
        if self._alert(d):
            self.alerts.append(d.seq)
        self.cursor = d.seq

    def replay(self, stream: Iterable[Any]) -> "StandingFilterMonitor":
        for r in stream:
            self.feed(r)
        return self
