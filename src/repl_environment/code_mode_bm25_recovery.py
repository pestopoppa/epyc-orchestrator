"""Opt-in Code Mode helpers: field-weighted BM25 tool ranking and durable REPL checkpoints.

Pure stdlib, deterministic, no I/O. Nothing here is wired into the live REPL by default.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_TOK = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower().replace("_", " "))


class FieldWeightedBM25ToolSelector:
    """BM25F-style ranking: name > description > param schema (default 3.0 > 1.5 > 1.0)."""

    def __init__(self, tools: Sequence[Mapping[str, Any]], *, name_weight: float = 3.0,
                 description_weight: float = 1.5, param_schema_weight: float = 1.0,
                 k1: float = 1.2, b: float = 0.75) -> None:
        if not name_weight > description_weight > param_schema_weight > 0:
            raise ValueError("require name_weight > description_weight > param_schema_weight > 0")
        self.k1, self.b = k1, b
        self.names: list[str] = []
        self._tf: list[Counter[str]] = []
        self._len: list[float] = []
        for t in tools:
            tf: Counter[str] = Counter()
            schema = t.get("parameters") or t.get("input_schema") or t.get("schema") or {}
            fields = ((str(t.get("name", "")), name_weight), (str(t.get("description", "")), description_weight),
                      (json.dumps(schema, sort_keys=True, default=str), param_schema_weight))
            for text, w in fields:
                for tok in _tokens(text):
                    tf[tok] += w
            self.names.append(str(t.get("name", "")))
            self._tf.append(tf)
            self._len.append(sum(tf.values()))
        n = len(self._tf)
        self._avg = (sum(self._len) / n) if n else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        self._idf = {tok: math.log(1 + (n - c + 0.5) / (c + 0.5)) for tok, c in df.items()}

    def scores(self, query: str) -> dict[str, float]:
        q = _tokens(query)
        out: dict[str, float] = {}
        for name, tf, ln in zip(self.names, self._tf, self._len):
            s = 0.0
            for tok in q:
                f = tf.get(tok, 0.0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * ln / (self._avg or 1.0))
                    s += self._idf[tok] * f * (self.k1 + 1) / norm
            out[name] = s
        return out

    def rank(self, query: str, k: int = 8) -> list[str]:
        sc = self.scores(query)
        order = sorted(sc, key=lambda n: (-sc[n], n))
        return [n for n in order if sc[n] > 0][: max(1, int(k))]


# --- durable REPL checkpoint ------------------------------------------------------------------
class CheckpointError(ValueError):
    """Raised (fail-closed) for corrupted, tampered, or unserializable checkpoints."""


@dataclass(frozen=True)
class ReplCheckpointEnvelope:
    locals: dict[str, Any]
    step_cursor: int
    tool_call_history: list[dict[str, Any]] = field(default_factory=list)
    pending_continuations: list[dict[str, Any]] = field(default_factory=list)
    version: int = 1
    digest: str = ""

    def _body(self) -> dict[str, Any]:
        return {"version": self.version, "locals": self.locals, "step_cursor": self.step_cursor,
                "tool_call_history": self.tool_call_history,
                "pending_continuations": self.pending_continuations}

    def to_json(self) -> str:
        return json.dumps({**self._body(), "digest": self.digest}, sort_keys=True)


def _canon(body: Mapping[str, Any]) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)


def suspend_repl_state(locals_: Mapping[str, Any], step_cursor: int,
                       tool_call_history: Sequence[Mapping[str, Any]] = (),
                       pending_continuations: Sequence[Mapping[str, Any]] = ()) -> str:
    """Serialise in-flight state; non-JSON-serializable locals are skipped (listed in ``_skipped``)."""
    keep: dict[str, Any] = {}
    skipped: list[str] = []
    for k in sorted(locals_):
        try:
            json.dumps(locals_[k], allow_nan=False)
            keep[k] = locals_[k]
        except (TypeError, ValueError):
            skipped.append(k)
    if skipped:
        keep["_skipped"] = skipped
    env = ReplCheckpointEnvelope(keep, int(step_cursor), [dict(x) for x in tool_call_history],
                                 [dict(x) for x in pending_continuations])
    digest = hashlib.sha256(_canon(env._body()).encode()).hexdigest()
    return ReplCheckpointEnvelope(**{**env.__dict__, "digest": digest}).to_json()


def resume_repl_state(payload: str) -> ReplCheckpointEnvelope:
    try:
        d = json.loads(payload)
        digest = d.pop("digest")
        if hashlib.sha256(_canon(d).encode()).hexdigest() != digest:
            raise CheckpointError("checkpoint digest mismatch")
        return ReplCheckpointEnvelope(d["locals"], d["step_cursor"], d["tool_call_history"],
                                      d["pending_continuations"], d["version"], digest)
    except CheckpointError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise CheckpointError(f"corrupt checkpoint: {e}") from e
