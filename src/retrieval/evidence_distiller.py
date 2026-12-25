"""UTM-V4 answer-time evidence distiller (bounded budget, source-ID citing).

Deterministic extractive distillation of retrieved evidence chunks under a hard
token budget (1024 / 2048). Every kept sentence carries a ``[src:<id>]`` tag and
the result carries a ``source_ids`` map with raw-source recovery pointers. An
optional LLM callback may replace the extractor (live UTM-V6 A/B); its output is
always re-verified, ungrounded IDs are stripped, and the budget is re-enforced.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

BUDGETS = (1024, 2048)
DEFAULT_BUDGET = 1024
_SRC_RE = re.compile(r"\[src:([^\]\s]+)\]")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# callback(records, query, budget_tokens) -> distilled text containing [src:<id>] tags
DistillerCallback = Callable[[Sequence[Mapping[str, Any]], str, int], str]


def count_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def _truncate(text: str, budget: int) -> str:
    out, used = [], 0
    for line in text.splitlines():
        n = count_tokens(line)
        if used + n > budget:
            break
        out.append(line)
        used += n
    return "\n".join(out)


@dataclass
class DistilledEvidence:
    text: str
    source_ids: dict[str, dict[str, Any]]
    token_count: int
    budget: int
    telemetry: dict[str, Any] = field(default_factory=dict)


def cited_ids(text: str) -> list[str]:
    return _SRC_RE.findall(text)


def verify_recoverability(text: str, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check every cited ID maps to an input record. ``rate`` is 1.0 iff all do."""
    valid = {str(r["source_id"]) for r in records}
    cited = cited_ids(text)
    bad = sorted({c for c in cited if c not in valid})
    ok = len(cited) - sum(1 for c in cited if c in bad)
    return {
        "citations": len(cited),
        "recoverable": ok,
        "ungrounded": bad,
        "rate": 1.0 if not cited else ok / len(cited),
    }


def strip_ungrounded(text: str, records: Sequence[Mapping[str, Any]]) -> str:
    """Remove fabricated ``[src:...]`` tags; drop lines left with no grounded citation."""
    valid = {str(r["source_id"]) for r in records}
    lines = []
    for line in text.splitlines():
        ids = cited_ids(line)
        if ids and not any(i in valid for i in ids):
            continue
        lines.append(_SRC_RE.sub(lambda m: m.group(0) if m.group(1) in valid else "", line).rstrip())
    return "\n".join(ln for ln in lines if ln.strip())


def _terms(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"\w+", text) if len(t) > 2}


def distill(
    records: Sequence[Mapping[str, Any]],
    query: str = "",
    budget: int = DEFAULT_BUDGET,
    callback: DistillerCallback | None = None,
) -> DistilledEvidence:
    """Distill ``records`` ({source_id, text, [pointer]}) within ``budget`` tokens."""
    if budget <= 0:
        raise ValueError("budget must be positive")
    pointers = {
        str(r["source_id"]): {"pointer": r.get("pointer") or str(r["source_id"]), "record_index": i}
        for i, r in enumerate(records)
    }
    mode = "deterministic"
    text = ""
    if callback is not None:
        try:
            text = strip_ungrounded(callback(records, query, budget) or "", records)
            text = _truncate(text, budget)
            mode = "callback"
        except Exception:  # noqa: BLE001 - hook failure falls back to offline extraction
            text = ""
        if not text.strip():
            mode = "deterministic"
    if mode == "deterministic":
        qt = _terms(query)
        cands = []
        for ri, r in enumerate(records):
            for si, sent in enumerate(s.strip() for s in _SENT_RE.split(str(r.get("text", "")))):
                if sent:
                    cands.append((-len(qt & _terms(sent)), ri, si, str(r["source_id"]), sent))
        cands.sort()
        chosen, used = [], 0
        for _, ri, si, sid, sent in cands:
            line = f"[src:{sid}] {sent}"
            n = count_tokens(line)
            if used + n > budget:
                continue
            chosen.append((ri, si, line))
            used += n
        text = "\n".join(line for _, _, line in sorted(chosen))
    rep = verify_recoverability(text, records)
    used_ids = sorted(set(cited_ids(text)))
    return DistilledEvidence(
        text=text,
        source_ids={i: pointers[i] for i in used_ids},
        token_count=count_tokens(text),
        budget=budget,
        telemetry={
            "mode": mode,
            "input_tokens": sum(count_tokens(str(r.get("text", ""))) for r in records),
            "citations": rep["citations"],
            "recoverability": rep["rate"],
            "records_in": len(records),
            "records_cited": len(used_ids),
        },
    )


def distill_retrieval_results(
    results: list[dict[str, Any]],
    query: str,
    budget: int | None = None,
    callback: DistillerCallback | None = None,
) -> list[dict[str, Any]]:
    """Memory-read hook: flag-gated; returns ``results`` untouched when OFF/empty."""
    from src.features import features

    if not results or not features().answer_evidence_distiller:
        return results
    import os

    b = budget or int(os.environ.get("ORCHESTRATOR_ANSWER_EVIDENCE_BUDGET", DEFAULT_BUDGET))
    records = [
        {
            "source_id": f"{r.get('file')}#{r.get('line_range', ('', ''))[0]}-{r.get('line_range', ('', ''))[1]}",
            "text": r.get("snippet", ""),
            "pointer": r.get("file"),
        }
        for r in results
    ]
    d = distill(records, query, b, callback)
    out = []
    for item, rec in zip(results, records):
        lines = [ln for ln in d.text.splitlines() if ln.startswith(f"[src:{rec['source_id']}]")]
        if not lines:
            continue
        new = dict(item)
        new["snippet"] = "\n".join(lines)
        new["source_id"] = rec["source_id"]
        out.append(new)
    if out:
        out[0]["evidence_distill"] = {**d.telemetry, "budget": b, "token_count": d.token_count,
                                      "source_ids": d.source_ids}
    return out
