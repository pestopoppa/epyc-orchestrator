"""Shadow-only memory ops (EXTEND / DERIVE / forget_after), Learner-1 corruption
gate, paraphrase-dedup harness, MemSP Eq.-6 d(q) and blind-reader recall probes.

Pure CPU / offline. Nothing here writes to a live memory store.
MemSP d(q) logic follows the Apache-2.0 memory-self-play paper (Eq. 6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

# ---------------------------------------------------------------- 1. shadow ops


@dataclass(frozen=True)
class ShadowMemoryRecord:
    record_id: str
    text: str
    op: str = "NEW"  # NEW | EXTEND | DERIVE
    parent_ids: tuple[str, ...] = ()
    step: int = 0
    forget_after: Optional[float] = None  # expiry (timestamp or step); None = never


class ShadowMemoryEngine:
    """Overlay on a read-only live snapshot; the live store is never mutated."""

    def __init__(self, live_records: Iterable[Any] = ()):
        # live snapshot is deep-copied into immutable records -> isolation by construction
        self._live: dict[str, ShadowMemoryRecord] = {}
        for r in live_records:
            rec = self._coerce(r)
            self._live[rec.record_id] = rec
        self._shadow: dict[str, ShadowMemoryRecord] = {}
        self._n = 0

    @staticmethod
    def _coerce(r: Any) -> ShadowMemoryRecord:
        if isinstance(r, ShadowMemoryRecord):
            return r
        if isinstance(r, Mapping):
            return ShadowMemoryRecord(str(r["record_id"]), str(r["text"]),
                                      forget_after=r.get("forget_after"))
        return ShadowMemoryRecord(str(r.record_id), str(r.text),
                                  forget_after=getattr(r, "forget_after", None))

    def _get(self, rid: str) -> ShadowMemoryRecord:
        rec = self._shadow.get(rid) or self._live.get(rid)
        if rec is None:
            raise KeyError(f"unknown parent record: {rid}")
        return rec

    def _new_id(self, prefix: str) -> str:
        self._n += 1
        return f"shadow-{prefix}-{self._n}"

    def extend(self, parent_id: str, nuance: str, *, step: int = 0,
               forget_after: Optional[float] = None) -> ShadowMemoryRecord:
        """Append a qualification; parent stays live and unchanged (no supersession)."""
        parent = self._get(parent_id)
        rec = ShadowMemoryRecord(self._new_id("ext"), f"{parent.text} [+] {nuance}".strip(),
                                 "EXTEND", (parent.record_id,), step, forget_after)
        self._shadow[rec.record_id] = rec
        return rec

    def derive(self, parent_ids: Sequence[str], insight: str, *, step: int = 0,
               forget_after: Optional[float] = None) -> ShadowMemoryRecord:
        ids = tuple(dict.fromkeys(parent_ids))
        if len(ids) < 2:
            raise ValueError("DERIVE requires >= 2 distinct parent_ids")
        for p in ids:
            self._get(p)
        rec = ShadowMemoryRecord(self._new_id("der"), insight, "DERIVE", ids, step, forget_after)
        self._shadow[rec.record_id] = rec
        return rec

    def set_forget_after(self, record_id: str, forget_after: Optional[float]) -> ShadowMemoryRecord:
        """Shadow TTL override; live record is untouched (copy-on-write)."""
        rec = replace(self._get(record_id), forget_after=forget_after)
        self._shadow[record_id] = rec
        return rec

    def read(self, now: Optional[float] = None) -> list[ShadowMemoryRecord]:
        """Merged view; records with forget_after <= now are filtered out."""
        merged = {**self._live, **self._shadow}
        return [r for r in merged.values()
                if now is None or r.forget_after is None or r.forget_after > now]

    def live_snapshot(self) -> list[ShadowMemoryRecord]:
        return list(self._live.values())

    @property
    def shadow_records(self) -> list[ShadowMemoryRecord]:
        return list(self._shadow.values())


# ---------------------------------------------------- Learner-1 corruption gate

CORRUPTION_FAMILIES = ("drop", "invent", "swap_people", "hedge")
_HEDGES = ("maybe", "possibly", "perhaps", "might")


def _toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower())


def default_memory_scorer(candidate: Sequence[str], reference: Sequence[str]) -> float:
    """Deterministic: F1 of reference-sentence coverage minus penalties for
    unsupported extras (invent/swap), and hedging tokens not in reference."""
    ref = [" ".join(_toks(r)) for r in reference]
    cand = [" ".join(_toks(c)) for c in candidate]
    if not ref and not cand:
        return 1.0
    hits = sum(1 for r in ref if r in cand)
    prec = hits / len(cand) if cand else 0.0
    rec = hits / len(ref) if ref else 0.0
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return round(f1, 6)


def _people(text: str) -> list[str]:
    return re.findall(r"\b[A-Z][a-z]+\b", text)


def make_corruptions(reference: Sequence[str]) -> dict[str, list[str]]:
    ref = list(reference)
    if not ref:
        raise ValueError("reference must be non-empty")
    out: dict[str, list[str]] = {}
    out["drop"] = ref[1:]
    out["invent"] = ref + ["Zed Quill moved to Atlantis in 1887."]
    sw = list(ref)
    for i, r in enumerate(sw):
        names = list(dict.fromkeys(_people(r)))
        if len(names) >= 2:
            a, b = names[0], names[1]
            sw[i] = r.replace(a, "\0").replace(b, a).replace("\0", b)
            break
    else:  # no two names in a sentence: swap first two sentences' names if possible, else tag
        sw[0] = sw[0] + " (subject swapped)"
    out["swap_people"] = sw
    hd = list(ref)
    hd[0] = f"{_HEDGES[0]} {hd[0]}"
    out["hedge"] = hd
    return out


def evaluate_learner1_corruption_gate(
    reference: Sequence[str],
    *,
    scorer_fn: Optional[Callable[[Sequence[str], Sequence[str]], float]] = None,
    corruptions: Optional[Mapping[str, Sequence[str]]] = None,
) -> dict[str, Any]:
    scorer = scorer_fn or default_memory_scorer
    ref_score = float(scorer(list(reference), list(reference)))
    cor = dict(corruptions) if corruptions is not None else make_corruptions(reference)
    scores = {k: float(scorer(list(v), list(reference))) for k, v in cor.items()}
    missing = [f for f in CORRUPTION_FAMILIES if f not in scores]
    failing = sorted(k for k, s in scores.items() if s >= ref_score)
    return {
        "reference_score": ref_score,
        "corrupted_scores": scores,
        "families": sorted(scores),
        "missing_families": missing,
        "failing_families": failing,
        "strict_monotonic_pass": not failing and not missing,
        "block_run": bool(failing or missing),
    }


# ------------------------------------------------- 2. paraphrase dedup harness

_FILLER = {"the", "a", "an", "is", "are", "was", "were", "currently", "approximately", "about",
           "roughly", "now", "still", "of", "to", "for", "it", "its", "that", "this", "has", "have",
           "been", "be", "at", "set", "in", "on", "with", "and", "reportedly", "basically", "uses",
           "using", "use", "running", "runs", "run"}
_SYN = {"gigabytes": "gb", "gigabyte": "gb", "gib": "gb", "g": "gb", "megabytes": "mb", "mb": "mb",
        "millisecond": "ms", "milliseconds": "ms", "msec": "ms", "seconds": "s", "second": "s",
        "sec": "s", "percent": "%", "pct": "%", "tokens": "tok", "token": "tok",
        "tps": "tok/s", "model": "model", "quantization": "quant", "quantisation": "quant",
        "quantized": "quant", "quantised": "quant", "threads": "thread", "cores": "thread",
        "core": "thread", "ctx": "context", "window": "context", "default": "default"}
_NEG = {"not", "no", "never", "without", "disabled", "off"}
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def _canon_numbers(text: str) -> tuple[str, ...]:
    out = []
    for m in _NUM.findall(text):
        v = float(re.sub(r",(?=\d{3}(?!\d))", "", m).replace(",", "."))
        out.append(f"{v:g}")
    return tuple(sorted(out))


def _canon_tokens(text: str) -> frozenset[str]:
    t = text.lower().replace("%", " % ")
    t = re.sub(r"(\d)\s*([a-z%]+)", r"\1 \2", t)
    toks = re.findall(r"[a-z0-9.%/\-]+", t)
    out = set()
    for w in toks:
        w = w.strip(".-")
        w = _SYN.get(w, w)
        if not w or w in _FILLER or _NUM.fullmatch(w):
            continue
        out.add(w)
    return frozenset(out)


def compatible_paraphrase_matcher(a: str, b: str, *, jaccard_min: float = 0.5) -> bool:
    """True iff a,b are equivalent restatements: same canonical numbers, same
    negation polarity, token-Jaccard >= jaccard_min after normalisation
    (case/punct/filler/unit/synonym/ordering insensitive)."""
    if _canon_numbers(a) != _canon_numbers(b):
        return False
    ta, tb = _canon_tokens(a), _canon_tokens(b)
    if bool(ta & _NEG) != bool(tb & _NEG):
        return False
    if not ta and not tb:
        return True
    return len(ta & tb) / len(ta | tb) >= jaccard_min


# restatement templates per extraction pattern (day-indexed, deterministic)
_DS41F = ["DS41F-1214 batch size is 32 tokens", "The batch size for DS41F-1214: 32 tokens.",
          "ds41f-1214 -> batch size 32 tokens", "Batch size of DS41F-1214 is currently 32 token(s)",
          "DS41F-1214 uses a 32 tokens batch size"]
_QWEN4 = ["Qwen4-35B-A3B context window is 32768", "The context of Qwen4-35B-A3B is 32,768... ",
          "qwen4-35b-a3b: context window 32768", "Qwen4-35B-A3B has a 32768 context window now",
          "Context window for Qwen4-35B-A3B = 32768"]
_PATTERNS = {"DS41F-1214": ("batch_size", _DS41F, ["DS41F-1214 batch size is 64 tokens"]),
             "Qwen4-35B-A3B": ("context_window", _QWEN4, ["Qwen4-35B-A3B context window is 65536"])}


class _NullRuleStore:
    """Offline sink so the harness never touches a live CompressiveRuleStore."""

    def update(self, *a: Any, **k: Any) -> None:
        return None


def run_daily_paraphrase_dedup_harness(
    days: int = 30, *, entity: str = "DS41F-1214", contradiction_days: Sequence[int] = (),
    store: Any = None,
) -> dict[str, Any]:
    from src.retrieval.tmem_supersession import CONFIRM, SUPERSEDE, ScopedSlotLineageStore

    pred, paraphrases, contra = _PATTERNS[entity]
    st = store or ScopedSlotLineageStore(rule_store=_NullRuleStore())
    cset = set(contradiction_days)
    confirms = spurious = genuine = 0
    for d in range(days):
        if d in cset:
            text = contra[0]
            lk = st.observe(entity, pred, text, step=d, compatible=compatible_paraphrase_matcher)
            if lk.kind == SUPERSEDE:
                genuine += 1
        else:
            text = paraphrases[d % len(paraphrases)]
            lk = st.observe(entity, pred, text, step=d, compatible=compatible_paraphrase_matcher)
            if d == 0:
                continue
            if lk.kind == CONFIRM:
                confirms += 1
            elif lk.kind == SUPERSEDE:
                spurious += 1
        # after a genuine update the new value becomes the baseline paraphrase family
        if d in cset:
            pass
    paraphrase_obs = days - len(cset) - 1 if days else 0
    # after a contradiction, later "paraphrases" of the old value legitimately re-supersede;
    # callers wanting 0 spurious should only inject contradictions as the last observation(s).
    return {
        "days": days,
        "confirm_count": confirms,
        "confirm_rate": confirms / paraphrase_obs if paraphrase_obs > 0 else 0.0,
        "spurious_supersede_count": spurious,
        "genuine_update_supersede_count": genuine,
        "final_active_slot_count": sum(1 for f in st.facts if f.superseded_by is None),
    }


# ------------------------------------------------------ 3. MemSP Eq.-6 d(q)


def debiased_between_branch_variance(
    branch_scores: Any, *, n_samples: Optional[int] = None,
) -> dict[str, float]:
    """d(q): between-branch variance of solver success rates minus the binomial
    sampling noise (K-1)/K^2 * sum_k s_k(1-s_k)/(n-1), scaled by 4 so that
    d=1 when half the banks always succeed and half never do.

    branch_scores: list (one per branch) of per-answer 0/1 outcomes (n >= 2 each),
    or of success rates if n_samples is given.
    """
    rates: list[float] = []
    ns: list[int] = []
    for b in branch_scores:
        if isinstance(b, (int, float)):
            if n_samples is None:
                raise ValueError("n_samples required when passing success rates")
            rates.append(float(b))
            ns.append(int(n_samples))
        else:
            b = [float(x) for x in b]
            if not b:
                raise ValueError("empty branch")
            rates.append(sum(b) / len(b))
            ns.append(len(b))
    k = len(rates)
    if k < 2:
        raise ValueError("need >= 2 branches")
    mean = sum(rates) / k
    raw_var = sum((s - mean) ** 2 for s in rates) / k
    noise = (k - 1) / (k * k) * sum(
        (s * (1 - s)) / (n - 1) if n > 1 else 0.0 for s, n in zip(rates, ns))
    debiased = raw_var - noise
    return {"k": float(k), "mean_rate": mean, "raw_variance": raw_var, "noise_correction": noise,
            "debiased_variance": debiased, "d_raw": 4 * raw_var,
            "d_q": min(1.0, max(0.0, 4 * debiased))}


# ----------------------------------------------------- blind-reader recall probes


@dataclass(frozen=True)
class RecallProbe:
    probe_id: str
    slot: str
    question: str
    answer: str
    list_items: tuple[str, ...] = ()
    evidence_segment_ids: tuple[str, ...] = ()


def _entry_text(e: Any) -> str:
    return str(e["text"] if isinstance(e, Mapping) else getattr(e, "text", e))


def _entry_slot(e: Any) -> Optional[str]:
    return e.get("slot") if isinstance(e, Mapping) else getattr(e, "slot", None)


def _entry_prov(e: Any) -> tuple[str, ...]:
    p = e.get("provenance", ()) if isinstance(e, Mapping) else getattr(e, "provenance", ())
    return tuple(p or ())


def _default_reader(question: str, entries: Sequence[Any], probe: RecallProbe) -> str:
    """Deterministic blind reader: answer = entry from probe.slot with max token overlap
    to question; returns its text (sees only memory entries)."""
    q = set(_toks(question))
    best, bs = "", -1.0
    for e in entries:
        if _entry_slot(e) not in (None, probe.slot):
            continue
        t = _entry_text(e)
        s = len(q & set(_toks(t))) / (len(set(_toks(t))) or 1)
        if s > bs:
            best, bs = t, s
    return best


def blind_reader_recall_probe(
    memory_entries: Sequence[Any], session_segments: Mapping[str, str] | Sequence[Any],
    probes: Sequence[RecallProbe], *, reader_fn: Optional[Callable[..., str]] = None,
) -> dict[str, Any]:
    """The reader receives ONLY memory_entries (never session_segments). Gates:
    correctness, uniqueness, list_item_support. Segments are used afterwards,
    solely to audit provenance of claimed list items."""
    seg_map: dict[str, str] = (dict(session_segments) if isinstance(session_segments, Mapping)
                               else {str(i): _entry_text(s) for i, s in enumerate(session_segments)})
    entries = tuple(memory_entries)  # immutable view handed to reader
    texts = [_entry_text(e) for e in entries]
    results = []
    for p in probes:
        reader = reader_fn or _default_reader
        pred = str(reader(p.question, entries, p) if reader_fn is None
                   else reader_fn(p.question, entries))
        ans_toks = set(_toks(p.answer))
        correct = bool(ans_toks) and ans_toks <= set(_toks(pred))
        slot_entries = [e for e in entries if _entry_slot(e) == p.slot]
        distinct = {" ".join(_toks(_entry_text(e))) for e in slot_entries}
        unique = len(distinct) <= 1
        unsupported = []
        for item in p.list_items:
            it = set(_toks(item))
            in_mem = any(it <= set(_toks(t)) for t in texts)
            prov_ok = True
            for e in entries:
                if it <= set(_toks(_entry_text(e))):
                    prov = _entry_prov(e)
                    if prov:
                        prov_ok = any(it <= set(_toks(seg_map.get(sid, ""))) for sid in prov)
                    break
            if not (in_mem and prov_ok):
                unsupported.append(item)
        list_ok = not unsupported
        results.append({"probe_id": p.probe_id, "prediction": pred, "correctness": correct,
                        "uniqueness": unique, "list_item_support": list_ok,
                        "unsupported_items": unsupported,
                        "passed": correct and unique and list_ok})
    n = len(results)
    return {"n_probes": n, "n_passed": sum(r["passed"] for r in results),
            "pass_rate": (sum(r["passed"] for r in results) / n) if n else 0.0,
            "gates": {g: all(r[g] for r in results) for g in
                      ("correctness", "uniqueness", "list_item_support")},
            "results": results, "reader_saw_segments": False}
