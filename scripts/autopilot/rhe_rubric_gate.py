"""AP-RHE rubric gate + trigger audit (default-OFF via ``AUTOPILOT_RHE_RUBRIC_GATE``).

Pure/offline helpers: outcome-free behavioral rubrics with many-to-many realization links and top-k
retrieval (TF-IDF cosine; optional locally-cached MiniLM, never downloaded), a pre-evaluation
generalization content gate, an inert-flag trigger audit, held-out repeat-band promotion check,
R3 winner-base merge manifest and an offline journal replay.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

RHE_GATE_ENV = "AUTOPILOT_RHE_RUBRIC_GATE"
RUBRIC_FIELDS = ("rubric_id", "behavior_requirement", "applicability", "boundary", "evidence_refs")
DEFAULT_K = 3


def rhe_gate_on() -> bool:
    return str(os.environ.get(RHE_GATE_ENV, "0")).strip().lower() in {"1", "true", "yes", "on"}


# ---- (a) rubric records, M:N links, retrieval ---------------------------------------------------------
_OUTCOME_WORDS = re.compile(r"\b(?:accepted|rejected|passed|failed|score[sd]?|pass@\d|improved|regress\w*)\b", re.I)


def make_rubric(rubric_id: str, behavior_requirement: str, applicability: str = "",
                boundary: str = "", evidence_refs: Iterable[str] = ()) -> dict[str, Any]:
    """Structured rubric; outcome-free: outcome words in the requirement raise ValueError."""
    if not str(rubric_id).strip() or not str(behavior_requirement).strip():
        raise ValueError("rubric_id and behavior_requirement are required")
    if _OUTCOME_WORDS.search(behavior_requirement):
        raise ValueError("behavior_requirement must be outcome-free")
    return {
        "rubric_id": str(rubric_id),
        "behavior_requirement": str(behavior_requirement),
        "applicability": str(applicability),
        "boundary": str(boundary),
        "evidence_refs": [str(e) for e in evidence_refs],
    }


def validate_rubric(rec: Mapping[str, Any]) -> list[str]:
    errs = [f"missing:{f}" for f in RUBRIC_FIELDS if f not in rec]
    if isinstance(rec.get("evidence_refs"), (str, bytes)):
        errs.append("evidence_refs:not_list")
    return errs


class RubricStore:
    """In-memory rubric store with many-to-many links to accepted/rejected realization ids."""

    def __init__(self) -> None:
        self.rubrics: dict[str, dict[str, Any]] = {}
        self._links: dict[str, dict[str, set[str]]] = {}  # rubric_id -> {"accepted": set, "rejected": set}

    def add(self, rubric: Mapping[str, Any]) -> None:
        errs = validate_rubric(rubric)
        if errs:
            raise ValueError(",".join(errs))
        rid = str(rubric["rubric_id"])
        self.rubrics[rid] = dict(rubric)
        self._links.setdefault(rid, {"accepted": set(), "rejected": set()})

    def link(self, rubric_id: str, realization_id: str, outcome: str) -> None:
        if outcome not in ("accepted", "rejected"):
            raise ValueError("outcome must be accepted|rejected")
        if rubric_id not in self.rubrics:
            raise KeyError(rubric_id)
        self._links[rubric_id][outcome].add(str(realization_id))

    def realizations(self, rubric_id: str) -> dict[str, list[str]]:
        L = self._links.get(rubric_id, {"accepted": set(), "rejected": set()})
        return {k: sorted(v) for k, v in L.items()}

    def rubrics_for(self, realization_id: str) -> list[str]:
        return sorted(r for r, L in self._links.items() if any(realization_id in s for s in L.values()))

    def retrieve(self, query: str, k: int = DEFAULT_K) -> list[dict[str, Any]]:
        return retrieve_top_k(query, list(self.rubrics.values()), k)


_TOK = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> list[str]:
    return _TOK.findall(str(text).lower())


def _rubric_text(r: Mapping[str, Any]) -> str:
    return " ".join(str(r.get(f, "")) for f in ("behavior_requirement", "applicability", "boundary"))


def _tfidf_scores(query: str, docs: Sequence[str]) -> list[float]:
    toks = [_tokens(d) for d in docs]
    q = _tokens(query)
    n = len(docs)
    df: Counter[str] = Counter()
    for t in toks:
        df.update(set(t))
    idf = {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}

    def vec(ts: list[str]) -> dict[str, float]:
        c = Counter(ts)
        return {w: v * idf.get(w, 1.0) for w, v in c.items()}

    def cos(a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(v * b.get(w, 0.0) for w, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    qv = vec(q)
    return [cos(qv, vec(t)) for t in toks]


def _minilm_scores(query: str, docs: Sequence[str]) -> list[float] | None:
    """Optional embedder: only when explicitly enabled and cached locally (no network)."""
    if os.environ.get("AUTOPILOT_RHE_USE_MINILM", "0") != "1":
        return None
    try:  # pragma: no cover - environment dependent
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        e = m.encode([query, *docs], normalize_embeddings=True)
        return [float(e[0] @ e[i + 1]) for i in range(len(docs))]
    except Exception:  # noqa: BLE001
        return None


def retrieve_top_k(query: str, rubrics: Sequence[Mapping[str, Any]], k: int = DEFAULT_K) -> list[dict[str, Any]]:
    """Deterministic top-k (score desc, rubric_id asc); zero-score rubrics are excluded."""
    if not rubrics or k <= 0:
        return []
    docs = [_rubric_text(r) for r in rubrics]
    scores = _minilm_scores(query, docs) or _tfidf_scores(query, docs)
    ranked = sorted(zip(scores, rubrics), key=lambda p: (-round(p[0], 12), str(p[1].get("rubric_id", ""))))
    return [dict(r, score=round(s, 6)) for s, r in ranked[:k] if s > 0]


# ---- (b) generalization content gate ------------------------------------------------------------------
_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    ("benchmark_question_id", re.compile(
        r"\b(?:qid[-_ ]?\d+|humaneval[/_-]\d+|gsm8k[-_ ]?\w*\d+|mmlu[-_ ]\w*\d+|t4-\d+(?:-\d+)?)\b", re.I)),
    ("suite_filename", re.compile(r"[\w./-]+\.(?:jsonl|json|yaml|yml)\b", re.I)),
    ("trial_recitation", re.compile(r"\b(?:trial[ _#-]?\d+|t\d{3,5})\b", re.I)),
)
_ADVISORY = re.compile(r"\b(?:should|please|try to|remember to|be sure to|always|never|consider)\b", re.I)


def evaluate_generalization_gate(content: str, *, kind: str = "prompt",
                                 structural_required: bool = False) -> dict[str, Any]:
    """Pre-evaluation veto. ``kind`` in {prompt, code, flag}; advisory prompt text is vetoed when a
    structural knob (code/flag) is required."""
    text = str(content or "")
    reasons: list[str] = []
    hits: dict[str, list[str]] = {}
    for name, pat in _PATTERNS:
        m = [x if isinstance(x, str) else x[0] for x in pat.findall(text)]
        if m:
            reasons.append(name)
            hits[name] = sorted(set(m))[:5]
    if structural_required and kind == "prompt" and _ADVISORY.search(text):
        reasons.append("advisory_where_structural_required")
    return {"veto": bool(reasons), "reasons": reasons, "hits": hits}


# ---- (c) trigger audit + held-out repeat band ---------------------------------------------------------
def audit_mutation_triggers(flag_paths: Iterable[str], fired: Iterable[str]) -> list[dict[str, str]]:
    fired_set = {str(f) for f in fired}
    return [{"flag_path": str(p), "status": "fired" if str(p) in fired_set else "inert"}
            for p in sorted({str(x) for x in flag_paths})]


def verify_heldout_repeat_band(*, test_view_delta: float | None, repeat_deltas: Sequence[float],
                               min_repeats: int = 2) -> dict[str, Any]:
    """Promote only if the SEAGym test-view delta > 0 and every repeat delta is > 0 (band excludes 0)."""
    reasons: list[str] = []
    if test_view_delta is None or not math.isfinite(test_view_delta):
        reasons.append("no_test_view")
    elif test_view_delta <= 0:
        reasons.append("test_view_nonpositive")
    if len(repeat_deltas) < min_repeats:
        reasons.append("insufficient_repeats")
    elif min(repeat_deltas) <= 0:
        reasons.append("repeat_band_includes_nonpositive")
    band = (min(repeat_deltas), max(repeat_deltas)) if repeat_deltas else None
    return {"promote": not reasons, "reasons": reasons, "band": band}


# ---- (d) R3 merge manifest ----------------------------------------------------------------------------
def build_winner_base_merge_manifest(winner_rules: Sequence[str], loser_changes: Sequence[Mapping[str, Any]],
                                     structurally_enforced: Iterable[str]) -> dict[str, Any]:
    """Keep the winner base; prune advisory rules already enforced in code; loser changes need an explicit
    ``keep`` flag and may not duplicate a structural rule."""
    enforced = {e.strip().lower() for e in structurally_enforced}
    kept = [r for r in winner_rules if r.strip().lower() not in enforced]
    pruned = [r for r in winner_rules if r.strip().lower() in enforced]
    salvaged, dropped = [], []
    for c in loser_changes:
        txt = str(c.get("rule", ""))
        if c.get("keep") is True and txt.strip().lower() not in enforced and txt not in kept:
            salvaged.append(txt)
        else:
            dropped.append(txt)
    return {"base": "winner", "kept": kept, "pruned_redundant": pruned,
            "salvaged_from_loser": salvaged, "dropped_from_loser": dropped}


# ---- (e) offline journal replay -----------------------------------------------------------------------
def replay_journal_rhe_audit(path: str | Path | None = None,
                             records: Iterable[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Read-only. Reports n, veto_count, inert_count, sign_agreement_count (gate veto vs. non-accept)."""
    rows: list[Mapping[str, Any]] = list(records) if records is not None else []
    if records is None and path is not None and Path(path).is_file():
        with open(path) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    n = veto = inert = agree = 0
    for r in rows:
        n += 1
        text = " ".join(str(r.get(k, "")) for k in ("description", "diff", "unified_diff", "mutated_content"))
        v = evaluate_generalization_gate(text, kind=str(r.get("kind", "prompt")))["veto"]
        veto += v
        if r.get("flag_fired") is False:
            inert += 1
        verdict = str(r.get("verdict", r.get("decision", r.get("status", "")))).lower()
        accepted = verdict in {"accept", "accepted", "keep", "pass"}
        if verdict and (v != accepted):
            agree += 1
    return {"n": n, "veto_count": veto, "inert_count": inert, "sign_agreement_count": agree,
            "source_present": bool(rows)}
