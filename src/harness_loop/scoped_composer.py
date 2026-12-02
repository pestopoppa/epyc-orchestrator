"""Track B (UFH): Harness^2-style scoped proposing (INV process + DOM domain) with a KEEP_BASE composer.

Wraps any :class:`Proposer` (e.g. ``ReferenceEditorProposer``). Two scoped calls (INV, DOM), each
with one retry and then inheritance of the base (no edit for that scope); a strict token/cost cap;
a deterministic line-level composer (MERGE / ADOPT_INV / ADOPT_DOM / KEEP_BASE) whose decision
lines read ``kept|revised|dropped -> edit -> evidence(count)``; and a structured lesson entry that
rejects confounded-only evidence (AK-PM-18). No failure traces => deterministic KEEP_BASE with zero
proposer calls. The composer never touches a model itself.
"""

from __future__ import annotations

import difflib
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence

from src.harness_loop.interfaces import Candidate, ProposalResult, Proposer, ProposerView

DECISIONS = ("MERGE", "ADOPT_INV", "ADOPT_DOM", "KEEP_BASE")
SCOPES = {
    "INV": "SCOPE=INV (process): edit only generic procedure/workflow wording; no domain facts.",
    "DOM": "SCOPE=DOM (domain): edit only domain/task-specific guidance; no generic process rules.",
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    max_tokens: int
    usd_per_1k_tokens: float = 0.0
    max_usd: float | None = None
    spent_tokens: int = 0

    @property
    def spent_usd(self) -> float:
        return self.spent_tokens / 1000.0 * self.usd_per_1k_tokens

    def exhausted(self) -> bool:
        return self.spent_tokens >= self.max_tokens or (
            self.max_usd is not None and self.spent_usd >= self.max_usd)

    def over(self) -> bool:
        return self.spent_tokens > self.max_tokens or (
            self.max_usd is not None and self.spent_usd > self.max_usd)


def _result_tokens(res: ProposalResult, view: ProposerView) -> int:
    known = [t.total() for t in res.tokens]
    if res.tokens and all(k is not None for k in known):
        return int(sum(known))  # type: ignore[arg-type]
    # not captured (None != 0): conservative char/4 estimate for the cap only
    chars = len(view.incumbent_text) + sum(len(c.mutated_text) for c in res.candidates)
    return max(1, chars // 4)


@dataclass(frozen=True)
class ComposeResult:
    decision: str
    candidate: Candidate | None
    mutated_text: str
    decision_lines: tuple[str, ...]
    lesson: dict[str, Any]
    tokens_spent: int
    usd_spent: float
    calls: int
    notes: tuple[str, ...] = ()


def build_lesson(cue: str, lesson: str, evidence: Sequence[dict[str, Any]],
                 confidence: float) -> dict[str, Any]:
    """Structured lesson or ``NO_ENTRY``; confounded-only (or empty) evidence is rejected."""
    clean = [e for e in evidence if not e.get("confounded")]
    if not cue or not lesson:
        return {"entry": "NO_ENTRY", "reason": "empty cue/lesson"}
    if not clean:
        return {"entry": "NO_ENTRY", "reason": "AK-PM-18: confounded-only evidence"
                if evidence else "no evidence"}
    return {"entry": "LESSON", "cue": cue, "lesson": lesson[:500],
            "evidence": [e["id"] for e in clean], "confidence": max(0.0, min(1.0, confidence))}


NO_ENTRY: dict[str, Any] = {"entry": "NO_ENTRY", "reason": "keep_base"}


def _edits(base: list[str], new: list[str]) -> list[tuple[int, int, list[str]]]:
    sm = difflib.SequenceMatcher(a=base, b=new, autojunk=False)
    return [(i1, i2, new[j1:j2]) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]


def _overlap(a: tuple[int, int, list[str]], b: tuple[int, int, list[str]]) -> bool:
    if a[0] == a[1] == b[0] == b[1]:
        return True  # two insertions at the same point
    return a[0] < b[1] and b[0] < a[1]


class ScopedComposer:
    def __init__(self, proposer: Proposer | Callable[..., ProposalResult], *,
                 budget: Budget, retries: int = 1,
                 confounded_ids: frozenset[str] = frozenset()) -> None:
        self._call = proposer.propose if hasattr(proposer, "propose") else proposer
        self.model_id = getattr(proposer, "model_id", "callable")
        self.budget = budget
        self.retries = retries
        self.confounded_ids = confounded_ids

    def _scoped(self, scope: str, view: ProposerView, notes: list[str]) -> tuple[Candidate | None, int]:
        sv = replace(view, selection_rule=f"{view.selection_rule}\n{SCOPES[scope]}".strip())
        calls = 0
        for attempt in range(self.retries + 1):
            if self.budget.exhausted():
                notes.append(f"{scope}:budget_exhausted->inherit")
                return None, calls
            calls += 1
            try:
                res = self._call(sv, max_candidates=1)
            except Exception as exc:  # noqa: BLE001 - any proposer failure => retry then inherit
                notes.append(f"{scope}:attempt{attempt}:{type(exc).__name__}")
                continue
            self.budget.spent_tokens += _result_tokens(res, sv)
            if self.budget.over():
                notes.append(f"{scope}:over_budget->discarded")
                return None, calls
            if res.candidates and res.candidates[0].mutated_text != view.incumbent_text:
                return res.candidates[0], calls
            notes.append(f"{scope}:attempt{attempt}:no_edit")
            if res.candidates:  # a valid "no change" answer is final, not a failure
                return None, calls
        notes.append(f"{scope}:inherit_base")
        return None, calls

    def compose(self, view: ProposerView) -> ComposeResult:
        base = view.incumbent_text
        notes: list[str] = []
        if not view.traces:
            return self._result("KEEP_BASE", view, None, base, [], NO_ENTRY, 0,
                                ["no_failure_cases->deterministic_keep_base"])
        inv, c1 = self._scoped("INV", view, notes)
        dom, c2 = self._scoped("DOM", view, notes)
        blines = base.split("\n")
        e_inv = _edits(blines, inv.mutated_text.split("\n")) if inv else []
        e_dom = _edits(blines, dom.mutated_text.split("\n")) if dom else []
        e_dom_kept = [e for e in e_dom if not any(_overlap(e, i) for i in e_inv)]
        if len(e_dom_kept) < len(e_dom):
            notes.append(f"dom_edits_dropped_on_overlap:{len(e_dom) - len(e_dom_kept)}")
        n_ev = len(view.traces)  # evidence available to justify any edit
        if n_ev == 0:  # pragma: no cover - guarded above
            e_inv, e_dom_kept = [], []
        used_inv, used_dom = bool(e_inv), bool(e_dom_kept)
        decision = ("MERGE" if used_inv and used_dom else "ADOPT_INV" if used_inv
                    else "ADOPT_DOM" if used_dom else "KEEP_BASE")
        applied = sorted([(e, "INV") for e in e_inv] + [(e, "DOM") for e in e_dom_kept],
                         key=lambda x: (x[0][0], x[0][1]))
        out: list[str] = []
        lines: list[str] = []
        pos = 0
        for (i1, i2, repl), scope in applied:
            out.extend(blines[pos:i1])
            out.extend(repl)
            pos = i2
            verdict = "dropped" if not repl else "revised"
            lines.append(f"L{i1 + 1}-{i2}: {verdict} -> [{scope}] "
                         f"{'|'.join(repl)[:120] or '(removed)'} -> evidence({n_ev})")
        out.extend(blines[pos:])
        mutated = "\n".join(out)
        touched = {k for (e, _s) in applied for k in range(e[0], max(e[1], e[0] + 1))}
        kept = [i for i in range(len(blines)) if i not in touched]
        lines.insert(0, f"decision: {decision}")
        lines.append(f"kept: {len(kept)}/{len(blines)} base lines -> unchanged -> evidence(0)")
        cand = None
        src = inv or dom
        if decision != "KEEP_BASE" and src is not None:
            cand = replace(src, candidate_id=f"{src.candidate_id}-{decision.lower()}",
                           mutated_text=mutated,
                           rationale=f"composer:{decision}")
        lesson = NO_ENTRY
        if cand is not None:
            cue_c = Counter(e for t in view.traces for e in t.events)
            cue = cue_c.most_common(1)[0][0] if cue_c else ""
            ev = [{"id": t.trace_id, "confounded": t.trace_id in self.confounded_ids}
                  for t in view.traces if cue in t.events]
            lesson = build_lesson(cue, (src.rationale if src else "") or f"{decision} edit",
                                  ev, min(1.0, len(ev) / max(1, n_ev)))
        return self._result(decision, view, cand, mutated if cand else base, lines, lesson,
                            c1 + c2, notes)

    def _result(self, decision: str, view: ProposerView, cand: Candidate | None, text: str,
                lines: list[str], lesson: dict[str, Any], calls: int,
                notes: list[str]) -> ComposeResult:
        if decision == "KEEP_BASE" and not lines:
            lines = ["decision: KEEP_BASE", "kept: all -> unchanged -> evidence(0)"]
        return ComposeResult(decision, cand, text, tuple(lines), lesson,
                             self.budget.spent_tokens, self.budget.spent_usd, calls, tuple(notes))
