#!/usr/bin/env python3
"""Journal-derived renderer for AutoPilot short-term memory.

The live AutoPilot loop uses this renderer to rebuild ``short_term_memory.md``
from the folded append-only journal view instead of accumulating AP-22 state via
read-modify-write updates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
ORCH_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

from context_budget import chars_for_tokens, truncate_to_budget  # noqa: E402
from experiment_journal import (  # noqa: E402
    ExperimentJournal,
    JournalEntry,
    negative_evidence_for_prompt,
    is_learning_eligible,
    has_negative_evidence,
    scrub_legacy_scale_text,
)


DEFAULT_LAST_N = 30
DEFAULT_BUDGET_TOKENS = 2000
PER_OPERATOR_CONTEXT_BUDGETS_ENV = "AUTOPILOT_PER_OPERATOR_CONTEXT_BUDGETS"
OPERATOR_BUDGET_OVERRIDES_ENV = "AUTOPILOT_OPERATOR_CONTEXT_BUDGETS"


def per_operator_context_budgets_enabled() -> bool:
    """Return True when ``autopilot_per_operator_context_budgets`` is enabled (default False)."""
    try:
        from src.flag_env import flag_env

        raw = flag_env().get(PER_OPERATOR_CONTEXT_BUDGETS_ENV)
        if raw is not None:
            return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    except Exception:
        raw = os.environ.get(PER_OPERATOR_CONTEXT_BUDGETS_ENV)
        if raw is not None:
            return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    try:
        from src.features import features

        return bool(features().autopilot_per_operator_context_budgets)
    except Exception:
        return False


@dataclass(frozen=True)
class OperatorContextBudget:
    """Per-operator context budget and priority-eviction configuration (AP-ME-1)."""

    operator_name: str
    budget_tokens: int
    budget_chars: int | None = None
    max_entries: int = 12
    max_related_cards: int = 3
    ancestor_k: int = 3
    sibling_k: int = 3
    prefer_failures: bool = False

    @property
    def effective_budget_chars(self) -> int:
        if self.budget_chars is not None:
            return max(0, int(self.budget_chars))
        return max(0, chars_for_tokens(int(self.budget_tokens)))

    @property
    def effective_budget_tokens(self) -> int:
        if self.budget_chars is not None:
            return max(0, int(self.budget_chars) // chars_for_tokens(1))
        return max(0, int(self.budget_tokens))


@dataclass(frozen=True)
class ContextBudgetTelemetry:
    """Budget accounting emitted when rendering an operator-scoped STM slice."""

    operator_name: str
    budget_chars: int
    used_chars: int
    dropped_entries: int
    kept_entries: int = 0
    eligible_entries: int = 0
    budget_tokens: int = 0
    truncated: bool = False
    flag_enabled: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "operator_name": self.operator_name,
            "budget_chars": self.budget_chars,
            "used_chars": self.used_chars,
            "dropped_entries": self.dropped_entries,
            "kept_entries": self.kept_entries,
            "eligible_entries": self.eligible_entries,
            "budget_tokens": self.budget_tokens,
            "truncated": self.truncated,
            "flag_enabled": self.flag_enabled,
        }


@dataclass(frozen=True)
class OperatorContextSlice:
    """Bounded operator STM slice paired with its budget telemetry."""

    text: str
    telemetry: ContextBudgetTelemetry

    @property
    def operator_name(self) -> str:
        return self.telemetry.operator_name

    @property
    def budget_chars(self) -> int:
        return self.telemetry.budget_chars

    @property
    def used_chars(self) -> int:
        return self.telemetry.used_chars

    @property
    def dropped_entries(self) -> int:
        return self.telemetry.dropped_entries

    def as_dict(self) -> dict[str, Any]:
        return {"text": self.text, "telemetry": self.telemetry.as_dict()}


DEFAULT_OPERATOR_BUDGETS: dict[str, OperatorContextBudget] = {
    "default": OperatorContextBudget(
        "default", budget_tokens=800, max_entries=12, max_related_cards=3, ancestor_k=3, sibling_k=3
    ),
    "controller": OperatorContextBudget(
        "controller", budget_tokens=800, max_entries=12, max_related_cards=3, ancestor_k=3, sibling_k=3
    ),
    "numeric_trial": OperatorContextBudget(
        "numeric_trial", budget_tokens=500, max_entries=8, max_related_cards=3, ancestor_k=3, sibling_k=3
    ),
    "seed_batch": OperatorContextBudget(
        "seed_batch", budget_tokens=400, max_entries=6, max_related_cards=3, ancestor_k=2, sibling_k=2
    ),
    "prompt_mutation": OperatorContextBudget(
        "prompt_mutation",
        budget_tokens=700,
        max_entries=10,
        max_related_cards=3,
        ancestor_k=3,
        sibling_k=3,
        prefer_failures=True,
    ),
    "prompt_mutation:targeted_fix": OperatorContextBudget(
        "prompt_mutation:targeted_fix",
        budget_tokens=700,
        max_entries=10,
        max_related_cards=3,
        ancestor_k=3,
        sibling_k=3,
        prefer_failures=True,
    ),
    "prompt_mutation:crossover": OperatorContextBudget(
        "prompt_mutation:crossover",
        budget_tokens=600,
        max_entries=8,
        max_related_cards=3,
        ancestor_k=2,
        sibling_k=2,
    ),
    "prompt_mutation:style_transfer": OperatorContextBudget(
        "prompt_mutation:style_transfer",
        budget_tokens=600,
        max_entries=8,
        max_related_cards=3,
        ancestor_k=2,
        sibling_k=2,
    ),
    "code_mutation": OperatorContextBudget(
        "code_mutation",
        budget_tokens=900,
        max_entries=12,
        max_related_cards=4,
        ancestor_k=3,
        sibling_k=3,
        prefer_failures=True,
    ),
    "code_mutation:targeted_fix": OperatorContextBudget(
        "code_mutation:targeted_fix",
        budget_tokens=900,
        max_entries=12,
        max_related_cards=4,
        ancestor_k=3,
        sibling_k=3,
        prefer_failures=True,
    ),
    "gepa_optimize": OperatorContextBudget(
        "gepa_optimize", budget_tokens=600, max_entries=8, max_related_cards=3, ancestor_k=3, sibling_k=3
    ),
    "structural_experiment": OperatorContextBudget(
        "structural_experiment",
        budget_tokens=750,
        max_entries=10,
        max_related_cards=3,
        ancestor_k=3,
        sibling_k=3,
    ),
    "debug": OperatorContextBudget(
        "debug",
        budget_tokens=1000,
        max_entries=16,
        max_related_cards=8,
        ancestor_k=3,
        sibling_k=3,
        prefer_failures=True,
    ),
    "failure_diagnosis": OperatorContextBudget(
        "failure_diagnosis",
        budget_tokens=1000,
        max_entries=16,
        max_related_cards=8,
        ancestor_k=3,
        sibling_k=3,
        prefer_failures=True,
    ),
}


def is_stm_eligible(entry: JournalEntry) -> bool:
    """Shared AP-22 trust filters for generated STM preview."""
    return is_learning_eligible(entry)


def _split_semicolon_text(text: str) -> list[str]:
    parts = [scrub_legacy_scale_text(part.strip()) for part in (text or "").split(";")]
    return [part for part in parts if part]


def _append_capped(target: list[str], value: str, cap: int) -> None:
    if not value:
        return
    target.append(value)
    del target[:-cap]


def render_generated_stm(
    entries: list[JournalEntry],
    *,
    last_n: int = DEFAULT_LAST_N,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
) -> str:
    """Render deterministic STM preview from folded journal entries."""
    eligible = [entry for entry in entries if is_stm_eligible(entry)][-last_n:]
    hypotheses: list[str] = []
    directions: list[str] = []
    failures: list[str] = []
    weak_suites: dict[str, float] = {}
    best_quality = 0.0
    last_trial = "(none)"

    cap = max(1, last_n)
    for entry in eligible:
        tag = f"[t{entry.trial_id}]"
        keep_revert = entry.keep_revert_decision or "n/a"
        last_trial = (
            f"Last trial: {entry.trial_id} ({entry.species}/{entry.action_type}, "
            f"q={entry.quality:.2f}, {keep_revert})"
        )
        best_quality = max(best_quality, float(entry.quality))
        if entry.hypothesis:
            status = "confirmed" if entry.pareto_status == "frontier" else "observed"
            _append_capped(
                hypotheses,
                (
                    f"{tag} {scrub_legacy_scale_text(entry.hypothesis)} -- "
                    f"{status} (q={entry.quality:.2f})"
                ),
                cap,
            )
        if entry.optimization_directions:
            for direction in _split_semicolon_text(entry.optimization_directions):
                _append_capped(directions, f"{tag} {direction}", cap)
        if has_negative_evidence(entry):
            failure = negative_evidence_for_prompt(entry, entries=entries, limit=160)
            _append_capped(
                failures,
                f"{tag} {entry.species}/{entry.action_type}: {failure}",
                cap,
            )
        suites = _entry_suite_quality(entry)
        for suite, quality in suites.items():
            try:
                q = float(quality)
            except (TypeError, ValueError):
                continue
            if q < 1.5:
                weak_suites[suite] = q

    lines = [
        "# AutoPilot Short-Term Memory",
        "<!-- Journal-derived generated view from folded append-only ledger -->",
        "",
        "## Running Hypotheses",
        *[f"- {item}" for item in hypotheses],
        "",
        "## Optimization Directions",
        *[f"- {item}" for item in directions],
        "",
        "## Failure Patterns",
        *[f"- {item}" for item in failures],
        "",
        "## Working Context",
        f"- {last_trial}",
        f"- Best quality: {best_quality:.2f}",
    ]
    if weak_suites:
        weak = ", ".join(
            f"{suite}={quality:.2f}" for suite, quality in sorted(weak_suites.items())
        )
        lines.append(f"- Weak suites: {weak}")
    lines.append("")
    return truncate_to_budget("\n".join(lines), budget_tokens, marker="...[truncated]")


def _entry_suite_quality(entry: JournalEntry) -> dict[str, Any]:
    details = entry.eval_details or {}
    if isinstance(details, dict):
        suites = details.get("per_suite_quality")
        if isinstance(suites, dict):
            return suites
    return {}


def _coerce_operator_budget(
    operator_name: str,
    raw: OperatorContextBudget | Mapping[str, Any] | int,
    fallback: OperatorContextBudget,
) -> OperatorContextBudget:
    if isinstance(raw, OperatorContextBudget):
        return OperatorContextBudget(
            operator_name=operator_name,
            budget_tokens=raw.budget_tokens,
            budget_chars=raw.budget_chars,
            max_entries=raw.max_entries,
            max_related_cards=raw.max_related_cards,
            ancestor_k=raw.ancestor_k,
            sibling_k=raw.sibling_k,
            prefer_failures=raw.prefer_failures,
        )
    if isinstance(raw, int) and not isinstance(raw, bool):
        return OperatorContextBudget(
            operator_name=operator_name,
            budget_tokens=max(0, raw // chars_for_tokens(1)),
            budget_chars=max(0, raw),
            max_entries=fallback.max_entries,
            max_related_cards=fallback.max_related_cards,
            ancestor_k=fallback.ancestor_k,
            sibling_k=fallback.sibling_k,
            prefer_failures=fallback.prefer_failures,
        )
    if isinstance(raw, Mapping):
        budget_chars = raw.get("budget_chars", fallback.budget_chars)
        budget_tokens = int(raw.get("budget_tokens", fallback.budget_tokens))
        return OperatorContextBudget(
            operator_name=operator_name,
            budget_tokens=budget_tokens,
            budget_chars=int(budget_chars) if budget_chars is not None else None,
            max_entries=max(0, int(raw.get("max_entries", fallback.max_entries))),
            max_related_cards=max(0, int(raw.get("max_related_cards", fallback.max_related_cards))),
            ancestor_k=max(0, int(raw.get("ancestor_k", fallback.ancestor_k))),
            sibling_k=max(0, int(raw.get("sibling_k", fallback.sibling_k))),
            prefer_failures=bool(raw.get("prefer_failures", fallback.prefer_failures)),
        )
    return fallback


def _env_operator_budget_overrides() -> dict[str, Any]:
    raw = os.environ.get(OPERATOR_BUDGET_OVERRIDES_ENV, "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def resolve_operator_budget(
    operator_name: str,
    *,
    operator_budgets: Mapping[str, OperatorContextBudget | Mapping[str, Any] | int] | None = None,
    budget_chars: int | None = None,
    budget_tokens: int | None = None,
    max_entries: int | None = None,
) -> OperatorContextBudget:
    """Resolve explicit per-operator budget with prefix + default fallbacks."""
    op = (operator_name or "default").strip() or "default"
    prefix = op.split(":", 1)[0] if ":" in op else ""

    base = (
        DEFAULT_OPERATOR_BUDGETS.get(op)
        or (DEFAULT_OPERATOR_BUDGETS.get(prefix) if prefix else None)
        or DEFAULT_OPERATOR_BUDGETS["default"]
    )
    resolved = OperatorContextBudget(
        operator_name=op,
        budget_tokens=base.budget_tokens,
        budget_chars=base.budget_chars,
        max_entries=base.max_entries,
        max_related_cards=base.max_related_cards,
        ancestor_k=base.ancestor_k,
        sibling_k=base.sibling_k,
        prefer_failures=base.prefer_failures,
    )

    for source in (_env_operator_budget_overrides(), operator_budgets or {}):
        if op in source:
            resolved = _coerce_operator_budget(op, source[op], resolved)
        elif prefix and prefix in source:
            resolved = _coerce_operator_budget(op, source[prefix], resolved)

    if budget_chars is not None or budget_tokens is not None or max_entries is not None:
        resolved = OperatorContextBudget(
            operator_name=op,
            budget_tokens=max(0, int(budget_tokens)) if budget_tokens is not None else resolved.budget_tokens,
            budget_chars=max(0, int(budget_chars)) if budget_chars is not None else resolved.budget_chars,
            max_entries=max(0, int(max_entries)) if max_entries is not None else resolved.max_entries,
            max_related_cards=resolved.max_related_cards,
            ancestor_k=resolved.ancestor_k,
            sibling_k=resolved.sibling_k,
            prefer_failures=resolved.prefer_failures,
        )
    return resolved


def _entry_operator_label(entry: JournalEntry) -> str:
    snapshot = entry.config_snapshot if isinstance(entry.config_snapshot, dict) else {}
    mutation = snapshot.get("mutation")
    if entry.action_type in ("prompt_mutation", "code_mutation") and isinstance(mutation, str):
        return f"{entry.action_type}:{mutation}"
    return str(entry.action_type or "")


def _lineage_sets(
    entries: Sequence[JournalEntry],
    target_trial_id: int | None,
    *,
    ancestor_k: int,
    sibling_k: int,
) -> tuple[set[int], set[int]]:
    if target_trial_id is None:
        return set(), set()
    parent_of = {
        int(e.trial_id): (int(e.parent_trial) if e.parent_trial is not None else None)
        for e in entries
    }
    ancestors: set[int] = set()
    seen: set[int] = set()
    node = parent_of.get(target_trial_id)
    while node is not None and node not in seen and len(ancestors) < ancestor_k:
        seen.add(node)
        ancestors.add(node)
        node = parent_of.get(node)
    target_parent = parent_of.get(target_trial_id)
    siblings: set[int] = set()
    if target_parent is not None and sibling_k > 0:
        cand_sibs = sorted(
            (
                int(e.trial_id)
                for e in entries
                if int(e.trial_id) < target_trial_id and parent_of.get(int(e.trial_id)) == target_parent
            ),
            reverse=True,
        )
        siblings.update(cand_sibs[:sibling_k])
    return ancestors, siblings


def _entry_priority_key(
    entry: JournalEntry,
    *,
    budget: OperatorContextBudget,
    ancestors: set[int],
    siblings: set[int],
) -> tuple[int, int, int, int, float, int]:
    """Higher tuple = higher priority to retain; lowest evicted first."""
    tid = int(entry.trial_id)
    op_label = _entry_operator_label(entry)
    op_prefix = budget.operator_name.split(":", 1)[0]
    same_op = 1 if (op_label == budget.operator_name or op_label.split(":", 1)[0] == op_prefix) else 0
    lineage_hit = 1 if (tid in ancestors or tid in siblings) else 0
    has_failure = 1 if has_negative_evidence(entry) else 0
    is_frontier = 1 if entry.pareto_status == "frontier" else 0
    failure_boost = has_failure if budget.prefer_failures else 0
    return (
        lineage_hit,
        failure_boost,
        is_frontier,
        same_op,
        float(entry.quality),
        tid,
    )


def _render_operator_markdown(
    kept_entries: Sequence[JournalEntry],
    *,
    all_entries: Sequence[JournalEntry],
    summary_entries: Sequence[JournalEntry],
    operator_name: str,
    cap: int,
) -> str:
    hypotheses: list[str] = []
    directions: list[str] = []
    failures: list[str] = []
    for entry in kept_entries:
        tag = f"[t{entry.trial_id}]"
        if entry.hypothesis:
            status = "confirmed" if entry.pareto_status == "frontier" else "observed"
            _append_capped(
                hypotheses,
                f"{tag} {scrub_legacy_scale_text(entry.hypothesis)} -- {status} (q={entry.quality:.2f})",
                cap,
            )
        if entry.optimization_directions:
            for direction in _split_semicolon_text(entry.optimization_directions):
                _append_capped(directions, f"{tag} {direction}", cap)
        if has_negative_evidence(entry):
            failure = negative_evidence_for_prompt(entry, entries=all_entries, limit=160)
            _append_capped(
                failures,
                f"{tag} {entry.species}/{entry.action_type}: {failure}",
                cap,
            )

    weak_suites: dict[str, float] = {}
    best_quality = 0.0
    last_trial = "(none)"
    for entry in summary_entries:
        keep_revert = entry.keep_revert_decision or "n/a"
        last_trial = (
            f"Last trial: {entry.trial_id} ({entry.species}/{entry.action_type}, "
            f"q={entry.quality:.2f}, {keep_revert})"
        )
        best_quality = max(best_quality, float(entry.quality))
        for suite, quality in _entry_suite_quality(entry).items():
            try:
                q = float(quality)
            except (TypeError, ValueError):
                continue
            if q < 1.5:
                weak_suites[suite] = q

    lines = [
        "# AutoPilot Short-Term Memory",
        f"<!-- Journal-derived generated view for operator={operator_name} -->",
        "",
        "## Running Hypotheses",
        *[f"- {item}" for item in hypotheses],
        "",
        "## Optimization Directions",
        *[f"- {item}" for item in directions],
        "",
        "## Failure Patterns",
        *[f"- {item}" for item in failures],
        "",
        "## Working Context",
        f"- {last_trial}",
        f"- Best quality: {best_quality:.2f}",
    ]
    if weak_suites:
        weak = ", ".join(
            f"{suite}={quality:.2f}" for suite, quality in sorted(weak_suites.items())
        )
        lines.append(f"- Weak suites: {weak}")
    lines.append("")
    return "\n".join(lines)


def _clip_to_chars(text: str, budget_chars: int) -> str:
    if budget_chars <= 0:
        return ""
    if len(text) <= budget_chars:
        return text
    lines = text.splitlines()
    kept: list[str] = []
    used = 0
    for line in lines:
        add_len = len(line) + (1 if kept else 0)
        if used + add_len > budget_chars:
            break
        kept.append(line)
        used += add_len
    if kept:
        return "\n".join(kept)
    return text[:budget_chars]


def render_operator_stm(
    entries: Sequence[JournalEntry],
    operator_name: str,
    *,
    operator_budgets: Mapping[str, OperatorContextBudget | Mapping[str, Any] | int] | None = None,
    target_trial_id: int | None = None,
    budget_chars: int | None = None,
    budget_tokens: int | None = None,
    max_entries: int | None = None,
) -> OperatorContextSlice:
    """Render a bounded, priority-evicted STM slice for a specific operator (AP-ME-1)."""
    budget = resolve_operator_budget(
        operator_name,
        operator_budgets=operator_budgets,
        budget_chars=budget_chars,
        budget_tokens=budget_tokens,
        max_entries=max_entries,
    )
    eff_chars = budget.effective_budget_chars
    eff_tokens = budget.effective_budget_tokens
    eligible = [entry for entry in entries if is_stm_eligible(entry)]
    eligible_count = len(eligible)

    if eff_chars == 0 or budget.max_entries == 0:
        telemetry = ContextBudgetTelemetry(
            operator_name=budget.operator_name,
            budget_chars=eff_chars,
            used_chars=0,
            dropped_entries=eligible_count,
            kept_entries=0,
            eligible_entries=eligible_count,
            budget_tokens=eff_tokens,
            truncated=eligible_count > 0,
            flag_enabled=True,
        )
        return OperatorContextSlice(text="", telemetry=telemetry)

    ancestors, siblings = _lineage_sets(
        eligible,
        target_trial_id,
        ancestor_k=budget.ancestor_k,
        sibling_k=budget.sibling_k,
    )

    scored = [
        (
            _entry_priority_key(
                entry,
                budget=budget,
                ancestors=ancestors,
                siblings=siblings,
            ),
            idx,
            entry,
        )
        for idx, entry in enumerate(eligible)
    ]
    # Select highest-priority entries up to budget.max_entries.
    scored_desc = sorted(scored, key=lambda item: (item[0], item[1]), reverse=True)
    selected_items = scored_desc[: budget.max_entries]
    # Keep chronological order for readable markdown; evict lowest priority first when over budget.
    kept_chronological = [item[2] for item in sorted(selected_items, key=lambda item: item[1])]
    eviction_order = [item[2] for item in sorted(selected_items, key=lambda item: (item[0], item[1]))]

    cap = max(1, budget.max_entries)
    rendered = _render_operator_markdown(
        kept_chronological,
        all_entries=entries,
        summary_entries=eligible,
        operator_name=budget.operator_name,
        cap=cap,
    )
    evict_idx = 0
    while len(rendered) > eff_chars and evict_idx < len(eviction_order):
        victim = eviction_order[evict_idx]
        evict_idx += 1
        kept_chronological = [entry for entry in kept_chronological if entry is not victim]
        rendered = _render_operator_markdown(
            kept_chronological,
            all_entries=entries,
            summary_entries=eligible,
            operator_name=budget.operator_name,
            cap=cap,
        )

    clipped = False
    if len(rendered) > eff_chars:
        rendered = _clip_to_chars(rendered, eff_chars)
        clipped = True

    kept_count = len(kept_chronological)
    dropped_count = eligible_count - kept_count
    telemetry = ContextBudgetTelemetry(
        operator_name=budget.operator_name,
        budget_chars=eff_chars,
        used_chars=len(rendered),
        dropped_entries=dropped_count,
        kept_entries=kept_count,
        eligible_entries=eligible_count,
        budget_tokens=eff_tokens,
        truncated=clipped or dropped_count > 0,
        flag_enabled=True,
    )
    return OperatorContextSlice(text=rendered, telemetry=telemetry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render journal-derived AutoPilot STM from folded ledger rows."
    )
    parser.add_argument(
        "--journal-dir",
        type=Path,
        default=None,
        help="Journal directory; defaults to orchestration/.",
    )
    parser.add_argument("--last-n", type=int, default=DEFAULT_LAST_N)
    parser.add_argument("--budget-tokens", type=int, default=DEFAULT_BUDGET_TOKENS)
    args = parser.parse_args(argv)

    if args.journal_dir is not None:
        journal_dir = args.journal_dir.expanduser().resolve()
        if not journal_dir.exists():
            print(f"journal directory does not exist: {journal_dir}", file=sys.stderr)
            return 2
        if not journal_dir.is_dir():
            print(f"journal path is not a directory: {journal_dir}", file=sys.stderr)
            return 2
    else:
        journal_dir = None

    journal = ExperimentJournal(journal_dir=journal_dir)
    print(
        render_generated_stm(
            journal.entries_with_supersessions(),
            last_n=args.last_n,
            budget_tokens=args.budget_tokens,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
