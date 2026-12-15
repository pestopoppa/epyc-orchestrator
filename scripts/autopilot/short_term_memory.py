"""Short-term memory for AutoPilot controller (AP-22 + AP-ME-1).

Maintains the journal-derived generated view as a markdown file.
Read by the controller before generating each proposal.
Written from the folded append-only journal view.

AP-ME-1 (behind default-off ``autopilot_per_operator_context_budgets``):
gives each autopilot operator/proposer its own configurable character/token
budget, bounded slice, deterministic priority eviction, and budget telemetry.
When the flag is off, behavior is 100% byte-identical to legacy AP-22.

Source: MiniMax M2.7 3-component self-evolution harness (intake-328/329).
"""

from __future__ import annotations

from os import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

ORCH_ROOT = Path(__file__).resolve().parents[2]
MEMORY_PATH = ORCH_ROOT / "orchestration" / "autopilot_short_term_memory.md"


def _journal_entries(journal_or_entries: Any) -> list[Any]:
    if isinstance(journal_or_entries, Sequence) and not isinstance(journal_or_entries, (str, bytes)):
        return list(journal_or_entries)
    if hasattr(journal_or_entries, "entries_with_supersessions"):
        return list(journal_or_entries.entries_with_supersessions())
    return list(journal_or_entries.all_entries())


def _strip_prompt_header(text: str) -> str:
    lines = [
        ln
        for ln in text.splitlines()
        if not ln.startswith("<!--") and not ln.startswith("# AutoPilot Short")
    ]
    return "\n".join(lines).strip() or "(empty memory)"


class ShortTermMemory:
    """Persistent generated-view store for the autopilot controller.

    Sections:
    - Running Hypotheses: active beliefs about what works, revised after each trial
    - Optimization Directions: forward-looking guidance for next trials
    - Failure Patterns: recurring failure signatures to avoid
    - Working Context: key running statistics
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        operator_budgets: Mapping[str, Any] | None = None,
    ):
        self.path = path or MEMORY_PATH
        self._generated_text: str | None = None
        self.operator_budgets: dict[str, Any] = dict(operator_budgets or {})
        self.last_telemetry: Any = None
        self.operator_telemetry: dict[str, Any] = {}
        self._operator_texts: dict[str, str] = {}

    def refresh_from_journal(
        self,
        journal: Any,
        *,
        last_n: int = 30,
        budget_tokens: int = 2000,
        operator_name: str | None = None,
        target_trial_id: int | None = None,
        budget_chars: int | None = None,
    ) -> str:
        """Rebuild memory from the folded append-only journal view."""
        from stm_generated_view import (
            per_operator_context_budgets_enabled,
            render_generated_stm,
            render_operator_stm,
        )

        entries = _journal_entries(journal)
        from failure_forensics import analyze_recent_trials, format_forensics_radar
        self._radar = format_forensics_radar(analyze_recent_trials(entries[-10:]))
        if not per_operator_context_budgets_enabled():
            text = render_generated_stm(
                entries,
                last_n=last_n,
                budget_tokens=budget_tokens,
            )
            self._generated_text = text
            self._write_generated_text(text)
            return text

        op = (operator_name or "controller").strip() or "controller"
        sliced = render_operator_stm(
            entries,
            op,
            operator_budgets=self.operator_budgets,
            target_trial_id=target_trial_id,
            budget_chars=budget_chars,
        )
        self.last_telemetry = sliced.telemetry
        self.operator_telemetry[sliced.operator_name] = sliced.telemetry
        self._operator_texts[sliced.operator_name] = sliced.text
        self._generated_text = sliced.text
        self._write_generated_text(sliced.text)
        return sliced.text

    def slice_for_operator(
        self,
        journal: Any,
        operator_name: str,
        *,
        target_trial_id: int | None = None,
        budget_chars: int | None = None,
        budget_tokens: int | None = None,
        max_entries: int | None = None,
        persist: bool = False,
    ) -> Any:
        """Build an operator-scoped bounded STM slice + budget telemetry (AP-ME-1).

        When ``autopilot_per_operator_context_budgets`` is off, returns an
        ``OperatorContextSlice`` containing the exact byte-identical legacy
        summary without mutating persisted state.
        """
        from stm_generated_view import (
            DEFAULT_BUDGET_TOKENS,
            DEFAULT_LAST_N,
            ContextBudgetTelemetry,
            OperatorContextSlice,
            is_stm_eligible,
            per_operator_context_budgets_enabled,
            render_generated_stm,
            render_operator_stm,
        )

        entries = _journal_entries(journal)
        if not per_operator_context_budgets_enabled():
            legacy_text = render_generated_stm(
                entries,
                last_n=DEFAULT_LAST_N,
                budget_tokens=DEFAULT_BUDGET_TOKENS,
            )
            eligible = [e for e in entries if is_stm_eligible(e)]
            kept = min(len(eligible), DEFAULT_LAST_N)
            telemetry = ContextBudgetTelemetry(
                operator_name=(operator_name or "default").strip() or "default",
                budget_chars=DEFAULT_BUDGET_TOKENS * 4,
                used_chars=len(legacy_text),
                dropped_entries=0,
                kept_entries=kept,
                eligible_entries=len(eligible),
                budget_tokens=DEFAULT_BUDGET_TOKENS,
                truncated="...[truncated]" in legacy_text,
                flag_enabled=False,
            )
            return OperatorContextSlice(text=legacy_text, telemetry=telemetry)

        sliced = render_operator_stm(
            entries,
            operator_name,
            operator_budgets=self.operator_budgets,
            target_trial_id=target_trial_id,
            budget_chars=budget_chars,
            budget_tokens=budget_tokens,
            max_entries=max_entries,
        )
        self.last_telemetry = sliced.telemetry
        self.operator_telemetry[sliced.operator_name] = sliced.telemetry
        self._operator_texts[sliced.operator_name] = sliced.text
        if persist:
            self._generated_text = sliced.text
            self._write_generated_text(sliced.text)
        return sliced

    def render_for_operator(
        self,
        journal: Any,
        operator_name: str,
        *,
        target_trial_id: int | None = None,
        budget_chars: int | None = None,
        budget_tokens: int | None = None,
        max_entries: int | None = None,
        persist: bool = False,
    ) -> str:
        """Return only the bounded markdown text for ``operator_name``."""
        return self.slice_for_operator(
            journal,
            operator_name,
            target_trial_id=target_trial_id,
            budget_chars=budget_chars,
            budget_tokens=budget_tokens,
            max_entries=max_entries,
            persist=persist,
        ).text

    def get_budget_telemetry(self, operator_name: str | None = None) -> Any:
        """Return the latest ContextBudgetTelemetry (optionally for an operator)."""
        if operator_name is not None:
            return self.operator_telemetry.get(operator_name)
        return self.last_telemetry

    def _write_generated_text(self, text: str) -> None:
        """Atomically persist the ledger-derived memory projection."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(f".{self.path.name}.tmp")
        tmp_path.write_text(text)
        replace(tmp_path, self.path)

    def to_text(self, operator_name: str | None = None) -> str:
        """Return memory content for controller/operator prompt injection."""
        from stm_generated_view import per_operator_context_budgets_enabled

        if (
            operator_name is not None
            and per_operator_context_budgets_enabled()
            and operator_name in self._operator_texts
        ):
            return _strip_prompt_header(self._operator_texts[operator_name])

        text: str
        radar = getattr(self, "_radar", "")
        if radar and self._generated_text is not None:
            return _strip_prompt_header(self._generated_text) + "\n\n" + radar
        if self._generated_text is not None:
            text = self._generated_text
        elif self.path.exists():
            text = self.path.read_text()
        else:
            return "(no memory yet — first trial)"
        return _strip_prompt_header(text)

    def clear(self) -> None:
        """Reset memory (e.g., on session restart or CLI command)."""
        self._generated_text = None
        self.last_telemetry = None
        self.operator_telemetry.clear()
        self._operator_texts.clear()
        if self.path.exists():
            self.path.unlink()
