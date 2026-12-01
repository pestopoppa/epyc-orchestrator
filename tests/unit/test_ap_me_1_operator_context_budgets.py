"""Serial unit tests for AP-ME-1 (Per-Operator Context Budgets for ShortTermMemory)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUTOPILOT_DIR = ROOT / "scripts" / "autopilot"
if str(AUTOPILOT_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOPILOT_DIR))

from experiment_journal import ExperimentJournal, JournalEntry  # noqa: E402
from short_term_memory import ShortTermMemory  # noqa: E402
from src.features import Features, reset_features, set_features  # noqa: E402
from src.flag_env import reset_cache as reset_flag_env_cache  # noqa: E402
from stm_generated_view import (  # noqa: E402
    DEFAULT_OPERATOR_BUDGETS,
    ContextBudgetTelemetry,
    OperatorContextBudget,
    per_operator_context_budgets_enabled,
    render_generated_stm,
    render_operator_stm,
    resolve_operator_budget,
)


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOPILOT_PER_OPERATOR_CONTEXT_BUDGETS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_PER_OPERATOR_CONTEXT_BUDGETS", raising=False)
    monkeypatch.delenv("AUTOPILOT_OPERATOR_CONTEXT_BUDGETS", raising=False)
    reset_flag_env_cache()
    reset_features()
    yield
    reset_flag_env_cache()
    reset_features()


def _entry(
    trial_id: int,
    *,
    action_type: str = "numeric_trial",
    mutation: str | None = None,
    parent_trial: int | None = None,
    quality: float = 1.5,
    pareto_status: str = "dominated",
    hypothesis: str = "",
    optimization_directions: str = "",
    failure_analysis: str = "",
    outcome_status: str = "ok",
    bug_corrupted_by: str = "",
) -> JournalEntry:
    snapshot: dict = {"type": action_type}
    if mutation:
        snapshot["mutation"] = mutation
    return JournalEntry(
        trial_id=trial_id,
        timestamp=f"2026-12-01T00:{trial_id:02d}:00+00:00",
        species="seeder" if action_type == "seed_batch" else action_type,
        action_type=action_type,
        tier=1,
        quality=quality,
        speed=25.0,
        cost=0.3,
        reliability=1.0,
        pareto_status=pareto_status,
        hypothesis=hypothesis or f"Hypothesis for trial {trial_id}",
        optimization_directions=optimization_directions or f"Direction {trial_id}",
        failure_analysis=failure_analysis,
        keep_revert_decision="keep" if pareto_status == "frontier" else "revert",
        config_snapshot=snapshot,
        parent_trial=parent_trial,
        outcome_status=outcome_status,
        bug_corrupted_by=bug_corrupted_by,
    )


def _sample_journal(tmp_path: Path, count: int = 12) -> ExperimentJournal:
    journal = ExperimentJournal(journal_dir=tmp_path / "journal")
    for idx in range(1, count + 1):
        is_failure = idx in (2, 7)
        is_frontier = idx in (3, 9)
        action_type = "prompt_mutation" if idx in (4, 8) else "numeric_trial"
        mutation = "targeted_fix" if action_type == "prompt_mutation" else None
        journal.record(
            _entry(
                idx,
                action_type=action_type,
                mutation=mutation,
                parent_trial=(idx - 1 if idx > 1 else None),
                quality=(2.4 if is_frontier else (0.9 if is_failure else 1.5 + idx * 0.02)),
                pareto_status=("frontier" if is_frontier else "dominated"),
                hypothesis=f"Hypothesis marker H{idx:02d} " + ("x" * 60),
                optimization_directions=f"Dir D{idx:02d} " + ("y" * 40),
                failure_analysis=(f"Regression F{idx:02d} on coder suite" if is_failure else ""),
            )
        )
    return journal


def test_flag_defaults_false_and_off_is_byte_identical_to_legacy(tmp_path: Path) -> None:
    assert Features().autopilot_per_operator_context_budgets is False
    assert per_operator_context_budgets_enabled() is False

    journal = _sample_journal(tmp_path, count=10)
    expected = render_generated_stm(journal.entries_with_supersessions())

    mem = ShortTermMemory(path=tmp_path / "stm.md")
    out_refresh = mem.refresh_from_journal(journal, operator_name="debug")
    out_legacy_to_text = mem.to_text(operator_name="debug")
    sliced_off = mem.slice_for_operator(journal, "prompt_mutation:targeted_fix")
    rendered_off = mem.render_for_operator(journal, "numeric_trial")

    assert out_refresh == expected
    assert sliced_off.text == expected
    assert rendered_off == expected
    assert sliced_off.telemetry.flag_enabled is False
    assert sliced_off.telemetry.dropped_entries == 0
    assert mem.last_telemetry is None

    # Stripping header matches legacy to_text() identically.
    expected_stripped = "\n".join(
        ln
        for ln in expected.splitlines()
        if not ln.startswith("<!--") and not ln.startswith("# AutoPilot Short")
    ).strip()
    assert out_legacy_to_text == expected_stripped


def test_per_operator_budgets_enforce_char_caps_and_emit_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOPILOT_PER_OPERATOR_CONTEXT_BUDGETS", "1")
    reset_flag_env_cache()
    assert per_operator_context_budgets_enabled() is True

    journal = _sample_journal(tmp_path, count=15)
    mem = ShortTermMemory(
        path=tmp_path / "stm.md",
        operator_budgets={
            "numeric_trial": OperatorContextBudget("numeric_trial", budget_tokens=150, max_entries=5),
            "debug": {"budget_chars": 1400, "max_entries": 10, "prefer_failures": True},
            "custom_op": 600,
        },
    )

    num_slice = mem.slice_for_operator(journal, "numeric_trial")
    dbg_slice = mem.slice_for_operator(journal, "debug")
    custom_slice = mem.slice_for_operator(journal, "custom_op")
    unknown_slice = mem.slice_for_operator(journal, "unknown_future_operator")

    assert num_slice.operator_name == "numeric_trial"
    assert num_slice.budget_chars == 600
    assert num_slice.used_chars == len(num_slice.text)
    assert num_slice.used_chars <= num_slice.budget_chars
    assert num_slice.dropped_entries > 0
    assert num_slice.telemetry.flag_enabled is True
    assert num_slice.telemetry.kept_entries + num_slice.dropped_entries == num_slice.telemetry.eligible_entries

    assert dbg_slice.operator_name == "debug"
    assert dbg_slice.budget_chars == 1400
    assert dbg_slice.used_chars == len(dbg_slice.text) <= 1400
    assert dbg_slice.used_chars > num_slice.used_chars

    assert custom_slice.operator_name == "custom_op"
    assert custom_slice.budget_chars == 600
    assert custom_slice.used_chars <= 600

    # Unknown operator falls back to default budget while preserving its operator_name.
    assert unknown_slice.operator_name == "unknown_future_operator"
    assert unknown_slice.budget_chars == DEFAULT_OPERATOR_BUDGETS["default"].effective_budget_chars
    assert unknown_slice.used_chars <= unknown_slice.budget_chars

    # Telemetry persisted on ShortTermMemory.
    assert isinstance(mem.get_budget_telemetry("numeric_trial"), ContextBudgetTelemetry)
    assert mem.get_budget_telemetry("debug") == dbg_slice.telemetry
    assert mem.get_budget_telemetry() == unknown_slice.telemetry


def test_deterministic_priority_eviction_prefers_frontier_failures_and_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_features(Features(autopilot_per_operator_context_budgets=True))
    journal = _sample_journal(tmp_path, count=10)
    entries = journal.entries_with_supersessions()

    # Tight budget (~2-3 entries) for debug operator (prefer_failures=True).
    s1 = render_operator_stm(entries, "debug", budget_chars=750, max_entries=3)
    s2 = render_operator_stm(entries, "debug", budget_chars=750, max_entries=3)

    assert s1.text == s2.text
    assert s1.telemetry == s2.telemetry
    assert s1.used_chars <= 750
    # Failure pattern F07 / frontier H09 should outrank plain dominated entries.
    assert "[t7]" in s1.text or "[t9]" in s1.text
    assert "[t1]" not in s1.text

    # Lineage priority: target_trial_id=5 has parent=4 and siblings; ancestor 4 should be prioritized.
    lin_slice = render_operator_stm(
        entries,
        "prompt_mutation:targeted_fix",
        target_trial_id=5,
        budget_chars=900,
        max_entries=3,
    )
    assert lin_slice.used_chars <= 900
    assert "[t4]" in lin_slice.text


def test_env_budget_overrides_and_zero_or_tiny_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOPILOT_PER_OPERATOR_CONTEXT_BUDGETS", "1")
    monkeypatch.setenv(
        "AUTOPILOT_OPERATOR_CONTEXT_BUDGETS",
        json.dumps({"gepa_optimize": {"budget_chars": 450, "max_entries": 4}}),
    )
    reset_flag_env_cache()

    resolved = resolve_operator_budget("gepa_optimize")
    assert resolved.effective_budget_chars == 450
    assert resolved.max_entries == 4

    journal = _sample_journal(tmp_path, count=6)
    mem = ShortTermMemory(path=tmp_path / "stm.md")

    gepa = mem.slice_for_operator(journal, "gepa_optimize")
    assert gepa.used_chars <= 450
    assert gepa.telemetry.operator_name == "gepa_optimize"

    zero_budget = mem.slice_for_operator(journal, "numeric_trial", budget_chars=0)
    assert zero_budget.text == ""
    assert zero_budget.used_chars == 0
    assert zero_budget.dropped_entries == 6
    assert zero_budget.telemetry.truncated is True

    tiny_budget = mem.slice_for_operator(journal, "numeric_trial", budget_chars=40)
    assert len(tiny_budget.text) <= 40
    assert tiny_budget.used_chars == len(tiny_budget.text)


def test_trust_filters_and_refresh_to_text_clear_with_flag_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOPILOT_PER_OPERATOR_CONTEXT_BUDGETS", "1")
    reset_flag_env_cache()

    journal = ExperimentJournal(journal_dir=tmp_path / "journal")
    journal.record(_entry(1, hypothesis="KEEP_ME", pareto_status="frontier"))
    journal.record(_entry(2, hypothesis="CORRUPT_DROP", bug_corrupted_by="contention"))
    journal.record(_entry(3, hypothesis="ERROR_DROP", outcome_status="error"))

    mem_path = tmp_path / "stm.md"
    mem = ShortTermMemory(path=mem_path)
    refreshed = mem.refresh_from_journal(journal, operator_name="controller")

    assert "KEEP_ME" in refreshed
    assert "CORRUPT_DROP" not in refreshed
    assert "ERROR_DROP" not in refreshed
    assert mem.last_telemetry is not None
    assert mem.last_telemetry.operator_name == "controller"
    assert mem.last_telemetry.eligible_entries == 1
    assert mem.last_telemetry.kept_entries == 1
    assert mem.last_telemetry.dropped_entries == 0
    assert "KEEP_ME" in mem.to_text("controller")
    assert "<!--" not in mem.to_text("controller")

    mem.clear()
    assert mem.last_telemetry is None
    assert mem.operator_telemetry == {}
    assert not mem_path.exists()
