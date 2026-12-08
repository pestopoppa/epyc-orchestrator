"""W6 closure audit: strategy evidence must follow the folded journal.

Consumer inventory (src/, scripts/, orchestration/):
* autopilot.py/actions.py: journal retrieval + convention selectors; explicit
  operator seeds are curated input, intentionally independent of trial outcomes.
* prompt_forge._coverage_retrieve: journal gateway; raw reads support offline
  callers only. The live actions caller requires the gateway and passes journal.
* knowledge_distiller: strategy_entries_for_distillation; structural_lab:
  strategy_rows_for_compression/strategy_rows_for_staleness_scan. Their legacy
  SQL fallbacks reject supplied journal/exclusion contexts.
* strategy_projection_report: folded frontier/consult projection audit, dry-run
  by default. dashboard, audit_journal_staleness, optimization_brief and
  handoff_closure_candidate_report: read-only diagnostics, not learned guidance.
* seed_operator_strategies: administrative ID checks, seeding and purge;
  reembed_stores_eg2: index maintenance; episodic_control: isolated experiment.
* evolution_manager writes strategies from filtered journal evidence, not store
  retrieval. known_null_corpus uses an ephemeral fixture. Other retrieve calls
  belong to corpus retrieval, not StrategyStore.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from experiment_journal import ExperimentJournal, JournalEntry
from orchestration.repl_memory.strategy_store import (
    StrategyStore,
    excluded_strategy_evidence_trial_ids,
)

ROOT = Path(__file__).resolve().parents[2]
# Implementation dispatch and isolated temporary-store experiment only; no
# production/autopilot reader or read-only CLI needs a whole-file exemption.
RAW_READ_ALLOWLIST = {
    "orchestration/repl_memory/strategy_store.py",
    "orchestration/repl_memory/episodic_control.py",  # TemporaryDirectory control/candidate stores.
}


def _raw_strategy_reads(source: str) -> list[int]:
    tree = ast.parse(source)
    store_names = {"strategy_store"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if ast.unparse(node.value.func).split(".")[-1] == "StrategyStore":
                store_names.update(ast.unparse(target) for target in node.targets)
        if isinstance(node, ast.arg) and node.annotation is not None:
            if "StrategyStore" in ast.unparse(node.annotation):
                store_names.add(node.arg)
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "retrieve"
        and (
            ast.unparse(node.func.value) in store_names
            or ast.unparse(node.func.value).endswith(".strategy_store")
        )
        and not any(keyword.arg == "excluded_trial_ids" for keyword in node.keywords)
    ]


def test_live_strategy_readers_use_quarantine_gateway():
    violations = []
    for directory in ("src", "scripts/autopilot", "orchestration/repl_memory"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            relative = path.relative_to(ROOT).as_posix()
            if relative in RAW_READ_ALLOWLIST:
                continue
            source = path.read_text(encoding="utf-8")
            raw_lines = set(_raw_strategy_reads(source))
            if relative == "scripts/autopilot/species/prompt_forge.py":
                # This function IS the journal gateway. Its two raw calls are
                # offline compatibility; separately pin the sole live boundary.
                gateway = next(
                    node
                    for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.FunctionDef) and node.name == "_coverage_retrieve"
                )
                gateway_source = ast.get_source_segment(source, gateway)
                assert (
                    'journal is not None and hasattr(strategy_store, "retrieve_for_journal")'
                    in gateway_source
                )
                calls = [node for node in ast.walk(gateway) if isinstance(node, ast.Call)]
                journal_calls = [
                    node
                    for node in calls
                    if isinstance(node.func, ast.Attribute)
                    and node.func.attr == "retrieve_for_journal"
                ]
                assert journal_calls
                assert all(
                    any(
                        kw.arg == "journal" and ast.unparse(kw.value) == "journal"
                        for kw in call.keywords
                    )
                    for call in journal_calls
                )
                offline_calls = [
                    node
                    for node in calls
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "retrieve"
                ]
                assert {ast.unparse(call) for call in offline_calls} == {
                    "strategy_store.retrieve(query_text, k=k, species=species)",
                    "strategy_store.retrieve(query_text, k=k)",
                }
                assert len(offline_calls) == 2
                # The journal-aware branch must return before either raw call.
                assert all(call.lineno > gateway.body[0].end_lineno for call in offline_calls)
                raw_lines -= {call.lineno for call in offline_calls}
            violations.extend(f"{relative}:{line}" for line in sorted(raw_lines))
    assert not violations, "Unquarantined strategy reads: " + ", ".join(violations)


def test_prompt_forge_live_boundary_requires_journal_gateway():
    path = ROOT / "scripts/autopilot/actions.py"
    tree = ast.parse(path.read_text())
    callers = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            calls = [
                call
                for call in ast.walk(node)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "diversity_coverage_penalty"
            ]
            if calls:
                callers.append(node.name)
                source = ast.unparse(node)
                assert (
                    "if not hasattr(ctx.strategy_store, 'retrieve_for_journal'):\n        return None"
                    in source
                )
                assert all(
                    any(
                        kw.arg == "journal" and ast.unparse(kw.value) == "ctx.journal"
                        for kw in call.keywords
                    )
                    for call in calls
                )
    assert callers == ["_mutation_diversity_coverage_pressure"]
    # No other production caller may silently acquire the offline fallback.
    for directory in ("src", "scripts/autopilot"):
        for path in (ROOT / directory).rglob("*.py"):
            if path.name in {"actions.py", "prompt_forge.py"}:
                continue
            assert "diversity_coverage_penalty(" not in path.read_text()
            assert "_coverage_retrieve(" not in path.read_text()


@pytest.mark.parametrize("receiver", ["strategy_store", "ctx.strategy_store", "memory"])
def test_static_guard_detects_unfiltered_reads(receiver):
    prefix = "memory = StrategyStore()\n" if receiver == "memory" else ""
    assert _raw_strategy_reads(prefix + f"{receiver}.retrieve('query')")
    assert not _raw_strategy_reads(
        prefix + f"{receiver}.retrieve('query', excluded_trial_ids=excluded)"
    )
    assert not _raw_strategy_reads(f"{receiver}.retrieve_for_journal('query', journal=j)")


class _Embedder:
    def embed_text(self, text: str, *, side: str) -> np.ndarray:
        return np.ones(8, dtype=np.float32) / np.sqrt(8)


@pytest.mark.parametrize(
    "fields",
    [
        {"bug_corrupted_by": "superseded"},
        {"bug_corrupted_by": "resource_contention"},
        {"eval_details": {"learning_exclusion": {"by": "w6-audit"}}},
        {"keep_revert_decision": "excluded"},
        {"outcome_status": "error"},
    ],
    ids=["superseded", "corrupted", "learning-excluded", "excluded", "error"],
)
def test_folded_journal_quarantines_all_strategy_views(tmp_path, fields):
    journal_dir = tmp_path / "journal"
    journal = ExperimentJournal(journal_dir=journal_dir)
    for trial_id in (1, 2):
        journal.record(
            JournalEntry(
                trial_id=trial_id,
                timestamp="2026-07-01T00:00:00Z",
                species="prompt_forge",
                action_type="prompt_mutation",
                tier=1,
                quality=1.0,
                speed=40.0,
                cost=0.1,
                reliability=1.0,
                pareto_status="frontier",
            )
        )
    with_store = StrategyStore(tmp_path / "strategies", embedding_dim=8, embedder=_Embedder())
    try:
        good = with_store.store("strategy clean", "strategy clean", 1, "prompt_forge")
        bad = with_store.store("strategy unsafe", "strategy unsafe", 2, "prompt_forge")
        mixed = with_store.store(
            "strategy mixed", "strategy mixed", 1, "prompt_forge", evidence_trial_ids=[1, 2]
        )
        good_convention = with_store.add_convention("clean", [good], 0.3, (1, 1), [1])
        bad_convention = with_store.add_convention("mixed", [good, bad], 0.3, (1, 2), [1, 2])
        assert {
            e.id for e in with_store.retrieve_for_journal("strategy", journal=journal, k=20)
        } == {good, bad, mixed}
        db_before = with_store._conn.serialize()
        journal.append_supersession_event(
            target_trial_ids=[2],
            fields=fields,
            reason="W6 regression",
            policy_version="w6",
            actor="test",
        )
        # Reopen to exercise persisted event replay, not an in-memory fake fold.
        folded = ExperimentJournal(journal_dir=journal_dir)
        assert not journal.all_entries()[1].bug_corrupted_by
        assert excluded_strategy_evidence_trial_ids(folded) == {2}
        assert {
            e.id for e in with_store.retrieve_for_journal("strategy", journal=folded, k=20)
        } == {good}
        assert {
            e["id"] for e in with_store.strategy_entries_for_distillation("raw", journal=folded)
        } == {good}
        assert {r["id"] for r in with_store.strategy_rows_for_compression(journal=folded)} == {good}
        assert {c["id"] for c in with_store.list_conventions(journal=folded)} == {good_convention}
        assert {c["id"] for c in with_store.list_conventions()} == {good_convention, bad_convention}
        report = with_store.frontier_journal_projection_report(folded)
        assert report["expected_count"] == 1
        assert report["skipped_count"] == 1
        assert with_store._conn.serialize() == db_before
    finally:
        with_store.close()
