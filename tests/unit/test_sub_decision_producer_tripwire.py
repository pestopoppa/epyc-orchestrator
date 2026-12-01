"""GUARD: `memories.sub_decision` has live producers AND actually populates in SQLite.

HISTORY (W-25). Originally a tripwire asserting zero producers while
`memories.sub_decision` was 0 / 64,515 with no producer anywhere. Now that live
write paths in `QScorer`, `ProcedureRegistry`, `seed_loader`, `ReplayEngine`,
and `mode_bias_audit` pass `sub_decision=`, this test enforces both halves of
the contract:

1. Structural: >= 1 live producer `sub_decision=` site exists in tracked source
   outside `episodic_store.py` and `backfill_sub_decision.py`, including
   `orchestration/repl_memory/q_scorer.py`.
2. End-to-end population: driving `ProgressLogger -> ProgressReader -> QScorer
   -> EpisodicStore` (routing, escalation, external scoring, and
   `ORCHESTRATOR_Q_TD_WRITE=1` updates) populates non-null `memories.sub_decision`
   in SQLite in 100% agreement with `classify_sub_decision`, while preserving
   NULL polarity on non-sub-decision routing events.
"""
from __future__ import annotations

import re
import sqlite3
import subprocess
from pathlib import Path

import numpy as np

from orchestration.repl_memory.episodic_store import EpisodicStore
from orchestration.repl_memory.progress_logger import ProgressLogger, ProgressReader
from orchestration.repl_memory.q_scorer import QScorer
from src.classifiers.subdecision_taxonomy import classify_sub_decision

REPO = Path(__file__).resolve().parents[2]

#: Files allowed to mention `sub_decision=` as storage/backfill definitions
#: rather than live producers.
_ALLOWED = ("orchestration/repl_memory/episodic_store.py",
            "scripts/memory/backfill_sub_decision.py")

_SEARCH_ROOTS = ("src", "scripts", "orchestration")


class _StubEmbedder:
    """Deterministic non-degenerate unit vectors for hermetic EpisodicStore tests."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _vec(self, seed_text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(seed_text)) % (2**32))
        vec = rng.standard_normal(self.dim).astype(np.float32)
        return vec / np.linalg.norm(vec)

    def embed_task_ir(self, task_ir: dict, *, side: str) -> np.ndarray:
        return self._vec(str(task_ir.get("objective", "")))

    def embed_failure_context(
        self, failure_context: dict, *, side: str
    ) -> np.ndarray:
        return self._vec(str(failure_context.get("reason", "")))


def _producer_call_sites() -> list[str]:
    """Every `sub_decision=` keyword-argument site outside the store and backfill."""
    out = subprocess.run(
        ["git", "grep", "-n", "sub_decision=", "--", *_SEARCH_ROOTS],
        cwd=REPO, capture_output=True, text=True, check=False).stdout
    hits = []
    for line in out.splitlines():
        if not line.strip():
            continue
        path = line.split(":", 1)[0]
        if path.endswith(_ALLOWED) or any(path == a for a in _ALLOWED):
            continue
        # A definition or a signature default is not a producer.
        if re.search(r"sub_decision=\s*(None|Optional|self\.sub_decision)\b", line):
            continue
        hits.append(line)
    return hits


def test_sub_decision_has_live_producers() -> None:
    """Assert >= 1 live `sub_decision=` producer call site is wired."""
    hits = _producer_call_sites()
    assert len(hits) >= 1, (
        "Expected at least 1 live `sub_decision=` producer call site outside "
        "episodic_store.py and backfill_sub_decision.py"
    )
    hit_paths = {line.split(":", 1)[0] for line in hits}
    assert "orchestration/repl_memory/q_scorer.py" in hit_paths, (
        f"Expected q_scorer.py among live producers, got {sorted(hit_paths)}"
    )


def test_sub_decision_populates_end_to_end_in_live_store(tmp_path: Path) -> None:
    """Drive ProgressLogger -> QScorer -> EpisodicStore and verify non-null DB rows."""
    store = EpisodicStore(db_path=tmp_path / "sessions", use_faiss=True)
    log_dir = tmp_path / "progress"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = ProgressLogger(log_dir=log_dir, buffer_size=1)
    reader = ProgressReader(log_dir=log_dir)
    scorer = QScorer(
        store=store,
        embedder=_StubEmbedder(store.embedding_dim),
        logger=logger,
        reader=reader,
    )
    try:
        # 1. Plain routing event -> NULL polarity preserved; escalation -> "spawn"
        logger.log_task_started(
            task_id="task-escalate",
            task_ir={"task_type": "code", "objective": "fix recursive bug", "priority": "normal"},
            routing_decision=["frontdoor"],
            routing_strategy="rules",
            routing_meta={"assigned_role": "thinker"},
        )
        logger.log_escalation(
            task_id="task-escalate",
            from_tier="frontdoor",
            to_tier="architect_general",
            reason="needs architectural escalation",
        )
        logger.log_task_completed(task_id="task-escalate", success=True)

        # 2. Delegation routing event -> "delegate"
        logger.log_task_started(
            task_id="task-delegate",
            task_ir={"task_type": "code", "objective": "delegate module build", "priority": "normal"},
            routing_decision=["delegate:worker_general"],
            routing_strategy="rules",
            routing_meta={"assigned_role": "worker"},
        )
        logger.log_task_completed(task_id="task-delegate", success=True)
        logger.flush()

        res_esc = scorer._score_task("task-escalate")
        assert res_esc["memories_created"] == 2
        scorer.reader._recent_cache = None
        res_del = scorer._score_task("task-delegate")
        assert res_del["memories_created"] == 1

        # 3. External scoring across remaining sub-decision classes + plain NULL
        scorer.score_external_result(
            "merge worker results",
            "aggregate:children",
            0.8,
            context={"task_type": "orchestration"},
        )
        scorer.score_external_result(
            "finish loop",
            "repl_done",
            0.9,
            context={"task_type": "orchestration"},
        )
        scorer.score_external_result(
            "send response",
            "tool_response:llm_query",
            0.7,
            context={"task_type": "orchestration"},
        )
        scorer.score_external_result(
            "direct chat turn",
            "frontdoor:direct",
            0.6,
            context={"task_type": "chat"},
        )
        store.flush()

        with sqlite3.connect(store.sqlite_path) as conn:
            non_null_count = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE sub_decision IS NOT NULL"
            ).fetchone()[0]
            rows = conn.execute(
                "SELECT action, action_type, sub_decision FROM memories"
            ).fetchall()

        assert non_null_count == 5
        assert len(rows) == 7

        observed = {(action, action_type): sd for action, action_type, sd in rows}
        assert observed[("frontdoor", "routing")] is None
        assert observed[("frontdoor:direct", "routing")] is None
        assert observed[("escalate:frontdoor->architect_general", "escalation")] == "spawn"
        assert observed[("delegate:worker_general", "routing")] == "delegate"
        assert observed[("aggregate:children", "routing")] == "aggregate"
        assert observed[("repl_done", "routing")] == "stop"
        assert observed[("tool_response:llm_query", "routing")] == "communicate"

        # 100% agreement with backfill classifier + round-trip via EpisodicStore API
        for mem in store.get_all_memories():
            assert mem.sub_decision == classify_sub_decision(mem.action, mem.action_type)
    finally:
        store.close()


def test_sub_decision_update_path_backfills_null_without_overwrite(
    tmp_path: Path, monkeypatch
) -> None:
    """ORCHESTRATOR_Q_TD_WRITE=1 merges sub_decision when NULL, never overwrites."""
    monkeypatch.setenv("ORCHESTRATOR_Q_TD_WRITE", "1")
    monkeypatch.setenv("ORCHESTRATOR_Q_TD_MATCH_K", "10")
    store = EpisodicStore(db_path=tmp_path / "sessions", use_faiss=True)
    log_dir = tmp_path / "progress"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = ProgressLogger(log_dir=log_dir, buffer_size=1)
    scorer = QScorer(
        store=store,
        embedder=_StubEmbedder(store.embedding_dim),
        logger=logger,
        reader=ProgressReader(log_dir=log_dir),
    )
    try:
        # Seed a legacy NULL-sub_decision escalation row for the same (reason, action)
        reason = "legacy escalation without sub_decision"
        emb = scorer.embedder.embed_failure_context({"reason": reason}, side="document")
        mid = store.store(
            embedding=emb,
            action="escalate:frontdoor->architect_general",
            action_type="escalation",
            context={"objective": reason, "task_type": "escalation"},
            outcome="success",
            initial_q=0.5,
            sub_decision=None,
        )
        store.flush()

        logger.log_task_started(
            task_id="task-td-esc",
            task_ir={"task_type": "code", "objective": "trigger escalation", "priority": "normal"},
            routing_decision=["frontdoor"],
            routing_strategy="rules",
        )
        logger.log_escalation(
            task_id="task-td-esc",
            from_tier="frontdoor",
            to_tier="architect_general",
            reason=reason,
        )
        logger.log_task_completed(task_id="task-td-esc", success=True)
        logger.flush()

        res = scorer._score_task("task-td-esc")
        assert res["memories_updated"] == 1

        mem = store.get_by_id(mid)
        assert mem is not None
        assert mem.sub_decision == "spawn"

        # Existing non-null sub_decision must not be overwritten
        assert store.merge_row_metadata(mid, sub_decision="delegate") is False
        assert store.get_by_id(mid).sub_decision == "spawn"
    finally:
        store.close()


def test_the_column_and_its_machinery_are_all_still_present() -> None:
    """Guards against accidental removal of the column or backfill script."""
    store = (REPO / "orchestration/repl_memory/episodic_store.py").read_text(encoding="utf-8")
    assert "sub_decision" in store
    assert (REPO / "scripts/memory/backfill_sub_decision.py").exists()
