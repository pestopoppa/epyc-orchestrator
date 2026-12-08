"""Persistent scaffold eligibility and blended-cost replay."""

import numpy as np
import pytest

from orchestration.repl_memory.episodic_store import EpisodicStore
from orchestration.repl_memory.retriever import RetrievalConfig, TwoPhaseRetriever
from src.autopilot_core.scaffold_nothink_composite import BlendedCost, blended_cost_ratio
from src.classifiers.subdecision_taxonomy import (
    VALID_SUBDECISIONS,
    classify_sub_decision,
    normalise_subdecision,
)


class Embedder:
    def __init__(self, embedding):
        self.embedding = embedding

    def embed_task_ir(self, task_ir, side):
        return self.embedding


@pytest.fixture
def embedding():
    return np.random.default_rng(42).standard_normal(1024).astype(np.float32)


def write(store, embedding, band, task_class="code", action="apply_scaffold"):
    return store.store(
        embedding,
        action,
        "scaffold_eligible",
        {"task_class": task_class, "difficulty_band": band},
        initial_q=0.5,
    )


def retrieve(store, embedding, band, task_class="code"):
    retriever = TwoPhaseRetriever(store, Embedder(embedding), RetrievalConfig(min_similarity=0.5))
    return retriever.retrieve_for_scaffold_eligibility({}, task_class, band)


def test_taxonomy():
    assert "scaffold_eligible" in VALID_SUBDECISIONS
    assert normalise_subdecision("SCAFFOLD_ELIGIBLE") == "scaffold_eligible"
    assert classify_sub_decision("apply_scaffold", "scaffold_eligible") == "scaffold_eligible"


def test_round_trip_and_cell_discrimination(tmp_path, embedding):
    path = tmp_path / "sessions"
    store = EpisodicStore(db_path=path, use_faiss=True)
    hard = write(store, embedding, "hard")
    easy = write(store, embedding, "easy")
    write(store, embedding, "hard", task_class="math")
    store.update_q_value(hard, 1, learning_rate=1)
    store.update_q_value(easy, 0, learning_rate=1)
    store.close()
    store = EpisodicStore(db_path=path, use_faiss=True)
    try:
        result = retrieve(store, embedding, "hard")
        assert len(result) == 1
        assert result[0].memory.id == hard
        assert result[0].memory.sub_decision == "scaffold_eligible"
        assert result[0].q_value == 1
        assert retrieve(store, embedding, "easy")[0].q_value == 0
        assert retrieve(store, embedding, "medium") == []
    finally:
        store.close()


def test_replay_blended_cost(tmp_path, embedding):
    store = EpisodicStore(db_path=tmp_path / "sessions", use_faiss=True)
    try:
        hard = write(store, embedding, "hard")
        easy = write(store, embedding, "easy")
        scaffold = blended_cost_ratio(BlendedCost(wall_clock_ms=100, gpu_generation_ms=20), 100)
        overthinking = blended_cost_ratio(BlendedCost(wall_clock_ms=300), 100)
        saturated = blended_cost_ratio(BlendedCost(wall_clock_ms=80), 100)
        for _ in range(5):
            store.update_scaffold_eligibility(
                hard,
                scaffold_correct=True,
                baseline_correct=False,
                scaffold_cost_ratio=scaffold,
                baseline_cost_ratio=overthinking,
            )
            store.update_scaffold_eligibility(
                easy,
                scaffold_correct=True,
                baseline_correct=True,
                scaffold_cost_ratio=scaffold,
                baseline_cost_ratio=saturated,
            )
        assert retrieve(store, embedding, "hard")[0].q_value > 0.5
        assert retrieve(store, embedding, "easy")[0].q_value < 0.5
    finally:
        store.close()
