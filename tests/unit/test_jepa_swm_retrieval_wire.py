import hashlib
import math
import pickle
import sys
import zipfile

import numpy as np
import pytest

from orchestration.repl_memory.skill_bank import Skill, SkillBank
from orchestration.repl_memory.swm_lite import (
    DEFAULT_JEPA_RANKER_DIR,
    JepaCheckpointIntegrityError,
    JepaSwmReranker,
    rerank_candidates_jepa_swm,
    verify_jepa_checkpoint_sha256,
)
from src.features import Features, get_features, reset_features

FLAG_ENV = "ORCHESTRATOR_JEPA_SWM_RETRIEVAL"
CHECKPOINT = DEFAULT_JEPA_RANKER_DIR / "student_ranker.pt"
PROMOTED_SHA256 = "431fbc84eab0fc32691cf2fc9cc1c57dc79b7b7e5cc65ceed25231d9d63ab197"


@pytest.fixture
def set_jepa_flag(monkeypatch):
    def set_flag(enabled):
        if enabled is None:
            monkeypatch.delenv(FLAG_ENV, raising=False)
        else:
            monkeypatch.setenv(FLAG_ENV, str(int(enabled)))
        reset_features()

    yield set_flag
    reset_features()


@pytest.fixture
def synthetic_ranker():
    return JepaSwmReranker(
        w0=np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32),
        b0=np.zeros(2, dtype=np.float32),
        w2=np.eye(2, dtype=np.float32),
        b2=np.array([0, 1], dtype=np.float32),
    )


def test_real_checkpoint_integrity_and_numpy_rerank(monkeypatch):
    assert CHECKPOINT.stat().st_size == 60_282_601
    for receipt in ("SHA256SUMS", "manifest.json"):
        assert verify_jepa_checkpoint_sha256(CHECKPOINT, CHECKPOINT.with_name(receipt)) == (
            PROMOTED_SHA256
        )

    monkeypatch.setitem(sys.modules, "torch", None)
    ranker = JepaSwmReranker.from_checkpoint()
    weights = (ranker.w0, ranker.b0, ranker.w2, ranker.b2)
    assert [weight.shape for weight in weights] == [(768, 1536), (768,), (768, 768), (768,)]
    assert all(weight.dtype == np.float32 for weight in weights)

    query = np.zeros(768, dtype=np.float32)
    query[0] = 1
    action = np.zeros_like(query)
    prediction = ranker.predict_next_state(query, action)
    goals = np.stack((query, prediction))
    scores = ranker.score_candidates(query, action, goals)
    assert np.isfinite(scores).all()
    assert scores[0] < scores[1] == 0
    np.testing.assert_array_equal(scores, ranker.score_candidates(query, action, goals))
    result = rerank_candidates_jepa_swm(
        ["query", "prediction"], query_embedding=query, candidate_embeddings=goals, enabled=True
    )
    assert result == [("prediction", 0), ("query", scores[0])]


def test_flag_defaults_and_no_checkpoint_io(monkeypatch, set_jepa_flag):
    set_jepa_flag(None)
    assert Features().jepa_swm_retrieval is False
    assert get_features(production=False).jepa_swm_retrieval is False
    assert get_features(production=True).jepa_swm_retrieval is False

    def unexpected_load(*args, **kwargs):
        pytest.fail("Default-off retrieval attempted to load a checkpoint")

    monkeypatch.setattr(JepaSwmReranker, "from_checkpoint", unexpected_load)
    assert rerank_candidates_jepa_swm(
        ["orthogonal", "parallel", "parallel tie", "opposite"],
        query_embedding=np.array([1, 0]),
        candidate_embeddings=np.array([[0, 1], [1, 0], [4, 0], [-1, 0]]),
    ) == [("parallel", 1.0), ("parallel tie", 1.0), ("orthogonal", 0.0), ("opposite", -1.0)]


def test_flag_on_uses_exact_gelu_and_negative_l2(set_jepa_flag, synthetic_ranker):
    set_jepa_flag(True)
    query = np.array([1, 0], dtype=np.float32)
    action = np.array([-1, 0], dtype=np.float32)
    goals = np.eye(2, dtype=np.float32)
    predicted_x = -0.5 * (1 + math.erf(-1 / math.sqrt(2)))
    np.testing.assert_allclose(synthetic_ranker.predict_next_state(query, action), [predicted_x, 1])
    ranked = rerank_candidates_jepa_swm(
        ["cosine", "energy"],
        query_embedding=query,
        candidate_embeddings=goals,
        action_embedding=action,
        ranker=synthetic_ranker,
    )
    assert [name for name, _ in ranked] == ["energy", "cosine"]
    assert [score for _, score in ranked] == pytest.approx(
        [-abs(predicted_x), -math.hypot(predicted_x - 1, 1)]
    )


def test_tampered_checkpoint_fails_closed(tmp_path, caplog):
    tampered = tmp_path / CHECKPOINT.name
    tampered.write_bytes(b"tampered checkpoint")
    (tmp_path / "SHA256SUMS").write_text(f"{PROMOTED_SHA256}  {tampered.name}\n")
    with pytest.raises(JepaCheckpointIntegrityError, match="SHA-256 mismatch"):
        verify_jepa_checkpoint_sha256(tampered)
    with pytest.raises(JepaCheckpointIntegrityError, match="SHA-256 mismatch"):
        JepaSwmReranker.from_checkpoint(tmp_path)
    assert rerank_candidates_jepa_swm(
        ["energy", "cosine"],
        query_embedding=np.array([1, 0]),
        candidate_embeddings=np.array([[0, 1], [1, 0]]),
        enabled=True,
        checkpoint_dir=tmp_path,
    ) == [("cosine", 1.0), ("energy", 0.0)]
    assert "using cosine similarity" in caplog.text


def test_missing_checkpoint_and_model_dimension_fall_back(tmp_path, caplog, synthetic_ranker):
    with pytest.raises(JepaCheckpointIntegrityError):
        verify_jepa_checkpoint_sha256(tmp_path / CHECKPOINT.name)
    for ranker in (None, synthetic_ranker):
        assert rerank_candidates_jepa_swm(
            ["orthogonal", "parallel"],
            query_embedding=np.array([1, 0, 0]),
            candidate_embeddings=np.array([[0, 1, 0], [1, 0, 0]]),
            enabled=True,
            checkpoint_dir=tmp_path,
            ranker=ranker,
        ) == [("parallel", 1.0), ("orthogonal", 0.0)]
    assert "Cannot decode" in caplog.text
    assert "JEPA goals must have width 2" in caplog.text


def test_valid_checksum_does_not_allow_unlisted_pickle_globals(tmp_path):
    checkpoint = tmp_path / CHECKPOINT.name
    with zipfile.ZipFile(checkpoint, "w") as archive:
        archive.writestr("ranker/data.pkl", pickle.dumps({"predictor": tmp_path}))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  {checkpoint.name}\n")
    with pytest.raises(JepaCheckpointIntegrityError, match="Unsupported checkpoint global"):
        JepaSwmReranker.from_checkpoint(tmp_path)


def test_skillbank_reranks_before_top_k(tmp_path, monkeypatch, set_jepa_flag, synthetic_ranker):
    set_jepa_flag(None)
    bank = SkillBank(tmp_path / "skills.db", faiss_path=tmp_path, embedding_dim=2)
    query = np.array([1, 0], dtype=np.float32)
    bank.store(
        Skill(
            id="cosine",
            title="Cosine",
            skill_type="tool_use",
            principle="Cosine",
            when_to_apply="Always",
        ),
        query.copy(),
    )
    bank.store(
        Skill(
            id="energy",
            title="Energy",
            skill_type="tool_use",
            principle="Energy",
            when_to_apply="Always",
        ),
        np.array([0.6, 0.8], dtype=np.float32),
    )
    loads = []

    def load(checkpoint_dir):
        loads.append(checkpoint_dir)
        return synthetic_ranker

    monkeypatch.setattr(JepaSwmReranker, "from_checkpoint", load)
    try:
        baseline = bank.search_by_embedding(query, k=2, min_similarity=0.5)
        assert [(skill.id, score) for skill, score in baseline] == [
            ("cosine", 1.0),
            ("energy", pytest.approx(0.6)),
        ]
        assert bank.search_by_embedding(query, k=1, min_similarity=0.5) == baseline[:1]
        assert not loads

        set_jepa_flag(True)
        assert bank.search_by_embedding(query, k=1, min_similarity=0.5) == baseline[1:]
        assert bank.find_duplicates(query, threshold=0.5) == baseline
        assert loads == [DEFAULT_JEPA_RANKER_DIR]
    finally:
        bank.close()
