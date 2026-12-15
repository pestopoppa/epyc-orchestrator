import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from orchestration.repl_memory.episodic_store import EpisodicStore
from orchestration.repl_memory.retriever import SkillAugmentedRouter
from orchestration.repl_memory.skill_bank import Skill, SkillBank
from src.api.services.memrl import _resolve_skillbank_dir
from src.api.services.routing_models import project_root


def test_skillbank_directory_resolution(tmp_path):
    sessions = tmp_path / "sessions"
    store = EpisodicStore(db_path=sessions, embedding_dim=4)
    try:
        assert _resolve_skillbank_dir(store) == sessions
    finally:
        store.close()
    assert _resolve_skillbank_dir(MagicMock(sqlite_path=None, db_path=tmp_path / "episodic.db")) == tmp_path
    assert _resolve_skillbank_dir(SimpleNamespace(db_path=sessions)) == sessions
    assert _resolve_skillbank_dir(SimpleNamespace()) == project_root() / "orchestration/repl_memory/sessions"


def test_skillbank_operations_across_threads(tmp_path):
    bank = SkillBank(db_path=tmp_path / "skills.db", faiss_path=tmp_path, embedding_dim=4)
    skill = Skill(id="s1", title="Test", skill_type="general", principle="Do it", when_to_apply="Always")
    vector = np.array([1, 0, 0, 0], dtype=np.float32)
    bank.store(skill, embedding=vector)
    errors = []

    def worker():
        try:
            assert bank.get_by_id("s1").id == "s1"
            assert bank.get_skills()[0].id == "s1"
            assert bank.search_by_embedding(vector)[0][0].id == "s1"
            bank.increment_retrieval(["s1"])
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    try:
        assert not errors
        assert bank.get_by_id("s1").retrieval_count == 1
    finally:
        bank.close()


@pytest.mark.parametrize("priors", [None, {"role": 0.8}])
def test_skill_router_forwards_optional_priors(priors):
    class Router:
        def route(self, task_ir, **kwargs):
            assert kwargs == ({} if priors is None else {"priors": priors})
            return ["role"], "strategy"

    embedder = SimpleNamespace(embed_task_ir=lambda task, side: None)
    retriever = SimpleNamespace(retrieve_for_task=lambda embedding, task_type: [])
    router = SkillAugmentedRouter(Router(), retriever, embedder)
    assert router.route({}, priors) == (["role"], "strategy")
    assert router.route_with_skills({}, priors) == (["role"], "strategy", "", [])


def test_skill_router_accepts_one_argument_router():
    router = SkillAugmentedRouter(
        SimpleNamespace(route=lambda task: (["role"], "strategy")),
        SimpleNamespace(retrieve_for_task=lambda embedding, task_type: []),
        SimpleNamespace(embed_task_ir=lambda task, side: None),
    )
    assert router.route_with_skills({}) == (["role"], "strategy", "", [])
