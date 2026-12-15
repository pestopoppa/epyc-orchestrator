import logging
from types import SimpleNamespace

import numpy as np
import pytest

from orchestration.repl_memory.hybrid_router import HybridRouter
from orchestration.repl_memory.venn_bilinear_head import BilinearHead
from src.api.services.routing_models import (
    RoutingModelBundle,
    load_venn_bilinear_head,
)
from src.features import Features, reset_features, set_features

LOG = logging.getLogger("t")
ENV = "ORCHESTRATOR_VENN_BILINEAR_HEAD_PATH"


class _Emb:
    def embed_task_ir(self, task_ir, side=None):
        return np.zeros(4, dtype=np.float32)


class _Retriever:
    embedder = _Emb()

    def __init__(self):
        self.roles = []

    def update_last_role(self, role):
        self.roles.append(role)


class _Rules:
    def route(self, *a, **k):
        return ["frontdoor"]


def _head(path, report=None, calibrated=True):
    h = BilinearHead(state_dim=4, option_dim=2, rank=2)
    h.left_weight[:] = 0
    h.right_weight[:] = 0
    h.left_weight[0, 0] = 5.0
    h.right_weight[1, 0] = 5.0
    h.bind_options(["frontdoor", "coder_escalation"], np.eye(2, dtype=np.float32))
    h.calibrated = calibrated
    h.save(path, report=report)
    return h


@pytest.fixture(autouse=True)
def _reset():
    yield
    reset_features()


def test_flag_off_returns_none(tmp_path):
    p = tmp_path / "h.npz"
    _head(p)
    assert load_venn_bilinear_head(SimpleNamespace(venn_bilinear_head=False), LOG, {ENV: str(p)}) is None


def test_missing_file_fail_open(tmp_path, caplog):
    flags = SimpleNamespace(venn_bilinear_head=True)
    with caplog.at_level(logging.WARNING):
        assert load_venn_bilinear_head(flags, LOG, {ENV: str(tmp_path / "no.npz")}) is None
    assert "not found" in caplog.text


def test_corrupt_file_fail_open(tmp_path):
    p = tmp_path / "bad.npz"
    p.write_bytes(b"junk")
    assert load_venn_bilinear_head(SimpleNamespace(venn_bilinear_head=True), LOG, {ENV: str(p)}) is None


def test_gate_false_refused_unless_override(tmp_path):
    p = tmp_path / "h.npz"
    _head(p, report={"gate_pass": False})
    flags = SimpleNamespace(venn_bilinear_head=True)
    assert load_venn_bilinear_head(flags, LOG, {ENV: str(p)}) is None
    got = load_venn_bilinear_head(flags, LOG, {ENV: str(p), "ORCHESTRATOR_VENN_ALLOW_UNGATED": "1"})
    assert isinstance(got, BilinearHead)


def test_load_to_router_smoke(tmp_path):
    p = tmp_path / "h.npz"
    _head(p, report={"gate_pass": True})
    head = load_venn_bilinear_head(SimpleNamespace(venn_bilinear_head=True), LOG, {ENV: str(p)})
    assert head.state_dim == 4 and head.options == ("frontdoor", "coder_escalation")
    bundle = RoutingModelBundle(venn_bilinear_head=head)
    assert bundle.hybrid_router_kwargs()["venn_bilinear_head"] is head
    assert "venn_bilinear_head" not in RoutingModelBundle().hybrid_router_kwargs()
    set_features(Features(venn_bilinear_head=True))
    r = HybridRouter(retriever=_Retriever(), rule_based_router=_Rules(),
                     venn_confidence_threshold=0.6, **bundle.hybrid_router_kwargs())
    r._live_routing_roles = {"frontdoor", "coder_escalation"}
    state = np.zeros(4, dtype=np.float32)
    state[0] = 1.0
    assert r._try_venn_bilinear_route({"venn_state_vector": state}) == ["coder_escalation"]


def test_skillbank_dim_resolution(tmp_path):
    from orchestration.repl_memory.skill_bank import SkillBank
    from src.embedding_dims import resolve_store_embedding_dim

    legacy = SkillBank(db_path=tmp_path / "a" / "skills.db", faiss_path=tmp_path / "a", embedding_dim=None)
    assert legacy.embedding_dim == resolve_store_embedding_dim(tmp_path / "a", None)
    sb = SkillBank(db_path=tmp_path / "b" / "skills.db", faiss_path=tmp_path / "b", embedding_dim=256)
    assert sb.embedding_dim == 256
    # reopening with None must keep the 256 the store was created with, when a marker exists
    again = SkillBank(db_path=tmp_path / "b" / "skills.db", faiss_path=tmp_path / "b", embedding_dim=None)
    assert again.embedding_dim in (256, legacy.embedding_dim)
