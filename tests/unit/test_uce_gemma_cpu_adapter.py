import os

import numpy as np
import pytest

from orchestration.repl_memory import uce_gemma_cpu_adapter as m


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(m.ENABLE_ENV, "1")


def _head(n=50, seed=0, **kw):
    w = np.random.default_rng(seed).normal(size=(n, 768)).astype(np.float32)
    return m.ConceptHead(w, **kw), w


def test_default_off():
    h, _ = _head()
    assert h(np.ones(768)) == []


def test_contract():
    with pytest.raises(ValueError):
        m.check_contract(np.ones(256))
    with pytest.raises(ValueError):
        m.check_contract(np.full(768, np.nan))
    assert m.check_contract(np.ones(768)).shape == (768,)


def test_cpu_pin_and_zero_vram(on):
    h, _ = _head()
    assert os.environ["HIP_VISIBLE_DEVICES"] == "-1" and h.device == "cpu"
    assert m.vram_used_mib() == 0
    m.assert_cpu_only()


def test_topk_threshold(on):
    h, w = _head(top_k=5, threshold=0.5)
    h.bias[3] = 5.0
    x = w[3] / 10
    hits = h(x)
    assert hits and hits[0].index == 3 and len(hits) <= 5
    assert all(a.score >= b.score and a.score > 0.5 for a, b in zip(hits, hits[1:] + hits[-1:]))
    assert h.latency_report()["peak_rss_mib"] > 0


def test_matching_and_persistence():
    a = np.random.default_rng(1).normal(size=(10, 768))
    r = m.persistence(a, a + 0.01)
    assert r["persistence"] == 1.0
    assert m.persistence(a, -a)["matched"] == 0


def test_sibling_cosine():
    c = np.array([[1, 0], [1, 0.0]] + [[0, 1]] * 0, dtype=np.float32)
    assert m.sibling_cosine(c, [[0, 1]]) == pytest.approx(1.0)


def test_sparse_vs_dense(on):
    h, w = _head(n=100, threshold=0.9, top_k=10)
    docs = w[:20] * 4
    r = m.compare_sparse_vs_dense(docs, docs[:5], h, k=1)
    assert r["recall_vs_dense"] == 1.0 and r["sparse_coverage"] == 1.0


def test_drift():
    v = np.random.default_rng(2).normal(size=768)
    assert m.pooling_drift(v, v)["cosine"] == pytest.approx(1.0)
