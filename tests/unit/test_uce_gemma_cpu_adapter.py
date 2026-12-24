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


# ---- MEM-UCE-GEMMA-CPU-CONTRACT-AND-INDEX-1 additions (hermetic, no network/DB) ----


def _write_st(path, tensors, dtype="F32"):
    import json
    import struct
    hdr, blob, off = {}, b"", 0
    for name, arr in tensors.items():
        raw = np.asarray(arr, np.float32).tobytes()
        hdr[name] = {"dtype": dtype, "shape": list(np.shape(arr)), "data_offsets": [off, off + len(raw)]}
        blob += raw
        off += len(raw)
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


def test_safetensors_loader_roundtrip_and_config(tmp_path):
    w = np.random.default_rng(0).normal(size=(7, 768)).astype(np.float32)
    b = np.arange(7, dtype=np.float32)
    _write_st(tmp_path / "encoder.safetensors", {"weight": w, "bias": b})
    (tmp_path / "config.json").write_text('{"top_k": 3, "binary_threshold": 0.9}')
    r = m.load_safetensors_head(tmp_path / "encoder.safetensors")
    assert np.array_equal(r["weight"], w) and np.array_equal(r["bias"], b)
    assert r["meta"]["top_k"] == 3 and r["meta"]["threshold"] == 0.9 and r["meta"]["n_concepts"] == 7


def test_safetensors_loader_rejects_bad_shapes(tmp_path):
    _write_st(tmp_path / "a.safetensors", {"weight": np.zeros((4, 256)), "bias": np.zeros(4)})
    with pytest.raises(ValueError):
        m.load_safetensors_head(tmp_path / "a.safetensors")
    _write_st(tmp_path / "b.safetensors", {"weight": np.zeros((4, 768))})
    with pytest.raises(ValueError):
        m.load_safetensors_head(tmp_path / "b.safetensors")


def test_verify_contract_pooling_drift_and_prefix():
    v = np.ones(768) / np.sqrt(768)
    ok = m.verify_embedding_contract(v, m.format_document("x"), "mean", "cls")
    assert ok["ok"] and ok["warnings"] and not ok["violations"]
    assert m.format_document(m.format_document("x")) == "title: none | text: x"
    bad = m.verify_embedding_contract(v[:256], "raw text", "cls")
    assert not bad["ok"] and len(bad["violations"]) >= 3
    assert not m.verify_embedding_contract(v * 2)["ok"]


def test_encode_batch_matches_single_and_default_off(monkeypatch):
    h, w = _head(n=60, top_k=8, threshold=0.5)
    h.bias[:] = 0
    x = w[:3] / 27 * 0.1
    assert m.encode_batch(h, x) == [[], [], []]
    monkeypatch.setenv(m.ENABLE_ENV, "1")
    got = m.encode_batch(h, x, unit_norm=False)
    single = [h(v) for v in x]
    assert [{c.index for c in g} for g in got] == [{c.index for c in g} for g in single]
    assert all(g and g[0].index == i for i, g in enumerate(got))


def test_persistence_disjoint_vs_identical_and_sibling_baseline():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(12, 768)), rng.normal(size=(12, 768))
    assert m.persistence(a, a)["persistence"] == 1.0
    assert m.persistence(a, b, min_cos=0.5)["persistence"] == 0.0
    c = np.vstack([np.ones((2, 768)), -np.ones((1, 768))])
    assert m.sibling_cosine(c, [[0, 1]]) > m.sibling_cosine(c, [[0, 2]])


def test_comparator_sparse_dense_lexical_and_verdict(monkeypatch):
    monkeypatch.setenv(m.ENABLE_ENV, "1")
    rng = np.random.default_rng(4)
    n_lab, per, n_con = 3, 6, 30
    cent = rng.normal(size=(n_lab, 768))
    labels = np.repeat(np.arange(n_lab), per)
    dense = np.stack([cent[g] + 0.05 * rng.normal(size=768) for g in labels]).astype(np.float32)
    w = np.zeros((n_con, 768), np.float32)
    w[:n_lab] = cent / np.linalg.norm(cent, axis=1, keepdims=True) * 30
    h = m.ConceptHead(w, bias=np.zeros(n_con), top_k=5, threshold=0.9)
    hits = m.encode_batch(h, dense)
    assert all(len(x) == 1 and x[0].index == lab for x, lab in zip(hits, labels))
    texts = [f"topic{g} word{g} common{i}" for i, g in enumerate(labels)]
    comp = m.compare_sparse_dense_lexical(dense, hits, texts, labels, n_con, k=3)
    assert comp["sparse_concept"]["recall_at_k"] == 1.0 and comp["sparse_concept"]["nmi"] > 0.9
    v = m.go_drop_verdict(comp, 1.0, 1.0, 5.0, 300.0, 0)
    assert v["verdict"] == "GO"
    assert m.go_drop_verdict(comp, 0.0, 1.0, 5.0, 300.0, 0)["verdict"] == "DROP"
    assert m.go_drop_verdict(comp, 1.0, 1.0, 5.0, 300.0, 5)["failed"] == ["zero_vram"]


def test_default_off_zero_vram_guard(monkeypatch):
    monkeypatch.delenv(m.ENABLE_ENV, raising=False)
    assert not m.is_enabled() and m.vram_used_mib() == 0
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError):
        m.assert_cpu_only()
