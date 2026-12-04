"""Coverage for opt-in spherical clustering and the offline replay."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.cluster import MiniBatchKMeans

from orchestration.repl_memory.emeans_spherical import NumpySphericalEmeans
from orchestration.repl_memory.routing_graph import BipartiteRoutingGraph
from scripts.analysis.routing_emeans_spherical_ab import run_ab, synthetic_data, verdict


def test_default_parity():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(35, 8))
    memories = [
        SimpleNamespace(embedding=x, context={"task_type": "code"}, task_description=str(i))
        for i, x in enumerate(X)
    ]
    graph = object.__new__(BipartiteRoutingGraph)
    graph.embedding_dim = 8
    graph._clear_graph = Mock()
    graph._create_task_type = Mock()
    graph._create_query_cluster = Mock()
    graph._compute_performance_edges = Mock()
    graph._count_edges = Mock(return_value=0)
    graph.sync_from_episodic_store(
        SimpleNamespace(get_all_memories=lambda: memories),
        SimpleNamespace(embed_text=lambda *a, **k: np.ones(8)),
    )
    expected = MiniBatchKMeans(n_clusters=5, random_state=42, batch_size=35)
    labels = expected.fit_predict(X)
    created = graph._create_query_cluster.call_args_list
    for i, call in enumerate(created):
        np.testing.assert_allclose(call.args[2], expected.cluster_centers_[i])
        assert call.args[4] == np.sum(labels == i)


def test_spherical_centers_and_cosine_assignments():
    X, _, _ = synthetic_data()
    model = NumpySphericalEmeans(8, random_state=3)
    labels = model.fit_predict(X)
    np.testing.assert_allclose(np.linalg.norm(model.cluster_centers_, axis=1), 1)
    np.testing.assert_array_equal(labels, np.argmax(X @ model.cluster_centers_.T, axis=1))
    np.testing.assert_array_equal(labels, NumpySphericalEmeans(8, 3).fit_predict(X))
    with pytest.raises(ValueError):
        model.fit_predict(np.zeros((8, 3)))


def test_five_seed_harness():
    X, y, source = synthetic_data()
    report = run_ab(X, y, source)
    assert report["dimensions"] == 256
    assert report["test_count"] > 0
    for arm in report["arms"].values():
        assert [row["seed"] for row in arm] == list(range(5))
        assert all(0 <= row["routing_accuracy"] <= 1 and row["runtime_ms"] > 0 for row in arm)
        assert all(row["cosine_silhouette"] is not None for row in arm)
    assert report["aa_floor"] >= 0
    assert report["verdict"] == verdict(report["ab_accuracy_delta"], report["aa_floor"])


def test_verdict_floor():
    assert verdict(0.03, 0.02) == "keep"
    assert verdict(0.02, 0.02) == "close"
    assert verdict(-0.03, 0.02) == "close"
