"""Offline routing graph migration tests with optional real storage engines."""

import hashlib
import json

import numpy as np
import pytest

from orchestration.repl_memory.routing_graph import (
    EMBEDDING_NODE_TABLES,
    REL_TABLES,
    BipartiteRoutingGraph,
)
from scripts.graph_router.migrate_routing_graph_dims import _checked_vector, _connect, main, migrate
from src.embedding_dims import EG2_SERVED_DIM, LEGACY_EMBEDDING_DIM


@pytest.mark.parametrize(
    "vector", [[0.0] * 1024, [[0.0]] * 256, [float("nan")] * 256, [True] * 256]
)
def test_vector_guard(vector):
    with pytest.raises(ValueError, match="embedding"):
        _checked_vector(vector, EG2_SERVED_DIM, "TaskType/task")


def test_runtime_guard_runs_before_role_upsert():
    graph = BipartiteRoutingGraph.__new__(BipartiteRoutingGraph)
    graph.embedding_dim = EG2_SERVED_DIM
    with pytest.raises(ValueError, match="Expected embedding shape"):
        graph.add_llm_role("role", "description", np.zeros(LEGACY_EMBEDDING_DIM), 1, 2, "HOT", 3)


@pytest.fixture(params=["kuzu", "duckdb"])
def scratch_source(request, tmp_path):
    backend = request.param
    pytest.importorskip(backend)
    source = tmp_path / "source.db"
    legacy = [1.0] * LEGACY_EMBEDDING_DIM
    with _connect(source, backend, read_only=False) as execute:
        if backend == "kuzu":
            graph = BipartiteRoutingGraph.__new__(BipartiteRoutingGraph)
            graph.conn = type("Connection", (), {"execute": staticmethod(execute)})()
            graph.embedding_dim = LEGACY_EMBEDDING_DIM
            graph._create_tables()
            graph._create_task_type("task", "original", np.array(legacy))
            graph._create_query_cluster("cluster", "query", np.array(legacy), "task", 7)
            graph.add_llm_role("role", "model", np.array(legacy), 8080, 10, "HOT", 4)
            execute("CREATE (:TaskType {id: 'null'})").close()
            execute(
                "MATCH (r:LLMRole), (q:QueryCluster) "
                "CREATE (r)-[:PERFORMANCE_ON {sample_count: 7}]->(q)"
            ).close()
        else:
            for table, node_id in zip(EMBEDDING_NODE_TABLES, ("task", "cluster", "role")):
                execute(
                    f"CREATE TABLE {table} (id VARCHAR PRIMARY KEY, label VARCHAR, "
                    f"embedding DOUBLE[{LEGACY_EMBEDDING_DIM}])"
                )
                execute(f"INSERT INTO {table} VALUES (?, 'original', ?)", [node_id, legacy])
            execute("INSERT INTO TaskType VALUES ('null', NULL, NULL)")
            for table in REL_TABLES:
                execute(f"CREATE TABLE {table} AS SELECT 7 AS sample_count")
    return backend, source


def test_scratch_schema_vector_and_count_parity(scratch_source, tmp_path, capsys):
    backend, source = scratch_source
    source_hash = hashlib.sha256(source.read_bytes()).digest()
    target = tmp_path / "scratch"
    assert (
        main(
            [
                "--db-path",
                str(source),
                "--backend",
                backend,
                "--dry-run",
                "--target-dir",
                str(target),
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "planned"
    assert set(plan["before"]["dims"].values()) == {LEGACY_EMBEDDING_DIM}
    assert not target.exists()
    with pytest.raises(ValueError, match="replacement vectors"):
        migrate(source, backend=backend, target_dir=target)
    assert not target.exists()

    replacement = [0.125] * EG2_SERVED_DIM
    values = {
        "TaskType": {"task": replacement},
        "QueryCluster": {"cluster": replacement},
        "LLMRole": {"role": replacement},
    }
    receipt = migrate(source, backend=backend, target_dir=target, replacements=values)
    assert receipt["status"] == "verified"
    assert (
        receipt["before"]["counts"]
        == receipt["after"]["counts"]
        == {
            "TaskType": 2,
            "QueryCluster": 1,
            "LLMRole": 1,
            "BELONGS_TO": 1,
            "PERFORMANCE_ON": 1,
        }
    )
    assert set(receipt["after"]["dims"].values()) == {EG2_SERVED_DIM}
    assert hashlib.sha256(source.read_bytes()).digest() == source_hash
    assert migrate(target / source.name, backend=backend)["rebuilt_tables"] == []
