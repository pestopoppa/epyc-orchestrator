"""Unit tests for REPL-EMB-R4: BipartiteRoutingGraph embedding_dim derivation,
schema-mismatch detection, and opt-in drop/recreate migration.

Runs without requiring the optional ``kuzu`` package by providing an in-memory
fake Kuzu module that accurately models:
- ``CREATE NODE TABLE IF NOT EXISTS <T>(... embedding DOUBLE[<N>] ...)`` (never
  alters an existing table's column type),
- ``CREATE REL TABLE IF NOT EXISTS <R>(...)``,
- ``CALL table_info('<T>') RETURN *``,
- ``DROP TABLE IF EXISTS <T>`` (enforcing Kuzu's rule that REL tables must be
  dropped before referenced NODE tables),
- ``MATCH (n:<T>) RETURN n.id, n.embedding ORDER BY n.id``.
"""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

from orchestration.repl_memory.routing_graph import (
    BipartiteRoutingGraph,
    RoutingGraphSchemaMismatch,
    _parse_embedding_array_dim,
    migrate_routing_graph_schema,
)
from src.embedding_dims import (
    EG2_SERVED_DIM,
    LEGACY_EMBEDDING_DIM,
    MARKER_NAME,
    TRUNCATE_DIM_ENV,
    StoreDimensionMismatch,
)

_CREATE_NODE_RE = re.compile(
    r"CREATE\s+NODE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+(\w+)\s*\(.*?embedding\s+(DOUBLE\[\d+\])",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_REL_RE = re.compile(
    r"CREATE\s+REL\s+TABLE\s+IF\s+NOT\s+EXISTS\s+(\w+)\s*\(",
    re.IGNORECASE,
)
_TABLE_INFO_RE = re.compile(r"CALL\s+table_info\('(\w+)'\)\s+RETURN\s+\*", re.IGNORECASE)
_DROP_TABLE_RE = re.compile(r"DROP\s+TABLE\s+IF\s+EXISTS\s+(\w+)", re.IGNORECASE)
_MATCH_NODE_RE = re.compile(r"MATCH\s+\(n:(\w+)\)\s+RETURN\s+n\.id,\s*n\.embedding", re.IGNORECASE)


class _FakeResult:
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def get_as_df(self) -> pd.DataFrame:
        return self._df


class _FakeKuzuRegistry:
    """Persistent in-memory table catalog keyed by DB path string."""

    def __init__(self) -> None:
        self.dbs: Dict[str, Dict[str, Any]] = {}
        self.open_handles: List[str] = []
        self.closed_handles: List[str] = []

    def get_store(self, path: str) -> Dict[str, Any]:
        return self.dbs.setdefault(
            path,
            {"node_tables": {}, "rel_tables": set(), "ddl_log": []},
        )


def _make_fake_kuzu_module(registry: _FakeKuzuRegistry) -> types.ModuleType:
    mod = types.ModuleType("kuzu")

    class FakeDatabase:
        def __init__(self, path: str):
            self.path = path
            self.closed = False
            registry.get_store(path)
            registry.open_handles.append(f"db:{path}")

        def close(self) -> None:
            if not self.closed:
                self.closed = True
                registry.closed_handles.append(f"db:{self.path}")

    class FakeConnection:
        def __init__(self, db: FakeDatabase):
            self.db = db
            self.closed = False
            registry.open_handles.append(f"conn:{db.path}")

        def close(self) -> None:
            if not self.closed:
                self.closed = True
                registry.closed_handles.append(f"conn:{self.db.path}")

        def execute(self, query: str, params: Optional[Dict[str, Any]] = None) -> _FakeResult:
            store = registry.get_store(self.db.path)
            store["ddl_log"].append(query.strip())

            m_node = _CREATE_NODE_RE.search(query)
            if m_node:
                table, col_type = m_node.group(1), m_node.group(2)
                # Faithfully model Kuzu: IF NOT EXISTS does NOT alter an existing table!
                if table not in store["node_tables"]:
                    store["node_tables"][table] = col_type.upper()
                return _FakeResult(pd.DataFrame())

            m_rel = _CREATE_REL_RE.search(query)
            if m_rel:
                store["rel_tables"].add(m_rel.group(1))
                return _FakeResult(pd.DataFrame())

            m_info = _TABLE_INFO_RE.search(query)
            if m_info:
                table = m_info.group(1)
                if table not in store["node_tables"]:
                    raise RuntimeError(f"Table {table} does not exist")
                return _FakeResult(
                    pd.DataFrame(
                        [
                            {"property id": 0, "name": "id", "type": "STRING"},
                            {
                                "property id": 1,
                                "name": "embedding",
                                "type": store["node_tables"][table],
                            },
                        ]
                    )
                )

            m_drop = _DROP_TABLE_RE.search(query)
            if m_drop:
                table = m_drop.group(1)
                if table in store["rel_tables"]:
                    store["rel_tables"].remove(table)
                elif table in store["node_tables"]:
                    # Enforce Kuzu's rule: cannot drop NODE table while REL tables reference it
                    if store["rel_tables"]:
                        raise RuntimeError(
                            f"Cannot delete node table {table} because rel tables "
                            f"{sorted(store['rel_tables'])} still reference it"
                        )
                    del store["node_tables"][table]
                return _FakeResult(pd.DataFrame())

            m_match = _MATCH_NODE_RE.search(query)
            if m_match:
                return _FakeResult(pd.DataFrame(columns=["n.id", "n.embedding"]))

            return _FakeResult(pd.DataFrame())

    mod.Database = FakeDatabase
    mod.Connection = FakeConnection
    return mod


@pytest.fixture
def fake_kuzu(monkeypatch):
    registry = _FakeKuzuRegistry()
    monkeypatch.setitem(sys.modules, "kuzu", _make_fake_kuzu_module(registry))
    return registry


class TestParseEmbeddingArrayDim:
    def test_valid_double_array_types(self):
        assert _parse_embedding_array_dim("DOUBLE[1024]") == 1024
        assert _parse_embedding_array_dim("DOUBLE[256]") == 256
        assert _parse_embedding_array_dim("  double[512] ") == 512

    def test_non_matching_types_return_none(self):
        assert _parse_embedding_array_dim("STRING") is None
        assert _parse_embedding_array_dim("DOUBLE[]") is None
        assert _parse_embedding_array_dim(None) is None


class TestRoutingGraphDimDerivation:
    def test_default_dim_follows_embedding_dims_env(self, tmp_path: Path, fake_kuzu, monkeypatch):
        monkeypatch.delenv(TRUNCATE_DIM_ENV, raising=False)
        db1 = tmp_path / "legacy" / "routing_graph"
        g_legacy = BipartiteRoutingGraph(path=db1)
        try:
            assert g_legacy.embedding_dim == LEGACY_EMBEDDING_DIM
            assert g_legacy.inspect_embedding_dims() == {
                "TaskType": 1024,
                "QueryCluster": 1024,
                "LLMRole": 1024,
            }
            feats = g_legacy.get_node_features()
            assert feats["task_type"].shape == (0, 1024)
        finally:
            g_legacy.close()

        monkeypatch.setenv(TRUNCATE_DIM_ENV, str(EG2_SERVED_DIM))
        db2 = tmp_path / "eg2" / "routing_graph"
        g_eg2 = BipartiteRoutingGraph(path=db2)
        try:
            assert g_eg2.embedding_dim == EG2_SERVED_DIM
            assert g_eg2.inspect_embedding_dims() == {
                "TaskType": 256,
                "QueryCluster": 256,
                "LLMRole": 256,
            }
            feats = g_eg2.get_node_features()
            assert feats["task_type"].shape == (0, 256)
            assert feats["query_cluster"].shape == (0, 256)
            assert feats["llm_role"].shape == (0, 256)
        finally:
            g_eg2.close()

    def test_invalid_embedding_dim_raises(self, tmp_path: Path, fake_kuzu):
        with pytest.raises(ValueError, match="positive"):
            BipartiteRoutingGraph(path=tmp_path / "rg", embedding_dim=0)

    def test_store_marker_mismatch_refuses_before_opening_db(self, tmp_path: Path, fake_kuzu):
        (tmp_path / MARKER_NAME).write_text(json.dumps({"dim": 256}), encoding="utf-8")
        with pytest.raises(StoreDimensionMismatch):
            BipartiteRoutingGraph(path=tmp_path / "routing_graph", embedding_dim=1024)
        assert fake_kuzu.open_handles == []


class TestRoutingGraphSchemaMismatchAndMigration:
    def test_existing_1024_db_fails_closed_when_opened_at_256(
        self, tmp_path: Path, fake_kuzu, monkeypatch
    ):
        db_path = tmp_path / "routing_graph"
        monkeypatch.delenv(TRUNCATE_DIM_ENV, raising=False)
        g_old = BipartiteRoutingGraph(path=db_path)
        g_old.close()

        # Now switch seam to 256: CREATE IF NOT EXISTS leaves tables at DOUBLE[1024],
        # so opening must fail closed without mutating the DB and must release handles.
        monkeypatch.setenv(TRUNCATE_DIM_ENV, str(EG2_SERVED_DIM))
        with pytest.raises(RoutingGraphSchemaMismatch) as exc_info:
            BipartiteRoutingGraph(path=db_path)

        assert exc_info.value.expected_dim == 256
        assert exc_info.value.mismatches == {
            "TaskType": 1024,
            "QueryCluster": 1024,
            "LLMRole": 1024,
        }
        # Existing DB tables remain untouched at DOUBLE[1024]
        assert fake_kuzu.dbs[str(db_path)]["node_tables"] == {
            "TaskType": "DOUBLE[1024]",
            "QueryCluster": "DOUBLE[1024]",
            "LLMRole": "DOUBLE[1024]",
        }
        # Kuzu handles were closed on failure (no leaked lock)
        assert fake_kuzu.closed_handles.count(f"db:{db_path}") == 2
        assert fake_kuzu.closed_handles.count(f"conn:{db_path}") == 2

    def test_recreate_schema_requires_explicit_confirm_drop(self, tmp_path: Path, fake_kuzu):
        db_path = tmp_path / "routing_graph"
        g = BipartiteRoutingGraph(path=db_path, embedding_dim=256)
        try:
            with pytest.raises(ValueError, match="confirm_drop=True"):
                g.recreate_schema()
        finally:
            g.close()

    def test_migrate_helper_refuses_without_confirm_drop(self, tmp_path: Path, fake_kuzu):
        db_path = tmp_path / "routing_graph"
        with pytest.raises(ValueError, match="confirm_drop=True"):
            migrate_routing_graph_schema(path=db_path, target_dim=256)

    def test_migrate_helper_drops_and_recreates_1024_to_256(self, tmp_path: Path, fake_kuzu):
        db_path = tmp_path / "routing_graph"
        g_old = BipartiteRoutingGraph(path=db_path, embedding_dim=1024)
        g_old.close()

        summary = migrate_routing_graph_schema(
            path=db_path,
            target_dim=EG2_SERVED_DIM,
            confirm_drop=True,
        )
        assert summary["migrated"] is True
        assert summary["previous_dims"] == {
            "TaskType": 1024,
            "QueryCluster": 1024,
            "LLMRole": 1024,
        }
        assert summary["target_dim"] == 256
        assert summary["verified_dims"] == {
            "TaskType": 256,
            "QueryCluster": 256,
            "LLMRole": 256,
        }

        # Second call is a no-op (already at 256, does not drop)
        ddl_count_before = len(fake_kuzu.dbs[str(db_path)]["ddl_log"])
        summary2 = migrate_routing_graph_schema(
            path=db_path,
            target_dim=EG2_SERVED_DIM,
            confirm_drop=True,
        )
        assert summary2["migrated"] is False
        new_ddl = fake_kuzu.dbs[str(db_path)]["ddl_log"][ddl_count_before:]
        assert not any("DROP TABLE" in stmt for stmt in new_ddl)
