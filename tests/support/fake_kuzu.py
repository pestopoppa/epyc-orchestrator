"""Shared in-memory fake Kuzu helper for offline REPL-EMB-R4 unit tests."""

from __future__ import annotations

import re
import sys
import types
from typing import Any, Dict, List, Optional

import pandas as pd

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


class FakeResult:
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def get_as_df(self) -> pd.DataFrame:
        return self._df


class FakeKuzuRegistry:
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


def make_fake_kuzu_module(registry: FakeKuzuRegistry) -> types.ModuleType:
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

        def execute(self, query: str, params: Optional[Dict[str, Any]] = None) -> FakeResult:
            store = registry.get_store(self.db.path)
            store["ddl_log"].append(query.strip())

            m_node = _CREATE_NODE_RE.search(query)
            if m_node:
                table, col_type = m_node.group(1), m_node.group(2)
                if table not in store["node_tables"]:
                    store["node_tables"][table] = col_type.upper()
                return FakeResult(pd.DataFrame())

            m_rel = _CREATE_REL_RE.search(query)
            if m_rel:
                store["rel_tables"].add(m_rel.group(1))
                return FakeResult(pd.DataFrame())

            m_info = _TABLE_INFO_RE.search(query)
            if m_info:
                table = m_info.group(1)
                if table not in store["node_tables"]:
                    raise RuntimeError(f"Table {table} does not exist")
                return FakeResult(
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
                    if store["rel_tables"]:
                        raise RuntimeError(
                            f"Cannot delete node table {table} because rel tables "
                            f"{sorted(store['rel_tables'])} still reference it"
                        )
                    del store["node_tables"][table]
                return FakeResult(pd.DataFrame())

            m_match = _MATCH_NODE_RE.search(query)
            if m_match:
                return FakeResult(pd.DataFrame(columns=["n.id", "n.embedding"]))

            return FakeResult(pd.DataFrame())

    mod.Database = FakeDatabase
    mod.Connection = FakeConnection
    return mod


def install_fake_kuzu(monkeypatch) -> FakeKuzuRegistry:
    registry = FakeKuzuRegistry()
    monkeypatch.setitem(sys.modules, "kuzu", make_fake_kuzu_module(registry))
    return registry
