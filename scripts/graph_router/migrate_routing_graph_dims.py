#!/usr/bin/env python3
"""Inspect an offline routing graph or rebuild its embedding columns in a scratch copy.

Pass --replacements with a JSON object keyed by node table and then by string
node ID. Supply a target-model vector for every non-null embedding whose
width changes. Null embeddings remain null. DuckDB snapshots use the same
node and edge table names as Kuzu and string node IDs.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from orchestration.repl_memory.routing_graph import (
    EMBEDDING_NODE_TABLES,
    BipartiteRoutingGraph,
    REL_TABLES,
    _parse_embedding_array_dim,
)
from src.embedding_dims import EG2_SERVED_DIM, LEGACY_EMBEDDING_DIM


@contextmanager
def _connect(path, backend, *, read_only):
    if backend == "duckdb":
        import duckdb

        try:
            with duckdb.connect(str(path), read_only=read_only) as conn:
                yield conn.execute
        except duckdb.Error as exc:
            raise RuntimeError(str(exc)) from exc
    else:
        import kuzu

        db = kuzu.Database(str(path), read_only=read_only, buffer_pool_size=128 * 1024**2)
        try:
            conn = kuzu.Connection(db)
            try:
                yield conn.execute
            finally:
                conn.close()
        finally:
            db.close()


def _rows(execute, query, backend):
    result = execute(query)
    if backend == "duckdb":
        return result.fetchall()
    try:
        return result.get_all()
    finally:
        result.close()


def _inspect(execute, backend):
    dims = {}
    counts = {}
    for table in EMBEDDING_NODE_TABLES:
        if backend == "duckdb":
            columns = _rows(execute, f"DESCRIBE main.{table}", backend)
            name_index, type_index = 0, 1
            query = f"SELECT count(*) FROM main.{table}"
        else:
            columns = _rows(execute, f"CALL table_info('{table}') RETURN *", backend)
            name_index, type_index = 1, 2
            query = f"MATCH (n:{table}) RETURN count(n)"
        types = [row[type_index] for row in columns if row[name_index] == "embedding"]
        dim = _parse_embedding_array_dim(types[0]) if len(types) == 1 else None
        if dim not in (LEGACY_EMBEDDING_DIM, EG2_SERVED_DIM):
            raise ValueError(f"{table}: unsupported embedding schema {types}")
        dims[table] = dim
        counts[table] = _rows(execute, query, backend)[0][0]
    for table in REL_TABLES:
        if backend == "duckdb":
            query = f"SELECT count(*) FROM main.{table}"
        else:
            query = f"MATCH ()-[r:{table}]->() RETURN count(r)"
        counts[table] = _rows(execute, query, backend)[0][0]
    return {"dims": dims, "counts": counts}


def _vectors(execute, backend, table):
    query = (
        f"SELECT id, embedding FROM main.{table}"
        if backend == "duckdb"
        else f"MATCH (n:{table}) RETURN n.id, n.embedding"
    )
    rows = _rows(execute, query, backend)
    if any(not isinstance(node_id, str) for node_id, _ in rows):
        raise ValueError(f"{table}: expected string node IDs")
    vectors = {node_id: None if vector is None else list(vector) for node_id, vector in rows}
    if len(vectors) != len(rows):
        raise ValueError(f"{table}: duplicate node IDs")
    return vectors


def _checked_vector(vector, dim, label):
    if not isinstance(vector, list) or len(vector) != dim:
        raise ValueError(f"{label}: expected a {dim}-element embedding")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
        raise ValueError(f"{label}: embedding values must be finite numbers")
    return [float(value) for value in vector]


def _plan(execute, backend, dims, target_dim, replacements):
    if not isinstance(replacements, dict) or set(replacements) - set(dims):
        raise ValueError("replacement JSON must map known node tables to vectors by ID")
    planned = {}
    for table, source_dim in dims.items():
        current = _vectors(execute, backend, table)
        supplied = replacements.get(table, {})
        required = {
            node_id
            for node_id, vector in current.items()
            if source_dim != target_dim and vector is not None
        }
        if not isinstance(supplied, dict) or set(supplied) != required:
            raise ValueError(f"{table}: supply exactly {len(required)} replacement vectors by ID")
        for node_id, vector in current.items():
            label = f"{table}/{node_id}"
            if vector is not None:
                _checked_vector(vector, source_dim, label)
            if node_id in required:
                current[node_id] = _checked_vector(supplied[node_id], target_dim, label)
        planned[table] = current
    return planned


_NODE_PROPERTIES = {
    "TaskType": ("id", "description"),
    "QueryCluster": ("id", "representative_text", "task_type_id", "sample_count"),
    "LLMRole": ("id", "description", "port", "tokens_per_second", "memory_tier", "memory_gb"),
}
_EDGE_SCHEMAS = {
    "BELONGS_TO": ("QueryCluster", "TaskType", ()),
    "PERFORMANCE_ON": (
        "LLMRole",
        "QueryCluster",
        ("success_rate", "avg_q_value", "avg_latency_s", "sample_count", "last_updated"),
    ),
}


def _kuzu_snapshot(execute):
    names = {row[1] for row in _rows(execute, "CALL show_tables() RETURN *", "kuzu")}
    if names != set(_NODE_PROPERTIES) | set(_EDGE_SCHEMAS):
        raise ValueError(f"unexpected Kuzu routing graph tables: {sorted(names)}")
    nodes = {}
    edges = {}
    for table, fields in _NODE_PROPERTIES.items():
        _check_kuzu_properties(execute, table, (*fields, "embedding"))
        projection = ", ".join(f"n.{field}" for field in fields)
        nodes[table] = _rows(execute, f"MATCH (n:{table}) RETURN {projection}", "kuzu")
    for table, (left, right, fields) in _EDGE_SCHEMAS.items():
        _check_kuzu_properties(execute, table, fields)
        projection = ", ".join(["a.id", "b.id", *(f"r.{field}" for field in fields)])
        edges[table] = _rows(
            execute, f"MATCH (a:{left})-[r:{table}]->(b:{right}) RETURN {projection}", "kuzu"
        )
    return nodes, edges


def _check_kuzu_properties(execute, table, fields):
    actual = {row[1] for row in _rows(execute, f"CALL table_info('{table}') RETURN *", "kuzu")}
    if actual != set(fields):
        raise ValueError(f"{table}: unexpected Kuzu schema properties {sorted(actual)}")


def _property_map(fields):
    return "{" + ", ".join(f"{field}: ${field}" for field in fields) + "}" if fields else ""


def _rebuild_kuzu(execute, target_dim, planned, snapshot):
    graph = BipartiteRoutingGraph.__new__(BipartiteRoutingGraph)
    graph.embedding_dim = target_dim
    graph.conn = execute.__self__
    graph._create_tables()
    nodes, edges = snapshot
    for table, rows in nodes.items():
        fields = (*_NODE_PROPERTIES[table], "embedding")
        properties = _property_map(fields)
        for row in rows:
            vector = planned[table][row[0]]
            execute(
                f"CREATE (n:{table} {properties})", dict(zip(fields, (*row, vector), strict=True))
            ).close()
    for table, rows in edges.items():
        left, right, fields = _EDGE_SCHEMAS[table]
        properties = _property_map(fields)
        for source_id, target_id, *values in rows:
            execute(
                f"MATCH (a:{left} {{id: $source_id}}), (b:{right} {{id: $target_id}}) "
                f"CREATE (a)-[:{table} {properties}]->(b)",
                dict(zip(fields, values, strict=True), source_id=source_id, target_id=target_id),
            ).close()


def _rebuild_duckdb(execute, table, target_dim, vectors):
    execute(f"ALTER TABLE main.{table} ALTER embedding TYPE DOUBLE[{target_dim}] USING NULL")
    for node_id, vector in vectors.items():
        if vector is not None:
            execute(f"UPDATE main.{table} SET embedding = ? WHERE id = ?", [vector, node_id])


def migrate(
    db_path,
    *,
    backend="kuzu",
    target_dim=EG2_SERVED_DIM,
    target_dir=None,
    dry_run=False,
    replacements=None,
):
    """Read the source under an engine read-only lock and publish a verified scratch copy."""
    if backend not in ("kuzu", "duckdb"):
        raise ValueError(f"unsupported backend: {backend}")
    if target_dim not in (LEGACY_EMBEDDING_DIM, EG2_SERVED_DIM):
        raise ValueError(f"unsupported target dimension: {target_dim}")
    source = Path(db_path).resolve(strict=True)
    target = Path(target_dir).resolve() if target_dir is not None and not dry_run else None
    if target is not None and (target == source or source in target.parents or target.exists()):
        raise ValueError("target directory must be new and outside the source database")
    receipt = {"backend": backend, "source": str(source), "target_dim": target_dim}
    with _connect(source, backend, read_only=True) as execute:
        before = _inspect(execute, backend)
        receipt["before"] = before
        changed = [table for table, dim in before["dims"].items() if dim != target_dim]
        receipt["rebuilt_tables"] = changed
        if target is None:
            return dict(receipt, status="planned")
        if Path(f"{source}.wal").exists() or (source.is_dir() and any(source.rglob("*.wal"))):
            raise ValueError("source has a WAL; checkpoint and close it before copying")
        planned = _plan(
            execute,
            backend,
            before["dims"],
            target_dim,
            {} if replacements is None else replacements,
        )
        with tempfile.TemporaryDirectory(dir=target.parent) as stage:
            scratch = Path(stage) / "copy"
            scratch.mkdir()
            copy = scratch / source.name
            snapshot = None
            if backend == "kuzu" and changed:
                snapshot = _kuzu_snapshot(execute)
                with _connect(copy, backend, read_only=False) as scratch_execute:
                    _rebuild_kuzu(scratch_execute, target_dim, planned, snapshot)
            else:
                if source.is_dir():
                    shutil.copytree(source, copy)
                else:
                    shutil.copy2(source, copy)
                if changed:
                    with _connect(copy, backend, read_only=False) as scratch_execute:
                        for table in changed:
                            _rebuild_duckdb(scratch_execute, table, target_dim, planned[table])
            with _connect(copy, backend, read_only=True) as scratch_execute:
                after = _inspect(scratch_execute, backend)
                actual = {table: _vectors(scratch_execute, backend, table) for table in planned}
                if (
                    after["counts"] != before["counts"]
                    or actual != planned
                    or any(dim != target_dim for dim in after["dims"].values())
                ):
                    raise ValueError("scratch validation failed: schema, counts or vectors differ")
                if snapshot is not None:
                    for original, rebuilt in zip(
                        snapshot, _kuzu_snapshot(scratch_execute), strict=True
                    ):
                        for table, rows in original.items():
                            if Counter(map(tuple, rows)) != Counter(map(tuple, rebuilt[table])):
                                raise ValueError(f"{table}: scratch node or edge data differs")
            # mkdir claims the destination without clobbering one created concurrently.
            target.mkdir()
            try:
                copy.rename(target / source.name)
            except OSError:
                target.rmdir()
                raise
    return dict(receipt, status="verified", after=after, scratch_path=str(target / source.name))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, required=True)
    parser.add_argument("--backend", choices=("kuzu", "duckdb"), default="kuzu")
    parser.add_argument("--target-dim", type=int, default=EG2_SERVED_DIM)
    parser.add_argument("--dry-run", action="store_true", help="Inspect only (also the default)")
    parser.add_argument("--target-dir", type=Path, help="New directory for the verified scratch DB")
    parser.add_argument("--replacements", type=Path, help="JSON file of target-model embeddings")
    args = parser.parse_args(argv)
    try:
        replacements = json.loads(args.replacements.read_text()) if args.replacements else None
        receipt = migrate(
            args.db_path,
            backend=args.backend,
            target_dim=args.target_dim,
            target_dir=args.target_dir,
            dry_run=args.dry_run,
            replacements=replacements,
        )
    except (ImportError, OSError, ValueError, RuntimeError, OverflowError) as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}))
        return 2
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
