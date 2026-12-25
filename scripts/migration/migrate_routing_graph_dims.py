#!/usr/bin/env python3
"""Offline, zero-inference routing_graph (Kuzu) dimension migration CLI (REPL-EMB-R4).

Thin wrapper over ``orchestration.repl_memory.routing_graph`` (schema logic lives there).
Never runs without ``--confirm-drop`` when a mismatch is found; backs up before dropping.
Repopulate afterwards with the printed ``repopulate_command``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REPOPULATE_COMMAND = "python scripts/graph_router/train_graph_router.py"


def _tree_signature(path: Path) -> List[tuple]:
    if path.is_file():
        return [(".", path.stat().st_size)]
    return sorted(
        (str(p.relative_to(path)), p.stat().st_size) for p in path.rglob("*") if p.is_file()
    )


def make_backup(db_path: Path, backup_dir: Optional[Path]) -> Path:
    """Copy ``db_path`` to a backup location and verify file names/sizes match."""
    dest = Path(backup_dir) if backup_dir else Path(f"{db_path}.bak-{time.strftime('%Y%m%dT%H%M%S')}")
    if dest.exists():
        raise FileExistsError(f"backup path already exists: {dest}")
    if db_path.is_dir():
        shutil.copytree(db_path, dest)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(db_path, dest)
    if _tree_signature(db_path) != _tree_signature(dest):
        raise RuntimeError(f"backup verification failed for {dest}")
    return dest


def _emit(receipt: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(receipt, sort_keys=True))
    else:
        for k, v in receipt.items():
            print(f"{k}: {v}")


def run(args: argparse.Namespace, kuzu_module: Any = None) -> int:
    if kuzu_module is not None:
        sys.modules["kuzu"] = kuzu_module
    try:
        import kuzu  # noqa: F401
    except ImportError:
        print(
            "error: kuzu is not installed. Install it with: pip install 'epyc-orchestrator[graph]'",
            file=sys.stderr,
        )
        return 3

    from orchestration.repl_memory.routing_graph import (
        BipartiteRoutingGraph,
        RoutingGraphSchemaMismatch,
        migrate_routing_graph_schema,
    )

    db_path = Path(args.db_path)
    target = int(args.target_dim)
    receipt: Dict[str, Any] = {
        "status": "",
        "before_dim": None,
        "before_dims": {},
        "target_dim": target,
        "backup_path": None,
        "dry_run": bool(args.dry_run),
        "recreated": False,
        "repopulate_command": None,
    }

    existed = db_path.exists()
    mismatch = None
    if existed:
        try:
            # __init__ runs check_schema_dims() and raises on mismatch (no mutation).
            graph = BipartiteRoutingGraph(
                path=db_path, embedding_dim=target, allow_schema_recreate=False
            )
            try:
                receipt["before_dims"] = graph.check_schema_dims()
            finally:
                graph.close()
        except RoutingGraphSchemaMismatch as exc:
            mismatch = exc
            receipt["before_dims"] = dict(exc.mismatches)
    dims = [d for d in receipt["before_dims"].values() if d is not None]
    receipt["before_dim"] = dims[0] if dims else None

    if not existed:
        receipt["status"] = "missing"
        _emit(receipt, args.json)
        return 0
    if mismatch is None:
        receipt["status"] = "up_to_date"
        _emit(receipt, args.json)
        return 0

    receipt["repopulate_command"] = REPOPULATE_COMMAND
    if args.dry_run:
        receipt["status"] = "mismatch_plan"
        _emit(receipt, args.json)
        return 0
    if not args.confirm_drop:
        receipt["status"] = "refused_confirm_drop_required"
        _emit(receipt, args.json)
        print("error: schema mismatch; re-run with --confirm-drop to back up and recreate.",
              file=sys.stderr)
        return 2

    receipt["backup_path"] = str(make_backup(db_path, args.backup_dir))
    summary = migrate_routing_graph_schema(path=db_path, target_dim=target, confirm_drop=True)
    receipt["recreated"] = bool(summary["migrated"])
    receipt["status"] = "migrated" if summary["migrated"] else "up_to_date"
    _emit(receipt, args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db-path", required=True, help="Kuzu routing graph path")
    p.add_argument("--target-dim", type=int, default=256)
    p.add_argument("--dry-run", action="store_true", help="Inspect only; emit plan")
    p.add_argument("--confirm-drop", action="store_true", help="Allow drop/recreate on mismatch")
    p.add_argument("--backup-dir", type=Path, default=None, help="Explicit backup destination")
    p.add_argument("--json", action="store_true", help="Machine-readable receipt")
    return p


def main(argv: Optional[List[str]] = None, kuzu_module: Any = None) -> int:
    return run(build_parser().parse_args(argv), kuzu_module=kuzu_module)


if __name__ == "__main__":
    sys.exit(main())
