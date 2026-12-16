#!/usr/bin/env python3
"""Refresh orchestration/derived/live_lineup.json from live llama-servers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.runtime.live_lineup import sync_all_live_log_symlinks, write_live_lineup  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=_ROOT)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--sync-symlinks", action="store_true")
    ap.add_argument("--also-symlink-dir", type=Path, action="append", default=[])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--check-drift", action="store_true")
    a = ap.parse_args(argv)
    path, data = write_live_lineup(a.repo_root, output_path=a.output)
    if a.sync_symlinks:
        sync_all_live_log_symlinks([a.repo_root / "logs", *a.also_symlink_dir])
    if a.json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        print(f"{path}: status={data['status']} ports={len(data['ports'])} drift={data['drift_count']}")
        for d in data["drift"]:
            print(d["message"])
    return 1 if (a.check_drift and data["drift"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
