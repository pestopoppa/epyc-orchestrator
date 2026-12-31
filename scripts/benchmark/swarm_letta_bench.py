#!/usr/bin/env python3
"""Print an offline matched-budget swarm comparison receipt as JSON."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.swarm_bench.topology import Topology
from src.swarm_bench.tracks import DEFAULT_BUDGET, DEFAULT_TOPOLOGY, run_comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--topology", type=Path, help="override the default TOML policy")
    parser.add_argument("--budget-tokens", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--chatter-tokens", type=int, default=12)
    args = parser.parse_args(argv)
    try:
        source = args.topology.read_text(encoding="utf-8") if args.topology else DEFAULT_TOPOLOGY
        receipt = run_comparison(
            Topology.from_toml(source), args.budget_tokens, args.chatter_tokens
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
