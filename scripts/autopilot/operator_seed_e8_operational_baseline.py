#!/usr/bin/env python3
"""Compatibility alias for ``operator_seed_operational_baseline.py``."""

from operator_seed_operational_baseline import *  # noqa: F401, F403
from operator_seed_operational_baseline import main

if __name__ == "__main__":
    raise SystemExit(main())
