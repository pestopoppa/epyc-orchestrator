#!/usr/bin/env python3
"""Thin wrapper: launch the orchestrator MCP stdio server bound to one trace session."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.trace.mcp_session_launcher import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
