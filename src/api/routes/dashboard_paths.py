"""Dashboard runtime path seam (LOOP-83 / A1-07 Stage 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class DashboardPaths:
    """Autopilot/dashboard runtime paths, overridable in tests via ``PATHS``."""

    autopilot_journal: Path
    autopilot_state: Path
    strategy_store_dir: Path
    planner_hint_seed: Path
    logs_dir: Path
    autopilot_log: Path
    autopilot_blacklist: Path

    @classmethod
    def default(cls, repo_root: Path) -> "DashboardPaths":
        logs = repo_root / "logs"
        return cls(
            autopilot_journal=repo_root / "orchestration" / "autopilot_journal.jsonl",
            autopilot_state=repo_root / "orchestration" / "autopilot_state.json",
            strategy_store_dir=repo_root / "orchestration" / "repl_memory" / "strategies",
            planner_hint_seed=repo_root
            / "scripts"
            / "autopilot"
            / "operator_seed_strategies.yaml",
            logs_dir=logs,
            autopilot_log=logs / "autopilot.log",
            autopilot_blacklist=repo_root / "orchestration" / "autopilot_blacklist.json",
        )


PATHS = DashboardPaths.default(_REPO_ROOT)
