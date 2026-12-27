"""Dashboard runtime path seam (LOOP-83 / A1-07 Stage 1)."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from src.api.routes.dashboard_tap import _dashboard_tmp_dir

_REPO_ROOT = Path(__file__).resolve().parents[3]


def nonempty_log_mtime(path: Path) -> int | None:
    try:
        info = path.stat()
    except OSError:
        return None
    if stat.S_ISREG(info.st_mode) and info.st_size:
        return info.st_mtime_ns
    return None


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

    runtime_dir: Path | None = None
    log_override: Path | None = None

    @property
    def autopilot_short_term_memory(self) -> Path:
        return self.autopilot_state.with_name("autopilot_short_term_memory.md")

    def resolve_autopilot_log(self) -> Path:
        if self.log_override is not None or nonempty_log_mtime(self.autopilot_log) is not None:
            return self.autopilot_log

        tmp = _dashboard_tmp_dir()
        newest = max(
            (
                (modified, path)
                for path in tmp.glob("autopilot_authority_*.log")
                if (modified := nonempty_log_mtime(path)) is not None
            ),
            default=None,
        )
        if newest is not None:
            return newest[1]
        fallback = tmp / "autopilot.log"
        if nonempty_log_mtime(fallback) is not None:
            return fallback
        return self.autopilot_log

    @classmethod
    def default(cls, repo_root: Path) -> "DashboardPaths":
        runtime_env = os.environ.get("AUTOPILOT_RUNTIME_DIR")
        runtime = Path(runtime_env) if runtime_env else None
        if runtime is not None and not runtime.is_dir():
            runtime = None
        log_override = os.environ.get("AUTOPILOT_LOG_PATH")
        override = Path(log_override) if log_override else None
        orch = (runtime or repo_root) / "orchestration"
        logs = (runtime or repo_root) / "logs"
        return cls(
            autopilot_journal=orch / "autopilot_journal.jsonl",
            autopilot_state=orch / "autopilot_state.json",
            strategy_store_dir=orch / "repl_memory" / "strategies",
            planner_hint_seed=repo_root / "scripts" / "autopilot" / "operator_seed_strategies.yaml",
            logs_dir=logs,
            autopilot_log=override or logs / "autopilot.log",
            runtime_dir=runtime,
            log_override=override,
            autopilot_blacklist=orch / "autopilot_blacklist.json",
        )


PATHS = DashboardPaths.default(_REPO_ROOT)
