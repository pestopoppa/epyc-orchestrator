"""AnchorOpt-style boundary-guard accounting (eligible/fired/executed/outcome).

Offline helpers only; never writes to a live store. ``evaluate_copied_store_write_controller``
works exclusively on sqlite online-backup copies inside a TemporaryDirectory.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

MODE_ENV = "ORCHESTRATOR_ANCHOROPT_RAW_TOOL_GUARD"
OUTCOMES = (
    "retry_emitted",
    "noop_bypassed",
    "already_sent",
    "budget_exhausted",
    "passed",
    "failed",
)


def guard_mode(env_name: str = MODE_ENV) -> str:
    """'active' (default, preserves incumbent behaviour) or 'noop' (control)."""
    return "noop" if os.environ.get(env_name, "active").strip().lower() == "noop" else "active"


@dataclass
class BoundaryGuardCounters:
    eligible: int = 0
    fired: int = 0
    executed: int = 0
    outcomes: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "fired": self.fired,
            "executed": self.executed,
            "outcomes": {k: int(self.outcomes.get(k, 0)) for k in OUTCOMES}
            | {k: int(v) for k, v in self.outcomes.items() if k not in OUTCOMES},
        }


class BoundaryGuard:
    """Thread-safe counter set for one guarded boundary."""

    def __init__(self, name: str = "boundary") -> None:
        self.name = name
        self._lock = threading.Lock()
        self._c = BoundaryGuardCounters()

    def record(self, *, fired: bool, executed: bool, outcome: str) -> None:
        with self._lock:
            self._c.eligible += 1
            self._c.fired += int(fired)
            self._c.executed += int(executed)
            self._c.outcomes[outcome] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"name": self.name, **self._c.as_dict()}

    def reset(self) -> None:
        with self._lock:
            self._c = BoundaryGuardCounters()


RAW_TOOL_GUARD = BoundaryGuard("raw_tool_final")


def evaluate_boundary_marginal_value(
    active_outcomes: Mapping[str, bool], noop_outcomes: Mapping[str, bool], *, active_extra_retries: int = 0
) -> dict[str, Any]:
    """Whole-corpus marginal task value of active vs no-op control (matched by key)."""
    keys = sorted(set(active_outcomes) & set(noop_outcomes))
    gains = [k for k in keys if active_outcomes[k] and not noop_outcomes[k]]
    regs = [k for k in keys if noop_outcomes[k] and not active_outcomes[k]]
    n = len(keys)
    net = len(gains) - len(regs)
    return {
        "n_matched": n,
        "marginal_gains": len(gains),
        "regressions": len(regs),
        "net_gain": net,
        "marginal_task_value": (net / n) if n else 0.0,
        "overhead_extra_retries": int(active_extra_retries),
        "net_gain_per_retry": (net / active_extra_retries) if active_extra_retries else None,
        "gain_keys": gains,
        "regression_keys": regs,
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _ro_backup(src: Path, dst: Path) -> None:
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(dst)
    try:
        s.backup(d)
    finally:
        d.close()
        s.close()


def make_fixture_db(path: Path, n: int = 200) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE memories(id TEXT, action_type TEXT, outcome TEXT, q_value REAL, created_at TEXT)")
    con.executemany(
        "INSERT INTO memories VALUES(?,?,?,?,?)",
        [(f"m{i}", "routing", "success" if i % 3 else "failure", 0.5 + (i % 7) / 20, f"2026-01-{1 + i % 28:02d}T{i % 24:02d}:00:00") for i in range(n)],
    )
    con.commit()
    con.close()


def evaluate_copied_store_write_controller(
    source_db_path: str | Path | None,
    *,
    construction_frac: float = 0.7,
    min_q: float = 0.5,
    max_rows: int = 20000,
) -> dict[str, Any]:
    """Compare no-op vs write-side (q-filter) memory on isolated copies.

    Rows ordered by created_at; first ``construction_frac`` build memory, later rows are
    held-out queries. Predictor: per-action_type success rate from memory. Candidate
    write controller only admits rows with q_value >= min_q. Source is never modified.
    """
    src = Path(source_db_path) if source_db_path else None
    fixture = src is None or not src.exists()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        if fixture:
            src = tdp / "fixture_source.db"
            make_fixture_db(src)
        assert src is not None
        pre_sha, pre_mtime = _sha256(src), src.stat().st_mtime_ns
        control, cand = tdp / "control.db", tdp / "candidate.db"
        _ro_backup(src, control)
        _ro_backup(src, cand)
        con = sqlite3.connect(control)
        rows = con.execute(
            "SELECT action_type, outcome, q_value FROM memories ORDER BY created_at, rowid LIMIT ?",
            (max_rows,),
        ).fetchall()
        con.close()
        cut = int(len(rows) * construction_frac)
        construct, held = rows[:cut], rows[cut:]

        def build(db: Path, admit) -> dict[str, tuple[int, int]]:
            c = sqlite3.connect(db)  # write only to the isolated copy
            c.execute("CREATE TABLE IF NOT EXISTS _mem(action_type TEXT, ok INT)")
            c.executemany(
                "INSERT INTO _mem VALUES(?,?)",
                [(a, int(o == "success")) for a, o, q in construct if admit(q)],
            )
            c.commit()
            stats = {a: (int(s or 0), int(n)) for a, s, n in c.execute("SELECT action_type,SUM(ok),COUNT(*) FROM _mem GROUP BY 1")}
            c.close()
            return stats

        def score(stats: dict[str, tuple[int, int]]) -> float:
            hits = 0
            for a, o, _ in held:
                s, n = stats.get(a, (0, 0))
                pred = (s / n) >= 0.5 if n else True
                hits += int(pred == (o == "success"))
            return hits / len(held) if held else 0.0

        noop_acc = score(build(control, lambda q: False))
        cand_stats = build(cand, lambda q: q is not None and q >= min_q)
        cand_acc = score(cand_stats)
        post_sha, post_mtime = _sha256(src), src.stat().st_mtime_ns
        isolation = {
            "source_sha256_before": pre_sha,
            "source_sha256_after": post_sha,
            "source_unchanged": pre_sha == post_sha and pre_mtime == post_mtime,
            "copies_in_tempdir": True,
            "live_write_enabled": False,
        }
        assert isolation["source_unchanged"], "source DB changed during eval"
    return {
        "source": "fixture" if fixture else str(source_db_path),
        "n_rows": len(rows),
        "n_construction": len(construct),
        "n_heldout": len(held),
        "heldout_acc_noop": noop_acc,
        "heldout_acc_candidate": cand_acc,
        "heldout_delta": cand_acc - noop_acc,
        "admitted_candidate_rows": sum(n for _, n in cand_stats.values()),
        "isolation": isolation,
    }


