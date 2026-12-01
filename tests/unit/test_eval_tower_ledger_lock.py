"""B2-19: instrument-ledger writes are flock-serialised and atomic."""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "autopilot"))
sys.path.insert(0, str(REPO))

import eval_tower  # noqa: E402


def _worker(path: str, prefix: str, n: int) -> None:
    eval_tower._INSTRUMENT_LEDGER_PATH = Path(path)
    for i in range(n):
        eval_tower._record_instrument_identity(f"{prefix}-{i}", "sha", {"t1": 1}, 1)


def test_concurrent_processes_keep_all_core_ids(tmp_path):
    path = tmp_path / "ledger.json"
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_worker, args=(str(path), f"p{k}", 40)) for k in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    data = json.loads(path.read_text())
    assert len(data) == 4 * 40
    assert not list(tmp_path.glob(".eval_instrument_ledger.*"))
    assert not list(tmp_path.glob("*.corrupt-*"))


def test_corrupt_ledger_is_kept_aside(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    path.write_text("{not json")
    monkeypatch.setattr(eval_tower, "_INSTRUMENT_LEDGER_PATH", path)
    assert eval_tower._record_instrument_identity("a", "sha", {}, 1) is None
    assert json.loads(path.read_text()).keys() == {"a"}
    aside = list(tmp_path.glob("ledger.json.corrupt-*"))
    assert len(aside) == 1 and aside[0].read_text() == "{not json"
