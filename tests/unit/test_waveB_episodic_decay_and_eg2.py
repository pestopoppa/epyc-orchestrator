"""Wave B: read-time era decay, EG2 threshold, seed CLI helpers."""
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from orchestration.repl_memory.retriever import TwoPhaseRetriever


def _r(**kw):
    cfg = dict(era_decay_half_life_days=0.0, era_model_mismatch_penalty=0.0,
               era_current_model_id="", eg2_min_similarity=None, eg2_dim=256,
               min_similarity=0.5)
    cfg.update(kw)
    r = TwoPhaseRetriever.__new__(TwoPhaseRetriever)
    r.config = SimpleNamespace(**cfg)
    return r


def _m(age_days, q=0.827, model_id=None):
    t = datetime.now(timezone.utc) - timedelta(days=age_days)
    return SimpleNamespace(updated_at=t, created_at=t, model_id=model_id)


def test_disabled_is_noop():
    assert _r()._era_adjusted_q(_m(100), 0.827) == 0.827


def test_decay_shrinks_old_not_fresh():
    r = _r(era_decay_half_life_days=63.0)
    old = r._era_adjusted_q(_m(25), 0.827)
    assert 0.74 < old < 0.76
    assert r._era_adjusted_q(_m(0), 0.827) > 0.82
    assert old < r._era_adjusted_q(_m(1), 0.9)


def test_model_mismatch_penalty():
    r = _r(era_model_mismatch_penalty=0.5, era_current_model_id="v13.1")
    assert abs(r._era_adjusted_q(_m(0, model_id=None), 0.8) - 0.65) < 1e-6
    assert r._era_adjusted_q(_m(0, model_id="v13.1"), 0.8) == 0.8


def test_eg2_threshold_only_for_256d():
    r = _r(eg2_min_similarity=0.3)
    assert r._effective_min_similarity(np.zeros(256)) == 0.3
    assert r._effective_min_similarity(np.zeros(1024)) == 0.5


def test_cli_percentiles():
    p = Path(__file__).resolve().parents[2] / "scripts/memory/seed_v13p1_episodic.py"
    spec = importlib.util.spec_from_file_location("seed13", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rep = mod.percentile_report(list(np.linspace(0, 1, 101)))
    assert rep["p50"] == 0.5 and set(rep) == {f"p{x}" for x in mod.PERCENTILES}
    assert mod.recommend_threshold(rep) == 0.25


def test_join_tasks_progress_schema(tmp_path):
    import json
    p = Path(__file__).resolve().parents[2] / "scripts/memory/seed_v13p1_episodic.py"
    spec = importlib.util.spec_from_file_location("seed13b", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ev = [
        {"event_type": "task_started", "task_id": "a", "data": {"objective": "do x", "task_type": "chat"}},
        {"event_type": "routing_decision", "task_id": "a", "data": {"routing": ["coder"]}},
        {"event_type": "task_completed", "task_id": "a", "outcome": "success", "data": {"producer_role": "coder"}},
        {"event_type": "task_started", "task_id": "b", "data": {"objective": "do y"}},
        {"event_type": "task_failed", "task_id": "b", "outcome": "failure", "data": {}},
        {"event_type": "task_started", "task_id": "c", "data": {"objective": "orphan"}},
    ]
    f = tmp_path / "l.jsonl"
    f.write_text("\n".join(json.dumps(e) for e in ev) + "\nnot json\n")
    rows = mod.join_tasks(f)
    assert [mod.initial_q(r) for r in rows] == [0.85, 0.25]
    assert rows[0]["routing"] == ["coder"] and rows[0]["producer_role"] == "coder"
    assert len(list(mod.iter_log(f))) == 3
