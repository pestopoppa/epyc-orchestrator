import json
import sys
from pathlib import Path

import numpy as np

from src.routing import stitch_realtrace_detector as d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_features_shape_and_provenance():
    evs = [
        {"event_type": "task_started", "data": {"objective": "alpha beta"}},
        {"event_type": "routing_decision", "data": {"routing": ["a"], "n": "zzz1 zzz2"}},
        {"event_type": "routing_decision", "data": {"routing": ["a"]}},
        {"event_type": "routing_fallback", "data": {"reason": "error"}},
        {"event_type": "plan_reviewed", "data": {"x": 1}},
        {"event_type": "exploration_completed", "data": {"tokens_spent": 0}},
    ]
    f = d.extract_step_features(evs)
    c = {n: i for i, n in enumerate(d.FEATURES)}
    assert f.shape == (6, len(d.FEATURES))
    assert f[-1, c["progress_ratio"]] == 1.0
    assert f[1, c["novel_argument_spans"]] > 0
    assert f[2, c["duplicate_tool_invocations"]] == 1
    assert f[4, c["ignored_error_flags"]] == 1
    assert f[-1, c["premature_submissions"]] >= 1


def test_loader_real_format(tmp_path):
    p = tmp_path / "x.jsonl"
    rows = [{"event_type": "task_started", "task_id": "t", "data": {}},
            {"event_type": "routing_decision", "task_id": "t", "data": {"routing": ["f"]}},
            {"event_type": "task_failed", "task_id": "t", "data": {}}]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    tr = d.load_trajectories([str(p)])
    assert len(tr) == 1 and tr[0]["label"] == 1 and len(tr[0]["events"]) == 2


def test_conformal_exact_and_monotone():
    s = np.arange(1, 20) / 20  # n=19
    assert d.conformal_quantile(s, 0.05) == s[18]  # ceil(20*.95)=19
    assert d.conformal_quantile(s, 0.10) == s[17]  # ceil(20*.9)=18
    assert d.conformal_quantile(s, 0.05) >= d.conformal_quantile(s, 0.10)
    assert d.conformal_quantile(s[:5], 0.05) == float("inf")


def test_models_kfold_auroc_fpr_latency():
    tr = d.fixture_trajectories(80)
    assert d.mlp_param_count(3 * len(d.FEATURES), 850) > 700_000
    for name in ("positional", "gbdt", "seq"):
        r = d.kfold_evaluate(tr, name, k=3, hidden_dim=16)
        assert 0.0 <= r["auroc_mean"] <= 1.0
        assert set(r["fpr"]) == {"0.05", "0.1"}
        if name != "positional":
            assert r["auroc_mean"] > 0.6
    assert d.benchmark_latency_ms("gbdt", tr, reps=3) > 0
