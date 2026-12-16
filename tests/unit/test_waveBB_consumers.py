"""Wave BB-2b: live_lineup consumers (q_scorer priors, routing stack_state)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from orchestration.repl_memory.q_scorer import (
    PRIOR_SOURCE_LIVE_LINEUP,
    PRIOR_SOURCE_STACK_PRIORS,
    stack_prior_q_scorer_priors_by_role,
)
from src.api.routes.chat_pipeline.routing_decision import _build_stack_state
from src.runtime.live_lineup import SCHEMA_VERSION
from tests.unit.test_q_scorer import _minimal_stack_prior_record, _write_stack_priors


def _lineup(tmp_path, roles):
    p = tmp_path / "live_lineup.json"
    p.write_text(json.dumps({"schema": SCHEMA_VERSION, "generated_ts": time.time(), "roles": roles}))
    return p


def _priors(tmp_path, tps=31.0):
    return _write_stack_priors(
        tmp_path / "stack_priors.yaml",
        {"frontdoor": _minimal_stack_prior_record(
            "frontdoor", throughput_tps=tps, quality_overall=0.9, memory_cost=1.0)},
    )


def test_live_samples_override(tmp_path):
    _lineup(tmp_path, {"frontdoor": {"live_decode_tps": 55.5, "live_decode_samples": 3}})
    p = stack_prior_q_scorer_priors_by_role(_priors(tmp_path))
    assert p.baseline_tps_by_role["frontdoor"] == 55.5
    assert p.baseline_tps_source_by_role["frontdoor"] == PRIOR_SOURCE_LIVE_LINEUP
    assert p.baseline_tps_source_by_role["frontdoor"] != "degraded_fallback"


def test_live_overrides_unscored(tmp_path):
    _lineup(tmp_path, {"frontdoor": {"live_decode_tps": 12.0, "live_decode_samples": 9}})
    p = stack_prior_q_scorer_priors_by_role(_priors(tmp_path, tps=None))
    assert p.baseline_tps_by_role["frontdoor"] == 12.0
    assert p.baseline_tps_source_by_role["frontdoor"] == PRIOR_SOURCE_LIVE_LINEUP


def test_few_samples_ignored(tmp_path):
    _lineup(tmp_path, {"frontdoor": {"live_decode_tps": 99.0, "live_decode_samples": 2}})
    p = stack_prior_q_scorer_priors_by_role(_priors(tmp_path))
    assert p.baseline_tps_by_role["frontdoor"] == 31.0
    assert p.baseline_tps_source_by_role["frontdoor"] == PRIOR_SOURCE_STACK_PRIORS


def test_absent_lineup_no_host_leak(tmp_path):
    p = stack_prior_q_scorer_priors_by_role(_priors(tmp_path))
    assert p.baseline_tps_by_role["frontdoor"] == 31.0
    assert PRIOR_SOURCE_LIVE_LINEUP not in p.baseline_tps_source_by_role.values()


def _cfg(name):
    return SimpleNamespace(model=SimpleNamespace(name=name), tier="HOT", numa_instances=2)


def test_stack_state_overlay():
    reg = {"frontdoor": _cfg("stale"), "worker": _cfg("reg-w"), "draft_x": _cfg("d")}
    live = {"frontdoor": {"model_id": "live-model", "live_decode_tps": 40.2}}
    s = _build_stack_state(reg, live)
    assert s["frontdoor"] == {"model": "live-model", "tier": "HOT", "instances": 2,
                              "source": "live_lineup", "live_decode_tps": 40.2}
    assert s["worker"] == {"model": "reg-w", "tier": "HOT", "instances": 2}
    assert "draft_x" not in s
