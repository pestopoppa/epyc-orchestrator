from datetime import datetime, timezone
from types import SimpleNamespace

from scripts.autopilot import autopilot as ap
from scripts.autopilot import era_prune

EPOCH = 1_800_000_000.0


def _iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def test_prune_drops_pre_epoch_keeps_post_epoch_and_is_idempotent():
    state = {
        "pareto_epoch_ts": EPOCH,
        "critic_rejected_signatures": {
            "old": {"recorded_at": _iso(EPOCH - 100)},
            "legacy": {"trial_id": 1208},
            "new": {"recorded_at": _iso(EPOCH + 100)},
        },
        "invalid_signature_counts": {"old": 3, "new": 1},
    }
    assert era_prune.prune_stale_era_rejections(state) is True
    assert set(state["critic_rejected_signatures"]) == {"new"}
    assert state["invalid_signature_counts"] == {}
    assert state["invalid_signature_epoch_ts"] == EPOCH
    state["invalid_signature_counts"] = {"new": 1}
    assert era_prune.prune_stale_era_rejections(state) is False
    assert state["invalid_signature_counts"] == {"new": 1}


def test_prune_noop_without_epoch():
    state = {"critic_rejected_signatures": {"a": {}}, "invalid_signature_counts": {"a": 1}}
    assert era_prune.prune_stale_era_rejections(state) is False
    assert state["invalid_signature_counts"] == {"a": 1}


def _blocked():
    return SimpleNamespace(
        providers_unavailable=False, deterministic_block_reason="guard"
    )


def test_block_substitutes_numeric_trial_at_high_memory(monkeypatch):
    monkeypatch.setattr(ap, "save_state", lambda *a, **k: None)
    monkeypatch.setattr(
        ap, "_dispatchable_numeric_surfaces", lambda: ("memrl_retrieval",)
    )
    action, halt = ap._fallback_when_no_action({}, _blocked(), 1, 68389, [])
    assert halt is None and action["type"] == "numeric_trial"
    assert action["surface"] == "memrl_retrieval"


def test_block_keeps_seed_batch_low_memory_or_no_surface(monkeypatch):
    monkeypatch.setattr(ap, "save_state", lambda *a, **k: None)
    monkeypatch.setattr(
        ap, "_dispatchable_numeric_surfaces", lambda: ("memrl_retrieval",)
    )
    action, _ = ap._fallback_when_no_action({}, _blocked(), 1, 100, [])
    assert action["type"] == "seed_batch"
    monkeypatch.setattr(ap, "_dispatchable_numeric_surfaces", lambda: ())
    action, _ = ap._fallback_when_no_action({}, _blocked(), 1, 68389, [])
    assert action["type"] == "seed_batch"
