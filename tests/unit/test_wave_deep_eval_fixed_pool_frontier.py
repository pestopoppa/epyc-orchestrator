import pytest

from src.autopilot_core.frontier_hygiene import is_observational_entry


def _e(action, tier):
    return {"config_snapshot": {"type": action}, "eval_tier": tier}


@pytest.mark.parametrize("tier", [2, 3, 4, "3"])
def test_deep_eval_fixed_pool_eligible(tier):
    assert not is_observational_entry(_e("deep_eval", tier))


@pytest.mark.parametrize("tier", [0, 1, None])
def test_deep_eval_rotating_or_unknown_observational(tier):
    assert is_observational_entry(_e("deep_eval", tier))


@pytest.mark.parametrize("action", ["seed_batch", "rollback", "distill_knowledge", "train_routing_models", "reset_memories"])
@pytest.mark.parametrize("tier", [1, 2, 3, 4])
def test_passive_actions_stay_observational(action, tier):
    assert is_observational_entry(_e(action, tier))


def test_replay_promotes_stale_observational_rows_and_includes_t4():
    from src.autopilot_core.journal_reconstruction import reconstruct_archive_from_journal_rows

    ts = "2026-12-20T00:00:00+00:00"
    rows = []
    for tid, tier in ((1922, 2), (1924, 3), (1926, 4)):
        rows.append({
            "trial_id": tid, "tier": tier, "timestamp": ts, "species": "s",
            "quality": 0.7, "speed": 1.0, "cost": 0.5, "reliability": 1.0,
            "reasoning": "", "config_snapshot": {"type": "deep_eval"},
            "pareto_status": "observational",  # stale historical value
        })
    arch = reconstruct_archive_from_journal_rows(
        rows, None, apply_frontier_hygiene=True, rotation_period=20, anti_mem_since=0.0
    )
    fr = arch["frontiers_by_tier"]
    assert [e["trial_id"] for e in fr["2"]] == [1922]
    assert [e["trial_id"] for e in fr["3"]] == [1924]
    assert [e["trial_id"] for e in fr["4"]] == [1926]
    assert set(arch["frontier_hygiene"]["active_cohort_by_tier"]) >= {"2", "3", "4"}
    assert all(e["pareto_status"] == "frontier" for e in arch["all_entries"])
