"""Unit tests for SEQ-SHINKA-1 non-stationary bandit & archive scheduler."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "autopilot"))

from seq_shinka_bandit import (  # noqa: E402
    BANDIT_ALGORITHMS,
    SCHEMA_VERSION,
    BanditConfig,
    BudgetSpec,
    BudgetTracker,
    CandidateRecord,
    InvalidConfigError,
    InvalidRewardError,
    IslandArchiveScheduler,
    MutationOperatorBandit,
    ReplayDecision,
    ReplayOutcome,
    ReplayRefusalError,
    SelectorParams,
    check_json_hygiene,
    compute_distribution_diversity,
    compute_parent_weights,
    evaluate_seq_shinka_screen,
    main as cli_main,
    replay_journal_paths,
    run_self_test,
    select_parent,
)


def _assert_hygiene_clean(payload: object) -> None:
    violations = check_json_hygiene(payload)
    assert violations == [], f"Unexpected JSON hygiene violations: {violations}"


@pytest.mark.parametrize("algorithm", BANDIT_ALGORITHMS)
def test_non_stationary_regime_shift_adaptation(algorithm: str) -> None:
    """All bandit policies must adapt when the optimal mutation operator flips mid-run."""
    ops = ("op_alpha", "op_beta", "op_gamma")
    bandit = MutationOperatorBandit(
        ops,
        BanditConfig(
            algorithm=algorithm,
            discount_gamma=0.84,
            exploration_c=0.45,
            temperature=0.12,
            min_cold_start_pulls=2,
            seed=2026,
        ),
    )
    rng = random.Random(2026)

    phase1_choices: list[str] = []
    for step in range(90):
        chosen = bandit.select(context_id=f"p1-{step}")
        mean = {"op_alpha": 0.92, "op_beta": 0.25, "op_gamma": 0.12}[chosen]
        reward = max(0.0, min(1.0, mean + (rng.random() - 0.5) * 0.08))
        bandit.update(chosen, reward)
        if step >= 60:
            phase1_choices.append(chosen)

    phase2_choices: list[str] = []
    for step in range(90, 210):
        chosen = bandit.select(context_id=f"p2-{step}")
        mean = {"op_alpha": 0.12, "op_beta": 0.20, "op_gamma": 0.93}[chosen]
        reward = max(0.0, min(1.0, mean + (rng.random() - 0.5) * 0.08))
        bandit.update(chosen, reward)
        if step >= 170:
            phase2_choices.append(chosen)

    pre_rate = sum(1 for c in phase1_choices if c == "op_alpha") / len(phase1_choices)
    post_rate = sum(1 for c in phase2_choices if c == "op_gamma") / len(phase2_choices)
    assert pre_rate >= 0.70, f"{algorithm} failed phase-1 lock-on: {pre_rate}"
    assert post_rate >= 0.70, f"{algorithm} failed phase-2 shift adaptation: {post_rate}"


def test_discounted_bandit_forgets_faster_than_undiscounted() -> None:
    """Non-stationary decay (gamma < 1) forgets stale phase-1 rewards faster than gamma=1."""
    ops = ("op_old", "op_new")
    disc = MutationOperatorBandit(
        ops, BanditConfig(algorithm="discounted_ucb", discount_gamma=0.80, seed=7)
    )
    stat = MutationOperatorBandit(
        ops, BanditConfig(algorithm="discounted_ucb", discount_gamma=1.0, seed=7)
    )
    # 60 pulls where op_old wins
    for _ in range(50):
        disc.update("op_old", 0.95)
        stat.update("op_old", 0.95)
    for _ in range(10):
        disc.update("op_old", 0.10)
        disc.update("op_new", 0.90)
        stat.update("op_old", 0.10)
        stat.update("op_new", 0.90)

    disc_scores = disc.arm_scores()
    stat_scores = stat.arm_scores()
    # Discounted empirical mean reflects the regime flip on op_old; stationary lags high
    assert disc_scores["op_old"]["empirical_mean"] < stat_scores["op_old"]["empirical_mean"]
    assert disc_scores["op_new"]["empirical_mean"] > disc_scores["op_old"]["empirical_mean"]


@pytest.mark.parametrize("min_pulls", [1, 2, 3])
@pytest.mark.parametrize("algorithm", BANDIT_ALGORITHMS)
def test_cold_start_exploration_guarantee(algorithm: str, min_pulls: int) -> None:
    """Every operator must be explored at least min_cold_start_pulls times first."""
    ops = ("op_c", "op_a", "op_b")
    bandit = MutationOperatorBandit(
        ops,
        BanditConfig(
            algorithm=algorithm,
            min_cold_start_pulls=min_pulls,
            seed=19,
        ),
    )
    seen: list[str] = []
    total_cold = len(ops) * min_pulls
    for step in range(total_cold):
        op = bandit.select(context_id=f"cs-{step}")
        seen.append(op)
        # Even if op_a gives max reward immediately, other ops still get cold-start pulls
        bandit.update(op, 1.0 if op == "op_a" else 0.0)

    counts = Counter(seen)
    assert counts == {op: min_pulls for op in ops}


def test_deterministic_seeded_sampling_and_reproducibility() -> None:
    """Identical seeds yield bit-identical trajectories and archive parent choices."""

    def _run_once(seed: int) -> tuple[list[str], str, list[str]]:
        bandit = MutationOperatorBandit(
            ("m1", "m2", "m3"),
            BanditConfig(
                algorithm="discounted_thompson",
                discount_gamma=0.9,
                min_cold_start_pulls=1,
                seed=seed,
            ),
        )
        rng = random.Random(seed)
        picks: list[str] = []
        for t in range(30):
            op = bandit.select(context_id=f"det-{t}")
            picks.append(op)
            bandit.update(op, 0.2 + 0.6 * rng.random())

        cands = [
            CandidateRecord("cand_a", score=0.75, offspring_count=2, island_id="i1"),
            CandidateRecord("cand_b", score=0.82, offspring_count=0, island_id="i2"),
            CandidateRecord("cand_c", score=0.78, offspring_count=1, island_id="i3"),
        ]
        parent_picks = [
            select_parent(
                cands,
                "shinka_weighted",
                decision_id=f"d-{i}",
                params=SelectorParams(seed=seed),
            )
            for i in range(12)
        ]
        return picks, bandit.snapshot()["state_digest"], parent_picks

    p1, d1, par1 = _run_once(555)
    p2, d2, par2 = _run_once(555)
    assert p1 == p2
    assert d1 == d2
    assert par1 == par2

    # Distinct seed should yield distinct stochastic draw sequence on weighted pools
    _, _, par_other = _run_once(999)
    assert par_other != par1


def test_fail_closed_invalid_nan_and_malformed_inputs() -> None:
    """NaN, Inf, bool, out-of-range rewards, bad configs, and empty menus fail closed."""
    bandit = MutationOperatorBandit(("op_1", "op_2"), BanditConfig())

    for bad_reward in (float("nan"), float("inf"), float("-inf"), True, False, None, "0.5", -0.1, 1.1):
        with pytest.raises(InvalidRewardError):
            bandit.update("op_1", bad_reward)  # type: ignore[arg-type]

    with pytest.raises(InvalidConfigError):
        bandit.update("nonexistent_op", 0.5)

    for bad_cfg in (
        {"algorithm": "unknown_algo"},
        {"discount_gamma": 0.0},
        {"discount_gamma": 1.05},
        {"discount_gamma": float("nan")},
        {"exploration_c": -0.5},
        {"ucb_xi": 0.0},
        {"temperature": 0.0},
        {"prior_alpha": 0.0},
        {"min_cold_start_pulls": -1},
        {"reward_min": 1.0, "reward_max": 1.0},
        {"algorithm": "discounted_thompson", "reward_max": 2.0},
        {"seed": True},
    ):
        with pytest.raises(InvalidConfigError):
            BanditConfig(**bad_cfg)  # type: ignore[arg-type]

    with pytest.raises(InvalidConfigError):
        MutationOperatorBandit([])
    with pytest.raises(InvalidConfigError):
        MutationOperatorBandit(["op_dup", "op_dup"])

    with pytest.raises(ReplayRefusalError):
        CandidateRecord("c1", score=float("nan"))
    with pytest.raises(ReplayRefusalError):
        CandidateRecord("c1", score=0.5, offspring_count=-1)
    with pytest.raises(ReplayRefusalError):
        select_parent([], "shinka_rank")
    with pytest.raises(ReplayRefusalError):
        select_parent(
            [CandidateRecord("c1", score=0.5)],
            "incumbent",
            current_parent_id="missing_parent",
        )

    tracker = BudgetTracker(BudgetSpec())
    with pytest.raises(InvalidRewardError):
        tracker.record_step(proposer_cost=float("nan"))
    with pytest.raises(InvalidRewardError):
        tracker.record_step(evaluator_calls=-1)
    with pytest.raises(InvalidRewardError):
        tracker.record_step(observed_score=float("inf"))


def test_shinka_parent_weights_and_inverse_offspring_anti_collapse() -> None:
    """Verify Shinka rank power-law & weighted sigmoid/inverse-offspring formulas."""
    cands = [
        CandidateRecord("peak_saturated", score=0.90, offspring_count=12, island_id="a"),
        CandidateRecord("peak_fresh", score=0.86, offspring_count=0, island_id="b"),
        CandidateRecord("mid_node", score=0.70, offspring_count=1, island_id="c"),
    ]
    params = SelectorParams(rank_alpha=1.0, weighted_lambda=2.0, seed=42)

    rank_w = compute_parent_weights(cands, "shinka_rank", params=params)
    assert math.isclose(rank_w["peak_saturated"], 1.0, rel_tol=1e-9)
    assert math.isclose(rank_w["peak_fresh"], 0.5, rel_tol=1e-9)
    assert math.isclose(rank_w["mid_node"], 1.0 / 3.0, rel_tol=1e-9)

    weighted_w = compute_parent_weights(cands, "shinka_weighted", params=params)
    # peak_fresh has 0 offspring (denom=1.0) so outweighs peak_saturated (denom=13.0)
    assert weighted_w["peak_fresh"] > weighted_w["peak_saturated"]

    greedy_w = compute_parent_weights(cands, "score_only", params=params)
    greedy_div = compute_distribution_diversity(greedy_w)
    shinka_div = compute_distribution_diversity(weighted_w)
    assert greedy_div["effective_sample_size"] == 1.0
    assert shinka_div["effective_sample_size"] > greedy_div["effective_sample_size"]
    assert shinka_div["shannon_entropy"] > greedy_div["shannon_entropy"]


def test_island_archive_diversity_preservation_and_migration() -> None:
    """IslandArchiveScheduler preserves multi-island coverage and runs elite migration."""
    scheduler = IslandArchiveScheduler(
        islands=("seeder", "numeric_swarm", "prompt_forge"),
        operators=("op_1", "op_2"),
        bandit_config=BanditConfig(algorithm="discounted_ucb", seed=17),
        budget_spec=BudgetSpec(max_evaluator_calls=12),
        migration_interval=4,
        max_island_share=0.5,
    )
    scheduler.add_candidate(CandidateRecord("r_seed", score=0.95, island_id="seeder"))
    scheduler.add_candidate(CandidateRecord("r_num", score=0.50, island_id="numeric_swarm"))
    scheduler.add_candidate(CandidateRecord("r_pf", score=0.55, island_id="prompt_forge"))

    step = 0
    while scheduler.budget.can_continue():
        pick = scheduler.schedule_next()
        child = CandidateRecord(
            candidate_id=f"node_{step}",
            score=0.60 + 0.02 * step,
            island_id=pick["island_id"],
            parent_id=pick["parent_id"],
        )
        scheduler.record_outcome(
            island_id=pick["island_id"],
            parent_id=pick["parent_id"],
            operator_id=pick["operator_id"],
            child_candidate=child,
            reward=0.75,
        )
        step += 1

    div = scheduler.diversity_summary()
    assert div["visited_islands"] == 3
    assert div["island_visit_coverage"] == 1.0
    assert div["migration_events"] == 3
    assert div["visit_diversity"]["top1_probability"] <= 0.55

    with pytest.raises(ReplayRefusalError):
        scheduler.schedule_next()


@pytest.mark.parametrize(
    ("spec_kwargs", "step_kwargs", "expected_reason"),
    [
        ({"max_evaluator_calls": 2}, {"evaluator_calls": 1, "observed_score": 0.5}, "budget_exhausted:evaluator_calls"),
        ({"max_proposer_tokens": 250}, {"proposer_tokens": 150, "observed_score": 0.5}, "budget_exhausted:proposer_tokens"),
        ({"max_proposer_cost": 0.15}, {"proposer_cost": 0.10, "observed_score": 0.5}, "budget_exhausted:proposer_cost"),
        ({"max_wall_seconds": 3.0}, {"wall_seconds": 2.0, "observed_score": 0.5}, "budget_exhausted:wall_seconds"),
        ({"max_evaluator_calls": 20, "plateau_patience": 2}, {"evaluator_calls": 1, "observed_score": 0.5}, "plateau_reached"),
    ],
)
def test_budget_aware_stopping_modes(
    spec_kwargs: dict[str, object],
    step_kwargs: dict[str, object],
    expected_reason: str,
) -> None:
    """BudgetTracker stops cleanly on every budget cap and plateau patience."""
    tracker = BudgetTracker(BudgetSpec(**spec_kwargs))  # type: ignore[arg-type]
    steps = 0
    while tracker.can_continue() and steps < 10:
        tracker.record_step(**step_kwargs)  # type: ignore[arg-type]
        steps += 1
    assert tracker.can_continue() is False
    assert tracker.stop_reason == expected_reason


def test_seq_shinka_screen_stop_rules_and_denominator_retention() -> None:
    """SEQ-SHINKA-1 screen retains invalid/abstention counts and triggers stop rules."""
    # Case 1: Holdout reversal across time-split blocks
    cands = (
        CandidateRecord("c_inc", score=0.70, offspring_count=3),
        CandidateRecord("c_scr", score=0.80, offspring_count=4),
        CandidateRecord("c_shk", score=0.79, offspring_count=0),
    )
    decisions_rev = [
        ReplayDecision(
            decision_id="d0",
            split="development",
            holdout_block="b0",
            parent_cluster_id="cl1",
            current_parent_id="c_inc",
            eligible_candidates=cands,
            outcomes={
                "c_inc": ReplayOutcome("scored", 0.5),
                "c_scr": ReplayOutcome("scored", 0.55),
                "c_shk": ReplayOutcome("scored", 0.6),
            },
        ),
        ReplayDecision(
            decision_id="d1",
            split="holdout",
            holdout_block="b1",
            parent_cluster_id="cl1",
            current_parent_id="c_inc",
            eligible_candidates=cands,
            outcomes={
                "c_inc": ReplayOutcome("scored", 0.5),
                "c_scr": ReplayOutcome("scored", 0.55),
                "c_shk": ReplayOutcome("scored", 0.7),
            },
        ),
        ReplayDecision(
            decision_id="d2",
            split="holdout",
            holdout_block="b2",
            parent_cluster_id="cl2",
            current_parent_id="c_inc",
            eligible_candidates=cands,
            outcomes={
                "c_inc": ReplayOutcome("scored", 0.6),
                "c_scr": ReplayOutcome("scored", 0.55),
                "c_shk": ReplayOutcome("scored", 0.5),  # reversal on block b2
            },
        ),
    ]
    res_rev = evaluate_seq_shinka_screen(
        decisions_rev,
        params=SelectorParams(rank_alpha=2.0, weighted_lambda=4.0, seed=42),
        bootstrap_replicates=50,
    )
    assert res_rev["arms"]["shinka_weighted"]["stop_rule"] == "holdout_reversal"

    # Case 2: Invalid/abstention retained in denominator & blocks continuation gain
    decisions_inv = [
        ReplayDecision(
            decision_id="d0",
            split="holdout",
            holdout_block="b1",
            parent_cluster_id="cl1",
            current_parent_id="c_inc",
            eligible_candidates=cands,
            outcomes={
                "c_inc": ReplayOutcome("scored", 0.5),
                "c_scr": ReplayOutcome("abstention", None, reason="abstained"),
                "c_shk": ReplayOutcome("invalid", None, reason="oom"),
            },
        )
    ]
    res_inv = evaluate_seq_shinka_screen(decisions_inv)
    assert res_inv["denominator_counts"]["total_arm_decisions"] == 4
    assert res_inv["denominator_counts"]["invalid"] >= 1
    assert res_inv["denominator_counts"]["abstention"] >= 1
    assert (
        res_inv["arms"]["shinka_weighted"]["stop_rule"]
        == "missing_scored_paired_continuation"
    )

    # Case 3: >= 95% choice agreement stops evaluation
    single_menu = (CandidateRecord("only_c", score=0.8, offspring_count=0),)
    decisions_agree = [
        ReplayDecision(
            decision_id=f"ag-{i}",
            split="holdout",
            holdout_block=f"b{i % 2}",
            parent_cluster_id=f"cl{i % 2}",
            current_parent_id="only_c",
            eligible_candidates=single_menu,
            outcomes={"only_c": ReplayOutcome("scored", 0.8)},
        )
        for i in range(4)
    ]
    res_agree = evaluate_seq_shinka_screen(decisions_agree)
    assert res_agree["arms"]["shinka_weighted"]["stop_rule"] == "choice_agreement_at_least_95pct"

    # Case 4: No held-out improvement over incumbent / score_only
    decisions_no_gain = [
        ReplayDecision(
            decision_id=f"ng-{i}",
            split="holdout",
            holdout_block=f"b{i % 2}",
            parent_cluster_id=f"cl{i % 2}",
            current_parent_id="c_inc",
            eligible_candidates=cands,
            outcomes={
                "c_inc": ReplayOutcome("scored", 0.75),
                "c_scr": ReplayOutcome("scored", 0.72),
                "c_shk": ReplayOutcome("scored", 0.70),
            },
        )
        for i in range(4)
    ]
    res_ng = evaluate_seq_shinka_screen(
        decisions_no_gain,
        params=SelectorParams(rank_alpha=2.0, weighted_lambda=4.0, seed=42),
    )
    assert res_ng["arms"]["shinka_weighted"]["stop_rule"] == "no_heldout_improvement"


def test_json_hygiene_rejects_pii_and_long_floats() -> None:
    """check_json_hygiene must catch /tmp/, 12-19 digit tokens, >6dp floats, and belief tags."""
    # Concatenate digits dynamically so literal 12-19 digit tokens never exist in source
    long_digits = "123456" + "7890123"
    assert len(long_digits) == 13
    assert "contains_12_to_19_digit_token" in check_json_hygiene({"acct": long_digits})
    assert "contains_/tmp/_path" in check_json_hygiene({"path": "/tmp/leak.json"})
    assert "contains_vidya_belief_tag" in check_json_hygiene({"note": "[belief: clm_1]"})
    assert "contains_float_gt6_decimals" in check_json_hygiene({"val": 0.1234567})


def test_readonly_journal_replay_fixture(tmp_path: Path) -> None:
    """replay_journal_paths reads JSONL shards read-only and never mutates input bytes."""
    journal = tmp_path / "autopilot_journal.jsonl"
    rows = [
        {"type": "journal_snapshot", "timestamp": "2026-06-01T00:00:00Z"},
        {
            "trial_id": 0,
            "species": "seeder",
            "action_type": "seed_batch",
            "quality": 1.8,
            "reliability": 0.9,
            "keep_revert_decision": "keep",
            "outcome_status": "ok",
            "parent_trial": None,
        },
        {
            "trial_id": 1,
            "species": "numeric_swarm",
            "action_type": "numeric_trial",
            "quality": 2.4,
            "reliability": 1.0,
            "keep_revert_decision": "keep",
            "outcome_status": "ok",
            "parent_trial": 0,
        },
        {
            "trial_id": 2,
            "species": "(killed)",
            "action_type": "seed_batch",
            "quality": 0.0,
            "reliability": 0.0,
            "keep_revert_decision": "",
            "outcome_status": "invalid",
            "parent_trial": None,
        },
        "{not valid json",
    ]
    raw_content = "\n".join(
        r if isinstance(r, str) else json.dumps(r) for r in rows
    ) + "\n"
    journal.write_text(raw_content, encoding="utf-8")
    before_sha = hashlib.sha256(journal.read_bytes()).hexdigest()

    report = replay_journal_paths([journal])
    after_sha = hashlib.sha256(journal.read_bytes()).hexdigest()

    assert before_sha == after_sha
    assert report["read_only"] is True
    assert report["total_trial_rows"] == 3
    assert report["malformed_lines"] == 1
    assert report["ledger_event_counts"] == {"journal_snapshot": 1}
    assert report["causal_replay_disposition"] == "not_evaluable"
    assert "eligible_candidates_or_lineage_selection_menu" in report["missing_prospective_fields"]
    assert report["observe_only_archive_snapshot"]["shinka_weighted"]["diversity"]["archive_size"] == 3
    assert report["observe_only_archive_snapshot"]["shinka_weighted"]["diversity"]["positive_support"] == 2
    _assert_hygiene_clean(report)


def test_self_test_and_cli_hygiene(tmp_path: Path) -> None:
    """run_self_test and CLI --self-test emit hygiene-clean JSON with exit code 0."""
    st = run_self_test()
    assert st["schema_version"] == SCHEMA_VERSION
    assert st["passed"] is True
    assert st["hygiene_violations"] == []
    _assert_hygiene_clean(st)

    out_path = tmp_path / "out.json"
    rc = cli_main(["--self-test", "--out", str(out_path)])
    assert rc == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["passed"] is True
    _assert_hygiene_clean(written)

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "autopilot" / "seq_shinka_bandit.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["passed"] is True
    _assert_hygiene_clean(parsed)
