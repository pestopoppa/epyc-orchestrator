"""Unit tests for LB-3 sampling policies, quick_mode tier wiring, and fan-out scaling.

Zero real inference: all model calls go through deterministic stubs.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml

from src.config.models import DelegationConfig
from src.parallel_step_executor import StepExecutor, compute_waves
from src.proactive_delegation.delegator import ProactiveDelegator, ReviewPlaneKnobs
from src.proactive_delegation.review_service import (
    CAT_REVIEW_DECISION,
    ArchitectReviewService,
)
from src.proactive_delegation.sampling_policy import (
    HARD_MAX_AGENTS_CEILING,
    HARD_MAX_CALLS_CEILING,
    FanoutCapError,
    ReviewSamplingConfig,
    ReviewTier,
    deterministic_sample_draw,
    evaluate_review_sampling_policy,
    resolve_fanout_budget,
    resolve_sample_rate,
    select_review_tier,
    validate_fanout_allocation,
)
from src.proactive_delegation.types import (
    ComplexitySignals,
    ReviewDecision,
    TaskComplexity,
)


class _StubPrimitives:
    def __init__(self, response: str = '{"d":"approve","s":0.9,"f":"ok"}'):
        self.response = response
        self.calls: list[dict] = []

    def llm_call(self, prompt, role=None, n_tokens=None, **kwargs):
        self.calls.append({"prompt": prompt, "role": role, "n_tokens": n_tokens, "kw": kwargs})
        return self.response


class _FakeReviewWithReminder:
    def __init__(self, default=ReviewDecision.APPROVE):
        self.calls: list[dict] = []
        self.default = default
        self.reminder_calls: list[int] = []

    def review(self, spec, subtask, output, quick_mode=False, **kwargs):
        self.calls.append(
            {"subtask": subtask, "output": output, "quick_mode": quick_mode, "kw": kwargs}
        )
        return ArchitectReviewService(
            _StubPrimitives('{"d":"approve","s":0.9,"f":"ok"}'),
            trace_sink=lambda _: None,
        ).review(spec, subtask, output, quick_mode=quick_mode, **kwargs)

    def build_plan_reminder(self, objective, plan_steps, step_index):
        self.reminder_calls.append(step_index)
        return f"REMINDER@{step_index}"


def _make_task(
    task_id: str = "task-1",
    session_id: str = "sess-1",
    objective: str = "implement helper",
    task_type: str = "chat",
    actions: list[str] | None = None,
    **extra,
) -> dict:
    steps = [
        {"id": f"S{i}", "action": act, "actor": "worker"}
        for i, act in enumerate(actions or [objective])
    ]
    ir = {
        "task_id": task_id,
        "session_id": session_id,
        "task_type": task_type,
        "objective": objective,
        "plan": {"steps": steps},
    }
    ir.update(extra)
    return ir


# ── 1. k% deterministic/seeded sampling ──────────────────────────────────────


class TestDeterministicKSampling:
    def test_sample_rate_and_k_percent_validation(self):
        assert resolve_sample_rate() == 1.0
        assert resolve_sample_rate(sample_rate=0.25) == 0.25
        assert resolve_sample_rate(k_percent=25) == 0.25
        assert resolve_sample_rate(sample_rate=0.25, k_percent=25.0) == 0.25
        assert resolve_sample_rate(k_percent=0) == 0.0
        assert resolve_sample_rate(k_percent=100) == 1.0

        for bad_rate in (-0.01, 1.01, math.nan, math.inf, True, False, "0.5"):
            with pytest.raises(ValueError):
                resolve_sample_rate(sample_rate=bad_rate)  # type: ignore[arg-type]

        for bad_pct in (-1, 100.1, math.nan, math.inf, True, False):
            with pytest.raises(ValueError):
                resolve_sample_rate(k_percent=bad_pct)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="conflicting"):
            resolve_sample_rate(sample_rate=0.2, k_percent=30.0)

    def test_draw_reproducible_and_keyed_by_session_and_task(self):
        d1 = deterministic_sample_draw("sess-A", "task-42", seed=7)
        d2 = deterministic_sample_draw("sess-A", "task-42", seed=7)
        assert d1 == d2
        assert 0.0 <= d1 < 1.0

        assert deterministic_sample_draw("sess-B", "task-42", seed=7) != d1
        assert deterministic_sample_draw("sess-A", "task-43", seed=7) != d1
        assert deterministic_sample_draw("sess-A", "task-42", seed=8) != d1

    @pytest.mark.parametrize(
        ("k_percent", "expected_rate", "tol"),
        [
            (0.0, 0.0, 0.0),
            (10.0, 0.10, 0.05),
            (25.0, 0.25, 0.06),
            (50.0, 0.50, 0.07),
            (100.0, 1.0, 0.0),
        ],
    )
    def test_sampling_distribution_matches_k_percent(self, k_percent, expected_rate, tol):
        cfg = ReviewSamplingConfig.from_percent(k_percent, sampling_seed=123)
        n = 500
        hits = 0
        for i in range(n):
            dec = evaluate_review_sampling_policy(
                {"task_id": f"task-{i}", "session_id": "sess-dist", "objective": "fix typo"},
                {"id": "S0", "action": "fix typo"},
                config=cfg,
                complexity=TaskComplexity.SIMPLE,
            )
            if dec.should_review:
                hits += 1
        observed = hits / n
        assert abs(observed - expected_rate) <= tol

    def test_critical_and_escalated_never_randomly_dropped_even_at_zero_percent(self):
        cfg = ReviewSamplingConfig.from_percent(0.0, complexity_threshold=3)

        cases = [
            ({"task_id": "t1", "critical": True}, {"id": "S0", "action": "fix typo"}, {}),
            ({"task_id": "t2", "escalated": True}, {"id": "S0", "action": "fix typo"}, {}),
            ({"task_id": "t3", "risk_class": "critical"}, {"id": "S0", "action": "fix typo"}, {}),
            ({"task_id": "t4", "priority": "urgent"}, {"id": "S0", "action": "fix typo"}, {}),
            (
                {"task_id": "t5"},
                {"id": "S0", "action": "/architect fix typo"},
                {"signals": ComplexitySignals(architect_requested=True)},
            ),
            (
                {"task_id": "t6"},
                {"id": "S0", "action": "normal edit"},
                {"action_context": {"paths": ["MEASUREMENT.md"]}},
            ),
        ]
        for task_ir, step, kw in cases:
            dec = evaluate_review_sampling_policy(
                task_ir,
                step,
                config=cfg,
                complexity=TaskComplexity.SIMPLE,
                **kw,
            )
            assert dec.should_review is True
            assert dec.critical_or_escalated is True
            assert dec.review_tier is ReviewTier.FULL_ARCHITECT
            assert dec.reason == "critical_or_escalated_override"
            assert dec.override_reasons


# ── 2. quick_mode tier wiring with QUICK_REVIEW_PROMPT ───────────────────────


class TestQuickModeTierWiring:
    def test_select_review_tier_routes_low_medium_vs_complex_or_critical(self):
        for comp in (TaskComplexity.TRIVIAL, TaskComplexity.SIMPLE, TaskComplexity.MODERATE):
            tier, _ = select_review_tier(comp, quick_mode_tiering_enabled=True)
            assert tier is ReviewTier.QUICK_MODE

        tier_complex, _ = select_review_tier(
            TaskComplexity.COMPLEX, quick_mode_tiering_enabled=True
        )
        assert tier_complex is ReviewTier.FULL_ARCHITECT

        tier_crit, _ = select_review_tier(
            TaskComplexity.SIMPLE,
            quick_mode_tiering_enabled=True,
            critical_or_escalated=True,
        )
        assert tier_crit is ReviewTier.FULL_ARCHITECT

        tier_high_risk, _ = select_review_tier(
            TaskComplexity.MODERATE,
            quick_mode_tiering_enabled=True,
            risk_class="high",
        )
        assert tier_high_risk is ReviewTier.FULL_ARCHITECT

    def test_review_service_auto_routes_to_quick_review_prompt_with_telemetry(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_DELEGATION_QUICK_MODE_TIERING_ENABLED", "1")
        prims = _StubPrimitives('{"d":"approve","s":0.85,"f":"looks fine"}')
        events: list = []
        svc = ArchitectReviewService(prims, trace_sink=events.append)

        # Simple/medium item -> QUICK_REVIEW_PROMPT
        r_quick = svc.review(
            {"task_id": "tq", "objective": "implement helper"},
            {"id": "S0", "action": "add helper function"},
            "def f(): return 1",
            sampling_metadata={"sample_rate": 0.25, "reason": "sampled_in"},
        )
        assert prims.calls[0]["prompt"].startswith("Review: add helper function")
        assert r_quick.metadata["review_tier"] == "quick_mode"
        assert r_quick.metadata["quick_mode"] is True
        assert r_quick.metadata["prompt_template"] == "QUICK_REVIEW_PROMPT"
        assert r_quick.metadata["sampling_policy"]["sample_rate"] == 0.25

        # Complex item -> full REVIEW_PROMPT_TEMPLATE
        r_full = svc.review(
            {"task_id": "tc", "objective": "design distributed consensus protocol"},
            {"id": "S1", "action": "design distributed consensus architecture across services"},
            "design doc",
        )
        assert prims.calls[1]["prompt"].startswith("Review specialist output.")
        assert r_full.metadata["review_tier"] == "full_architect"
        assert r_full.metadata["quick_mode"] is False
        assert r_full.metadata["prompt_template"] == "REVIEW_PROMPT_TEMPLATE"

        # Trace telemetry recorded cleanly
        assert len(events) == 2
        assert events[0].category == CAT_REVIEW_DECISION
        assert '"quick_mode": true' in events[0].detail_json
        assert '"review_tier": "quick_mode"' in events[0].detail_json
        assert '"prompt_template": "QUICK_REVIEW_PROMPT"' in events[0].detail_json
        assert '"review_tier": "full_architect"' in events[1].detail_json

    def test_review_service_default_keeps_full_architect_prompt(self, monkeypatch):
        monkeypatch.delenv("ORCHESTRATOR_DELEGATION_QUICK_MODE_TIERING_ENABLED", raising=False)
        prims = _StubPrimitives('{"d":"approve","s":0.9,"f":"ok"}')
        svc = ArchitectReviewService(prims, trace_sink=lambda _: None)
        rev = svc.review(
            {"objective": "implement helper"},
            {"id": "S0", "action": "add helper function"},
            "def f(): return 1",
        )
        assert prims.calls[0]["prompt"].startswith("Review specialist output.")
        assert rev.metadata["review_tier"] == "full_architect"
        assert rev.metadata["quick_mode"] is False

    def test_delegator_wires_quick_mode_in_sequential_and_parallel_modes(self):
        knobs = ReviewPlaneKnobs(quick_mode_tiering_enabled=True, review_sample_rate=1.0)
        events: list = []
        prims_spec = _StubPrimitives("specialist output")
        prims_rev = _StubPrimitives('{"d":"approve","s":0.9,"f":"ok"}')
        delegator = ProactiveDelegator(Mock(roles={}), prims_spec, review_knobs=knobs)
        delegator.review_service = ArchitectReviewService(prims_rev, trace_sink=events.append)

        task_ir = _make_task(
            task_id="t-tier",
            session_id="s-tier",
            actions=[
                "add helper function",
                "design distributed consensus architecture across services",
            ],
        )
        res = asyncio.run(delegator.delegate(task_ir))
        assert res.all_approved is True
        assert prims_rev.calls[0]["prompt"].startswith("Review: add helper function")
        assert prims_rev.calls[1]["prompt"].startswith("Review specialist output.")
        assert [d["review_tier"] for d in res.sampling_decisions] == [
            "quick_mode",
            "full_architect",
        ]

        # Parallel StepExecutor path also routes S0 -> quick_mode and S1 -> full_architect
        prims_rev_par = _StubPrimitives('{"d":"approve","s":0.9,"f":"ok"}')
        delegator_par = ProactiveDelegator(Mock(roles={}), _StubPrimitives("out"), review_knobs=knobs)
        delegator_par.review_service = ArchitectReviewService(
            prims_rev_par, trace_sink=lambda _: None
        )
        with patch("src.features.features") as mock_features:
            mock_features.return_value.parallel_execution = True
            mock_features.return_value.personas = False
            res_par = asyncio.run(delegator_par.delegate(task_ir))
        assert res_par.all_approved is True
        assert prims_rev_par.calls[0]["prompt"].startswith("Review: add helper function")
        assert prims_rev_par.calls[1]["prompt"].startswith("Review specialist output.")


# ── 3. Fan-out effort-scaling rules & fail-closed validation ─────────────────


class TestFanoutEffortScaling:
    def test_simple_task_scaled_to_1_agent_3_to_10_calls(self):
        b = resolve_fanout_budget(
            {"task_type": "simple", "objective": "write a helper function", "plan": {"steps": [{"id": "S0"}]}}
        )
        assert b.task_category == "simple"
        assert b.min_agents == 1 and b.max_agents == 1 and b.recommended_agents == 1
        assert b.min_calls == 3 and b.max_calls == 10
        assert 3 <= b.recommended_calls <= 10

    def test_complex_comparison_architectural_scaled_to_2_to_4_agents_with_ceiling(self):
        for task_type, obj, steps in [
            ("comparison", "Compare Redis vs Valkey", 2),
            ("architectural", "Design distributed fault-tolerant service", 3),
            ("chat", "Evaluate trade-offs across 4 microservice designs", 4),
        ]:
            b = resolve_fanout_budget(
                {
                    "task_type": task_type,
                    "objective": obj,
                    "plan": {"steps": [{"id": f"S{i}"} for i in range(steps)]},
                }
            )
            assert b.task_category == "complex_comparison"
            assert b.min_agents == 2 and b.max_agents == HARD_MAX_AGENTS_CEILING
            assert 2 <= b.recommended_agents <= 4
            assert b.max_calls == HARD_MAX_CALLS_CEILING
            assert b.call_ceiling == HARD_MAX_CALLS_CEILING

    def test_unknown_task_type_fails_closed_conservatively(self):
        b = resolve_fanout_budget({"task_type": "unrecognized_xyz", "objective": ""})
        assert b.task_category == "simple"
        assert b.max_agents == 1
        assert b.max_calls == 10

    def test_fail_closed_cap_validation_rejects_bad_inputs_and_overages(self):
        simple_b = resolve_fanout_budget({"task_type": "simple", "objective": "fix typo"})
        ok = validate_fanout_allocation(simple_b, planned_agents=1, planned_calls=5)
        assert ok.allowed is True

        bad = validate_fanout_allocation(simple_b, planned_agents=2, planned_calls=11)
        assert bad.allowed is False
        assert len(bad.violations) == 2

        with pytest.raises(FanoutCapError):
            validate_fanout_allocation(
                simple_b, planned_agents=2, planned_calls=5, fail_closed=True
            )
        with pytest.raises(FanoutCapError):
            resolve_fanout_budget({"task_type": "simple"}, requested_agents=2)
        with pytest.raises(FanoutCapError):
            resolve_fanout_budget({"task_type": "comparison"}, requested_calls=25)
        for invalid in (0, -1, True):
            with pytest.raises(FanoutCapError):
                resolve_fanout_budget({"task_type": "simple"}, max_calls_ceiling=invalid)  # type: ignore[arg-type]

    def test_delegator_enforces_fanout_caps_when_enabled(self):
        # 1) Plan with > 10 steps on a simple task fails closed when fanout scaling is enabled.
        knobs = ReviewPlaneKnobs(fanout_effort_scaling_enabled=True)
        prims = _StubPrimitives("out")
        delegator = ProactiveDelegator(Mock(roles={}), prims, review_knobs=knobs)
        oversized = _make_task(
            task_type="simple",
            objective="fix typo",
            actions=[f"fix typo {i}" for i in range(11)],
        )
        res = asyncio.run(delegator.delegate(oversized))
        assert res.all_approved is False
        assert "Fan-out cap exceeded" in res.aggregated_output
        assert res.fanout_policy is not None and res.fanout_policy["allowed"] is False
        assert prims.calls == []

        # 2) Parallel burst concurrency is clamped to max_agents (1 for simple, 4 for complex)
        task_simple_par = {
            "task_id": "t-par",
            "task_type": "simple",
            "objective": "fix typo",
            "plan": {
                "parallelism": {"max_concurrent_steps": 8},
                "steps": [
                    {"id": "S0", "action": "fix typo a", "actor": "worker"},
                    {"id": "S1", "action": "fix typo b", "actor": "worker"},
                ],
            },
        }
        seen_burst: list[int] = []
        orig_init = StepExecutor.__init__

        def _spy_init(self_exec, *args, **kwargs):
            orig_init(self_exec, *args, **kwargs)
            seen_burst.append(self_exec.max_burst_concurrent)

        with (
            patch("src.features.features") as mock_features,
            patch.object(StepExecutor, "__init__", _spy_init),
        ):
            mock_features.return_value.parallel_execution = True
            mock_features.return_value.personas = False
            res_par = asyncio.run(delegator.delegate(task_simple_par))
        assert res_par.all_approved is True
        assert seen_burst == [1]

        # 3) Complex/comparison parallel burst is clamped to 4 (2-4 agents)
        task_cmp_par = {
            "task_id": "t-cmp-par",
            "task_type": "comparison",
            "objective": "Compare 4 architectures",
            "plan": {
                "parallelism": {"max_concurrent_steps": 12},
                "steps": [
                    {"id": f"S{i}", "action": f"evaluate option {i}", "actor": "worker"}
                    for i in range(4)
                ],
            },
        }
        seen_burst.clear()
        with (
            patch("src.features.features") as mock_features,
            patch.object(StepExecutor, "__init__", _spy_init),
        ):
            mock_features.return_value.parallel_execution = True
            mock_features.return_value.personas = False
            res_cmp = asyncio.run(delegator.delegate(task_cmp_par))
        assert res_cmp.all_approved is True
        assert seen_burst == [4]
        assert res_cmp.fanout_policy is not None
        assert res_cmp.fanout_policy["budget"]["task_category"] == "complex_comparison"
        assert "fanout_policy" in res_cmp.to_dict()


# ── 4. Interaction: TaskComplexity + per-session caps + reminder substitution ─


class TestPolicyInteractions:
    def test_complexity_threshold_and_k_sampling_compose_with_critical_override(self):
        cfg = ReviewSamplingConfig(
            sample_rate=0.0,
            complexity_threshold=3,  # COMPLEX only
            quick_mode_tiering_enabled=True,
        )
        # Simple task dropped by complexity gate
        d_simple = evaluate_review_sampling_policy(
            {"task_id": "t1"}, {"id": "S0", "action": "fix typo"}, config=cfg
        )
        assert d_simple.should_review is False
        assert d_simple.reason == "complexity_below_threshold"

        # Complex non-critical task passes complexity gate, then sampled out by 0% rate
        d_complex = evaluate_review_sampling_policy(
            {"task_id": "t2"},
            {"id": "S0", "action": "design distributed fault-tolerant microservice architecture"},
            config=cfg,
        )
        assert d_complex.should_review is False
        assert d_complex.reason == "sampled_out"

        # Critical/escalated simple task overrides BOTH gates and gets FULL_ARCHITECT
        d_crit = evaluate_review_sampling_policy(
            {"task_id": "t3", "escalated": True},
            {"id": "S0", "action": "fix typo"},
            config=cfg,
        )
        assert d_crit.should_review is True
        assert d_crit.review_tier is ReviewTier.FULL_ARCHITECT
        assert d_crit.reason == "critical_or_escalated_override"

    def test_per_session_cap_stops_review_and_aggregate_pass(self):
        cfg = ReviewSamplingConfig(sample_rate=1.0, max_session_iterations=2)
        d_cap = evaluate_review_sampling_policy(
            {"task_id": "t-cap"},
            {"id": "S0", "action": "implement feature"},
            config=cfg,
            session_iterations_used=2,
        )
        assert d_cap.should_review is False
        assert d_cap.session_cap_reached is True
        assert d_cap.reason == "session_cap_reached"

        # In ProactiveDelegator, exhausted session cap skips per-subtask and final-aggregate review
        knobs = ReviewPlaneKnobs(review_sample_rate=0.0, reminder_cadence=1)
        prims = _StubPrimitives("specialist out")
        delegator = ProactiveDelegator(
            Mock(roles={}), prims, max_total_iterations=0, review_knobs=knobs
        )
        rev_svc = _FakeReviewWithReminder()
        delegator.review_service = rev_svc

        res = asyncio.run(delegator.delegate(_make_task(actions=["a", "b"])))
        assert res.all_approved is True
        assert rev_svc.calls == []  # cap=0 -> no aggregate review either
        assert all(d["session_cap_reached"] is True for d in res.sampling_decisions)

    def test_reminder_substitution_fires_on_sampled_out_steps(self):
        knobs = ReviewPlaneKnobs(
            review_sample_rate=0.0,  # skip all non-critical per-subtask reviews
            reminder_cadence=1,      # inject reminder at step_index >= 1
        )
        prims = _StubPrimitives("specialist out")
        delegator = ProactiveDelegator(Mock(roles={}), prims, review_knobs=knobs)
        rev_svc = _FakeReviewWithReminder()
        delegator.review_service = rev_svc

        task_ir = _make_task(
            task_id="t-rem",
            session_id="s-rem",
            actions=["step zero", "step one", "step two"],
        )
        res = asyncio.run(delegator.delegate(task_ir))
        assert res.all_approved is True
        # Reminder injected on steps 1 and 2 even though per-subtask reviews were sampled out
        assert rev_svc.reminder_calls == [1, 2]
        assert prims.calls[1]["prompt"].startswith("REMINDER@1")
        assert prims.calls[2]["prompt"].startswith("REMINDER@2")
        assert [d["reminder_substituted"] for d in res.sampling_decisions] == [
            False,
            True,
            True,
        ]
        # Single final-aggregate review still covers the skipped subtasks
        assert len(rev_svc.calls) == 1
        assert rev_svc.calls[0]["subtask"]["id"] == "__final_aggregate__"

    def test_config_manifest_and_defaults_preserve_existing_behavior(self, monkeypatch):
        for var in (
            "ORCHESTRATOR_DELEGATION_REVIEW_SAMPLE_RATE",
            "ORCHESTRATOR_DELEGATION_REVIEW_SAMPLING_SEED",
            "ORCHESTRATOR_DELEGATION_QUICK_MODE_TIERING_ENABLED",
            "ORCHESTRATOR_DELEGATION_QUICK_MODE_MAX_COMPLEXITY",
            "ORCHESTRATOR_DELEGATION_FANOUT_EFFORT_SCALING_ENABLED",
            "ORCHESTRATOR_DELEGATION_FANOUT_MAX_CALLS_CEILING",
        ):
            monkeypatch.delenv(var, raising=False)

        assert ReviewPlaneKnobs.from_config() == ReviewPlaneKnobs()
        dcfg = DelegationConfig()
        assert dcfg.review_sample_rate == 1.0
        assert dcfg.quick_mode_tiering_enabled is False
        assert dcfg.fanout_effort_scaling_enabled is False

        manifest_path = Path(__file__).resolve().parents[2] / "orchestration" / "review_plane_knobs.yaml"
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        names = {k["name"].split(".")[-1] for k in manifest["knobs"]}
        assert {
            "review_sample_rate",
            "review_sampling_seed",
            "quick_mode_tiering_enabled",
            "quick_mode_max_complexity",
            "fanout_effort_scaling_enabled",
            "fanout_max_calls_ceiling",
        } <= names
        # Smoke check wave computation remains intact
        assert len(compute_waves([{"id": "S0", "action": "a"}])) == 1
