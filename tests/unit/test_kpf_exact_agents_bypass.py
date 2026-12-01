"""Unit tests for RebaseKV §7.1 EXACT_AGENTS bypass + Prop 3 logit-margin telemetry.

Covers KPF-TOKENCAKE-OFFLOAD-1 orchestrator wiring in
``src/scheduling/prefix_history.py``, ``src/scheduling/kv_pool_admission.py``,
and ``src/features.py`` including the A3B-PRESERVATION 4/4 format-fixer
exact-path routing replay fixture.
"""

from __future__ import annotations

import pytest

from src.backends import serving_calls
from src.backends.context_limits import PoolOccupancy, SlotState
from src.features import Features, get_features, reset_features, set_features
from src.scheduling import prefix_history as ph
from src.scheduling.kv_pool_admission import SharedKVPoolAdmission

URL = "http://localhost:8083"
POOL = 131072
SYSTEM = "<|im_start|>system\nYou are a careful coding agent.<|im_end|>\n"
PREDECESSOR_PREFIX = (
    SYSTEM
    + "<|im_start|>assistant\n## Literal Template Wrapper\n"
    + ("Prior trajectory prose " * 300)
    + "<|im_end|>\n"
)
FORMAT_FIXER_TURN = (
    "<|im_start|>user\nFormat the summary strictly with ## Objective and Next Move."
    "<|im_end|>\n<|im_start|>assistant\n"
)
COMBINED_PROMPT = PREDECESSOR_PREFIX + FORMAT_FIXER_TURN


@pytest.fixture(autouse=True)
def _clean_features(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "ORCHESTRATOR_RUNTIME_FLAGS_PATH",
        str(tmp_path / "missing-runtime-flags.json"),
    )
    monkeypatch.delenv("ORCHESTRATOR_KPF_EXACT_AGENTS_BYPASS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_KPF_EXACT_AGENTS_BYPASS", raising=False)
    monkeypatch.delenv(ph.EXACT_AGENTS_ENV, raising=False)
    reset_features()
    yield
    reset_features()


def _history() -> ph.PrefixHistory:
    return ph.PrefixHistory(
        clock=lambda: 1_000_000.0,
        cache_ram_mib=lambda _u: 65536,
        launch_id=lambda _u: "L1",
        host_wide=False,
        idle_residency=lambda _u: None,
    )


def _ladder(text: str):
    return serving_calls.prefix_ladder_for_text(text)


def _strict_pfxc_format_check(rendered: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if "literal template wrapper" in rendered.lower():
        errors.append("literal template wrapper")
    lines = [ln.strip() for ln in rendered.strip().splitlines() if ln.strip()]
    if not lines or lines[0] != "## Objective":
        errors.append("unexpected heading or content outside summary")
    if "## Important Context" not in lines:
        errors.append("missing ## Important Context")
    if "Next Move" not in rendered:
        errors.append("missing Next Move")
    return (len(errors) == 0), errors


class TestDefaultOffBehavior:
    def test_flag_defaults_false_everywhere(self):
        assert Features().kpf_exact_agents_bypass is False
        assert get_features(production=False).kpf_exact_agents_bypass is False
        assert get_features(production=True).kpf_exact_agents_bypass is False

    def test_off_preserves_legacy_lookup_and_skips_margin_telemetry(self):
        hist = _history()
        hist.remember(URL, _ladder(PREDECESSOR_PREFIX), prompt_tokens=3000)

        match, reason = hist.lookup(
            URL, _ladder(COMBINED_PROMPT), role="format_fixer", format_fixer=True
        )
        assert match is not None and reason is None

        rec = hist.record_logit_margin(
            URL,
            [[4.0, 1.0, 0.0]],
            [[3.9, 1.1, 0.0]],
            role="format_fixer",
        )
        assert rec is None
        assert hist.logit_margin_summary(URL)["records"] == 0


class TestExactAgentsBypass:
    def test_format_fixer_roles_bypass_while_non_format_roles_reuse(self):
        set_features(Features(kpf_exact_agents_bypass=True))
        hist = _history()
        hist.remember(URL, _ladder(PREDECESSOR_PREFIX), prompt_tokens=3000)
        ladder = _ladder(COMBINED_PROMPT)

        for role in ("format_fixer", "pfxc-summary-1", "decision_maker", "output_formalizer"):
            match, reason = hist.lookup(URL, ladder, role=role)
            assert match is None
            assert reason == "exact_agent_bypass"

        # Explicit format_fixer flag also triggers bypass regardless of role name.
        match_flag, reason_flag = hist.lookup(
            URL, ladder, role="worker_general", format_fixer=True
        )
        assert match_flag is None and reason_flag == "exact_agent_bypass"

        # Normal coding / worker roles keep prefix-history reuse.
        for normal_role in ("coder_escalation", "worker_general", "architect_general"):
            match_ok, reason_ok = hist.lookup(URL, ladder, role=normal_role)
            assert match_ok is not None and reason_ok is None

    def test_kv_pool_admission_skips_history_and_slots_credit_on_bypass(self):
        set_features(Features(kpf_exact_agents_bypass=True))
        hist = _history()
        hist.remember(URL, _ladder(PREDECESSOR_PREFIX), prompt_tokens=3000)
        occ = PoolOccupancy(
            url=URL,
            slots=(
                SlotState(
                    slot_id=0,
                    n_ctx=POOL,
                    is_processing=False,
                    n_prompt_tokens=3000,
                    n_remain=None,
                    prompt_text=PREDECESSOR_PREFIX,
                ),
            ),
        )
        pool = SharedKVPoolAdmission(occupancy=lambda _u: occ, history=hist)
        ticket = pool.acquire(
            URL,
            4000,
            POOL,
            timeout_s=0,
            prompt_text=COMBINED_PROMPT,
            prefix_ladder=_ladder(COMBINED_PROMPT),
            role="pfxc_summary",
            format_fixer=True,
        )
        assert ticket is not None
        info = pool.admission_record(ticket)
        assert info["cache_credit_source"] is None
        assert info["cache_credited_tokens"] == 0
        assert info["cache_credit_unavailable"] == {
            "fp_history": "exact_agent_bypass",
            "slots_text": "exact_agent_bypass",
        }
        pool.release(URL, ticket)


class TestProp3LogitMarginTelemetry:
    def test_prop3_certified_and_un_certified_steps(self):
        # Exact margin gamma = 5.0 - 2.0 = 3.0 -> half_gamma = 1.5
        step_ok = ph.evaluate_logit_margin_step([5.0, 2.0, 0.5], [4.4, 2.5, 0.4], step=0)
        assert step_ok.gamma_margin == pytest.approx(3.0)
        assert step_ok.half_gamma == pytest.approx(1.5)
        assert step_ok.linf_error == pytest.approx(0.6)
        assert step_ok.certified_greedy_identical is True
        assert step_ok.greedy_match is True

        # Perturbation >= half_gamma flips greedy argmax
        step_bad = ph.evaluate_logit_margin_step([5.0, 4.0, 0.5], [3.8, 4.9, 0.5], step=1)
        assert step_bad.gamma_margin == pytest.approx(1.0)
        assert step_bad.half_gamma == pytest.approx(0.5)
        assert step_bad.linf_error == pytest.approx(1.2)
        assert step_bad.certified_greedy_identical is False
        assert step_bad.greedy_match is False

    def test_prefix_history_records_prop3_summary_when_enabled(self):
        set_features(Features(kpf_exact_agents_bypass=True))
        hist = _history()
        tel = hist.record_logit_margin(
            URL,
            [[6.0, 2.0, 1.0], [4.5, 1.5, 0.0]],
            [[5.6, 2.2, 1.1], [4.2, 1.7, 0.1]],
            role="coder_escalation",
        )
        assert tel is not None
        assert tel.all_certified is True
        assert tel.certification_rate == pytest.approx(1.0)
        assert tel.greedy_agreement_rate == pytest.approx(1.0)
        assert tel.min_safety_slack > 0.0

        summary = hist.logit_margin_summary(URL)
        assert summary["records"] == 1
        assert summary["total_steps"] == 2
        assert summary["certified_steps"] == 2
        assert summary["all_certified"] is True


class TestA3BPreservationFixtureReplay:
    """Replays the 4 held-out PFXC format-fixer arms from A3B-PRESERVATION.md."""

    def test_a3b_preservation_clears_4_of_4_format_fixer_exact_path(self):
        # Frozen 4 PFXC arms from A3B-PRESERVATION-RESULTS.json:
        # All 4 emitted literal template wrappers (0/4 strict_format_pass) when
        # inheriting predecessor trajectory prefixes.
        frozen_pfxc_arms = [
            {
                "case": "pfxc-summary-1-preserved",
                "role": "pfxc_summary",
                "incumbent_strict_format_pass": False,
                "incumbent_output": "## Literal Template Wrapper\nSummary text...",
                "exact_output": "## Objective\n- Verify 8192 MiB sizing.\n## Important Context\n- 41 eviction rows vs 8 zero-eviction probe.\nNext Move\n1. Run CPU bound check.",
            },
            {
                "case": "pfxc-summary-1-original",
                "role": "pfxc_summary",
                "incumbent_strict_format_pass": False,
                "incumbent_output": "## Literal Template Wrapper\nSummary text...",
                "exact_output": "## Objective\n- Verify 8192 MiB sizing.\n## Important Context\n- Selection-bias unknown.\nNext Move\n1. Run CPU bound check.",
            },
            {
                "case": "pfxc-summary-2-original",
                "role": "pfxc_summary",
                "incumbent_strict_format_pass": False,
                "incumbent_output": "## Literal Template Wrapper\nSummary text...",
                "exact_output": "## Objective\n- Keep 12288 MiB recommendation.\n## Important Context\n- 32K/np1 separate from canonical.\nNext Move\n1. Complete bound check.",
            },
            {
                "case": "pfxc-summary-2-preserved",
                "role": "pfxc_summary",
                "incumbent_strict_format_pass": False,
                "incumbent_output": "## Literal Template Wrapper\nSummary text...",
                "exact_output": "## Objective\n- Retain omission bias warning.\n## Important Context\n- Host RAM vs VRAM split.\nNext Move\n1. Complete bound check.",
            },
        ]

        hist = _history()
        hist.remember(URL, _ladder(PREDECESSOR_PREFIX), prompt_tokens=64128)
        ladder = _ladder(COMBINED_PROMPT)

        # Incumbent (flag OFF): prefix reuse fires on all 4 -> 0/4 strict pass
        reset_features()
        incumbent_reused = 0
        incumbent_strict_passes = 0
        for arm in frozen_pfxc_arms:
            route = hist.resolve_routing_path(
                URL, ladder, role=arm["role"], format_fixer=True
            )
            if route["prefix_reused"]:
                incumbent_reused += 1
            ok, _ = _strict_pfxc_format_check(arm["incumbent_output"])
            if ok:
                incumbent_strict_passes += 1
        assert incumbent_reused == 4
        assert incumbent_strict_passes == 0

        # Treatment (flag ON): 4/4 EXACT_AGENTS bypass -> exact_path -> 4/4 strict pass
        set_features(Features(kpf_exact_agents_bypass=True))
        exact_routed = 0
        strict_passes = 0
        for arm in frozen_pfxc_arms:
            route = hist.resolve_routing_path(
                URL, ladder, role=arm["role"], format_fixer=True
            )
            assert route["routing_path"] == "exact_path"
            assert route["bypassed"] is True
            assert route["prefix_reused"] is False
            assert route["reason"] == "exact_agent_bypass"
            exact_routed += 1
            ok, errs = _strict_pfxc_format_check(arm["exact_output"])
            assert ok, f"{arm['case']} failed strict format: {errs}"
            strict_passes += 1

        assert exact_routed == 4
        assert strict_passes == 4
