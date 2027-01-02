"""Regression tests: proactive review guard, audit->architect, gate thresholds, :8083 cache-ram."""
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from scripts.server import v14_cutover_flags as v14
from src.api.routes.chat_pipeline import routing_decision as rd
from src.api.routes.chat_pipeline.proactive_stage import (
    _execute_proactive,
    _is_review_or_forensics_prompt,
)
from src.typed_decisions import transition_gates as tg

AUDIT = "Review the impact of the change to this function signature."
DIFF = "Review this:\ndiff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,2 @@\n-a\n+b\n"


def _req(prompt, force_role=None):
    r = MagicMock()
    r.prompt, r.context, r.real_mode = prompt, None, True
    r.task_root = r.context_bundle = r.allow_delegation = None
    r.force_role = force_role
    return r


def _run(req):
    from src.proactive_delegation import TaskComplexity

    with patch("src.api.routes.chat_pipeline.proactive_stage.features") as f, patch(
        "src.proactive_delegation.classify_task_complexity"
    ) as cls:
        f.return_value = MagicMock(parallel_execution=True, dispatch_plan=False,
                                   dispatch_gate_shadow=False, hs19_interface_contract=False)
        cls.return_value = (TaskComplexity.SIMPLE, MagicMock())
        routing = MagicMock()
        routing.routing_decision = ["frontdoor"]
        out = asyncio.run(_execute_proactive(req, routing, MagicMock(), None, 0.0))
        return out, cls


@pytest.mark.parametrize("p", [DIFF, "Do a code review of this PR", "log forensics on this traceback"])
def test_review_prompts_bypass_proactive(p):
    assert _is_review_or_forensics_prompt(p)
    out, cls = _run(_req(p))
    assert out is None
    cls.assert_not_called()


def test_forced_proactive_still_runs():
    _, cls = _run(_req(DIFF, force_role="proactive_delegation"))
    cls.assert_called()


def test_audit_routes_to_architect_then_coder():
    live = {"architect_general", "coder_escalation", "frontdoor"}
    assert rd._promote_frontdoor_specialist_route(AUDIT, "", live)[0] == "architect_general"
    assert rd._promote_frontdoor_specialist_route(AUDIT, "", live - {"architect_general"})[0] == "coder_escalation"
    assert rd._promote_frontdoor_specialist_route(AUDIT, "", live, allow_architect=False)[0] == "coder_escalation"
    assert rd._refine_architect_pre_route(AUDIT, "", {}, live) is None


def test_default_thresholds(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_DM_POST_FRONTDOOR_ARCH_THRESHOLD", raising=False)
    assert tg.post_frontdoor_arch_threshold() == 0.85
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_ARCH_THRESHOLD", "0.9")
    assert tg.post_frontdoor_arch_threshold() == 0.9
    monkeypatch.setenv("ORCHESTRATOR_DM_BACKEND", "mobius_llamacpp")
    monkeypatch.delenv("ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD", raising=False)
    assert tg.fast_worker_gate_threshold() == 0.65
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD", "0.7")
    assert tg.fast_worker_gate_threshold() == 0.7


def _cache_ram(argv):
    return argv[argv.index("--cache-ram") + 1]


def test_cache_ram_8083_zero_others_kept():
    base = ["--cache-ram", "65536"]
    assert _cache_ram(v14.apply_v14(list(base), 8083, enabled=True)) == "0"
    assert _cache_ram(v14.apply_v14(["--cache-ram", "32768"], 8070, enabled=True)) == "32768"
    assert _cache_ram(v14.apply_v14(["--cache-ram", "16384"], 8074, enabled=True)) == "16384"
    reg = yaml.safe_load((Path(__file__).resolve().parents[2] / "orchestration" / "model_registry.yaml").read_text())
    assert reg["server_mode"]["architect_critic"]["cache_ram"] == 0
