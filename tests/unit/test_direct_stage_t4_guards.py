"""T4 deterministic guards: inline-patch verification and strict-budget compaction."""

import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage as ds
from src.api.routes.chat_utils import RoutingResult

PKG = "src.api.routes.chat_pipeline.direct_stage"


def _vr(has_diff=True, verified=True, repaired=False, answer="A", reason="r"):
    return SimpleNamespace(
        has_diff=has_diff,
        verified=verified,
        repaired=repaired,
        normalized_answer=answer,
        reason=reason,
        target_files=(),
    )


def _run(prompt, replies, prims, state, role, extra_patches=()):
    scopes = []
    prims.llm_call.side_effect = list(replies)
    prims.get_last_inference_meta.return_value = {}
    prims.get_request_deadline_s.return_value = None
    routing = RoutingResult(
        task_id="t4",
        task_ir={},
        use_mock=False,
        routing_decision=[role],
        routing_strategy="deterministic",
    )

    def scope(**kw):
        scopes.append(kw)
        return nullcontext()

    patches = [
        patch(f"{PKG}.thinking_controls_scope", side_effect=scope),
        patch(f"{PKG}._should_formalize", return_value=(False, None)),
        patch(f"{PKG}._quality_escalate", side_effect=lambda a, p, pr, r, **kw: (a, r)),
        patch(f"{PKG}.score_completed_task"),
        patch(
            "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
            return_value=False,
        ),
        *extra_patches,
    ]
    from contextlib import ExitStack

    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        resp = ds._execute_direct(
            ChatRequest(prompt=prompt, real_mode=True),
            routing,
            prims,
            state,
            time.perf_counter(),
            role,
        )
    return resp, scopes


def _patch_flags(verify):
    return [
        patch(f"{PKG}._is_inline_patch_prompt", return_value=True),
        patch(f"{PKG}.verify_and_repair_inline_patch", side_effect=verify),
    ]


def test_inline_patch_repaired_without_retry(mock_llm_primitives, mock_app_state):
    resp, scopes = _run(
        "Write a patch for foo.py",
        ["```diff\nbad\n```"],
        mock_llm_primitives,
        mock_app_state,
        "coder_escalation",
        _patch_flags(lambda *a, **k: _vr(repaired=True, answer="FIXED")),
    )
    assert mock_llm_primitives.llm_call.call_count == 1
    assert resp.answer == "FIXED"
    assert scopes[0]["reasoning_effort"] == "low"
    assert scopes[0]["reasoning_budget_tokens"] <= 2048


def test_inline_patch_unverified_retries_once_thinking_off(mock_llm_primitives, mock_app_state):
    results = iter([_vr(has_diff=False, verified=False), _vr(answer="GOOD")])
    resp, scopes = _run(
        "Write a patch for foo.py",
        ["<think>never ends", "```diff\n--- a\n```"],
        mock_llm_primitives,
        mock_app_state,
        "coder_escalation",
        _patch_flags(lambda *a, **k: next(results)),
    )
    assert mock_llm_primitives.llm_call.call_count == 2
    assert scopes[1] == {"enable_thinking": False, "reasoning_budget_tokens": 0}
    assert resp.answer == "GOOD"


def test_inline_patch_retry_never_regresses(mock_llm_primitives, mock_app_state):
    results = iter([_vr(has_diff=True, verified=False), _vr(has_diff=False, verified=False)])
    resp, _ = _run(
        "Write a patch for foo.py",
        ["ORIG", "narration only"],
        mock_llm_primitives,
        mock_app_state,
        "coder_escalation",
        _patch_flags(lambda *a, **k: next(results)),
    )
    assert resp.answer == "ORIG"


SRC = "Summarize in 60 tokens. Keep /srv/data/app.log and exit code 137."


def _compaction_patches():
    return [patch(f"{PKG}._strict_compaction_limit", return_value=(60, "token"))]


def test_compaction_ok_no_retry(mock_llm_primitives, mock_app_state):
    resp, _ = _run(
        SRC,
        ["Crash: /srv/data/app.log exit code 137."],
        mock_llm_primitives,
        mock_app_state,
        "frontdoor",
        _compaction_patches(),
    )
    assert mock_llm_primitives.llm_call.call_count == 1
    assert mock_llm_primitives.llm_call.call_args.kwargs["n_tokens"] >= 512
    assert "137" in resp.answer


def test_compaction_missing_anchor_retries_and_selects_better(mock_llm_primitives, mock_app_state):
    good = "Crash: /srv/data/app.log exit code 137."
    resp, scopes = _run(
        SRC,
        ["Something crashed.", good],
        mock_llm_primitives,
        mock_app_state,
        "frontdoor",
        _compaction_patches(),
    )
    assert mock_llm_primitives.llm_call.call_count == 2
    assert scopes[-1] == {"enable_thinking": False, "reasoning_budget_tokens": 0}
    assert resp.answer == good


def test_compaction_keeps_original_when_retry_fails(mock_llm_primitives, mock_app_state):
    resp, _ = _run(
        SRC,
        ["Something crashed.", "[ERROR: boom]"],
        mock_llm_primitives,
        mock_app_state,
        "frontdoor",
        _compaction_patches(),
    )
    assert mock_llm_primitives.llm_call.call_count == 2
    assert resp.answer == "Something crashed."
