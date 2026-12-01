"""EV-21 (EV-12) unit tests — execution-free patch pre-gate wired into coder_escalation dispatch.

Pure offline tests (zero inference, zero server). Proves:
  1. Runtime flag ``patch_pre_gate_dispatch`` (``ORCHESTRATOR_PATCH_PRE_GATE_DISPATCH``)
     defaults OFF in both test and production postures.
  2. Flag OFF (default): 100% legacy passthrough with zero pre-gate calls on both
     ``CoderEscalationNode`` (pydantic_graph) and ``coder_escalation_node`` (LangGraph).
  3. Flag ON + provably-broken patch (syntax error, bad hunk context, malformed diff,
     or fail-closed gate error): logs structured pre-gate skip record
     (``skipped_inference=True``, ``gate_reasons``, ``role="coder_escalation"``) and
     returns structured rejection WITHOUT invoking the ``coder_escalation`` LLM
     backend (``llm_calls == 0``).
  4. Flag ON + clean/valid patch (or inconclusive/non-patch escalation): proceeds
     normally to ``coder_escalation`` inference (``llm_calls == 1``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_graph import End

from src.features import Features, get_features, reset_features, set_features
from src.graph.langgraph.nodes import coder_escalation_node
from src.graph.langgraph.state import task_state_to_lg
from src.graph.nodes import CoderEscalationNode
from src.graph.state import GraphConfig, TaskDeps, TaskState
from src.roles import Role
from src.verification.patch_verifier import CERT_DIFF, CERT_STACK_TRACE, FAIL, PASS

_BASE = {"pkg/mod.py": "def add(a, b):\n    return a + b\n"}

_DIFF_OK = (
    "--- a/pkg/mod.py\n"
    "+++ b/pkg/mod.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def add(a, b):\n"
    "-    return a + b\n"
    "+    return a + b + 0\n"
)

_DIFF_BAD_CONTEXT = (
    "--- a/pkg/mod.py\n"
    "+++ b/pkg/mod.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def subtract(a, b):\n"
    "-    return a - b\n"
    "+    return a - b - 0\n"
)

_DIFF_BREAKS_COMPILE = (
    "--- a/pkg/mod.py\n"
    "+++ b/pkg/mod.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def add(a, b):\n"
    "-    return a + b\n"
    "+    return a + b +\n"
)

_DIFF_NEW_FILE_SYNTAX_ERROR = (
    "--- /dev/null\n"
    "+++ b/pkg/broken_new.py\n"
    "@@ -0,0 +1,2 @@\n"
    "+def broken(:\n"
    "+    pass\n"
)


class _SpyPrimitives:
    """Offline spy LLM backend proving exact llm_call invocation counts."""

    def __init__(self) -> None:
        self.llm_calls = 0

    def llm_call(self, *args, **kwargs):
        self.llm_calls += 1
        return "FINAL('escalated answer')"


def _make_ctx(
    *,
    artifacts: dict | None = None,
    last_output: str = "",
    last_code: str = "",
    task_id: str = "ev21-task-1",
    primitives: _SpyPrimitives | None = None,
    repl: object | None = None,
):
    state = TaskState(
        task_id=task_id,
        prompt="Fix pkg/mod.py",
        current_role=Role.CODER_ESCALATION,
        role_history=[str(Role.FRONTDOOR), str(Role.CODER_ESCALATION)],
        escalation_count=1,
        turns=1,
        max_turns=10,
        last_output=last_output,
        last_code=last_code,
        artifacts=dict(artifacts or {}),
    )
    spy = primitives or _SpyPrimitives()
    deps = TaskDeps(
        primitives=spy,  # type: ignore[arg-type]
        repl=repl,  # type: ignore[arg-type]
        config=GraphConfig(max_retries=2, max_escalations=2, max_turns=10),
    )
    return SimpleNamespace(state=state, deps=deps), spy


def _mock_turn_invoking_llm(spy: _SpyPrimitives, answer: str = "Escalated fix applied"):
    async def _fake_turn(ctx, role):
        spy.llm_call("coder_escalation prompt", role=str(role))
        return (answer, None, True, {"_tool_outputs": []})

    return AsyncMock(side_effect=_fake_turn)


@pytest.fixture(autouse=True)
def _reset_feature_singleton():
    reset_features()
    yield
    reset_features()


# ── 1. Runtime flag posture ────────────────────────────────────────────────


class TestPatchPreGateFlagRegistration:
    def test_flag_defaults_off_in_test_and_prod(self, monkeypatch, tmp_path):
        monkeypatch.setenv(
            "ORCHESTRATOR_RUNTIME_FLAGS_PATH",
            str(tmp_path / "missing-runtime-flags.json"),
        )
        monkeypatch.delenv("ORCHESTRATOR_PATCH_PRE_GATE_DISPATCH", raising=False)
        monkeypatch.delenv("ORCHESTRATOR_FEATURE_PATCH_PRE_GATE_DISPATCH", raising=False)

        assert Features().patch_pre_gate_dispatch is False
        assert get_features(production=False).patch_pre_gate_dispatch is False
        assert get_features(production=True).patch_pre_gate_dispatch is False

    def test_env_var_toggles_flag(self, monkeypatch, tmp_path):
        monkeypatch.setenv(
            "ORCHESTRATOR_RUNTIME_FLAGS_PATH",
            str(tmp_path / "missing-runtime-flags.json"),
        )
        monkeypatch.setenv("ORCHESTRATOR_PATCH_PRE_GATE_DISPATCH", "1")
        assert get_features(production=False).patch_pre_gate_dispatch is True

        monkeypatch.setenv("ORCHESTRATOR_PATCH_PRE_GATE_DISPATCH", "0")
        assert get_features(production=False).patch_pre_gate_dispatch is False


# ── 2. Flag OFF (default): 100% legacy passthrough ────────────────────────


class TestFlagOffLegacyPassthrough:
    def test_pydantic_graph_flag_off_never_calls_pre_gate(self):
        set_features(Features(patch_pre_gate_dispatch=False))
        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_BREAKS_COMPILE,
                "patch_base_tree": _BASE,
            }
        )
        mock_turn = _mock_turn_invoking_llm(spy)
        gate_spy = MagicMock()

        with (
            patch("src.graph.nodes._execute_turn", mock_turn),
            patch("src.verification.patch_pre_gate.evaluate_patch_pre_gate", gate_spy),
        ):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        assert isinstance(result, End)
        assert result.data.success is True
        assert result.data.answer == "Escalated fix applied"
        assert spy.llm_calls == 1
        assert mock_turn.await_count == 1
        assert gate_spy.call_count == 0
        assert "patch_pre_gate" not in ctx.state.artifacts
        assert "patch_pre_gate_skipped" not in ctx.state.artifacts

    def test_langgraph_flag_off_never_calls_pre_gate(self):
        set_features(Features(patch_pre_gate_dispatch=False))
        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_BAD_CONTEXT,
                "patch_base_tree": _BASE,
            }
        )
        state_dict = task_state_to_lg(ctx.state)
        config = {"configurable": {"deps": ctx.deps}}
        mock_turn = _mock_turn_invoking_llm(spy)
        gate_spy = MagicMock()

        with (
            patch("src.graph.langgraph.nodes._execute_turn", mock_turn),
            patch("src.verification.patch_pre_gate.evaluate_patch_pre_gate", gate_spy),
        ):
            out = asyncio.run(coder_escalation_node(state_dict, config))

        assert out["next_node"] == "__end__"
        assert out["_result"]["success"] is True
        assert spy.llm_calls == 1
        assert mock_turn.await_count == 1
        assert gate_spy.call_count == 0


# ── 3. Flag ON: provably-broken patches skip inference with structured log ─


class TestFlagOnSkipsBrokenPatchInference:
    def test_pydantic_graph_syntax_error_skips_inference_and_logs(self, caplog):
        set_features(Features(patch_pre_gate_dispatch=True))
        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_BREAKS_COMPILE,
                "patch_base_tree": _BASE,
            },
            task_id="ev21-syntax-fail",
        )
        mock_turn = _mock_turn_invoking_llm(spy)

        with (
            caplog.at_level(logging.WARNING, logger="src.graph.decision_gates"),
            patch("src.graph.nodes._execute_turn", mock_turn),
        ):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        # Zero LLM calls and zero _execute_turn calls.
        assert spy.llm_calls == 0
        assert mock_turn.await_count == 0

        # Structured rejection returned as End[TaskResult].
        assert isinstance(result, End)
        assert result.data.success is False
        payload = json.loads(result.data.answer)
        assert payload["event"] == "patch_pre_gate_skip"
        assert payload["role"] == "coder_escalation"
        assert payload["task_id"] == "ev21-syntax-fail"
        assert payload["skipped_inference"] is True
        assert payload["verdict"] == FAIL
        assert payload["certificate_type"] == CERT_STACK_TRACE
        assert payload["should_escalate"] is False
        assert payload["gate_reasons"]
        assert any("stack_trace" in r for r in payload["gate_reasons"])

        # State artifacts record the skip.
        assert ctx.state.artifacts["patch_pre_gate_skipped"] is True
        assert ctx.state.artifacts["patch_pre_gate"]["skipped_inference"] is True

        # Structured log capture proves one logged coder_escalation skip.
        skip_logs = [
            rec
            for rec in caplog.records
            if getattr(rec, "skipped_inference", False) is True
            and getattr(rec, "role", None) == "coder_escalation"
        ]
        assert len(skip_logs) == 1
        rec = skip_logs[0]
        assert rec.gate_reasons == payload["gate_reasons"]
        assert rec.patch_pre_gate["skipped_inference"] is True
        assert '"skipped_inference": true' in rec.getMessage()

    def test_langgraph_bad_context_skips_inference_and_logs(self, caplog):
        set_features(Features(patch_pre_gate_dispatch=True))
        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_BAD_CONTEXT,
                "patch_base_tree": _BASE,
            },
            task_id="ev21-lg-bad-context",
        )
        state_dict = task_state_to_lg(ctx.state)
        config = {"configurable": {"deps": ctx.deps}}
        mock_turn = _mock_turn_invoking_llm(spy)

        with (
            caplog.at_level(logging.WARNING, logger="src.graph.decision_gates"),
            patch("src.graph.langgraph.nodes._execute_turn", mock_turn),
        ):
            out = asyncio.run(coder_escalation_node(state_dict, config))

        assert spy.llm_calls == 0
        assert mock_turn.await_count == 0
        assert out["next_node"] == "__end__"
        assert out["_result"]["success"] is False

        payload = json.loads(out["_result"]["answer"])
        assert payload["skipped_inference"] is True
        assert payload["role"] == "coder_escalation"
        assert payload["verdict"] == FAIL
        assert payload["certificate_type"] == CERT_DIFF
        assert payload["gate_reasons"]
        assert out["artifacts"]["patch_pre_gate_skipped"] is True

        skip_logs = [
            rec
            for rec in caplog.records
            if getattr(rec, "skipped_inference", False) is True
            and getattr(rec, "role", None) == "coder_escalation"
        ]
        assert len(skip_logs) == 1

    def test_malformed_diff_from_fenced_last_output_skips_without_base_tree(self, caplog):
        set_features(Features(patch_pre_gate_dispatch=True))
        ctx, spy = _make_ctx(
            last_output="Here is my broken patch:\n```diff\nnot a valid unified diff at all\n```\n",
            task_id="ev21-malformed-fenced",
        )
        mock_turn = _mock_turn_invoking_llm(spy)

        with (
            caplog.at_level(logging.WARNING, logger="src.graph.decision_gates"),
            patch("src.graph.nodes._execute_turn", mock_turn),
        ):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        assert spy.llm_calls == 0
        assert mock_turn.await_count == 0
        assert isinstance(result, End)
        assert result.data.success is False
        payload = json.loads(result.data.answer)
        assert payload["skipped_inference"] is True
        assert payload["certificate_type"] == CERT_DIFF
        assert payload["role"] == "coder_escalation"

    def test_new_file_syntax_error_skips_without_base_tree(self):
        set_features(Features(patch_pre_gate_dispatch=True))
        ctx, spy = _make_ctx(
            last_output=_DIFF_NEW_FILE_SYNTAX_ERROR,
            task_id="ev21-new-file-syntax",
        )
        mock_turn = _mock_turn_invoking_llm(spy)

        with patch("src.graph.nodes._execute_turn", mock_turn):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        assert spy.llm_calls == 0
        assert mock_turn.await_count == 0
        payload = json.loads(result.data.answer)
        assert payload["skipped_inference"] is True
        assert payload["certificate_type"] == CERT_STACK_TRACE

    def test_fail_closed_gate_exception_skips_inference(self, caplog):
        set_features(Features(patch_pre_gate_dispatch=True))
        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_OK,
                "patch_base_tree": _BASE,
            },
            task_id="ev21-gate-error",
        )
        mock_turn = _mock_turn_invoking_llm(spy)

        with (
            caplog.at_level(logging.WARNING, logger="src.graph.decision_gates"),
            patch("src.graph.nodes._execute_turn", mock_turn),
            patch(
                "src.verification.patch_pre_gate.evaluate_patch_pre_gate",
                side_effect=RuntimeError("synthetic verifier fault"),
            ),
        ):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        assert spy.llm_calls == 0
        assert mock_turn.await_count == 0
        assert isinstance(result, End)
        assert result.data.success is False
        payload = json.loads(result.data.answer)
        assert payload["skipped_inference"] is True
        assert payload["certificate_type"] == "gate_error"
        assert any("fail-closed" in r for r in payload["gate_reasons"])
        assert any(getattr(rec, "skipped_inference", False) for rec in caplog.records)

    @pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
    def test_real_git_worktree_bad_patch_skips_inference(self, tmp_path):
        set_features(Features(patch_pre_gate_dispatch=True))
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "mod.py").write_text(_BASE["pkg/mod.py"], encoding="utf-8")

        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_BAD_CONTEXT,
                "repo_root": str(tmp_path),
            },
            task_id="ev21-real-git-worktree",
        )
        mock_turn = _mock_turn_invoking_llm(spy)

        with patch("src.graph.nodes._execute_turn", mock_turn):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        assert spy.llm_calls == 0
        assert mock_turn.await_count == 0
        payload = json.loads(result.data.answer)
        assert payload["skipped_inference"] is True
        assert payload["verdict"] == FAIL
        assert payload["certificate_type"] == CERT_DIFF


# ── 4. Flag ON: clean / inconclusive / non-patch proceed normally ──────────


class TestFlagOnValidPatchProceeds:
    def test_pydantic_graph_valid_patch_proceeds_to_coder_escalation(self):
        set_features(Features(patch_pre_gate_dispatch=True))
        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_OK,
                "patch_base_tree": _BASE,
            },
            task_id="ev21-valid-pg",
        )
        mock_turn = _mock_turn_invoking_llm(spy, answer="Clean patch accepted")

        with patch("src.graph.nodes._execute_turn", mock_turn):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        assert isinstance(result, End)
        assert result.data.success is True
        assert result.data.answer == "Clean patch accepted"
        assert spy.llm_calls == 1
        assert mock_turn.await_count == 1
        assert ctx.state.artifacts["patch_pre_gate"]["verdict"] == PASS
        assert ctx.state.artifacts["patch_pre_gate"]["skipped_inference"] is False
        assert "patch_pre_gate_skipped" not in ctx.state.artifacts

    def test_langgraph_valid_patch_proceeds_to_coder_escalation(self):
        set_features(Features(patch_pre_gate_dispatch=True))
        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_OK,
                "patch_base_tree": _BASE,
            },
            task_id="ev21-valid-lg",
        )
        state_dict = task_state_to_lg(ctx.state)
        config = {"configurable": {"deps": ctx.deps}}
        mock_turn = _mock_turn_invoking_llm(spy, answer="Clean LG patch accepted")

        with patch("src.graph.langgraph.nodes._execute_turn", mock_turn):
            out = asyncio.run(coder_escalation_node(state_dict, config))

        assert out["next_node"] == "__end__"
        assert out["_result"]["success"] is True
        assert out["_result"]["answer"] == "Clean LG patch accepted"
        assert spy.llm_calls == 1
        assert mock_turn.await_count == 1
        assert out["artifacts"]["patch_pre_gate"]["verdict"] == PASS
        assert out["artifacts"]["patch_pre_gate"]["skipped_inference"] is False

    def test_inconclusive_missing_base_tree_proceeds(self, tmp_path):
        set_features(Features(patch_pre_gate_dispatch=True))
        missing_dir = tmp_path / "nonexistent_base_dir"
        ctx, spy = _make_ctx(
            artifacts={
                "candidate_patch": _DIFF_OK,
                "patch_base_tree": str(missing_dir),
            },
            task_id="ev21-inconclusive",
        )
        mock_turn = _mock_turn_invoking_llm(spy)

        with patch("src.graph.nodes._execute_turn", mock_turn):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        assert isinstance(result, End)
        assert result.data.success is True
        assert spy.llm_calls == 1
        assert mock_turn.await_count == 1
        assert ctx.state.artifacts["patch_pre_gate"]["verdict"] == "inconclusive"
        assert ctx.state.artifacts["patch_pre_gate"]["skipped_inference"] is False

    def test_non_patch_escalation_proceeds_untouched(self):
        set_features(Features(patch_pre_gate_dispatch=True))
        ctx, spy = _make_ctx(
            last_output="Unable to derive closed-form formula in frontdoor.",
            task_id="ev21-non-patch",
        )
        mock_turn = _mock_turn_invoking_llm(spy)
        gate_spy = MagicMock()

        with (
            patch("src.graph.nodes._execute_turn", mock_turn),
            patch("src.verification.patch_pre_gate.evaluate_patch_pre_gate", gate_spy),
        ):
            result = asyncio.run(CoderEscalationNode().run(ctx))

        assert isinstance(result, End)
        assert result.data.success is True
        assert spy.llm_calls == 1
        assert mock_turn.await_count == 1
        assert gate_spy.call_count == 0
