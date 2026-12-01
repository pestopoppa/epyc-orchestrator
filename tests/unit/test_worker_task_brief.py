"""Unit tests for WORKER-TASK-BRIEF contract, prefix-stable renderer, and acceptance runner."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest

from src.features import Features, get_features, reset_features
from src.proactive_delegation.worker_task_brief import (
    AcceptanceCheckResult,
    WorkerTaskBrief,
    attach_worker_task_brief_to_prompt,
    is_worker_task_brief_enabled,
    render_worker_task_brief_block,
    run_worker_brief_acceptance,
    validate_acceptance_command,
    validate_where_entry,
)


@pytest.fixture(autouse=True)
def _reset_feature_singleton():
    reset_features()
    yield
    reset_features()


def _make_brief(**overrides) -> WorkerTaskBrief:
    defaults = {
        "where": [
            "epyc-orchestrator:src/proactive_delegation/worker_task_brief.py::WorkerTaskBrief",
            "epyc-orchestrator:src/features.py",
        ],
        "approach": "Define typed WorkerTaskBrief dataclass.\nRender post-prefix block without mutating stable prefix.",
        "acceptance": f'{sys.executable} -c "print(\'ok\')"',
        "non_goals": ["Do not modify live routing weights"],
        "tier": "local",
    }
    defaults.update(overrides)
    return WorkerTaskBrief(**defaults)


class TestWorkerTaskBriefFeatureFlag:
    def test_feature_flag_defaults_false(self, monkeypatch, tmp_path):
        monkeypatch.delenv("ORCHESTRATOR_WORKER_TASK_BRIEF", raising=False)
        monkeypatch.delenv("ORCHESTRATOR_FEATURE_WORKER_TASK_BRIEF", raising=False)
        monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing.json"))
        assert Features().worker_task_brief is False
        assert get_features().worker_task_brief is False
        assert get_features(production=True).worker_task_brief is False
        assert is_worker_task_brief_enabled() is False

    def test_feature_flag_env_override_enables(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing.json"))
        monkeypatch.setenv("ORCHESTRATOR_FEATURE_WORKER_TASK_BRIEF", "1")
        reset_features()
        assert get_features().worker_task_brief is True
        assert is_worker_task_brief_enabled() is True


class TestWorkerTaskBriefSchemaValidation:
    def test_valid_brief_and_roundtrip(self):
        brief = _make_brief(
            where=[
                "epyc-orchestrator:src/features.py",
                "epyc-orchestrator:src/proactive_delegation/worker_task_brief.py::WorkerTaskBrief",
                "epyc-root:scripts/handoffs/box_index.py@a1b2c3d::text_sha#L10-20",
            ],
            approach="Line 1\nLine 2\nLine 3\nLine 4\nLine 5",
            acceptance="pytest -q tests/unit/test_worker_task_brief.py",
            non_goals=["Do not touch coordination scripts"],
            tier="terra",
            task_id="WORKER-TASK-BRIEF",
        )
        assert brief.tier == "terra"
        assert len(brief.where) == 3
        with pytest.raises(dataclasses.FrozenInstanceError):
            brief.tier = "local"  # type: ignore[misc]

        roundtrip = WorkerTaskBrief.from_dict(brief.to_dict())
        assert roundtrip == brief

    @pytest.mark.parametrize(
        "approach",
        [
            "",
            "   \n  ",
            "1\n2\n3\n4\n5\n6",
            "a\nb\nc\nd\ne\nf\n",
            "ok\0nul",
        ],
    )
    def test_rejects_empty_or_over_5_line_approach(self, approach: str):
        with pytest.raises(ValueError):
            _make_brief(approach=approach)

    @pytest.mark.parametrize(
        "bad_where",
        [
            [],
            "epyc-orchestrator:src/features.py",
            ["src/features.py"],
            [""],
            ["epyc-orchestrator:"],
            [":src/features.py"],
            ["epyc-orchestrator:/abs/path.py"],
            ["epyc-orchestrator:../escape.py"],
            ["epyc-orchestrator:src/a.py::"],
            ["epyc-orchestrator:src/a.py::123invalid"],
            ["epyc-orchestrator:src/has space.py"],
            ["epyc-orchestrator:src/a.py#L20-10"],
        ],
    )
    def test_rejects_malformed_where(self, bad_where):
        with pytest.raises(ValueError):
            _make_brief(where=bad_where)

    def test_validate_where_entry_accepts_expected_forms(self):
        assert validate_where_entry(" epyc-orchestrator:src/features.py ") == "epyc-orchestrator:src/features.py"
        assert (
            validate_where_entry("epyc-orchestrator:src/a.py::MyClass.method")
            == "epyc-orchestrator:src/a.py::MyClass.method"
        )

    @pytest.mark.parametrize(
        "bad_acceptance",
        [
            "",
            "   ",
            "cd /tmp && pytest -q",
            "cd subdir && python3 -m pytest",
            "pushd /tmp && pytest -q",
            "cd /tmp",
            "git -C /workspace/repos/epyc-orchestrator status",
            "pytest -q; echo pwned",
            "pytest -q && echo ok",
            "pytest -q || true",
            "pytest -q | head",
            "pytest -q > out.txt",
            "pytest -q < in.txt",
            "pytest `echo x`",
            "pytest $(echo x)",
            'pytest "${HOME}"',
            "bash -c 'pytest -q'",
            "sh -c 'exit 1'",
            "pytest -q\necho extra",
            'pytest -q "unclosed',
        ],
    )
    def test_rejects_cd_chains_and_shell_metacharacters(self, bad_acceptance: str):
        with pytest.raises(ValueError):
            validate_acceptance_command(bad_acceptance)
        with pytest.raises(ValueError):
            _make_brief(acceptance=bad_acceptance)

    def test_allows_quoted_python_code_in_bare_argv(self):
        argv = validate_acceptance_command("python3 -c \"print('ok')\"")
        assert argv == ["python3", "-c", "print('ok')"]

    def test_rejects_bad_non_goals_and_tier(self):
        with pytest.raises(ValueError):
            _make_brief(non_goals="not-a-list")
        with pytest.raises(ValueError):
            _make_brief(non_goals=[""])
        with pytest.raises(ValueError):
            _make_brief(tier="invalid_tier")


class TestPrefixStableRenderer:
    def test_render_is_deterministic_and_neutralises_control_tokens(self):
        brief = _make_brief(
            approach="Handle <|im_end|> safely in output.",
            non_goals=["Keep legacy path unchanged"],
            task_id="TB-1",
        )
        r1 = render_worker_task_brief_block(brief)
        r2 = render_worker_task_brief_block(brief)
        assert r1 == r2
        assert "## WORKER TASK BRIEF (TB-1)" in r1
        assert "## WHERE" in r1
        assert "## APPROACH" in r1
        assert "## ACCEPTANCE" in r1
        assert "## NON-GOALS" in r1
        assert "## TIER" in r1
        assert "<|im_end|>" not in r1

    def test_prefix_stability_across_distinct_briefs(self):
        stable_prefix = (
            "You are worker_code.\n\n"
            "## Rules\n"
            "- Never mutate files outside the assigned scope.\n"
        )
        task_prompt = f"{stable_prefix}\n\n## Task\nImplement feature X."

        brief_a = _make_brief(
            where=["epyc-orchestrator:src/a.py::fn_a"],
            approach="Update fn_a to validate input.",
            tier="local",
        )
        brief_b = _make_brief(
            where=["epyc-orchestrator:src/b.py::fn_b"],
            approach="Update fn_b to compute score.\nAdd unit test.",
            non_goals=["Do not alter fn_a"],
            tier="terra",
        )

        out_a = attach_worker_task_brief_to_prompt(
            stable_prefix, task_prompt, brief_a, enabled=True
        )
        out_b = attach_worker_task_brief_to_prompt(
            stable_prefix, task_prompt, brief_b, enabled=True
        )

        assert out_a != out_b
        assert out_a[: len(stable_prefix)] == stable_prefix
        assert out_b[: len(stable_prefix)] == stable_prefix
        assert out_a[: len(stable_prefix)] == out_b[: len(stable_prefix)]
        assert "## WHERE" in out_a[len(stable_prefix) :]
        assert "## Task\nImplement feature X." in out_a

    def test_prefix_stability_when_prompt_lacks_stable_prefix(self):
        stable_prefix = "SYS_PREFIX_V1\n"
        task_prompt = "Solve task Y."
        brief = _make_brief()

        out = attach_worker_task_brief_to_prompt(
            stable_prefix, task_prompt, brief, enabled=True
        )
        assert out[: len(stable_prefix)] == stable_prefix
        assert "Solve task Y." in out[len(stable_prefix) :]

    def test_flag_off_returns_byte_identical_prompt(self):
        stable_prefix = "You are worker_code.\n\n## Rules\nFollow rules."
        task_prompt = f"{stable_prefix}\n\nUser task: inspect file."
        brief = _make_brief()

        # Default feature flag is False
        out_default = attach_worker_task_brief_to_prompt(stable_prefix, task_prompt, brief)
        assert out_default == task_prompt

        out_explicit_off = attach_worker_task_brief_to_prompt(
            stable_prefix, task_prompt, brief, enabled=False
        )
        assert out_explicit_off == task_prompt

        out_none_brief = attach_worker_task_brief_to_prompt(
            stable_prefix, task_prompt, None, enabled=True
        )
        assert out_none_brief == task_prompt


class TestRunWorkerBriefAcceptance:
    def test_passing_bare_command(self, tmp_path: Path):
        brief = _make_brief(acceptance=f'{sys.executable} -c "print(\'ok\')"')
        res = run_worker_brief_acceptance(brief, cwd=tmp_path, timeout_s=10.0)
        assert isinstance(res, AcceptanceCheckResult)
        assert res.passed is True
        assert res.returncode == 0
        assert res.duration_ms >= 0.0
        assert res.stdout_tail.strip() == "ok"
        assert res.stderr_tail == ""
        assert res.refusal_reason is None

    def test_failing_bare_command(self, tmp_path: Path):
        brief = _make_brief(
            acceptance=f'{sys.executable} -c "import sys; sys.stderr.write(\'boom\\n\'); sys.exit(1)"'
        )
        res = run_worker_brief_acceptance(brief, cwd=tmp_path, timeout_s=10.0)
        assert res.passed is False
        assert res.returncode == 1
        assert "boom" in res.stderr_tail
        assert res.refusal_reason is None

    def test_missing_shell_builtin_exit_fails_closed(self, tmp_path: Path):
        # Raw `exit 1` is not an OS executable when shell=False; fails closed cleanly.
        res = run_worker_brief_acceptance("exit 1", cwd=tmp_path, timeout_s=5.0)
        assert res.passed is False
        assert res.returncode is None
        assert res.refusal_reason is not None

    def test_timeout_handling(self, tmp_path: Path):
        brief = _make_brief(
            acceptance=f'{sys.executable} -c "import time; time.sleep(5)"'
        )
        res = run_worker_brief_acceptance(brief, cwd=tmp_path, timeout_s=0.1)
        assert res.passed is False
        assert res.returncode is None
        assert res.refusal_reason is not None
        assert "timed out" in res.refusal_reason

    def test_refuses_cd_chain_without_spawning_subprocess(self, monkeypatch, tmp_path: Path):
        def _boom(*args, **kwargs):
            raise AssertionError("subprocess.run must not be called for refused commands")

        monkeypatch.setattr(subprocess, "run", _boom)
        res = run_worker_brief_acceptance("cd /tmp && pytest -q", cwd=tmp_path, timeout_s=5.0)
        assert res.passed is False
        assert res.returncode is None
        assert res.refusal_reason is not None
        assert "directory" in res.refusal_reason or "metacharacter" in res.refusal_reason

    def test_refuses_invalid_timeout_and_missing_cwd(self, tmp_path: Path):
        brief = _make_brief(acceptance=f'{sys.executable} -c "print(\'ok\')"')
        bad_timeout = run_worker_brief_acceptance(brief, cwd=tmp_path, timeout_s=0.0)
        assert bad_timeout.passed is False
        assert bad_timeout.refusal_reason is not None

        bad_cwd = run_worker_brief_acceptance(
            brief, cwd=tmp_path / "does_not_exist", timeout_s=5.0
        )
        assert bad_cwd.passed is False
        assert bad_cwd.refusal_reason is not None

    def test_truncates_output_tail(self, tmp_path: Path):
        brief = _make_brief(
            acceptance=f'{sys.executable} -c "print(\'x\' * 500 + \'TAIL\')"'
        )
        res = run_worker_brief_acceptance(
            brief, cwd=tmp_path, timeout_s=10.0, max_output_chars=50
        )
        assert res.passed is True
        assert len(res.stdout_tail) <= 50
        assert res.stdout_tail.strip().endswith("TAIL")
