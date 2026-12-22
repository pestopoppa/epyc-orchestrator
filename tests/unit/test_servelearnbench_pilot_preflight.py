"""Offline tests for the pinned ServeLearnBench Banking L1 pilot."""

import json
import socket
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.benchmark import servelearnbench_pilot as pilot


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Pilot preflight attempted network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)


@pytest.fixture
def stub_repo(tmp_path, monkeypatch):
    package = tmp_path / "servelearnbench"
    package.mkdir()
    (package / "fingerprint.py").touch()
    for name in tuple(sys.modules):
        if name == "servelearnbench" or name.startswith("servelearnbench."):
            monkeypatch.delitem(sys.modules, name)

    def stub_module(name, **members):
        module = ModuleType(name)
        module.__file__ = str(package / f"{name.rsplit('.', 1)[-1]}.py")
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)

    batches = [
        [
            SimpleNamespace(task_id=f"w{window}-{index}", z={"slice": slice_id})
            for index, slice_id in enumerate(["adapt"] * 21 + ["general"] * general)
        ]
        for window, general in enumerate((20, 26, 21, 27))
    ]
    bundle = {
        "meta": {"domain": "banking"},
        "serving": [None] * 336,
        "test_set": lambda window: batches[window],
    }
    fingerprint = Mock(return_value=dict(pilot.PINNED_FINGERPRINT))
    stub_module("servelearnbench.fingerprint", fingerprint=fingerprint)
    stub_module(
        "servelearnbench.scenarios",
        get_bundle=lambda name, fresh: bundle,
        n_windows=lambda bundle: len(batches),
    )

    class Method:
        def row_extra(self, *args):
            return {}

    class Blind(Method):
        name = "blind"

    class Oracle(Method):
        name = "oracle"

    class RAG(Method):
        name = "rag"

    stub_module("servelearnbench.llm", ModelConfig=SimpleNamespace)
    stub_module("servelearnbench.methods", Blind=Blind, Method=Method, Oracle=Oracle, RAG=RAG)
    revision = Mock(return_value=SimpleNamespace(stdout=pilot.REVISION + "\n"))
    monkeypatch.setattr(pilot.subprocess, "run", revision)
    return SimpleNamespace(
        path=tmp_path,
        bundle=bundle,
        batches=batches,
        fingerprint=fingerprint,
        revision=revision,
    )


def test_hermetic_preflight_and_repo_selection(stub_repo, monkeypatch):
    monkeypatch.setenv("SERVELEARNBENCH_REPO", str(stub_repo.path))
    original_path = list(sys.path)
    original_bytecode = sys.dont_write_bytecode
    result = pilot.preflight_banking_l1()
    assert result.repo_path == stub_repo.path
    assert len(result.test_slices) == 178
    assert set(window for window, _ in result.test_slices) == {0, 1, 2, 3}
    stub_repo.fingerprint.assert_called_once_with("banking_l1")
    assert sys.path == original_path
    assert sys.dont_write_bytecode == original_bytecode
    with pytest.raises(pilot.PreflightError, match="checkout missing"):
        pilot.preflight_banking_l1(stub_repo.path / "missing")


def test_fingerprint_mismatch_blocks_builder(stub_repo):
    stub_repo.fingerprint.return_value["test"] = "changed"
    with pytest.raises(pilot.PreflightError, match="fingerprint mismatch: test"):
        pilot.build_pilot(stub_repo.path)


def test_wrong_revision_rejected_before_fingerprint(stub_repo):
    stub_repo.revision.return_value.stdout = "wrong\n"
    with pytest.raises(pilot.PreflightError, match="revision mismatch"):
        pilot.build_pilot(stub_repo.path)
    stub_repo.fingerprint.assert_not_called()


def test_refuse_already_loaded_package_from_another_checkout(stub_repo, monkeypatch):
    monkeypatch.setattr(sys.modules["servelearnbench.fingerprint"], "__file__", __file__)
    with pytest.raises(pilot.PreflightError, match="already loaded from outside"):
        pilot.preflight_banking_l1(stub_repo.path)


@pytest.mark.parametrize("change", ["test_slice", "serving", "windows", "verifier", "domain"])
def test_invalid_bundle_rejected_even_with_matching_fingerprint(stub_repo, change):
    if change == "test_slice":
        stub_repo.batches[0][0].z["slice"] = "general"
    elif change == "serving":
        stub_repo.bundle["serving"].pop()
    elif change == "windows":
        stub_repo.batches.pop()
    elif change == "verifier":
        stub_repo.bundle["verifier"] = object()
    else:
        stub_repo.bundle["meta"]["domain"] = "pitch"
    with pytest.raises(pilot.PreflightError, match="slice mismatch|4 windows|zero LLM judge"):
        pilot.preflight_banking_l1(stub_repo.path)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_tokens": 8193}, "max_tokens"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": None}, "max_tokens"),
        ({"workers": 3}, "workers"),
        ({"workers": 0}, "workers"),
        ({"workers": True}, "workers"),
        ({"llm_judge": True}, "LLM judges"),
        ({"training": True}, "training-based"),
    ],
)
def test_guardrails_reject_before_loading_checkout(kwargs, message):
    with pytest.raises(ValueError, match=message):
        pilot.build_pilot(**kwargs)


def test_model_config_and_runner_arms(stub_repo):
    plan = pilot.build_pilot(stub_repo.path)
    assert vars(plan.model_config) == {
        "model": "Qwen4-35B-A3B",
        "base_url": "http://127.0.0.1:8070/v1",
        "api_key": "EMPTY",
        "reasoning_effort": None,
        "max_tokens": 8192,
    }
    assert plan.workers == 2
    assert tuple(plan.arms) == ("blind", "oracle", "rag", "skillbank_swm_lite")
    arm = plan.arms["skillbank_swm_lite"]
    task = SimpleNamespace(instruction="new request", z={"rule": "private"})
    assert arm.learns and arm.block_size == 12
    arm.setup({"rules": "private"})
    assert arm.context(task, "serving", 0) == ""
    arm.update([SimpleNamespace(instruction="past request", reward=1.0, record="private")])
    assert arm.context(task, "test", 0) == "Learned lessons:\n- succeeded on: past request"
    assert arm.row_extra(task, "test", 0) == {}
    arm.setup({})
    assert arm.context(task, "test", 0) == ""


@pytest.mark.parametrize("flag", ["--preflight-only", "--dry-run"])
def test_cli_validates_offline(stub_repo, capsys, flag):
    assert (
        pilot.main(
            [flag, "--repo-path", str(stub_repo.path), "--workers", "1", "--max-tokens", "4096"]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["slices"] == {"hidden": 84, "fully_specified": 94}
    assert receipt["grader"] == "db_hash_and_structured_answer"
    assert receipt["llm_judge"] is False
    assert receipt["workers"] == 1
    assert receipt["max_tokens"] == 4096
    assert receipt["arms"] == list(pilot.PILOT_ARMS)


def test_cli_rejects_bad_checkout(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        pilot.main(["--dry-run", "--repo-path", str(tmp_path)])
    assert exc.value.code == 2
    assert "checkout missing" in capsys.readouterr().err


def _test_rows(preflight):
    return [
        {
            "scenario": "banking_l1",
            "method": "blind",
            "model": pilot.MODEL,
            "phase": "test",
            "window": window,
            "task_id": task_id,
            "slice": slice_id,
            "reward": float(slice_id == "adapt"),
            "judge_tokens": {"calls": 0},
        }
        for (window, task_id), slice_id in preflight.test_slices.items()
    ]


def test_separate_deterministic_slice_scores(stub_repo):
    preflight = pilot.preflight_banking_l1(stub_repo.path)
    rows = _test_rows(preflight)
    expected = {
        "hidden": {"tasks": 84, "correct": 84, "accuracy": 1.0},
        "fully_specified": {"tasks": 94, "correct": 0, "accuracy": 0.0},
    }
    assert pilot.report_slices(preflight, "blind", rows) == expected
    assert (
        pilot.report_slices(
            preflight, "blind", [{"config": {}}, {"phase": "serving"}, *reversed(rows)]
        )
        == expected
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reward": 0.5}, "binary DB-hash"),
        ({"judge_tokens": {"calls": 1}}, "zero judge usage"),
        ({"judge_tokens": None}, "zero judge usage"),
        ({"judge_tokens": {}}, "zero judge usage"),
        ({"slice": "general"}, "Unexpected or duplicate"),
        ({"method": "oracle"}, "Unexpected or duplicate"),
        ({"task_id": "unregistered"}, "Unexpected or duplicate"),
    ],
)
def test_reject_invalid_result_rows(stub_repo, change, message):
    preflight = pilot.preflight_banking_l1(stub_repo.path)
    rows = _test_rows(preflight)
    rows[0].update(change)
    with pytest.raises(ValueError, match=message):
        pilot.report_slices(preflight, "blind", rows)


def test_reject_incomplete_or_duplicate_results(stub_repo):
    preflight = pilot.preflight_banking_l1(stub_repo.path)
    rows = _test_rows(preflight)
    with pytest.raises(ValueError, match="Incomplete"):
        pilot.report_slices(preflight, "blind", rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        pilot.report_slices(preflight, "blind", [*rows, rows[0]])


def test_t4_windowed_smart_novice_ablation():
    spec = pilot.T4_ABLATION
    assert (spec.version, spec.protocol, spec.cohort) == (
        "T4-v1.1",
        "EESD windowed",
        "smart-novice",
    )
    assert [(arm.name, arm.history, arm.feedback) for arm in spec.arms] == [
        ("memory-off", False, False),
        ("history-only", True, False),
        ("feedback-only", False, True),
        ("full", True, True),
    ]
    pilot.validate_t4_ablation(spec)
    for invalid in (
        replace(spec, protocol="unwindowed"),
        replace(spec, cohort="expert"),
        replace(spec, arms=spec.arms[:-1]),
        replace(spec, arms=(*spec.arms[:-1], replace(spec.arms[-1], feedback=False))),
    ):
        with pytest.raises(ValueError, match="four-arm"):
            pilot.validate_t4_ablation(invalid)


def test_real_checkout_preflight_and_db_hash_grading():
    if not (pilot.DEFAULT_REPO / "servelearnbench" / "fingerprint.py").is_file():
        pytest.skip("pinned local ServeLearnBench checkout is absent")
    plan = pilot.build_pilot(pilot.DEFAULT_REPO)
    assert plan.model_config.model == pilot.MODEL
    assert tuple(plan.arms) == pilot.PILOT_ARMS
    # Exercise the actual verifier independently of any inference client.
    with pilot._checkout_imports(plan.preflight.repo_path):
        from servelearnbench.engine.types import Action, Task
        from servelearnbench.engine.verifier import EvalVerifier

        task = Task(
            task_id="verify",
            user_id="test",
            instruction="report the value",
            actions=[],
            answer={"kind": "value", "expect": 2, "compare": "int"},
        )
        verifier = EvalVerifier()

        def db():
            return {"a": [1, 2], "b": 3}

        good = [Action(name="finish", kwargs={"answer": 2})]
        wrong_answer = [Action(name="finish", kwargs={"answer": 3})]
        right = verifier.compute({"b": 3, "a": [1, 2]}, task, db, {}, good)
        wrong_state = verifier.compute({"a": [2, 1], "b": 3}, task, db, {}, good)
        wrong = verifier.compute(db(), task, db, {}, wrong_answer)
    assert (right.reward, wrong_state.reward, wrong.reward) == (1, 0, 0)
    assert right.agent_data_hash == right.gt_data_hash
    assert wrong_state.agent_data_hash != wrong_state.gt_data_hash
    rows = _test_rows(plan.preflight)
    for row in rows:
        row["reward"] = right.reward if row["slice"] == "adapt" else wrong.reward
    assert pilot.report_slices(plan.preflight, "blind", rows) == {
        "hidden": {"tasks": 84, "correct": 84, "accuracy": 1.0},
        "fully_specified": {"tasks": 94, "correct": 0, "accuracy": 0.0},
    }
