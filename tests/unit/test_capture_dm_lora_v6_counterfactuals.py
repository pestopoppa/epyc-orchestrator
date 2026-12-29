import ast
import json
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from scripts.routing import capture_dm_lora_v6_counterfactuals as capture
from src.tools.worker_fast_tools import DeterministicToolRegistry

ROOT = capture.get_config().paths.llm_root
V5 = ROOT / "artifacts/dm_lora_v5_train"
EXPORT = ROOT / "tmp/dm_lora_hard_negatives_t1950_worker_fast_20261229.jsonl"
BUNDLE = ROOT / "tmp/s4_dm_lora_v5_stage/bundle_root"


@pytest.fixture(autouse=True)
def prohibit_http(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline tests must not open HTTP connections")

    monkeypatch.setattr(capture, "urlopen", forbidden)


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(capture.jsonlines(records))
    return path


def test_v5_row_and_native_rendering_parity():
    source = V5 / capture.FILES["train"].format(version=5)
    with source.open() as handle:
        expected = {r["edge"]: r for r in (json.loads(next(handle)) for _ in range(5))}
    item = {"qid": "fixture", "prompt": "Evaluate 2 + 2.", "expected": "4"}
    actual = capture.training_rows(item, capture.synthetic_results([item])[0])
    # Extract the S4 pure renderer and banks without importing Colab's training dependencies.
    scope = {"json": json, "re": capture.re}
    for filename in ("colab_dm_transition_lora.py", "colab_dm_counterfactual_v3_lora.py"):
        tree = ast.parse((BUNDLE / filename).read_text())
        selected = [
            node
            for node in tree.body
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name)
                    and target.id in {"_NATIVE_INSTRUCTIONS", "_CONTROL_PATTERN", "QUESTIONS"}
                    for target in node.targets
                )
            )
            or (isinstance(node, ast.FunctionDef) and node.name == "render_native_knowline_example")
        ]
        scope["transition"] = SimpleNamespace(QUESTIONS=scope.get("QUESTIONS"))
        exec(compile(ast.Module(body=selected, type_ignores=[]), filename, "exec"), scope)
    for row in actual:
        v5 = expected[row["edge"]]
        assert row.keys() == v5.keys()
        for field in ("features", "labels", "metadata"):
            assert {k: type(v) for k, v in row[field].items()} == {
                k: type(v) for k, v in v5[field].items()
            }
        prefix, pairs = scope["render_native_knowline_example"](
            row["edge"],
            row["features"],
            row["labels"],
        )
        assert json.loads(prefix.split("STATE:\n")[1].split("\n\n")[0]) == row["features"]
        assert [cue.strip() for cue, _ in pairs] == [f"{name}:" for name in row["labels"]]
        assert all(letter in "ABCD" for _, letter in pairs)


def test_discovery_manifest_and_leakage(tmp_path):
    runtime = tmp_path / "tmp/autopilot-e23-runtime"
    t2 = write_jsonl(
        runtime / "data/autopilot/eval_tower/t2_pool.jsonl",
        [
            {"id": "T2", "prompt": "Hidden alpha."},
        ],
    )
    t3 = runtime / "data/autopilot/eval_tower/t3_manifest.json"
    t3.write_text(json.dumps({"files": {"t3_data.jsonl": {}}}))
    write_jsonl(t3.with_name("t3_data.jsonl"), [{"id": "T3", "prompt": "ÉVALUATE CATS?"}])
    t4 = write_jsonl(
        tmp_path / "data/eval/t4_fixture/t4_pool.jsonl",
        [
            {"id": "T4", "prompt": "One two three four five six seven eight."},
        ],
    )
    state = runtime / "orchestration/autopilot_state.json"
    state.parent.mkdir()
    state.write_text(json.dumps({"eval_tower": {"heldout_qids": ["state-only"]}}))
    train = write_jsonl(runtime / "data/question_pool/non_eval_candidates.jsonl", [])
    eval_paths, train_paths = capture.discover(tmp_path, tmp_path / "repo")
    assert set(eval_paths) >= {t2, t3, t4, state}
    assert train_paths == [train]
    candidates = [
        {"id": "alias", "task_id": "T2", "prompt": "Unrelated id match"},
        {"qid": "different", "prompt": " e\u0301valuate\tCATS! "},
        {"qid": "other", "prompt": "Intro TWO three four five six seven eight Conclusion"},
        {"qid": "v", "prompt": "Unrelated validation identity"},
        {"qid": "v-text", "prompt": "Val wording recorded as part of this test now"},
        {"qid": "state-only", "prompt": "Another identity-only manifest entry"},
        {"qid": "unique", "prompt": "Bananas ripen."},
    ]
    accepted, proof = capture.filter_candidates(
        candidates,
        capture.holdouts(tmp_path, eval_paths),
        [
            {
                "task_id": "v:coder_escalation",
                "features": {
                    "request": "Val wording recorded as part of this test yesterday",
                },
            },
        ],
    )
    assert accepted == [candidates[-1]]
    assert proof["rejected_by_check"] == {
        "t2_t3_t4_holdout_overlap": 2,
        "val_qid_overlap": 1,
        "exact_text_overlap": 1,
        "7gram_overlap": 2,
    }
    assert all(proof[k] == 0 for k in proof["rejected_by_check"])
    t3.write_text(json.dumps({"files": {"missing.jsonl": {}}}))
    with pytest.raises(ValueError, match="missing manifest member"):
        list(capture.holdouts(tmp_path, [t3]))
    with pytest.raises(FileNotFoundError):
        list(capture.holdouts(tmp_path, [tmp_path / "absent.json"]))


@pytest.mark.parametrize("reject_worker", [False, True])
def test_three_tier_tool_capture_and_real_verifier(monkeypatch, reject_worker):
    registry = capture.build_default_worker_fast_registry(include_symbolic=True)
    assert isinstance(registry, DeterministicToolRegistry)
    monkeypatch.setattr(capture, "build_default_worker_fast_registry", lambda **_: registry)
    arrivals = Barrier(3, timeout=5)
    lock = Lock()
    turns = {}
    executed = []
    original = registry.dispatch

    def dispatch(name, args):
        outcome = original(name, args)
        with lock:
            executed.append(outcome)
        return outcome

    monkeypatch.setattr(registry, "dispatch", dispatch)

    def fake_transport(url, payload, timeout):
        assert timeout == 60
        role = payload["model"]
        assert url == f"mock:{role}"
        with lock:
            turns[role] = turns.get(role, 0) + 1
            turn = turns[role]
        assert {t["function"]["name"] for t in payload["tools"]} == {
            t["function"]["name"] for t in registry.openai_schemas(("text_structure",))
        }
        if turn == 1:
            arrivals.wait()
        if turn == 1 and role == "worker_fast":
            message = {
                "tool_calls": [
                    {
                        "id": "answer",
                        "type": "function",
                        "function": {
                            "name": "text_stats_regex",
                            "arguments": json.dumps({"text": "one two three four"}),
                        },
                    }
                ]
            }
            finish = "tool_calls"
        else:
            if role == "worker_fast":
                tool = payload["messages"][-1]
                assert tool["role"] == "tool"
                result = json.loads(tool["content"])
                assert result["ok"], result
            message = {"content": "3" if role == "frontdoor" else "4"}
            finish = "stop"
        return {
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": {
                "completion_tokens": 2,
                "completion_tokens_details": {
                    "reasoning_tokens": 300 if role == "coder_escalation" else 0,
                },
            },
            "_meta": {"confidence": 0.0001 if reject_worker else 1.0},
        }

    item = {
        "qid": "tool-task",
        "prompt": "What is the word count of one two three four?",
        "expected": "4",
    }
    (result,) = capture.capture(
        [item], {r: f"mock:{r}" for r in capture.ROLES}, 4, 60, fake_transport
    )
    assert turns == dict(zip(capture.ROLES, (2, 1, 1), strict=True))
    assert len(executed) == 1 and executed[0]["ok"]
    assert result["worker_fast"]["tokens"] == 4
    assert result["worker_fast"]["latency_ms"] >= 0
    assert result["worker_fast"]["passed"] is True
    assert result["worker_fast"]["verifier_accepted"] is not reject_worker
    labels = {row["edge"]: row["labels"] for row in capture.training_rows(item, result)}
    assert labels == {
        "pre_routing": {
            "route_tier": "architect_consult" if reject_worker else "simple_worker",
            "thinking_tier": "deep" if reject_worker else "none",
        },
        "fast_worker_gate": {"decision": "no" if reject_worker else "yes"},
        "post_frontdoor": {"decision": "escalate"},
        "post_specialist": {"decision": "finalize"},
    }
    assert capture.training_rows({**item, "hard_negative": "router_code_verifier_leak"}, result)[1][
        "labels"
    ] == {"decision": "no"}


@pytest.mark.parametrize(
    ("role_override", "expected_role"),
    [
        ({}, "coder_escalation"),
        ({"executing_specialist": "coder_escalation"}, "coder_escalation"),
        ({"executing_specialist": "architect_general"}, "architect_general"),
        ({"executing_specialist": "frontdoor"}, "coder_escalation"),
    ],
)
def test_post_specialist_feature_invariant_to_grader_verdict(role_override, expected_role):
    item = {"qid": "fixture", "prompt": "Evaluate 2 + 2.", "expected": "4", **role_override}
    results = capture.synthetic_results([item])[0]
    results["worker_fast"]["passed"] = False
    results["frontdoor"]["passed"] = False
    results["coder_escalation"]["thinking_tokens"] = 512
    results["coder_escalation"]["passed"] = False
    (failed,) = (
        row for row in capture.training_rows(item, results) if row["edge"] == "post_specialist"
    )
    results["coder_escalation"]["passed"] = True
    (passed,) = (
        row for row in capture.training_rows(item, results) if row["edge"] == "post_specialist"
    )

    assert failed["features"] == passed["features"]
    assert passed["features"]["specialist"] == expected_role
    assert failed["task_id"] == passed["task_id"] == f"fixture:{expected_role}"
    assert failed["labels"]["decision"] == "reinvestigate"
    assert passed["labels"]["decision"] == "finalize"


def test_tool_turn_limit_and_unoffered_tool():
    requests = []
    executions = []
    item = {"qid": "turn-cap", "prompt": "Compute the word count of this text.", "expected": "4"}
    tools = capture.build_default_worker_fast_registry().openai_schemas(("text_structure",))

    def transport(url, payload, timeout):
        requests.append(payload)
        turn = len(requests)
        assert ("tools" in payload) == (turn < 3)
        if turn == 3:
            return {"choices": [{"message": {"content": "4"}, "finish_reason": "length"}]}
        if turn == 2:
            denied = json.loads(payload["messages"][-1]["content"])
            assert denied["ok"] is False
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": str(turn),
                                "function": {
                                    "name": "datetime_calc" if turn == 1 else "text_stats_regex",
                                    "arguments": '{"text":"one two three four"}',
                                },
                            },
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    def dispatch(name, args):
        executions.append(name)
        return {"ok": True}

    result = capture.capture_tier(item, "frontdoor", "mock", dispatch, tools, 60, transport)
    assert executions == ["text_stats_regex"]
    assert result["tool_calls"] == [
        {"name": "datetime_calc", "ok": False},
        {"name": "text_stats_regex", "ok": True},
    ]
    assert not result["passed"]


def test_code_grading_requires_isolation(monkeypatch):
    item = {"scoring_method": "code-test", "scoring_config": {"test_code": "assert add(1, 2) == 3"}}
    monkeypatch.setattr(capture.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="requires bubblewrap"):
        capture.grade(item, "def add(a, b): return a + b")

    def sandbox(command, **kwargs):
        assert command[0] == "/mock/bwrap" and "--unshare-all" in command
        assert "<answer>" in kwargs["input"] and "assert add(1, 2) == 3" in kwargs["input"]
        receipt = ast.literal_eval(kwargs["input"].splitlines()[-1][6:-1])
        kwargs["stdout"].write((receipt + "\n").encode())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(capture.shutil, "which", lambda _: "/mock/bwrap")
    monkeypatch.setattr(capture.subprocess, "run", sandbox)
    assert capture.grade(item, "```python\ndef add(a, b): return a + b\n```")


@pytest.mark.parametrize(
    ("method", "expected", "answer", "ok"),
    [
        ("exact", "4", "4", True),
        ("numeric", "3.1415926535", "3.141592654", True),
        ("numeric", "4", "nan", False),
        ("regex", "a[0-9]+", "a12", True),
        ("regex", "a[0-9]+", "prefix a12", False),
        ("reference", "four", "five", False),
    ],
)
def test_deterministic_grades(method, expected, answer, ok):
    assert capture.grade({"scoring_method": method, "expected": expected}, answer) is ok


def test_hard_negative_folding_uses_full_inputs_and_guard():
    exported = list(capture.rows(EXPORT))
    assert len(exported) == 14
    first, second = exported[:2]
    items = [
        {
            "id": item["question_id"],
            "expected": "4",
            "request": item["request_head_800"].ljust(item["request_chars"], "x"),
            "context": item["context_head_200"].ljust(item["context_chars"], "x"),
        }
        for item in (first, second)
    ]
    folded, unresolved = capture.fold_hard_negatives(exported, items)
    assert len(folded) == 12 and unresolved == 2
    assert folded[0]["request"] == items[0]["request"]
    assert {first["qid"], first["question_id"]} <= capture.identities(folded[0])
    accepted, proof = capture.filter_candidates(folded, [{"qid": first["qid"]}], [])
    assert len(accepted) == 11
    assert first["qid"] not in {r["qid"] for r in accepted}
    assert accepted[0]["qid"] == second["qid"]
    assert proof["t2_t3_t4_holdout_overlap"] == 0
    (row,) = capture.training_rows(accepted[0])
    assert (row["edge"], row["labels"]) == ("fast_worker_gate", {"decision": "no"})


def test_offline_artifacts(tmp_path, monkeypatch):
    pool = write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"id": "new_synthetic", "prompt": "Compute 12 divided by 3.", "expected": "4"},
        ],
    )
    holdout = write_jsonl(
        tmp_path / "holdout.jsonl", [{"qid": item["qid"]} for item in capture.rows(EXPORT)]
    )
    monkeypatch.setattr(capture, "discover", lambda *_: ([holdout], [pool]))
    out = tmp_path / "out"
    assert capture.main(["--synthetic-dry-run", "--v5-dir", str(V5), "--out-dir", str(out)]) == 0
    for split, pattern in capture.FILES.items():
        original = (V5 / pattern.format(version=5)).read_bytes()
        emitted = (out / pattern.format(version=6)).read_bytes()
        if split == "train":
            assert emitted.startswith(original)
            assert len(emitted.splitlines()) == len(original.splitlines()) + 4
        else:
            assert emitted == original
    summary = json.loads((out / "summary.json").read_bytes())
    original_summary = json.loads((V5 / "summary.json").read_bytes())
    assert summary.keys() >= original_summary.keys()
    assert summary["counts"]["val"] == original_summary["counts"]["val"]
    assert summary["capture"]["captured_items"] == 1
    assert summary["capture"]["hard_negatives_unresolved"] == 4
    proof = summary["anti_leakage"]
    assert all(
        proof[key] is True
        for key in (
            "v5_val_byte_identical",
            "v5_hardneg_val_byte_identical",
            "v5_train_prefix_byte_identical",
        )
    )
    assert all(proof[key] == 0 for key in proof["rejected_by_check"])
    (raw,) = capture.rows(out / "raw_3tier_capture.jsonl")
    assert raw["synthetic"] and set(raw["tiers"]) == set(capture.ROLES)
    covered = set()
    for line in (out / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        assert capture.digest(out / name) == checksum
        covered.add(name)
    assert covered == {p.name for p in out.iterdir()} - {"SHA256SUMS"}
