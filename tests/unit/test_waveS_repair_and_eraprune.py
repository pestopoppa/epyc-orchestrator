import json

from scripts.autopilot import controller_io, era_prune


def test_wrapped_action_values_are_normalized_without_repair():
    action = {
        "type": "seed_batch",
        "n_questions": {"value": 10, "type": "integer"},
        "suites": {"value": ["math"], "type": "array"},
        "params": {"turns": {"value": {"value": 3}}, "confidence": {"value": 0.8}},
    }
    result = controller_io.extract_action_with_repair(
        f"```json:autopilot_actions\n{json.dumps(action)}\n```",
        complete=lambda *_: (_ for _ in ()).throw(AssertionError("unexpected repair")),
    )
    assert result.value == {
        "type": "seed_batch",
        "n_questions": 10,
        "suites": ["math"],
        "params": {"turns": 3, "confidence": 0.8},
    }
    assert result.repair_calls == 0


def test_repair_unwraps_before_evidence_check():
    result = controller_io.extract_action_with_repair(
        'Run seed_batch with n_questions 10 and suites ["math"].',
        complete=lambda *_: json.dumps(
            {
                "type": "seed_batch",
                "n_questions": {"value": 10, "type": "integer"},
                "suites": {"value": ["math"], "type": "array"},
            }
        ),
    )
    assert result.status == "repaired"
    assert result.value == {"type": "seed_batch", "n_questions": 10, "suites": ["math"]}


def test_prune_opt_in_and_cli_dry_run_apply(tmp_path, capsys):
    state = {
        "critic_rejected_signatures": {
            "rationale": {"reason": "critic: The parsed rationale is empty"},
            "turns": {"action": {"type": "consult_gate_probe", "turns": {"value": 2}}},
            "flag": {"action": {"type": "structural_experiment", "flags": {"skillbank": True}}},
            "keep": {"action": {"type": "consult_gate_probe", "turns": 2}},
        }
    }
    path = tmp_path / "state.json"
    path.write_text(json.dumps(state))
    assert era_prune.pruned_rejections(state) == state
    args = [
        str(path),
        "--prune-stale-parser-rejections",
        "--prune-flag",
        "skillbank",
        "--prune-flag",
        "other",
    ]
    assert era_prune.main(args) == 0
    assert json.loads(path.read_text()) == state
    assert json.loads(capsys.readouterr().out)["removed"] == ["flag", "rationale", "turns"]
    assert era_prune.main([*args, "--apply"]) == 0
    assert list(json.loads(path.read_text())["critic_rejected_signatures"]) == ["keep"]
