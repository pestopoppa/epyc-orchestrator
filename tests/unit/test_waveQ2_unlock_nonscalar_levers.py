"""Wave Q.2 planner guidance, complete prerequisites, and scalar saturation."""

import importlib
import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.autopilot_core.action_identity import action_config_identity
from src.autopilot_core.planner_evidence import format_planner_evidence_section
from src.autopilot_core import planner_evidence
from tests.unit.autopilot_factories import make_journal_entry

autopilot = importlib.import_module("scripts.autopilot.autopilot")
coordinator = importlib.import_module("planner_coordinator")
unlock = importlib.import_module("nonscalar_unlock")
LEVERS = ("numeric_trial", *unlock.NONSCALAR_LEVERS)


def _trials(count=4):
    return [make_journal_entry(trial_id=i, action_type="numeric_trial") for i in range(count)]


def _lab(count=80):
    flags = {f"flag_{i:03d}": i % 2 == 0 for i in range(count)}
    flags.update(tool_selector_shadow=True, skillbank=False, venn_router=False)
    schema = [{"name": name, "dependencies": []} for name in flags]
    schema[-1]["dependencies"] = ["tool_selector_shadow", "skillbank"]
    return SimpleNamespace(current_flags=lambda: flags, flag_schema=lambda: schema)


def test_w8_evidence_names_all_four_replayable_levers():
    row = {
        "trial_id": 1,
        "tier": 1,
        "quality": 1.0,
        "reliability": 1.0,
        "seq": {"candidate": "test", "z": 1.0, "state": "budget_exhausted"},
        "config_snapshot": {"type": "numeric_trial", "params": {"x": 1}},
        "eval_details": {"question_results": [{"qid": "q", "correct": True}]},
    }
    text = format_planner_evidence_section([row])
    confirmation = next(line for line in text.splitlines() if "W8 confirmation needs" in line)
    pressure = next(line for line in text.splitlines() if "W8 replay pressure:" in line)
    for guidance in (confirmation, pressure):
        assert all(lever in guidance for lever in LEVERS)
        assert "consult_gate_probe" not in guidance


@pytest.mark.parametrize(
    "pressure",
    [
        "W8 replay pressure: no accumulating candidate exists",
        "W8 replay pressure: 1/1 accumulating candidate(s) are replayable",
    ],
)
def test_w8_availability_advertises_mutations_to_planner_and_critic(pressure):
    text, _, selectable = autopilot._build_action_availability(
        journal=SimpleNamespace(entries_with_supersessions=lambda: []),
        known_actions=list(LEVERS),
        memory_count=100,
        converged=False,
        slot_memory_text="",
        blacklist=[],
        w8_replay_pressure_text=pressure,
    )
    priority = next(line for line in text.splitlines() if "W8" in line)
    assert all(lever in priority for lever in LEVERS)
    assert "consult_gate_probe" not in priority
    assert set(LEVERS) <= set(selectable)
    critique = coordinator.build_critique_prompt(
        "### Action Availability\n" + text,
        "draft",
        {"type": "prompt_mutation"},
        {},
        allowed_action_types=selectable,
    )
    assert priority in critique


@pytest.mark.parametrize("action_type", ["prompt_mutation", "gepa_optimize"])
def test_mutations_are_replayable_with_served_file_identity(action_type):
    action = {"type": action_type}
    served = {"files": {"orchestration/prompts/test.md": "a" * 64}}
    assert action_config_identity(action, served_content=served)
    assert autopilot._seq_promotion_replay_blocker(action, served) == ""
    assert "served-file identity" in autopilot._seq_promotion_replay_blocker(action)


def test_complete_compact_feature_table_survives_critic_limit():
    lab = _lab()
    block = autopilot._build_feature_flags_block(lab)
    assert len(block) > coordinator._CRITIQUE_SECTION_CHAR_LIMIT
    for name, enabled in lab.current_flags().items():
        assert f"{name}={'ON' if enabled else 'OFF'} [requires:" in block
    assert "venn_router=OFF [requires: tool_selector_shadow(ON), skillbank(OFF)]" in block
    prompt = "### Feature Flags (live state + dependency rules)\n" + block + "\n## Next\nsecret"
    critique = coordinator.build_critique_prompt(
        prompt, "draft", {"type": "structural_experiment"}, {}
    )
    assert block in critique
    assert "truncated for critic" not in critique
    assert "secret" not in critique


@pytest.mark.parametrize("flag,expected", [("skillbank", False), ("tool_selector_shadow", True)])
def test_compact_feature_state_remains_machine_readable(flag, expected):
    block = autopilot._build_feature_flags_block(_lab())
    assert coordinator._feature_flag_state_from_prompt(block, flag) is expected


def test_unknown_flag_state_is_explicit_and_never_assumed_off():
    def unavailable():
        raise ConnectionError("offline")

    lab = _lab()
    lab.current_flags = unavailable
    block = autopilot._build_feature_flags_block(lab)
    assert "venn_router=? [requires: tool_selector_shadow(?), skillbank(?)]" in block
    assert coordinator._feature_flag_state_from_prompt(block, "venn_router") is None


def test_other_critic_sections_still_have_a_budget():
    text = coordinator._extract_markdown_section(
        "### System Health\n" + "x" * 3000, "### System Health"
    )
    assert "truncated for critic" in text


@pytest.mark.parametrize("count", [4, 5, 15])
def test_saturation_nudge_names_available_levers(count):
    block = unlock.build_nonscalar_nudge(_trials(count), LEVERS)
    assert "NON-SCALAR EXPLORATION NUDGE" in block
    assert "0 frontier admissions" in block
    assert "Avoid another marginal scalar knob tweak" in block
    assert all(lever in block for lever in unlock.NONSCALAR_LEVERS)
    assert block.strip() in coordinator._selected_critique_context(block)


@pytest.mark.parametrize("count", [0, 1, 3])
def test_short_scalar_history_does_not_nudge(count):
    assert unlock.build_nonscalar_nudge(_trials(count), LEVERS) == ""


@pytest.mark.parametrize(
    "override",
    [
        {"action_type": "prompt_mutation"},
        {"action_type": "structural_experiment"},
        {"pareto_status": "frontier"},
        {"eval_details": {"frontier_admission": "representative"}},
    ],
)
def test_recent_nonscalar_or_admission_resets_saturation(override):
    rows = _trials(7)
    rows[-2] = make_journal_entry(**{"action_type": "numeric_trial", **override})
    assert unlock.build_nonscalar_nudge(rows, LEVERS) == ""


def test_observations_do_not_break_scalar_streak():
    rows = _trials()
    rows.insert(2, make_journal_entry(action_type="deep_eval", pareto_status="frontier"))
    assert unlock.build_nonscalar_nudge(rows, LEVERS, observational_actions={"deep_eval"})


def test_old_admission_outside_recent_window_does_not_suppress_nudge():
    rows = [make_journal_entry(pareto_status="frontier"), *_trials()]
    assert unlock.build_nonscalar_nudge(rows, LEVERS)


def test_nudge_only_names_selectable_levers():
    block = unlock.build_nonscalar_nudge(_trials(), ["numeric_trial", "gepa_optimize"])
    assert "gepa_optimize" in block
    assert "prompt_mutation" not in block
    assert "structural_experiment" not in block
    assert unlock.build_nonscalar_nudge(_trials(), ["numeric_trial"]) == ""


@pytest.mark.parametrize("action_type", ["prompt_mutation", "gepa_optimize"])
@pytest.mark.parametrize("identified", [True, False])
def test_planner_replay_summary_matches_mutation_identity_requirement(action_type, identified):
    row = {
        "trial_id": 1,
        "config_snapshot": {"type": action_type},
        "eval_details": {"served_content": {"files": {"prompt.md": "a" * 64}}}
        if identified
        else {},
        "seq": {
            "candidate": "mutation",
            "z": 1.0,
            "state": "accumulating",
            "E_quality": 2.0,
            "E_rate_noninf": 2.0,
        },
    }
    pressure = planner_evidence._w8_replay_pressure_line([row])
    assert f"{int(identified)}/1 accumulating candidate(s) are replayable" in pressure
    if not identified:
        assert "missing_served_content" in pressure
        assert all(lever in pressure for lever in LEVERS)
        assert "consult_gate_probe" not in pressure


def test_feature_schema_unavailability_remains_explicit():
    lab = SimpleNamespace(current_flags=lambda: {}, flag_schema=lambda: [])
    assert "registry unavailable" in autopilot._build_feature_flags_block(lab)


@pytest.mark.parametrize("action_type", ["prompt_mutation", "gepa_optimize"])
@pytest.mark.parametrize("target", [None, "", "  ", 42, "frontdoor.md"])
def test_w8_mutation_dispatch_requires_file(action_type, target):
    action = {"type": action_type, "file": target}
    expected = None if target == "frontdoor.md" else f"{action_type}_missing_file"
    assert autopilot._w8_candidate_generation_deferral_reason(action) == expected


@pytest.mark.parametrize("action_type", ["prompt_mutation", "gepa_optimize"])
def test_w8_mutation_dispatch_rejects_absent_file(action_type):
    assert autopilot._w8_candidate_generation_deferral_reason({"type": action_type}) == (
        f"{action_type}_missing_file"
    )


@pytest.mark.parametrize("action_type", ["prompt_mutation", "gepa_optimize"])
@pytest.mark.parametrize(
    "pressure",
    [
        "W8 replay pressure: no accumulating candidate exists",
        "W8 replay pressure: 1/1 accumulating candidate(s) are replayable",
    ],
)
def test_w8_preserves_valid_mutation(action_type, pressure):
    action = {"type": action_type, "file": "frontdoor.md"}
    rationale = {"falsifier": "same-tier quality regression"}
    preserved, reason = autopilot._replace_w8_candidate_generation_deferral(
        action,
        [],
        rationale,
        trial_counter=42,
        w8_replay_pressure_text=pressure,
    )
    assert preserved is action
    assert reason is rationale


@pytest.mark.parametrize("action_type", ["prompt_mutation", "gepa_optimize"])
@pytest.mark.parametrize("identity", ["current", "sha", "content", "served", "multitier"])
def test_deep_eval_replays_served_prompt(tmp_path, action_type, identity):
    actions = importlib.import_module("actions")
    path = tmp_path / "prompt.md"
    path.write_text("served candidate")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    candidate = {"type": action_type, "file": "prompt.md"}
    marker = {"action": candidate}
    if identity == "sha":
        candidate["file_sha256"] = digest
    elif identity == "content":
        candidate["prompt_content"] = "served candidate"
    elif identity in {"served", "multitier"}:
        marker["candidate_served_content"] = {"files": {str(path): digest}}
    state = {"trial_counter": 42}
    state_key = (
        "_multitier_candidate_validation"
        if identity == "multitier"
        else ("_seq_promotion_candidate_replay")
    )
    state[state_key] = marker
    result = SimpleNamespace(details={})
    tower = SimpleNamespace(evaluate=Mock(return_value=result))
    forge = SimpleNamespace(_resolve_prompt_path=Mock(return_value=path))
    ctx = SimpleNamespace(state=state, forge=forge, tower=tower, journal=None)
    replayed, species = actions._action_deep_eval({"type": "deep_eval", "tier": 2}, ctx)
    assert replayed is result
    assert species == "seeder"
    detail = result.details["seq_promotion_candidate_replay"]
    assert detail["candidate_action_type"] == action_type
    assert detail["file_sha256"] == digest
    assert state[actions.SERVED_CONTENT_STATE_KEY] == detail["served_content"]
    assert path.read_text() == "served candidate"
    assert state_key not in state
    assert tower.evaluate.call_args.kwargs.get("promotion_eval", False) == (identity != "multitier")


@pytest.mark.parametrize("action_type", ["prompt_mutation", "gepa_optimize"])
@pytest.mark.parametrize("failure", ["missing", "sha", "content", "served", "empty_file"])
def test_deep_eval_rejects_missing_or_changed_prompt(tmp_path, action_type, failure):
    actions = importlib.import_module("actions")
    path = tmp_path / "prompt.md"
    if failure != "missing":
        path.write_text("changed bytes")
    candidate = {"type": action_type, "file": "prompt.md"}
    marker = {"action": candidate}
    if failure == "sha":
        candidate["file_sha256"] = "a" * 64
    elif failure == "content":
        candidate["prompt_content"] = "original bytes"
    elif failure == "served":
        marker["candidate_served_content"] = {"files": {str(path): "a" * 64}}
    elif failure == "empty_file":
        candidate["file"] = ""
    tower = SimpleNamespace(evaluate=Mock())
    ctx = SimpleNamespace(
        state={"_seq_promotion_candidate_replay": marker},
        tower=tower,
        forge=SimpleNamespace(_resolve_prompt_path=lambda _: path),
    )
    result, species = actions._action_deep_eval({"type": "deep_eval"}, ctx)
    assert isinstance(result, actions.SkipOutcome)
    assert result.status == "invalid"
    assert species == "seeder"
    tower.evaluate.assert_not_called()
