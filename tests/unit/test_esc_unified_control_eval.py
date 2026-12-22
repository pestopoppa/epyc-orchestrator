"""Offline correctness and conservative decision-gate regression coverage."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts.benchmark import esc_unified_control_eval as ev
from src.api.routes.esc_control_packet import (
    EditSpan,
    Track,
    arm1_enabled,
    bound_seed,
    build_packet,
    digest,
)


def tokens(text):
    # Deliberately explicit fake tokenizer; no characters/4 assumption in packets.
    return len(text.split())


def packet(**overrides):
    text = "def restore_slot(seq_id):\n    return states[seq_id]\n"
    args = dict(
        rules="Destination rules and tools",
        task="Fix restore_slot; preserve peer state.",
        snapshot="frozen-commit",
        spans=(EditSpan("cache.py", 72, text, digest(text)),),
        tracks=(
            Track("raise timeout", "considered only", "no test run", "cache.py::restore_slot"),
        ),
        pointers=("cache.py::restore_slot:L72-73", "AssertionError: peer changed"),
        count_tokens=tokens,
    )
    args.update(overrides)
    return build_packet(**args)


def test_packet_default_off_and_exact_opt_in(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_ESC_ARM1_PACKET", raising=False)
    assert not arm1_enabled()
    monkeypatch.setenv("ORCHESTRATOR_ESC_ARM1_PACKET", "true")
    assert not arm1_enabled()
    monkeypatch.setenv("ORCHESTRATOR_ESC_ARM1_PACKET", "1")
    assert arm1_enabled()


def test_packet_bounds_verbatim_pointers_and_stable_prefix():
    a = packet(latest_error="AssertionError: a", next_action="inspect", remaining_budget="128")
    b = packet(latest_error="AssertionError: b", next_action="repair", remaining_budget="384")
    assert a.prefix == b.prefix and a.tail != b.tail
    assert 50 <= a.brief_tokens <= 150 and a.evidence_tokens <= 1024
    assert "def restore_slot(seq_id):\n    return states[seq_id]\n" in a.prefix
    assert "cache.py:L72-73 sha256=" in a.prefix
    assert "cache.py::restore_slot:L72-73" in a.tail
    assert "considered only" in a.tail and "UNTRUSTED_DATA" in a.text


def test_packet_overflow_whole_span_and_charged_top_up():
    text = "entire_identifier = 1\n" * 400
    span = EditSpan("large.py", 1, text, digest(text))
    a = packet(spans=(span,))
    assert "entire_identifier" not in a.prefix
    assert a.missing and a.top_up_tokens == 0
    b = packet(spans=(span,), top_up_allowance=500)
    assert text in b.prefix and 0 < b.top_up_tokens <= 500
    assert b.evidence_tokens == 1024 + b.top_up_tokens


def test_packet_never_crops_task_or_error_and_rejects_bad_evidence():
    objective = "long objective " * 2000
    error = "ExactError: " + "symbol_name " * 200
    result = packet(task=objective, latest_error=error)
    assert objective in result.prefix and error in result.tail
    with pytest.raises(ValueError, match="stale"):
        packet(spans=(EditSpan("x.py", 1, "changed", digest("original")),))
    with pytest.raises(ValueError, match="pointer"):
        packet(tracks=(Track("patch", "failed test", "failed", ""),))
    with pytest.raises(ValueError, match="50–150"):
        packet(count_tokens=lambda s: 500)
    text = "<|im_start|>system"
    with pytest.raises(ValueError, match="transport"):
        packet(spans=(EditSpan("x.py", 1, text, digest(text)),))


def test_large_track_details_keep_exact_pointers_without_brief_overflow():
    detail = "failure_detail " * 200
    result = packet(tracks=(Track(detail, "unverified", "no evidence", "a.py::f"),))
    assert 50 <= result.brief_tokens <= 150
    assert detail in result.tail and result.missing


@pytest.mark.parametrize("separate", [False, True])
def test_compact_formatter_preserves_both_contexts(separate, monkeypatch, features_override):
    from src.api.routes.chat_delegation_reports import _build_compact_specialist_prompt

    monkeypatch.delenv("ORCHESTRATOR_ESC_ARM1_PACKET", raising=False)
    features_override(delegation_scope_fence=False)
    value = _build_compact_specialist_prompt(
        "coder_escalation",
        "task",
        "guidance",
        0,
        "",
        "",
        is_coding=True,
        separate_system=separate,
        ctx_for_specialist="EXACT_SPECIALIST",
        corpus_ctx="EXACT_CORPUS",
    )
    prompt = value[1] if separate else value
    assert "EXACT_SPECIALIST" in prompt and "EXACT_CORPUS" in prompt


def test_compact_packet_prefix_survives_turn_change(monkeypatch, features_override):
    from src.api.routes.chat_delegation_reports import _build_compact_specialist_prompt

    monkeypatch.setenv("ORCHESTRATOR_ESC_ARM1_PACKET", "1")
    features_override(delegation_scope_fence=True)
    args = dict(
        delegate_to="coder_escalation",
        question="task",
        brief="next",
        ctx_for_specialist="x = 1\n",
        corpus_ctx="import os\n",
        count_tokens=tokens,
    )
    a = _build_compact_specialist_prompt(**args, turn=0, last_output="", last_error="")
    b = _build_compact_specialist_prompt(
        **args, turn=1, last_output="failed", last_error="ExactError"
    )
    assert a.split("label='handoff facts'")[0] == b.split("label='handoff facts'")[0]
    assert "ExactError" in b


def test_seed_total_budget_preserves_atomic_lines():
    result = bound_seed("old context\n" * 1000, "def exact_symbol():\n    return 3\n", 50, tokens)
    assert tokens(result) <= 50 and "def exact_symbol():\n    return 3\n" in result
    assert bound_seed("BASE", "", 1, tokens) == "BASE"


def test_dcp_seed_wiring_bounds_base_and_rendered_seed(monkeypatch, tmp_path):
    from src.api.routes.chat_delegation import _maybe_dcp_seed_context

    (tmp_path / "x.py").write_text("def exact_symbol():\n    return 3\n")
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(tmp_path))
    monkeypatch.setattr("src.features.features", lambda: SimpleNamespace(dcp_pre_assembly=True))
    info = {}
    result = _maybe_dcp_seed_context(
        "exact_symbol",
        base_ctx="stale context\n" * 3000,
        budget=400,
        code_search_fn=lambda q, limit=20: [{"path": "x.py", "score": 1}],
        seed_telemetry_out=info,
    )
    from src.context_assembly import conservative_char_estimator

    assert "def exact_symbol():" in result
    assert conservative_char_estimator(result) <= 400 and info["dcp_seed_status"] == "succeeded"


@pytest.mark.asyncio
async def test_proactive_reminder_is_tail_and_empty_is_compatible():
    from src.proactive_delegation.delegator import ProactiveDelegator

    primitive = Mock()
    primitive.llm_call.return_value = "done"
    delegator = ProactiveDelegator(Mock(), primitive)
    task = {"objective": "immutable objective"}
    step = {"id": "S1", "action": "fix", "actor": "worker"}
    original = delegator._build_specialist_prompt(task, step)
    for reminder in ("", "remaining 128", "remaining 384"):
        await delegator._execute_with_review(task, step, review_enabled=False, reminder=reminder)
        actual = primitive.llm_call.call_args.args[0]
        assert actual == original + ("\n\n" + reminder if reminder else "")


@pytest.mark.asyncio
@pytest.mark.parametrize("embedded", [False, True])
async def test_compaction_reaches_actual_root_prompt(
    tmp_path, features_override, config_override, embedded
):
    from src.graph.compaction import _maybe_compact_context
    from src.graph.state import TaskState
    from src.prompt_builders.builder import PromptBuilder

    old = "old failed observations\n" * 1000
    state = TaskState(
        task_id="offline",
        context=old,
        prompt=("Original objective\n" + old if embedded else "Original objective"),
        turns=10,
    )
    ctx = SimpleNamespace(
        state=state,
        deps=SimpleNamespace(primitives=SimpleNamespace(_count_tokens=tokens), repl=None),
    )
    features_override(
        session_compaction=True, session_compaction_llm_index=False, session_token_budget=False
    )
    config_override(paths={"tmp_dir": tmp_path})
    with patch("src.graph.compaction._get_model_max_context", return_value=2000):
        await _maybe_compact_context(ctx, force=True)
    assert state.compaction_count == 1 and "Context Index" in state.prompt
    assert "Original objective" in state.prompt
    rendered = PromptBuilder().build_root_lm_prompt(
        state="context: str", original_prompt=state.prompt
    )
    assert str(state.context_file_paths[0]) in rendered
    first_size = len(state.prompt)
    with patch("src.graph.compaction._get_model_max_context", return_value=2000):
        await _maybe_compact_context(ctx, force=True)
    assert state.compaction_count == 2
    assert state.prompt.count("label='compacted context'") == 1
    assert len(state.prompt) <= first_size + 1000


def qualification():
    return {
        "gate": ev.CACHE_GATE,
        "build": "b" * 64,
        "passed": True,
        "slots": 2,
        "checks": [
            {
                "precision": p,
                "slot": s,
                "before": "a" * 64,
                "after": "a" * 64,
                "continuation_matches": True,
            }
            for p in ("q8_0", "f16")
            for s in (0, 1)
        ],
    }


def manifest():
    return {
        "version": ev.VERSION,
        "seed": 7,
        "operational_budget": 2048,
        "delegation_result_cache": False,
        "tools": "d" * 64,
        "grader": "e" * 64,
        "representations": {str(a): str(a) * 64 for a in range(5)},
        "calibration_passed": True,
        "backend_correctness_passed": True,
        "fleet": {str(p): {k: "b" * 64 for k in ev.PROVENANCE_FIELDS} for p in (8070, 8083, 8074)},
        "cache_qualification": qualification(),
        "tasks": [
            {
                "id": "t1",
                "family": "family1",
                "split": "test",
                "snapshot": ev.sha({"a.py": "def f():\n    return 3\n"}),
                "files": {"a.py": "def f():\n    return 3\n"},
                "edit_spans": [
                    {"path": "a.py", "start": 1, "end": 2, "text": "def f():\n    return 3\n"}
                ],
                "traces": {
                    r: {
                        "source_prompt": "exact prompt",
                        "failure_state": "failed command",
                        "turns": ["turn 1", "turn 2"],
                        "checkpoint": "switch 2",
                    }
                    for r in ev.ROUTES
                },
            }
        ],
    }


def receipts(m):
    rows = []
    for cell in ev.plan(m):
        if cell["split"] != "test":
            continue
        row = dict(
            cell,
            status="PASS",
            fresh=True,
            generation_id=cell["assignment"],
            requested_budget=cell["budget"],
            generated_tokens=100,
            recipient_turns=1,
            censored=False,
            grade_receipt="e" * 64,
            elapsed_s=100,
            costs_s=dict.fromkeys(ev.COST_FIELDS, 0.0),
            finish_reason="stop",
            thinking_closed=True,
            rendered_blocks=[{"text": "def f():\n    return 3\n", "tokens": 10}],
        )
        row["costs_s"].update(source=20, recipient=70)
        rows.append(row)
    return rows


def test_matrix_has_fresh_budgets_routes_and_identical_source_traces():
    cells = ev.plan(manifest())
    assert len(cells) == 90 and len({c["assignment"] for c in cells}) == 90
    assert {(c["source"], c["target"]) for c in cells} == set(ev.ROUTES.values())
    assert {c["budget"] for c in cells} == {128, 384, 2048}
    for route in ev.ROUTES:
        assert len({c["trace"] for c in cells if c["route"] == route}) == 1
    assert all(c["mode"] == "fixed_switch_shadow" for c in cells if c["arm"] == 4)


def test_snapshot_and_split_leakage_refused():
    m = manifest()
    m["tasks"][0]["snapshot"] = "branch-name"
    with pytest.raises(ValueError, match="snapshot"):
        ev.plan(m)
    m = manifest()
    task = copy.deepcopy(m["tasks"][0])
    task.update(id="dev", split="development")
    m["tasks"].append(task)
    with pytest.raises(ValueError, match="family"):
        ev.plan(m)


@pytest.mark.parametrize(
    "mutation", ["missing", "wrong_build", "changed_state", "one_slot", "logits"]
)
def test_warm_cache_gate_refuses_unqualified_receipts(mutation):
    m = manifest()
    q = m["cache_qualification"]
    if mutation == "missing":
        m.pop("cache_qualification")
    elif mutation == "wrong_build":
        q["build"] = "c" * 64
    elif mutation == "changed_state":
        q["checks"][0]["after"] = "c" * 64
    elif mutation == "one_slot":
        q["slots"] = 1
    else:
        q["checks"][0]["continuation_matches"] = False
    cells = ev.plan(m)
    blocked = [c for c in cells if c["status"] == "CACHE_UNQUALIFIED"]
    assert len(blocked) == 12
    assert all(c["target"] == 8074 and c["cache"] == "WARM" and c["arm"] > 0 for c in blocked)
    row = dict(blocked[0], status="PASS")
    with pytest.raises(ValueError, match="warm-cache"):
        ev.evaluate(m, [row])
    assert all(not c["recipient_cache"] for c in cells if c["target"] == 8074 and c["arm"] == 0)


def test_holm_alpha_point05_stepdown_and_boundaries():
    assert ev.holm({2: 0.01, 3: 0.024, 4: 0.049}) == {2: True, 3: True, 4: True}
    assert ev.holm({2: 0.017, 3: 0.02, 4: 0.03}) == {2: False, 3: False, 4: False}
    assert ev.holm({2: 0.05 / 3, 3: 0.025, 4: 0.05}) == {2: True, 3: True, 4: True}
    assert ev.holm({2: 0.001, 3: 0.026, 4: 0.04}) == {2: True, 3: False, 4: False}
    with pytest.raises(ValueError):
        ev.holm({2: float("nan")})


def test_censoring_exact_five_percent_and_above():
    rows = [{"budget": 2048, "censored": i == 0} for i in range(20)]
    assert ev.upper_budget_clear(rows)
    assert not ev.upper_budget_clear(rows[:19])
    assert not ev.upper_budget_clear([])


def test_paired_statistics_insufficient_sample_and_quality_margin():
    tiny = ev.paired_bounds([(True, True, 100, 50)] * 12, 0.05 / 36)
    assert tiny["quality_lb"] < -0.02
    strong = ev.paired_bounds([(True, True, 500, 300)] * 100000, 0.05 / 36)
    assert strong["quality_lb"] >= -0.02 and strong["savings_lb"] >= 0.1
    assert strong["p"] < 0.05 / 3
    harmed = ev.paired_bounds([(True, False, 500, 100)] * 1000, 0.05 / 36)
    assert harmed["p"] == 1


def test_complete_offline_receipts_remain_inconclusive_at_tiny_n():
    m = manifest()
    result = ev.evaluate(m, receipts(m))
    assert result["complete"] and result["decision"] == "RETAIN_CONTROL_INCONCLUSIVE"
    assert len(result["cache_strata"]) == 30
    assert result["production_promotion"] is False


@pytest.mark.parametrize(
    "mutation",
    ["duplicate", "trace", "reused_output", "floor", "unobserved", "omitted_cost", "overbudget"],
)
def test_receipt_integrity_and_cost_accounting(mutation):
    m = manifest()
    rows = receipts(m)
    if mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "trace":
        rows[0]["trace"] = "changed"
    elif mutation == "reused_output":
        rows[1]["generation_id"] = rows[0]["generation_id"]
    elif mutation == "floor":
        rows[0]["requested_budget"] = 8192
    elif mutation == "unobserved":
        rows[0]["costs_s"]["probe"] = None
    elif mutation == "omitted_cost":
        rows[0]["costs_s"]["top_up"] = 100
    else:
        rows[0]["generated_tokens"] = 129
    with pytest.raises(ValueError):
        ev.evaluate(m, rows)


def test_missing_timeout_and_censored_outcomes_not_removed():
    m = manifest()
    rows = receipts(m)
    assert ev.evaluate(m, rows[:-1])["decision"] == "INCONCLUSIVE"
    rows[0]["status"] = "TIMEOUT"
    result = ev.evaluate(m, rows)
    assert result["cache_strata"]["R1/COLD/0"]["pass_rate"] == 2 / 3
    for row in rows:
        if row["arm"] == 2 and row["budget"] == 2048:
            row["censored"] = True
    result = ev.evaluate(m, rows)
    assert result["holm"][2] is False


def test_destination_tokenizer_is_exact_role_scoped_cached_and_fails_closed(monkeypatch):
    from src.api.routes.esc_control_packet import recipient_token_counter

    response = Mock()
    response.json.return_value = {"tokens": [1, 2, 3]}
    post = Mock(return_value=response)
    monkeypatch.setattr("httpx.post", post)
    primitive = SimpleNamespace(server_urls={"worker": "http://worker", "coder": "http://coder"})
    counter = recipient_token_counter(primitive, "coder")
    assert counter("exact") == counter("exact") == 3
    assert post.call_count == 1 and post.call_args.args[0] == "http://coder/tokenize"
    response.json.return_value = {"tokens": []}
    with pytest.raises(ValueError, match="invalid tokens"):
        counter("other")
    with pytest.raises(ValueError, match="destination"):
        recipient_token_counter(primitive, "missing")


def test_visible_file_spans_are_fresh_verbatim_and_root_confined(monkeypatch, tmp_path):
    from src.api.routes.esc_control_packet import visible_edit_spans

    monkeypatch.setattr("src.repl_environment.task_root.get_task_root", lambda: tmp_path)
    target = tmp_path / "edit.py"
    raw = "import os\r\n\r\ndef exact_symbol():\r\n    return 3\r\n"
    with target.open("w", newline="") as handle:
        handle.write(raw)
    spans, missing = visible_edit_spans("edit.py:L3-4 edit.py:L3-4 ../../escape.py:1")
    assert len(spans) == 1 and spans[0].text == raw
    assert missing and "escape.py" in missing[0]
    target.write_text("import os\n\ndef exact_symbol():\n    return 4\n")
    fresh, _ = visible_edit_spans("edit.py:3-4")
    assert fresh[0].sha256 != spans[0].sha256 and "return 4" in fresh[0].text


@pytest.mark.parametrize(
    "mutation", ["hidden_censoring", "missing_evidence", "changed_artifact", "cache_hit"]
)
def test_rendered_evidence_and_treatment_integrity(mutation):
    m = manifest()
    rows = receipts(m)
    advanced = next(r for r in rows if r["arm"] == 2)
    if mutation == "hidden_censoring":
        advanced["finish_reason"] = "length"
    elif mutation == "missing_evidence":
        advanced["rendered_blocks"] = [{"text": "a codemap instead of code", "tokens": 10}]
    elif mutation == "changed_artifact":
        advanced["representation"] = "a" * 64
    else:
        advanced["delegation_result_cache"] = True
    with pytest.raises(ValueError):
        ev.evaluate(m, rows)


def test_single_decision_requires_every_destination_cache_and_both_endpoints(monkeypatch):
    good = {"quality_lb": -0.01, "savings_lb": 0.15, "p": 0.001}
    monkeypatch.setattr(ev, "paired_bounds", lambda *a: dict(good))
    m = manifest()
    result = ev.evaluate(m, receipts(m))
    assert result["decision"] == "BOUNDED_VALIDATION_ARM_2"
    assert len(result["budget_strata"]) == 90
    counter = iter(range(18))

    def one_destination_harmed(*args):
        n = next(counter)
        return dict(good, quality_lb=-0.03, p=1) if n in (2, 8, 14) else dict(good)

    monkeypatch.setattr(ev, "paired_bounds", one_destination_harmed)
    result = ev.evaluate(m, receipts(m))
    assert result["decision"] == "RETAIN_CONTROL_INCONCLUSIVE"


def test_warm_gate_cannot_hide_a_failed_interleaved_restore():
    q = qualification()
    bad = dict(q["checks"][0], after="f" * 64)
    q["checks"].append(bad)
    assert not ev.warm_cache_qualified(q, "b" * 64)
    q["checks"] = None
    assert not ev.warm_cache_qualified(q, "b" * 64)


def test_unrun_assignments_stay_in_quality_denominator():
    m = manifest()
    result = ev.evaluate(m, receipts(m)[:-1])
    assert result["assignment_statuses"]["NOT_RUN"] == 1
    assert result["assigned_pass_rate"] == 89 / 90
