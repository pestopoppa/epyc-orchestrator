"""MHS-13-IMPL-1 unit tests: Scoped dual-lens (INV/DOM) proposer + KEEP_BASE composer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "autopilot") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "autopilot"))

from species.prompt_forge import (  # noqa: E402
    MUTATION_REQUIRE_SCREEN_ENV,
    PROMPTFORGE_SCOPED_COMPOSER_ENV,
    EvalIdVocabulary,
    PromptForge,
    code_mutation_screen_stamp,
)
from species.prompt_forge_scoped import (  # noqa: E402
    AP54_AP55_STAGE_CONTRACT,
    PREFLIGHT_GUARD_DELEGATION,
    parse_decision_lines,
    render_score_free_rejections,
    run_scoped_propose_compose,
    scoped_composer_enabled,
    structural_preflight_validate,
)
from src.autopilot_core.known_null_corpus import (  # noqa: E402
    audit_prompt_presupposition,
    build_known_null_corpus,
)

BASE_FRONTDOOR = (
    "# Front Door Orchestrator\n"
    "TaskIR mode\n"
    "Direct-answer mode\n"
    "Answer tags (scoped)\n"
)


def _make_forge(tmp_path: Path, vocab_rows: list[dict[str, str]] | None = None) -> PromptForge:
    (tmp_path / "frontdoor.md").write_text(BASE_FRONTDOOR, encoding="utf-8")
    vocab = EvalIdVocabulary.from_rows(
        vocab_rows
        or [
            {
                "id": "sentinel_eval_id_99",
                "suite": "math",
                "prompt": "Compute 2 + 2.",
                "expected": "4",
            }
        ]
    )
    return PromptForge(prompts_dir=tmp_path, auto_commit=False, eval_id_vocabulary=vocab)


def test_flag_is_default_off_and_contracts_are_explicit() -> None:
    assert scoped_composer_enabled({}) is False
    assert scoped_composer_enabled({PROMPTFORGE_SCOPED_COMPOSER_ENV: "0"}) is False
    assert scoped_composer_enabled({PROMPTFORGE_SCOPED_COMPOSER_ENV: "1"}) is True
    assert "prompt_integrity" in PREFLIGHT_GUARD_DELEGATION
    assert "universal_transfer_and_leakage" in PREFLIGHT_GUARD_DELEGATION
    assert "eval_stage" in AP54_AP55_STAGE_CONTRACT
    assert "promotion_stage" in AP54_AP55_STAGE_CONTRACT


def test_flag_off_preserves_legacy_single_shot_behavior(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(PROMPTFORGE_SCOPED_COMPOSER_ENV, raising=False)
    forge = _make_forge(tmp_path)
    calls: list[str] = []

    def _stub(prompt: str) -> str:
        calls.append(prompt)
        return f"```markdown\n{BASE_FRONTDOOR}\nVerify outputs before final reply.\n```"

    monkeypatch.setattr(forge, "_invoke_claude", _stub)
    mut = forge.propose_mutation(
        target_file="frontdoor.md",
        mutation_type="targeted_fix",
        failure_context="Turn 3 omitted verification.",
    )
    assert len(calls) == 1
    assert mut.scoped_verdict is None
    assert mut.safety_valid is True
    assert "Verify outputs before final reply." in mut.mutated_content


def test_ev14f_presupposition_removed_when_flag_enabled(monkeypatch) -> None:
    monkeypatch.setenv(PROMPTFORGE_SCOPED_COMPOSER_ENV, "1")
    rows = audit_prompt_presupposition(ROOT)
    by_template = {row["template"]: row for row in rows}
    assert (
        by_template["PromptForge._build_mutation_prompt(targeted_fix, failure_context='')"] [
            "presupposes_failures"
        ]
        is False
    )
    assert (
        by_template["PromptForge._build_code_mutation_prompt(targeted_fix, failure_context='')"] [
            "presupposes_failures"
        ]
        is False
    )


def test_known_null_zero_failure_returns_deterministic_keep_base(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(PROMPTFORGE_SCOPED_COMPOSER_ENV, "1")
    corpus = build_known_null_corpus(episodes_per_suite=1)
    forge = _make_forge(tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(forge, "_invoke_claude", lambda p: (calls.append(p), "should_not_run")[1])

    mut = forge.propose_mutation(
        target_file="frontdoor.md",
        mutation_type="targeted_fix",
        failure_context="",
        per_suite_quality=corpus.per_suite_quality(),
        description="",
    )
    assert calls == []
    assert mut.mutated_content == BASE_FRONTDOOR
    assert mut.safety_valid is True
    assert mut.safety_reason.startswith("keep_base:")
    assert mut.scoped_verdict is not None
    assert mut.scoped_verdict["decision"] == "KEEP_BASE"
    assert mut.scoped_verdict["abstention_reason"] == "no_failures_observed"


def test_dual_lens_merge_with_decision_lines_and_score_free_rejections(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv(PROMPTFORGE_SCOPED_COMPOSER_ENV, "1")
    forge = _make_forge(tmp_path)
    seen_prompts: list[str] = []

    merged = (
        BASE_FRONTDOOR
        + "\n- Always verify command exit codes before summarizing.\n"
        + "- Preserve exact JSON key names required by downstream tools.\n"
    )

    def _stub(prompt: str) -> str:
        seen_prompts.append(prompt)
        if "LENS: INV" in prompt:
            return (
                "```markdown\n"
                + BASE_FRONTDOOR
                + "\n- Always verify command exit codes before summarizing.\n"
                + "```"
            )
        if "LENS: DOM" in prompt:
            return (
                "```markdown\n"
                + BASE_FRONTDOOR
                + "\n- Preserve exact JSON key names required by downstream tools.\n"
                + "```"
            )
        assert "MHS-13 composer" in prompt
        return (
            "DECISION: MERGE\n"
            "kept -> inv_exit_check -> trace_04_step_7_unchecked_rc(2)\n"
            "kept -> dom_json_keys -> trace_09_step_3_key_drift(1)\n"
            "dropped -> redundant_style -> not_grounded(0)\n"
            f"```markdown\n{merged}```"
        )

    monkeypatch.setattr(forge, "_invoke_claude", _stub)
    rejected = [
        {
            "target": "frontdoor.md",
            "reason": "regression",
            "summary": "removed tool schema check",
            "suite_deltas": {"math": -0.45},
        }
    ]
    mut = forge.propose_mutation(
        target_file="frontdoor.md",
        mutation_type="targeted_fix",
        failure_context="trace_04_step_7_unchecked_rc; trace_09_step_3_key_drift",
        rejected_records=rejected,
    )
    assert len(seen_prompts) == 3
    assert "LENS: INV" in seen_prompts[0]
    assert "LENS: DOM" in seen_prompts[1]
    # Score-free AP-53 rejection rendering must never leak numeric suite deltas.
    assert "-0.45" not in seen_prompts[0]
    assert "-0.45" not in seen_prompts[1]
    assert mut.safety_valid is True
    assert mut.scoped_verdict is not None
    assert mut.scoped_verdict["decision"] == "MERGE"
    assert len(mut.scoped_verdict["decision_lines"]) == 3
    assert "verify command exit codes" in mut.mutated_content
    assert "exact JSON key names" in mut.mutated_content


def test_retry_once_then_inherit_on_malformed_composer_output() -> None:
    calls = {"n": 0}

    def _stub(prompt: str) -> str:
        calls["n"] += 1
        if "LENS: INV" in prompt:
            return f"```markdown\n{BASE_FRONTDOOR}\n- Check return codes.\n```"
        if "LENS: DOM" in prompt:
            return "DECISION: KEEP_BASE"
        # Composer returns malformed output both times (no DECISION header / no evidence).
        return "I think this looks fine, let's keep going without structured output."

    verdict = run_scoped_propose_compose(
        invoke_fn=_stub,
        target_file="frontdoor.md",
        original_content=BASE_FRONTDOOR,
        evidence_context="trace_11_step_2_nonzero_rc",
    )
    # 1 INV + 1 DOM + 2 Composer attempts (initial + 1 retry)
    assert calls["n"] == 4
    assert verdict.decision == "KEEP_BASE"
    assert verdict.fell_back is True
    assert verdict.retry_count == 1
    assert verdict.content == BASE_FRONTDOOR
    assert "missing_composer_decision_header" in verdict.preflight_errors


def test_structural_preflight_catches_braces_trigger_and_missing_script(tmp_path: Path) -> None:
    orig = "# Skill\nTrigger: when building kernels\nRun scripts/ok.py\n"
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "ok.py").write_text("pass\n", encoding="utf-8")

    bad = "# Skill\nNo trigger line here {stray_var} and scripts/does_not_exist.py\n"
    errors = structural_preflight_validate(
        target_file="skills/kernel_skill.md",
        original_content=orig,
        candidate_content=bad,
        repo_root=tmp_path,
        is_skill_or_template=True,
    )
    assert any(e.startswith("unexpected_template_braces:") for e in errors)
    assert "missing_trigger_line" in errors
    assert "missing_referenced_script:scripts/does_not_exist.py" in errors


def test_mhs3_leakage_still_rejects_composed_prompt(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(PROMPTFORGE_SCOPED_COMPOSER_ENV, "1")
    forge = _make_forge(tmp_path)

    def _stub(prompt: str) -> str:
        if "LENS: INV" in prompt:
            return f"```markdown\n{BASE_FRONTDOOR}\n- Handle sentinel_eval_id_99 carefully.\n```"
        if "LENS: DOM" in prompt:
            return "DECISION: KEEP_BASE"
        return (
            "DECISION: ADOPT_INV\n"
            "kept -> inv_leak -> trace_01_step_1(1)\n"
            f"```markdown\n{BASE_FRONTDOOR}\n- Handle sentinel_eval_id_99 carefully.\n```"
        )

    monkeypatch.setattr(forge, "_invoke_claude", _stub)
    mut = forge.propose_mutation(
        target_file="frontdoor.md",
        mutation_type="targeted_fix",
        failure_context="trace_01_step_1",
    )
    assert mut.safety_valid is False
    assert "leak" in mut.safety_reason.lower()
    assert mut.mutated_content == BASE_FRONTDOOR


def test_code_mutation_scoped_composer_preserves_mhs8_screen_stamp(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv(PROMPTFORGE_SCOPED_COMPOSER_ENV, "1")
    monkeypatch.setenv(MUTATION_REQUIRE_SCREEN_ENV, "1")
    target = "src/tool_policy.py"
    original = (ROOT / target).read_text(encoding="utf-8")
    forge = _make_forge(tmp_path)

    def _stub(prompt: str) -> str:
        if "LENS: INV" in prompt:
            return f"```python\n{original}\nMHS13_TEST_CONST = 1\n```"
        if "LENS: DOM" in prompt:
            return "DECISION: KEEP_BASE"
        return (
            "DECISION: ADOPT_INV\n"
            "kept -> inv_const -> trace_02_step_4(1)\n"
            f"```python\n{original}\nMHS13_TEST_CONST = 1\n```"
        )

    monkeypatch.setattr(forge, "_invoke_claude", _stub)
    mut = forge.propose_code_mutation(
        target_file=target,
        mutation_type="targeted_fix",
        failure_context="trace_02_step_4_missing_const",
    )
    assert mut.safety_valid is True
    assert mut.syntax_valid is True
    assert mut.screen_stamp == code_mutation_screen_stamp(mut)
    assert mut.scoped_verdict is not None
    assert mut.scoped_verdict["decision"] == "ADOPT_INV"


def test_parse_decision_lines_rejects_ungrounded_kept_line() -> None:
    lines, errs = parse_decision_lines("kept -> edit_a -> no_evidence(0)\n")
    assert lines == []
    assert "decision_line_ungrounded:edit_a" in errs
    rendered = render_score_free_rejections(
        [{"target": "frontdoor.md", "summary": "bad edit", "reason": "regression"}]
    )
    assert "frontdoor.md" in rendered
