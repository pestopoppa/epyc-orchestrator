import json

from src.proactive_delegation.compressed_consultation import (
    StructuredConsultationBrief,
    build_distillation_prompt,
    extract_fallback_anchors,
    parse_and_validate_brief,
    should_escalate_to_tier3,
)


def test_prompt_contains_schema_and_inputs():
    prompt = build_distillation_prompt("context", "question", 123)
    for value in ("ONLY", "verbatim_identifiers", "verbatim_flags_and_paths", "123", "context", "question"):
        assert value in prompt


def test_json_and_fenced_parsing():
    data = {"problem_statement": "Broken", "verbatim_identifiers": ["foo", "foo"],
            "verbatim_flags_and_paths": [], "verbatim_fault_lines": [],
            "question_for_architect": "Why?"}
    for output in (json.dumps(data), f"```json\n{json.dumps(data)}\n```"):
        brief = parse_and_validate_brief(output, "", "")
        assert brief.problem_statement == "Broken"
        assert brief.verbatim_identifiers == ["foo"]
        assert brief.to_dict()["question_for_architect"] == "Why?"


def test_malformed_and_backfill():
    context = "cs43-2-champ-qwentts: numactl --membind=2,3\nERROR: GLIBC_2.42 missing"
    for output in ("not json", '{"problem_statement":"broken"}'):
        brief = parse_and_validate_brief(output, context, "What now?")
        assert "cs43-2-champ-qwentts" in brief.verbatim_identifiers
        assert "GLIBC_2.42" in brief.verbatim_identifiers
        assert "--membind=2,3" in brief.verbatim_flags_and_paths
        assert "ERROR: GLIBC_2.42 missing" in brief.verbatim_fault_lines
        assert "--membind=2,3" in brief.backfilled_anchors


def test_extraction_and_bounds():
    anchors = extract_fallback_anchors("/etc/test.yaml -np 4 FOO=bar commit abc1234\nexit code 1")
    assert {"/etc/test.yaml", "-np 4", "FOO=bar"} <= set(anchors["verbatim_flags_and_paths"])
    assert "abc1234" in anchors["verbatim_identifiers"]
    brief = parse_and_validate_brief("{}", "x" * 5000, "Why?", 42)
    for limit in (0, 1, 42, 1200):
        assert len(brief.render_for_architect(limit)) <= limit


def test_escalation():
    brief = StructuredConsultationBrief()
    assert should_escalate_to_tier3(brief)
    assert should_escalate_to_tier3(brief, "Unsure how to resolve this")
    assert should_escalate_to_tier3(brief, "Solved", 0.4)
    assert not should_escalate_to_tier3(brief, "Solved by restarting", 0.9)
