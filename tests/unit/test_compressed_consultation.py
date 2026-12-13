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


def test_fallback_preserves_incident_anchors_amid_repeated_logs():
    noise = "INFO b-4912 GET /health telemetry"
    incident = (
        "ERROR cs43-2-champ-qwentts GLIBC_2.42 missing --membind=2,3 "
        "in ToolOutput and _read_session_file"
    )
    context = "\n".join([noise] * 20 + [incident] + [noise] * 20)
    brief = parse_and_validate_brief("{}", context, "How do we fix this?")
    rendered = brief.render_for_architect(1200)
    for anchor in ("cs43-2-champ-qwentts", "GLIBC_2.42", "--membind=2,3", "ToolOutput", "_read_session_file"):
        assert anchor in rendered
    for section in ("Problem", "Question", "Identifiers", "Flags/paths", "Faults"):
        assert f"{section}:" in rendered
    assert len(brief.problem_statement) <= 240
    assert len(rendered) <= 1200


def test_prose_wrapped_json_and_section_budgets():
    brief = parse_and_validate_brief(
        'Here is the brief:\n```json\n{"problem_statement": "' + "x" * 5000 + '"}\n```',
        "ERROR ToolOutput failed --membind=2,3 on cs43-2-champ-qwentts",
        "Why?",
    )
    rendered = brief.render_for_architect(1200)
    for section in ("Question:", "Identifiers:", "Flags/paths:", "Faults:"):
        assert section in rendered
    assert len(rendered.splitlines()[0].removeprefix("Problem: ")) <= 320
    assert len(rendered) <= 1200
