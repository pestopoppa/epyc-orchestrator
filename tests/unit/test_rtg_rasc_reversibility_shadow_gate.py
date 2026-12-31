import json
import os

import pytest

from scripts.analysis.rasc_reversibility_replay import main
from src.graph.approval_gate import HaltReason
from src.routing.rasc_reversibility_gate import (
    ENV_RASC_SHADOW,
    classify_tool,
    evaluate_shadow,
    rasc_shadow_enabled,
)
from src.typed_decisions.effect_contracts import load_contracts


@pytest.mark.parametrize("value", [None, "0"])
def test_default_off_preserves_identity(value, monkeypatch):
    if value is None:
        monkeypatch.delenv(ENV_RASC_SHADOW, raising=False)
    else:
        monkeypatch.setenv(ENV_RASC_SHADOW, value)
    proposals = ["write_file", "absent_tool"]
    passed, events = evaluate_shadow("worker_fast", proposals)
    assert not rasc_shadow_enabled()
    assert passed is proposals
    assert events == ()


def test_real_contracts_shadow_only(monkeypatch):
    monkeypatch.setenv(ENV_RASC_SHADOW, "1")
    assert rasc_shadow_enabled()
    contracts = load_contracts()
    assert classify_tool("read_file", contracts) == "read-only"
    proposals = ["read_file", "write_file", "http_post", "web_research", "absent_tool"]
    passed, events = evaluate_shadow("worker_general", proposals)
    assert passed is proposals
    assert [(event.tool_name, event.effect_class) for event in events] == [
        ("write_file", "mutating"),
        ("http_post", "external_side_effect"),
        ("web_research", "unknown"),
        ("absent_tool", "unknown"),
    ]
    for event in events:
        assert event.from_role == "worker_general"
        assert event.to_role == "frontdoor"
        assert event.reason == HaltReason.DESTRUCTIVE_TOOL.value == "destructive_tool"
        assert event.shadow_only is True
        assert event.blocked is False


@pytest.mark.parametrize(
    "entry", [{}, {"reuse_allowed": True}, {"effect_class": "read_only"}, None]
)
def test_unclassified_contract_defers(entry):
    _, events = evaluate_shadow(
        "worker", ["test_tool"], contracts={"test_tool": entry}, enabled=True
    )
    assert events[0].effect_class == "unknown"


def test_irreversible_worker_coder_defers_to_coder_escalation():
    _, events = evaluate_shadow(
        "worker_coder", ["a"], contracts={"a": {"effect_class": "irreversible"}}, enabled=True
    )
    assert events[0].to_role == "coder_escalation"


@pytest.mark.parametrize("role", ["frontdoor", "coder_escalation", "architect_general", ""])
def test_non_worker_does_not_defer(role):
    proposals = ["write_file", "absent_tool"]
    passed, events = evaluate_shadow(role, proposals, enabled=True)
    assert passed is proposals
    assert events == ()


@pytest.mark.parametrize("source_option", ["--logs-dir", "--log-glob"])
def test_archive_replay(source_option, tmp_path, capsys, monkeypatch):
    newest = tmp_path / "new.jsonl"
    rows = [
        {
            "role": "worker_fast",
            "turns": [
                {"messages": [{"role": "assistant", "tool_calls": ["read_file", "write_file"]}]},
                {"role": "frontdoor", "tool_calls": ["http_post"]},
                {"tool_calls": [{"function": {"name": "absent_tool"}}]},
            ],
        },
        {"kind": "tool_call", "role": "worker", "tool": "write_file"},
        {"event_type": "tool_call", "data": {"role": "worker_general", "tool_name": "http_post"}},
        {"kind": "tool_call", "tool": "task_list"},
        {"role": "tool", "name": "write_file"},
    ]
    newest.write_text("\n".join(map(json.dumps, rows)) + "\n{partial\n")
    oldest = tmp_path / "old.jsonl"
    oldest.write_text('{"kind":"tool_call","role":"worker","tool":"write_file"}\n')
    os.utime(oldest, (1, 1))
    monkeypatch.setenv(ENV_RASC_SHADOW, "0")

    pattern = tmp_path if source_option == "--logs-dir" else tmp_path / "*.jsonl"
    assert main([source_option, str(pattern), "--max-files", "1"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["files_matched"] == 2
    assert receipt["files_scanned"] == [str(newest)]
    assert receipt["lines_scanned"] == len(rows) + 1
    assert receipt["malformed_lines"] == 1
    assert receipt["total_tool_calls"] == 7
    assert receipt["tool_calls_missing_role"] == 1
    assert receipt["worker_tool_calls"] == 5
    assert receipt["worker_non_read_or_unclassified_calls"] == 4
    assert receipt["worker_non_read_or_unclassified_share"] == pytest.approx(4 / 5)
    assert receipt["would_have_escalated_count"] == 4
    assert receipt["would_have_escalated_rate"] == pytest.approx(4 / 7)
    assert receipt["top_mutating_tools"] == [
        {"tool_name": "http_post", "count": 2},
        {"tool_name": "write_file", "count": 2},
    ]


def test_fixture_replay(capsys):
    assert main(["--fixture"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["source"] == "fixture"
    assert receipt["total_tool_calls"] == 3
    assert receipt["would_have_escalated_count"] == 1
    assert receipt["files_scanned"] == []


def test_archive_scan_stops_at_line_limit(tmp_path, capsys):
    path = tmp_path / "trace.jsonl"
    event = '{"kind":"tool_call","role":"worker","tool":"write_file"}\n'
    path.write_text(event * 3)
    assert main(["--logs-dir", str(tmp_path), "--max-lines", "2"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["lines_scanned"] == receipt["would_have_escalated_count"] == 2
