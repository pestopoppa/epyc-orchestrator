"""Unit tests for DCP-13 delegation hand-off fidelity (src/routing/delegation_handoff_fidelity.py)."""

from __future__ import annotations

import hashlib

import pytest

from src.routing.delegation_handoff_fidelity import (
    FidelityReport,
    HandoffFacts,
    HandoffPacket,
    check_handoff_fidelity,
    detect_truncation,
    extract_handoff_facts,
    parse_report_handle,
    report_digest,
    validate_handoff_packet,
)

ARCH_BRIEF = """\
Task: fix the delegation early-return path.
DECISION: return the full report on D|Approved instead of the handle.
- Decision: keep `_store_report_handle` persisting the handle.
Constraint: no new inference calls.
- You MUST NOT change the synthesis prompt.
- NEVER drop report bytes on timeout.
Files: src/api/routes/chat_delegation.py:203-220 and src/orchestration/delegation_reports.py
Touch `_compress_report_for_loop` and call worker_summarize() only when needed.
See DelegationConfig.trace_enabled for logging.
"""


def _handle_text(report: str, rid: str = "r1", summary: str = "short summary") -> str:
    d = report_digest(report)
    return f"[REPORT_HANDLE id={rid} chars={d['chars']} sha16={d['sha16']}]\nSummary:\n{summary}"


# ── extraction ───────────────────────────────────────────────────────────


class TestExtraction:
    def test_decisions(self):
        f = extract_handoff_facts(ARCH_BRIEF)
        assert "return the full report on D|Approved instead of the handle." in f.decisions
        assert "keep `_store_report_handle` persisting the handle." in f.decisions

    def test_verdict_line_is_decision(self):
        f = extract_handoff_facts("preamble\nD|Approved, ship it\n")
        assert "D|Approved, ship it" in f.decisions

    def test_constraints_label_and_keywords(self):
        f = extract_handoff_facts(ARCH_BRIEF)
        assert "no new inference calls." in f.constraints
        assert "You MUST NOT change the synthesis prompt." in f.constraints
        assert "NEVER drop report bytes on timeout." in f.constraints

    def test_constraint_not_duplicated_from_label(self):
        f = extract_handoff_facts("Constraint: you MUST keep tests green\n")
        assert f.constraints == ("you MUST keep tests green",)

    def test_lowercase_must_is_not_constraint(self):
        assert extract_handoff_facts("we must think about it").constraints == ()

    def test_file_pointers_with_line_ranges(self):
        f = extract_handoff_facts(ARCH_BRIEF)
        assert "src/api/routes/chat_delegation.py:203-220" in f.file_pointers
        assert "src/orchestration/delegation_reports.py" in f.file_pointers

    def test_file_pointer_single_line_and_relative(self):
        f = extract_handoff_facts("see ./tools/run.sh:12 and environment.py:543.")
        assert "./tools/run.sh:12" in f.file_pointers
        assert "environment.py:543" in f.file_pointers

    def test_url_like_without_extension_ignored(self):
        assert extract_handoff_facts("go to src/routing now").file_pointers == ()

    def test_symbols(self):
        f = extract_handoff_facts(ARCH_BRIEF)
        assert "_compress_report_for_loop" in f.symbol_pointers
        assert "_store_report_handle" in f.symbol_pointers
        assert "worker_summarize" in f.symbol_pointers
        assert "DelegationConfig.trace_enabled" in f.symbol_pointers

    def test_backticked_file_not_symbol(self):
        f = extract_handoff_facts("edit `src/x.py` and `foo.bar()`")
        assert "src/x.py" in f.file_pointers
        assert "foo.bar" in f.symbol_pointers
        assert all("x.py" not in s for s in f.symbol_pointers)

    def test_backticked_non_identifier_ignored(self):
        assert extract_handoff_facts("run `pytest -q tests`").symbol_pointers == ()

    def test_empty_and_none(self):
        assert extract_handoff_facts("").total == 0
        assert extract_handoff_facts(None).total == 0  # type: ignore[arg-type]

    def test_dedupe_preserves_order(self):
        f = extract_handoff_facts("`a_b` then `c_d` then `a_b`")
        assert f.symbol_pointers == ("a_b", "c_d")

    def test_as_dict_and_total(self):
        f = HandoffFacts(decisions=("x",), file_pointers=("a.py", "b.py"))
        assert f.total == 3
        assert f.as_dict()["file_pointers"] == ["a.py", "b.py"]


# ── handles / digests ────────────────────────────────────────────────────


class TestHandles:
    def test_digest_matches_store_report_formula(self):
        text = "  full report body  "
        d = report_digest(text)
        assert d["chars"] == str(len("full report body"))
        assert d["sha16"] == hashlib.sha256(b"full report body").hexdigest()[:16]

    def test_parse_handle(self):
        h = parse_report_handle("[REPORT_HANDLE id=abc chars=42 sha16=0123456789abcdef]\nSummary:\nx")
        assert h == {"id": "abc", "chars": "42", "sha16": "0123456789abcdef"}

    def test_parse_handle_absent(self):
        assert parse_report_handle("no handle here") is None
        assert parse_report_handle("") is None


# ── truncation ───────────────────────────────────────────────────────────


class TestTruncation:
    def test_identical_no_issues(self):
        assert detect_truncation("Hello world.", "Hello world.") == []

    def test_prefix_truncation(self):
        codes = {i.code for i in detect_truncation("Alpha beta gamma delta.", "Alpha beta ga")}
        assert "silent_prefix_truncation" in codes

    @pytest.mark.parametrize(
        "suffix",
        ["[truncated]", "[... truncated 300 chars]", "<truncated>", "...", "…", "... (120 more chars)"],
    )
    def test_markers(self, suffix):
        codes = {i.code for i in detect_truncation("A complete answer.", f"A complete {suffix}")}
        assert "truncation_marker" in codes

    def test_marker_in_source_not_flagged(self):
        src = "Log tail: [truncated] by upstream."
        assert all(i.code != "truncation_marker" for i in detect_truncation(src, src))

    def test_mid_sentence_warning(self):
        issues = detect_truncation("The fix is complete and tested.", "Rewritten: the fix is comp")
        assert [i.code for i in issues] == ["mid_sentence_end"]
        assert issues[0].severity == "warning"

    def test_empty_delivered(self):
        assert detect_truncation("x.", "   ")[0].code == "empty_handoff"
        assert detect_truncation("", "") == []


# ── end-to-end fidelity ──────────────────────────────────────────────────


class TestCheckFidelity:
    def test_verbatim_passes(self):
        r = check_handoff_fidelity(ARCH_BRIEF, ARCH_BRIEF)
        assert isinstance(r, FidelityReport)
        assert r.ok and r.preserved_fraction == 1.0 and not r.truncated
        assert r.missing == {}

    def test_reformatted_whitespace_and_bold_still_passes(self):
        src = "DECISION: use plan B\nConstraint: keep API stable\n"
        dst = "**Decision**: use   plan B.\n* constraint -  Keep API stable\n"
        r = check_handoff_fidelity(src, dst)
        assert r.ok, r.as_dict()

    def test_lost_decision_and_constraint(self):
        dst = ARCH_BRIEF.replace("DECISION: return the full report on D|Approved instead of the handle.\n", "")
        dst = dst.replace("- NEVER drop report bytes on timeout.\n", "")
        r = check_handoff_fidelity(ARCH_BRIEF, dst)
        assert not r.ok
        codes = [i.code for i in r.errors]
        assert "decision_lost" in codes and "constraint_lost" in codes
        assert r.preserved_fraction < 1.0

    def test_line_anchor_loss_is_file_pointer_loss(self):
        dst = ARCH_BRIEF.replace(":203-220", "")
        r = check_handoff_fidelity(ARCH_BRIEF, dst)
        assert r.missing["file_pointers"] == ["src/api/routes/chat_delegation.py:203-220"]

    def test_symbol_loss(self):
        dst = ARCH_BRIEF.replace("`_compress_report_for_loop`", "the compressor")
        r = check_handoff_fidelity(ARCH_BRIEF, dst)
        assert "_compress_report_for_loop" in r.missing["symbol_pointers"]

    def test_symbol_prefix_does_not_count_as_preserved(self):
        r = check_handoff_fidelity("call `foo_bar`.", "call foo_barbaz.")
        assert r.missing["symbol_pointers"] == ["foo_bar"]

    def test_silent_prefix_truncation_flagged(self):
        r = check_handoff_fidelity(ARCH_BRIEF, ARCH_BRIEF[: len(ARCH_BRIEF) // 2])
        assert r.truncated and not r.ok
        assert any(i.code == "silent_prefix_truncation" for i in r.issues)

    def test_required_facts_merged(self):
        req = HandoffFacts(symbol_pointers=("fetch_report",))
        r = check_handoff_fidelity("plain text.", "plain text.", required=req)
        assert r.missing == {"symbol_pointers": ["fetch_report"]}
        assert r.source_facts.total == 1

    def test_handle_only_user_return_is_error(self):
        report = "Full specialist report.\nDECISION: adopt approach X.\n"
        delivered = _handle_text(report, summary="adopt approach X")
        r = check_handoff_fidelity(report, delivered, user_facing=True)
        assert r.handle_only
        codes = {i.code for i in r.errors}
        assert "handle_only_user_return" in codes
        assert "handle_digest_mismatch" not in codes

    def test_handle_only_internal_is_allowed_when_facts_survive(self):
        report = "Full specialist report."
        r = check_handoff_fidelity(report, _handle_text(report, summary="Full specialist report."))
        assert r.ok and not r.handle_only

    def test_handle_with_full_report_user_facing_ok(self):
        report = "Full specialist report.\nDECISION: adopt X.\n"
        delivered = _handle_text(report, summary="s") + "\n\n" + report
        r = check_handoff_fidelity(report, delivered, user_facing=True)
        assert not r.handle_only
        assert r.ok, r.as_dict()

    def test_handle_digest_mismatch(self):
        report = "Full specialist report."
        delivered = _handle_text("a different report") + "\n" + report
        r = check_handoff_fidelity(report, delivered)
        assert any(i.code == "handle_digest_mismatch" and i.item == "r1" for i in r.errors)

    def test_low_char_ratio_warning_only(self):
        src = "Plain prose. " * 50
        r = check_handoff_fidelity(src, "Plain prose.", min_char_ratio=0.5)
        assert any(i.code == "low_char_ratio" and i.severity == "warning" for i in r.issues)
        assert r.char_ratio < 0.5

    def test_no_ratio_warning_by_default(self):
        src = "Plain prose. " * 50
        r = check_handoff_fidelity(src, "Plain prose.")
        assert all(i.code != "low_char_ratio" for i in r.issues)

    def test_empty_source(self):
        r = check_handoff_fidelity("", "anything.")
        assert r.ok and r.preserved_fraction == 1.0 and r.char_ratio == 1.0

    def test_as_dict_serialisable(self):
        import json

        r = check_handoff_fidelity(ARCH_BRIEF, "nothing.")
        d = r.as_dict()
        json.dumps(d)
        assert d["ok"] is False
        assert set(d["missing"]) <= {"decisions", "constraints", "file_pointers", "symbol_pointers"}


# ── packet validation ────────────────────────────────────────────────────


class TestPacket:
    def _pkt(self, **kw):
        base = dict(
            source_role="architect_general",
            target_role="coder_escalation",
            brief=ARCH_BRIEF,
            decisions=("keep `_store_report_handle` persisting the handle.",),
            constraints=("no new inference calls",),
            file_pointers=("src/api/routes/chat_delegation.py:203-220",),
            symbol_pointers=("worker_summarize",),
        )
        base.update(kw)
        return HandoffPacket(**base)

    def test_valid_packet(self):
        assert validate_handoff_packet(self._pkt()) == []

    def test_missing_roles_and_brief(self):
        codes = {i.code for i in validate_handoff_packet(self._pkt(source_role=" ", target_role="", brief=""))}
        assert codes == {"missing_source_role", "missing_target_role", "empty_brief"}

    def test_declared_items_absent_from_brief(self):
        pkt = self._pkt(
            decisions=("ship plan Z",),
            constraints=("MUST use GPU",),
            file_pointers=("src/nope.py:1",),
            symbol_pointers=("ghost_fn",),
        )
        codes = sorted(i.code for i in validate_handoff_packet(pkt))
        assert codes == [
            "constraint_not_in_brief",
            "decision_not_in_brief",
            "file_not_in_brief",
            "symbol_not_in_brief",
        ]

    def test_user_facing_handle_rejected(self):
        pkt = self._pkt(brief=_handle_text("x"), decisions=(), constraints=(), file_pointers=(), symbol_pointers=(), user_facing=True)
        assert [i.code for i in validate_handoff_packet(pkt)] == ["handle_in_user_facing"]

    def test_internal_handle_allowed(self):
        pkt = self._pkt(brief=_handle_text("x"), decisions=(), constraints=(), file_pointers=(), symbol_pointers=())
        assert validate_handoff_packet(pkt) == []


def test_live_caller_chat_delegation_invokes_fidelity_audit(monkeypatch, caplog):
    import logging

    from src.api.routes import chat_delegation as cd

    src = "Decision: use `Foo.bar()` in src/a/b.py\n" + "x " * 200
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_FIDELITY_AUDIT", raising=False)
    with caplog.at_level(logging.WARNING):
        out = cd._audit_delegation_fidelity(src, "short", "coder")
    assert out is not None and out["ok"] is False
    assert "fidelity issue" in caplog.text
    assert cd._audit_delegation_fidelity(src, src, "coder") is None
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_FIDELITY_AUDIT", "0")
    assert cd._audit_delegation_fidelity(src, "short", "coder") is None
