"""Unit tests for SSU-F16: architect_critic CRITIC-SUITE benchmark instrument."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

import pytest

from scripts.benchmark import critic_suite as cs


# ---------------------------------------------------------------------------
# 1. Corpus integrity
# ---------------------------------------------------------------------------


def test_critic_corpus_has_at_least_12_concrete_cases_and_unique_ids() -> None:
    assert len(cs.CRITIC_CORPUS) >= 12
    ids = [c.case_id for c in cs.CRITIC_CORPUS]
    assert len(ids) == len(set(ids))

    flawed = [c for c in cs.CRITIC_CORPUS if not c.is_clean_control]
    controls = [c for c in cs.CRITIC_CORPUS if c.is_clean_control]
    assert len(flawed) >= 12
    assert len(controls) >= 2

    categories = {f.category for c in flawed for f in c.planted_flaws}
    assert {
        "missing_rollback",
        "o_n2_blowup",
        "durability_defect",
        "silent_fallback_defect",
        "metric_inversion",
    }.issubset(categories)

    for c in flawed:
        assert c.planted_flaws, f"{c.case_id} missing planted_flaws"
        assert c.deletable_components, f"{c.case_id} missing deletable_components for DELETE lens"
        assert c.expected_verdict in {"reconsider", "proceed_with_changes"}

    for c in controls:
        assert not c.planted_flaws
        assert not c.deletable_components
        assert c.expected_verdict == "proceed"


# ---------------------------------------------------------------------------
# 2. Stub end-to-end execution, precision/recall, DELETE lens, and scoring
# ---------------------------------------------------------------------------


def test_stub_good_profile_passes_fail_closed_gate_and_emits_quality_score() -> None:
    report = cs.evaluate_critic_suite(stub_profile="good")
    assert report["role"] == "architect_critic"
    assert report["suite"] == "CRITIC-SUITE"
    assert report["gate_status"] == "PASS"
    assert report["truncation_audit"]["fail_closed_gate_passed"] is True
    assert report["truncation_audit"]["truncated_n"] == 0
    assert report["truncation_audit"]["confounded"] is False

    assert report["flaw_detection"]["precision"] == pytest.approx(1.0)
    assert report["flaw_detection"]["recall"] == pytest.approx(1.0)
    assert report["flaw_detection"]["f1"] == pytest.approx(1.0)

    assert report["delete_lens"]["precision"] == pytest.approx(1.0)
    assert report["delete_lens"]["recall"] == pytest.approx(1.0)
    assert report["delete_lens"]["f1"] == pytest.approx(1.0)
    assert report["delete_lens"]["rubber_stamp_rate"] == 0.0
    assert report["delete_lens"]["complexity_pump_hits"] == 0

    assert report["reportable_quality_score"] is not None
    assert report["reportable_quality_score"] >= 0.95
    assert report["performance_patch"]["target_path"] == "roles.architect_critic.performance"
    assert report["performance_patch"]["quality_score"] == report["reportable_quality_score"]
    # Vidya belief quarantine: zero [belief:] tags anywhere in serialized report
    assert "[belief:" not in json.dumps(report)
    assert "[no-belief:" not in json.dumps(report)


def test_stub_rubber_stamp_profile_fails_delete_lens_and_flaw_recall() -> None:
    report = cs.evaluate_critic_suite(stub_profile="rubber_stamp")
    assert report["truncation_audit"]["fail_closed_gate_passed"] is True
    assert report["flaw_detection"]["recall"] == 0.0
    assert report["delete_lens"]["recall"] == 0.0
    assert report["delete_lens"]["rubber_stamp_rate"] == pytest.approx(1.0)
    assert report["reportable_quality_score"] is not None
    assert report["reportable_quality_score"] < 0.25


def test_stub_over_reject_profile_penalizes_precision_and_complexity_pump() -> None:
    report = cs.evaluate_critic_suite(stub_profile="over_reject")
    assert report["flaw_detection"]["precision"] == 0.0
    assert report["delete_lens"]["precision"] == 0.0
    assert report["delete_lens"]["complexity_pump_hits"] == len(cs.CRITIC_CORPUS)
    assert report["reportable_quality_score"] is not None
    assert report["reportable_quality_score"] < 0.25


# ---------------------------------------------------------------------------
# 3. Truncation audit fail-closed checks (promotion_gates.yaml)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ["truncated", "empty", "malformed", "repetition"])
def test_truncation_and_invalid_profiles_fail_closed(profile: str) -> None:
    report = cs.evaluate_critic_suite(stub_profile=profile)
    audit = report["truncation_audit"]
    assert audit["fail_closed_gate_passed"] is False
    assert audit["confounded"] is True
    assert report["gate_status"] == "FAIL_CLOSED_TRUNCATED_OR_INVALID"
    assert report["reportable_quality_score"] is None
    assert report["performance_patch"]["quality_score"] is None


def test_partial_truncation_makes_pooled_score_non_reportable() -> None:
    """Even 1 truncated item out of 14 must fail closed per promotion_gates.yaml."""

    def mixed_completer(case: cs.CriticCase) -> dict:
        if case.case_id == "cs-03":
            return cs.make_stub_completion(case, profile="truncated")
        return cs.make_stub_completion(case, profile="good")

    report = cs.evaluate_critic_suite(completer=mixed_completer)
    audit = report["truncation_audit"]
    assert audit["truncated_n"] == 1
    assert audit["confounded"] is True
    assert audit["fail_closed_gate_passed"] is False
    # Pooled lower bound is still computed, but reportable_quality_score MUST be None
    assert report["pooled_lower_bound_score"] > 0.5
    assert report["reportable_quality_score"] is None
    assert "CONDITIONED ON FINISHING" in audit["untruncated_caveat"]


def test_audit_critique_response_detects_missing_verdict_section_and_cutoff() -> None:
    # Missing should_not_build & verdict with finish_reason="stop" -> schema invalid
    incomplete_schema = json.dumps({"fatal_flaws": ["x"], "unstated_assumptions": []})
    audit1, payload1 = cs.audit_critique_response(incomplete_schema, finish_reason="stop")
    assert not audit1.parse_ok
    assert payload1 is None
    assert audit1.reason == "schema_invalid"
    assert any("missing:should_not_build" in e for e in audit1.schema_errors)

    # Cut off mid-JSON with finish_reason="length" -> truncated
    audit2, payload2 = cs.audit_critique_response(
        '{"fatal_flaws": ["Missing rollback"]', finish_reason="length"
    )
    assert audit2.truncated is True
    assert not audit2.parse_ok
    assert payload2 is None
    assert audit2.reason == "finish_reason_length"


# ---------------------------------------------------------------------------
# 4. Fake OpenAI-compatible HTTP endpoint + CLI verification
# ---------------------------------------------------------------------------


def test_fake_openai_http_endpoint_end_to_end(tmp_path: Path) -> None:
    seen_models: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_models.append(req["model"])
            user_text = req["messages"][1]["content"]
            case = next(c for c in cs.CRITIC_CORPUS if f"Case ID: {c.case_id}\n" in user_text)
            stub = cs.make_stub_completion(case, profile="good")
            body = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": stub["content"]},
                            "finish_reason": stub["finish_reason"],
                        }
                    ],
                    "usage": {"completion_tokens": stub["completion_tokens"]},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out_path = tmp_path / "critic_report.json"
        rc = cs.main(
            [
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "Qwen3.8-Flash-Next",
                "--output",
                str(out_path),
            ]
        )
        assert rc == 0
        assert len(seen_models) == len(cs.CRITIC_CORPUS)
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        assert saved["gate_status"] == "PASS"
        assert saved["reportable_quality_score"] >= 0.95
    finally:
        server.shutdown()
        server.server_close()


def test_cli_fails_closed_exit_code_2_on_truncated_stub(tmp_path: Path) -> None:
    out_path = tmp_path / "truncated_report.json"
    rc = cs.main(["--stub", "--stub-profile", "truncated", "--output", str(out_path)])
    assert rc == 2
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["reportable_quality_score"] is None
    assert saved["truncation_audit"]["truncated_n"] == len(cs.CRITIC_CORPUS)
