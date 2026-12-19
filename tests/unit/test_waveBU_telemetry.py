"""Wave BU-1: decision-model telemetry + schema-retry parse events."""
from unittest.mock import patch

from src.repl_environment import combined_ops, routing
from src.typed_decisions.predispatch_classifier import build_decision_model_telemetry


def test_telemetry_two_stage_disagreement():
    gate = {"decision_model_gate": {"role": "architect_general", "catalogues": [
        {"route_tier": "simple_worker", "confidence": 0.55, "abstention": "known"},
        {"route_tier": "architect_consult", "confidence": 0.9, "abstention": "known"}]}}
    t = build_decision_model_telemetry(gate, "r1")
    assert t["elephant_invoked"] and t["elephant_disagreed"]
    assert t["knowline_confidence"] == 0.55 and t["request_id"] == "r1"
    assert t["elephant_margin"] == 0.35 and t["escalation_reason"] == "elephant_tiebreak"


def test_telemetry_fail_open():
    assert build_decision_model_telemetry(None)["elephant_invoked"] is False
    assert build_decision_model_telemetry({"decision_model_gate": 5}) == {"request_id": None}
    t = build_decision_model_telemetry({"decision_model_fallback_reason": "busy"})
    assert t["escalation_reason"] == "busy"


def test_retry_logger_records_and_fails_open():
    for mod, src in ((routing, "repl_routing"), (combined_ops, "repl_combined_ops")):
        with patch("src.structured_output.parse_events.record_parse_event") as rec:
            mod._log_schema_retry(src, 1, 2, False, "bad")
        args, kw = rec.call_args
        assert args[1] == src and args[2] == "failed"
        assert kw["extra"] == {"attempt": 1, "max_retries": 2, "ok": False, "source": src}
        with patch("src.structured_output.parse_events.record_parse_event", side_effect=OSError):
            mod._log_schema_retry(src, 1, 2, True, None)
