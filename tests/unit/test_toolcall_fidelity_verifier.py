"""Unit tests for clean-room toolcall_fidelity_verifier (TOOLCALL-K2VV-EXACTO-GATE-1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

_EVAL_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "eval"
if str(_EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_EVAL_SCRIPTS))

import toolcall_fidelity_verifier as tv  # noqa: E402


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_clock",
            "description": "Zero-arg tool with explicit empty {} schema",
            "parameters": {},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ping_status",
            "description": "Zero-arg tool with omitted parameters key",
        },
    },
    {
        "type": "function",
        "function": {
            "name": "empty_props_tool",
            "description": "Zero-arg tool with empty properties dict",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def _make_response(finish_reason: str, tool_calls: list[dict] | None = None) -> dict:
    msg: dict = {"role": "assistant", "content": None}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": msg}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
    }


def _tc(name: str, arguments: object, tc_id: str = "call_1") -> dict:
    return {
        "id": tc_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


# ---- 1. JSON validity (malformed, truncated, non-standard, non-object) ----------------


@pytest.mark.parametrize(
    "bad_args",
    [
        '{"path": "/etc/hosts',  # truncated JSON
        '{"path": "/etc/hosts",}',  # trailing comma
        "",  # empty string
        "   ",  # whitespace only
        '{"path": "a.py"} trailing',  # trailing garbage
        '{"path": "a.py", "limit": NaN}',  # non-standard NaN
        '{"path": "a.py", "limit": Infinity}',  # non-standard Infinity
        None,  # null arguments
        12345,  # integer instead of JSON string/dict
    ],
)
def test_malformed_and_truncated_json_rejected(bad_args):
    res = tv.validate_tool_call(_tc("read_file", bad_args), SAMPLE_TOOLS)
    assert res.valid_name is True
    assert res.valid_json is False
    assert res.schema_match is False
    assert res.fully_valid is False
    assert res.error_category == "invalid_json"


@pytest.mark.parametrize("non_object_json", ["[1, 2, 3]", '"just a string"', "42", "true", "null"])
def test_valid_json_non_object_arguments_rejected(non_object_json):
    res = tv.validate_tool_call(_tc("read_file", non_object_json), SAMPLE_TOOLS)
    assert res.valid_name is True
    assert res.valid_json is True
    assert res.is_json_object is False
    assert res.schema_match is False
    assert res.fully_valid is False
    assert res.error_category == "non_object_arguments"


# ---- 2. Input-tool membership (wrong / hallucinated / leaked SERVER_TOOLS) -----------


def test_unknown_tool_name_rejected_even_with_valid_json():
    res = tv.validate_tool_call(
        _tc("delete_everything", '{"path": "/tmp/a"}'),
        SAMPLE_TOOLS,
    )
    assert res.valid_json is True
    assert res.is_json_object is True
    assert res.valid_name is False
    assert res.schema_match is False
    assert res.server_tool_leak is False
    assert res.fully_valid is False
    assert res.error_category == "unknown_tool_name"


def test_missing_tool_name_rejected():
    res = tv.validate_tool_call(_tc("", "{}"), SAMPLE_TOOLS)
    assert res.valid_name is False
    assert res.error_category == "unknown_tool_name"


@pytest.mark.parametrize("server_tool", ["list_tools", "search_tools", "describe_tool"])
def test_leaked_orchestrator_server_tool_flagged(server_tool):
    res = tv.validate_tool_call(_tc(server_tool, "{}"), SAMPLE_TOOLS)
    assert res.valid_name is False
    assert res.server_tool_leak is True
    assert res.error_category == "unknown_tool_name"


# ---- 3. Zero-arg `{}` schemas & JSON Schema compliance -------------------------------


def test_zero_arg_empty_dict_schema_passes():
    # Regression guard for K2VV's `if not schema: return False` bug on `{}`.
    res = tv.validate_tool_call(_tc("get_clock", "{}"), SAMPLE_TOOLS)
    assert res.valid_json is True
    assert res.is_json_object is True
    assert res.valid_name is True
    assert res.zero_arg_schema is True
    assert res.schema_match is True
    assert res.fully_valid is True
    assert res.error_category is None


def test_zero_arg_omitted_parameters_schema_passes():
    res = tv.validate_tool_call(_tc("ping_status", "{}"), SAMPLE_TOOLS)
    assert res.valid_name is True
    assert res.zero_arg_schema is True
    assert res.schema_match is True
    assert res.fully_valid is True


def test_zero_arg_empty_properties_schema_validates_additional_properties():
    ok = tv.validate_tool_call(_tc("empty_props_tool", "{}"), SAMPLE_TOOLS)
    assert ok.zero_arg_schema is True
    assert ok.schema_match is True

    bad = tv.validate_tool_call(_tc("empty_props_tool", '{"extra": 1}'), SAMPLE_TOOLS)
    assert bad.valid_json is True
    assert bad.valid_name is True
    assert bad.schema_match is False
    assert bad.error_category == "schema_mismatch"


def test_strict_empty_schema_option_rejects_unexpected_keys_on_empty_dict_schema():
    # Standard JSON Schema allows any object against `{}`; strict_empty_schema rejects extra keys.
    permissive = tv.validate_tool_call(
        _tc("get_clock", '{"unexpected": 1}'), SAMPLE_TOOLS, strict_empty_schema=False
    )
    assert permissive.schema_match is True

    strict_bad = tv.validate_tool_call(
        _tc("get_clock", '{"unexpected": 1}'), SAMPLE_TOOLS, strict_empty_schema=True
    )
    assert strict_bad.schema_match is False
    assert strict_bad.error_category == "schema_mismatch"

    strict_ok = tv.validate_tool_call(
        _tc("get_clock", "{}"), SAMPLE_TOOLS, strict_empty_schema=True
    )
    assert strict_ok.schema_match is True


def test_schema_validation_pass_and_violations():
    ok = tv.validate_tool_call(_tc("read_file", '{"path": "a.py", "limit": 10}'), SAMPLE_TOOLS)
    assert ok.fully_valid is True
    assert ok.zero_arg_schema is False

    missing_req = tv.validate_tool_call(_tc("read_file", '{"limit": 10}'), SAMPLE_TOOLS)
    assert missing_req.valid_json is True
    assert missing_req.valid_name is True
    assert missing_req.schema_match is False
    assert missing_req.error_category == "schema_mismatch"

    wrong_type = tv.validate_tool_call(_tc("read_file", '{"path": "a.py", "limit": "ten"}'), SAMPLE_TOOLS)
    assert wrong_type.schema_match is False
    assert wrong_type.error_category == "schema_mismatch"

    extra_prop = tv.validate_tool_call(_tc("read_file", '{"path": "a.py", "bogus": true}'), SAMPLE_TOOLS)
    assert extra_prop.schema_match is False
    assert extra_prop.error_category == "schema_mismatch"


def test_arg_leak_markup_detected_and_empty_tool_calls_tracked_separately():
    leaked = tv.validate_tool_call(
        _tc("read_file", '{"path": "a.py</parameter><function=bash>"}'),
        SAMPLE_TOOLS,
    )
    assert leaked.valid_json is True
    assert leaked.valid_name is True
    assert leaked.schema_match is True
    assert leaked.arg_leak_detected is True
    assert "</parameter>" in leaked.arg_leak_markers
    assert "<function=" in leaked.arg_leak_markers
    assert leaked.fully_valid is False

    empty_eval = tv.evaluate_response(
        "req-empty-tc",
        SAMPLE_TOOLS,
        _make_response("tool_calls", []),
    )
    assert empty_eval.tool_call_triggered is True
    assert empty_eval.empty_tool_calls is True
    assert empty_eval.all_calls_valid is False

    summary = tv.summarize_evaluations([empty_eval])
    assert summary.empty_tool_calls_requests == 1
    assert summary.finish_tool_calls_requests == 1
    assert summary.successful_tool_call_requests == 0
    assert summary.request_schema_accuracy == 0.0


# ---- 4. Bounded retries & ETR-1 infra_failed accounting ------------------------------


def test_bounded_retries_succeeds_after_transient_503():
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(503, text="overloaded", headers={"Retry-After": "1.5"})
        return httpx.Response(
            200,
            json=_make_response("tool_calls", [_tc("get_clock", "{}")]),
        )

    transport = httpx.MockTransport(handler)
    endpoint = tv.parse_base_url("http://127.0.0.1:8080/v1")
    policy = tv.RetryPolicy(max_retries=3, initial_backoff_s=0.25, max_backoff_s=2.0)

    with httpx.Client(transport=transport) as client:
        evals = tv.run_live_verification(
            [{"request_id": "r1", "messages": [{"role": "user", "content": "time?"}], "tools": SAMPLE_TOOLS}],
            endpoint,
            retry_policy=policy,
            client=client,
            sleep_fn=sleeps.append,
        )

    assert calls["n"] == 3
    assert sleeps == [1.5, 1.5]
    assert len(evals) == 1
    assert evals[0].status == "ok"
    assert evals[0].attempts == 3
    assert evals[0].all_calls_valid is True


def test_bounded_retries_exhausted_never_loops_infinitely_and_records_infra_failed():
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, text="rate limited")

    transport = httpx.MockTransport(handler)
    endpoint = tv.parse_base_url("http://127.0.0.1:8080/v1")
    policy = tv.RetryPolicy(max_retries=2, initial_backoff_s=0.5, max_backoff_s=1.0)

    with httpx.Client(transport=transport) as client:
        evals = tv.run_live_verification(
            [{"request_id": "r-fail", "messages": [{"role": "user", "content": "hi"}], "tools": SAMPLE_TOOLS}],
            endpoint,
            retry_policy=policy,
            client=client,
            sleep_fn=sleeps.append,
        )

    # Strictly 1 initial + 2 retries = 3 total attempts.
    assert calls["n"] == 3
    assert sleeps == [0.5, 1.0]
    assert evals[0].status == "infra_failed"
    assert evals[0].attempts == 3
    assert "bounded retries exhausted (3/3)" in (evals[0].error_detail or "")

    summary = tv.summarize_evaluations(evals, endpoint=endpoint)
    assert summary.total_requests == 1
    assert summary.completed_requests == 0
    assert summary.infra_failed_count == 1
    assert summary.tool_call_propensity is None


def test_non_retryable_422_fails_immediately_on_first_attempt():
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(422, text="unprocessable entity")

    transport = httpx.MockTransport(handler)
    endpoint = tv.parse_base_url("http://127.0.0.1:8000/v1")
    policy = tv.RetryPolicy(max_retries=5)

    with httpx.Client(transport=transport) as client:
        evals = tv.run_live_verification(
            [{"request_id": "r422", "messages": [{"role": "user", "content": "hi"}], "tools": SAMPLE_TOOLS}],
            endpoint,
            retry_policy=policy,
            client=client,
            sleep_fn=sleeps.append,
        )

    assert calls["n"] == 1
    assert sleeps == []
    assert evals[0].status == "infra_failed"
    assert "non-retryable HTTP error" in (evals[0].error_detail or "")


# ---- 5. Tool-calling propensity drift & paired K2VV tool_call_f1 ---------------------


def _fixture_eval(req_id: str, triggered: bool, tool_name: str = "get_clock", args: str = "{}") -> tv.RequestEvaluation:
    resp = (
        _make_response("tool_calls", [_tc(tool_name, args)])
        if triggered
        else _make_response("stop", None)
    )
    return tv.evaluate_response(req_id, SAMPLE_TOOLS, resp)


def test_propensity_drift_within_band_and_perfect_f1():
    ref = [_fixture_eval(f"q{i}", i < 5) for i in range(10)]
    cand = [_fixture_eval(f"q{i}", i < 5) for i in range(10)]
    drift = tv.compare_propensity_and_f1(cand, ref, min_f1=0.80)

    assert drift.reference_propensity == pytest.approx(0.5)
    assert drift.candidate_propensity == pytest.approx(0.5)
    assert drift.propensity_delta == pytest.approx(0.0)
    assert drift.propensity_ratio == pytest.approx(1.0)
    assert drift.drift_direction == "within_band"
    assert drift.propensity_drift_flagged is False
    assert drift.tool_call_f1 == pytest.approx(1.0)
    assert drift.f1_pass is True
    assert drift.tool_distribution_l1_drift == pytest.approx(0.0)


def test_propensity_drift_detects_over_triggering():
    # Reference triggers on 4/10 (0.40); candidate floods 8/10 (0.80 = 2.0x).
    ref = [_fixture_eval(f"q{i}", i < 4) for i in range(10)]
    cand = [_fixture_eval(f"q{i}", i < 8) for i in range(10)]
    drift = tv.compare_propensity_and_f1(cand, ref, min_f1=0.80)

    assert drift.propensity_delta == pytest.approx(0.40)
    assert drift.propensity_ratio == pytest.approx(2.0)
    assert drift.drift_direction == "over_trigger"
    assert drift.propensity_drift_flagged is True
    assert drift.tp == 4 and drift.fp == 4 and drift.fn == 0 and drift.tn == 2
    assert drift.tool_call_precision == pytest.approx(0.5)
    assert drift.tool_call_recall == pytest.approx(1.0)
    assert drift.tool_call_f1 == pytest.approx(2.0 / 3.0)
    assert drift.f1_pass is False


def test_propensity_drift_detects_under_triggering_and_scalar_baseline():
    ref = [_fixture_eval(f"q{i}", i < 8) for i in range(10)]
    cand = [_fixture_eval(f"q{i}", i < 4) for i in range(10)]
    drift = tv.compare_propensity_and_f1(cand, ref, min_f1=0.80)

    assert drift.propensity_delta == pytest.approx(-0.40)
    assert drift.propensity_ratio == pytest.approx(0.5)
    assert drift.drift_direction == "under_trigger"
    assert drift.propensity_drift_flagged is True
    assert drift.tool_call_recall == pytest.approx(0.5)
    assert drift.f1_pass is False

    scalar_drift = tv.compare_propensity_and_f1(cand, None, baseline_propensity=0.80)
    assert scalar_drift.reference_propensity == pytest.approx(0.80)
    assert scalar_drift.propensity_drift_flagged is True
    assert scalar_drift.drift_direction == "under_trigger"
    assert scalar_drift.paired_count == 0
    assert scalar_drift.tool_call_f1 is None


def test_per_tool_propensity_l1_drift_catches_tool_substitution():
    ref = [_fixture_eval(f"q{i}", True, tool_name="get_clock") for i in range(4)]
    cand = [_fixture_eval(f"q{i}", True, tool_name="ping_status") for i in range(4)]
    drift = tv.compare_propensity_and_f1(cand, ref)

    assert drift.propensity_delta == pytest.approx(0.0)
    assert drift.propensity_drift_flagged is False
    assert drift.per_tool_propensity_delta["get_clock"] == pytest.approx(-1.0)
    assert drift.per_tool_propensity_delta["ping_status"] == pytest.approx(1.0)
    assert drift.tool_distribution_l1_drift == pytest.approx(2.0)


# ---- 6. CLI `--base-url` parsing, `:8000`/`:8080` guards & offline `--fixture` -------


@pytest.mark.parametrize(
    "raw_url,expected_chat_url,expected_lane,expected_port",
    [
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080/v1/chat/completions", "llama_server_direct", 8080),
        ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080/v1/chat/completions", "llama_server_direct", 8080),
        ("http://127.0.0.1:8080/v1/", "http://127.0.0.1:8080/v1/chat/completions", "llama_server_direct", 8080),
        (
            "http://127.0.0.1:8080/v1/chat/completions",
            "http://127.0.0.1:8080/v1/chat/completions",
            "llama_server_direct",
            8080,
        ),
        ("http://127.0.0.1:8070/v1", "http://127.0.0.1:8070/v1/chat/completions", "llama_server_direct", 8070),
        ("http://127.0.0.1:8083/v1", "http://127.0.0.1:8083/v1/chat/completions", "llama_server_direct", 8083),
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000/v1/chat/completions", "orchestrator_openai_compat", 8000),
        ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1/chat/completions", "orchestrator_openai_compat", 8000),
        (
            "http://127.0.0.1:8000/v1/chat/completions",
            "http://127.0.0.1:8000/v1/chat/completions",
            "orchestrator_openai_compat",
            8000,
        ),
        ("https://example.internal:9443/api/v1", "https://example.internal:9443/api/v1/chat/completions", "openai_compatible", 9443),
    ],
)
def test_parse_base_url_normalizes_direct_and_orchestrator_endpoints(
    raw_url, expected_chat_url, expected_lane, expected_port
):
    cfg = tv.parse_base_url(raw_url)
    assert cfg.chat_completions_url == expected_chat_url
    assert cfg.lane == expected_lane
    assert cfg.port == expected_port


@pytest.mark.parametrize("bad_url", ["", "ftp://127.0.0.1:8080/v1", "127.0.0.1:8080", "http:///v1"])
def test_parse_base_url_rejects_invalid_urls(bad_url):
    with pytest.raises(ValueError):
        tv.parse_base_url(bad_url)


def test_orchestrator_8000_payload_guards_and_unclamped_temperature():
    orch = tv.parse_base_url("http://127.0.0.1:8000/v1", role="frontdoor")
    good = tv.build_chat_request_payload(
        {"messages": [{"role": "user", "content": "check"}], "tools": SAMPLE_TOOLS},
        orch,
        temperature=1.4,  # K2VV clamped to 1.0; clean-room allows T > 1.0
    )
    assert good["x_force_role"] == "frontdoor"
    assert good["temperature"] == pytest.approx(1.4)

    # Rejects x_disable_repl=True with tools on :8000 (HTTP 422 trap).
    with pytest.raises(ValueError, match="x_disable_repl"):
        tv.build_chat_request_payload(
            {
                "messages": [{"role": "user", "content": "check"}],
                "tools": SAMPLE_TOOLS,
                "extra_body": {"x_disable_repl": True},
            },
            orch,
        )

    # Rejects toolless requests on :8000 by default (HS-OD-4 REPL mode split).
    with pytest.raises(ValueError, match="REPL"):
        tv.build_chat_request_payload(
            {"messages": [{"role": "user", "content": "check"}]},
            orch,
        )


def test_cli_offline_fixture_mode_for_both_8080_and_8000(tmp_path: Path, capsys):
    ref_records = [
        {
            "request_id": "req-1",
            "tools": SAMPLE_TOOLS,
            "response": _make_response("tool_calls", [_tc("get_clock", "{}")]),
        },
        {
            "request_id": "req-2",
            "tools": SAMPLE_TOOLS,
            "response": _make_response("tool_calls", [_tc("read_file", '{"path": "a.py"}')]),
        },
        {
            "request_id": "req-3",
            "tools": SAMPLE_TOOLS,
            "response": _make_response("stop"),
        },
    ]
    cand_records = [
        ref_records[0],
        {
            "request_id": "req-2",
            "tools": SAMPLE_TOOLS,
            "response": _make_response("tool_calls", [_tc("read_file", '{"path": "broken')]),
        },
        {
            "request_id": "req-3",
            "tools": SAMPLE_TOOLS,
            "response": _make_response("tool_calls", [_tc("hallucinated_tool", "{}")]),
        },
    ]
    ref_path = tmp_path / "ref.jsonl"
    cand_path = tmp_path / "cand.jsonl"
    out_path = tmp_path / "report.json"
    ref_path.write_text("\n".join(json.dumps(r) for r in ref_records) + "\n", encoding="utf-8")
    cand_path.write_text("\n".join(json.dumps(r) for r in cand_records) + "\n", encoding="utf-8")

    # Direct :8080 offline run with gate enforcement -> fails due to drift + low schema accuracy.
    rc = tv.main(
        [
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--fixture",
            str(cand_path),
            "--reference-fixture",
            str(ref_path),
            "--min-schema-accuracy",
            "0.90",
            "--fail-on-gate",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 2
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["mode"] == "offline_fixture"
    assert report["endpoint"]["lane"] == "llama_server_direct"
    assert report["endpoint"]["chat_completions_url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert report["summary"]["zero_arg_schema_calls"] == 1
    assert report["summary"]["zero_arg_schema_passed_calls"] == 1
    assert report["summary"]["invalid_json_count"] == 1
    assert report["summary"]["unknown_tool_name_count"] == 1
    assert report["drift"]["propensity_drift_flagged"] is True
    assert report["drift"]["drift_direction"] == "over_trigger"
    assert report["gate_passed"] is False

    # Orchestrator :8000 offline clean reference self-check -> passes cleanly.
    rc_ok = tv.main(
        [
            "--base-url",
            "http://127.0.0.1:8000",
            "--role",
            "frontdoor",
            "--fixture",
            str(ref_path),
            "--reference-fixture",
            str(ref_path),
            "--min-f1",
            "0.95",
            "--min-schema-accuracy",
            "1.0",
            "--fail-on-gate",
        ]
    )
    assert rc_ok == 0
    stdout_report = json.loads(capsys.readouterr().out)
    assert stdout_report["endpoint"]["lane"] == "orchestrator_openai_compat"
    assert stdout_report["endpoint"]["chat_completions_url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert stdout_report["gate_passed"] is True
    assert stdout_report["summary"]["request_schema_accuracy"] == pytest.approx(1.0)
