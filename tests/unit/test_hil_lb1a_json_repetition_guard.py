"""HIL-LB1a: JSON-prefix tolerance, strict request opt-out and truthful cut telemetry."""

import contextlib
import json
from unittest.mock import Mock

import pytest

from src.llm_primitives import LLMPrimitives
from src.llm_primitives.inference import _detect_streaming_repetition
from src.model_server import InferenceResult


_RECORD = {
    "noul": False,
    "probabilities": {"true": 0.0, "false": 1.0},
    "confidence": 1.0,
}
_PROSE = "I will execute the requested edit and then verify the resulting changes.\n"
_LOOPS = [
    _PROSE,
    "again ",
    "def retry():\n    perform_the_same_action_again()\n    return retry()\n",
    'tool_call(name="read_file", arguments={"path": "same_file.py"})\n',
    json.dumps(_RECORD) + "\n",  # Multiple root objects are not one JSON document.
]


def _backend(chunks):
    """No network: mirror the backend's StopIteration and partial-output contract."""

    def stream(_config, request, on_chunk):
        delivered = []
        for chunk in chunks:
            delivered.append(chunk)
            try:
                on_chunk(chunk)
            except StopIteration:
                break
        return InferenceResult(
            role=request.role,
            output="".join(delivered),
            tokens_generated=len(delivered),
            generation_speed=1.0,
            elapsed_time=0.1,
            success=True,
        )

    backend = Mock(spec=["infer_stream_text", "infer"])
    backend.infer_stream_text.side_effect = stream
    return backend


@pytest.fixture
def prims(monkeypatch):
    monkeypatch.delenv("INFERENCE_TAP_FILE", raising=False)
    return LLMPrimitives(mock_mode=False, server_urls={"coder": "http://localhost:9999"})


def _structured_cases():
    return [
        [_RECORD] * 24,
        [dict(_RECORD, id=i, value=f"answer {i}") for i in range(24)],
        [
            dict(_RECORD, probabilities={"A": float(i % 2), "B": float(1 - i % 2)})
            for i in range(24)
        ],
        {"answers": [_RECORD] * 24},
        [["status", "complete", {"confidence": 1.0}] for _ in range(24)],
        [
            {"id": i, "value": 'quote " braces } [ slash \\ snowman ☃', "n": -1.25e12}
            for i in range(24)
        ],
    ]


@pytest.mark.parametrize("data", _structured_cases())
@pytest.mark.parametrize("indent", [None, 2])
def test_24_record_json_complete_and_every_prefix(data, indent):
    text = json.dumps(data, indent=indent, ensure_ascii=True)
    assert not _detect_streaming_repetition(text)
    # Exercise cuts inside keys, values, Unicode escapes, numbers and delimiters.
    for end in range(1, len(text), 7):
        assert not _detect_streaming_repetition(text[:end]), end


@pytest.mark.parametrize("data", _structured_cases())
@pytest.mark.parametrize("chunk_size", [1, 17])
def test_24_records_survive_unconstrained_stream(prims, data, chunk_size):
    text = json.dumps(data, indent=2)
    backend = _backend([text[i : i + chunk_size] for i in range(0, len(text), chunk_size)])
    assert prims._call_caching_backend(backend, "JSON please", "coder") == text
    assert prims.get_last_inference_meta()["guard_fired"] is False


@pytest.mark.parametrize("block", _LOOPS)
def test_real_loops_cut_at_first_stream_check(prims, block):
    backend = _backend([block] * 150)
    out = prims._call_caching_backend(backend, "go", "coder")
    assert out == block * 50
    assert prims.get_last_inference_meta()["guard_fired"] is True
    assert _detect_streaming_repetition(out)


@pytest.mark.parametrize("indent", [None, 2])
def test_runaway_identical_json_records_have_high_threshold(indent):
    assert not _detect_streaming_repetition(json.dumps([_RECORD] * 63, indent=indent))
    assert _detect_streaming_repetition(json.dumps([_RECORD] * 64, indent=indent))
    assert _detect_streaming_repetition(json.dumps([_RECORD] * 64, indent=indent)[:-1])
    assert not _detect_streaming_repetition(
        json.dumps([dict(_RECORD, id=i) for i in range(160)], indent=indent)
    )


def test_duplicate_run_resets_and_compares_entire_record():
    rows = [_RECORD] * 40 + [dict(_RECORD, id=1)] + [_RECORD] * 40
    assert not _detect_streaming_repetition(json.dumps(rows, indent=2))
    # Same semantics, different key order: still a duplicate, even beyond the tail.
    rows = [_RECORD, dict(reversed(list(_RECORD.items())))] * 32
    assert _detect_streaming_repetition(json.dumps(rows))


@pytest.mark.parametrize("suffix", ["", '", "done": true}'])
def test_json_string_prose_loop_does_not_get_structure_exemption(suffix):
    text = '{"message": "' + json.dumps(_PROSE * 8)[1:-1] + suffix
    assert _detect_streaming_repetition(text)


@pytest.mark.parametrize("prefix", ["", "[not JSON\n", '{"broken": nope}\n'])
def test_invalid_json_does_not_hide_text_loop(prefix):
    assert _detect_streaming_repetition(prefix + _PROSE * 8)


@pytest.mark.parametrize("flag", [None, False, True, 1, "true"])
def test_opt_out_requires_explicit_true_and_does_not_leak(prims, flag):
    kwargs = {} if flag is None else {"disable_repetition_guard": flag}
    out = prims._call_caching_backend(_backend([_PROSE] * 100), "go", "coder", **kwargs)
    assert out == _PROSE * (100 if flag is True else 50)
    assert prims.get_last_inference_meta()["guard_fired"] is (flag is not True)
    # Per-call, never a sticky instance setting.
    assert prims._call_caching_backend(_backend([_PROSE] * 100), "go", "coder") == _PROSE * 50
    assert prims.get_last_inference_meta()["guard_fired"] is True


@pytest.mark.parametrize(
    "kwargs", [{"json_schema": {"type": "object"}}, {"grammar": 'root ::= "ok"'}]
)
def test_constraints_keep_the_existing_bypass(prims, kwargs):
    assert (
        prims._call_caching_backend(_backend([_PROSE] * 100), "go", "coder", **kwargs)
        == _PROSE * 100
    )
    assert prims.get_last_inference_meta()["guard_fired"] is False


@pytest.mark.parametrize("flag", [False, True])
def test_public_llm_call_forwards_opt_out_to_stream(prims, flag):
    prims._backends["coder"] = _backend([_PROSE] * 100)
    out = prims.llm_call("go", role="coder", skip_suffix=True, disable_repetition_guard=flag)
    assert out == _PROSE * (100 if flag else 50)
    assert prims.get_last_inference_meta()["guard_fired"] is (not flag)


@pytest.mark.parametrize("tap_stream", [False, True])
@pytest.mark.parametrize("cut", [False, True])
def test_tap_and_call_metadata_match_actual_cut(prims, monkeypatch, tap_stream, cut):
    tap = Mock()
    initial = {}

    @contextlib.contextmanager
    def section(_role, _prompt, metadata):
        initial.update(metadata)
        yield tap

    monkeypatch.setattr("src.inference_tap.is_active", lambda: True)
    monkeypatch.setattr("src.inference_tap.should_stream_role", lambda _role: tap_stream)
    monkeypatch.setattr("src.inference_tap.tap_section", section)
    chunks = [_PROSE] * 100 if cut else ["a varied and complete response"]
    prims._call_caching_backend(_backend(chunks), "go", "coder")
    assert initial["guard_fired"] is False
    assert prims.get_last_inference_meta()["guard_fired"] is cut
    assert tap.set_metadata.call_args_list[-1].kwargs["guard_fired"] is cut


def test_opt_out_does_not_disable_early_stop(prims):
    prims._early_stop_check = lambda text: "FINAL" in text
    out = prims._call_caching_backend(
        _backend(["first", "FINAL", "never"]), "go", "coder", disable_repetition_guard=True
    )
    assert out == "firstFINAL"
    assert prims.get_last_inference_meta()["guard_fired"] is False


def test_streaming_runaway_duplicates_wait_for_high_threshold(prims):
    row = json.dumps(_RECORD)
    chunks = ["[\n" + row] + [",\n" + row] * 199
    out = prims._call_caching_backend(_backend(chunks), "go", "coder")
    assert out == "".join(chunks[:100])
    assert prims.get_last_inference_meta()["guard_fired"] is True


def test_markdown_table_header_exemption_is_preserved():
    header = "| Column with a descriptive title | Another descriptive column |\n"
    separator = "| -------------------------------- | -------------------------- |\n"
    text = "".join(header + separator + f"| row {i} | value {i} |\n" for i in range(12))
    assert not _detect_streaming_repetition(text)


def test_no_cut_resets_previous_cut_metadata(prims):
    prims._call_caching_backend(_backend([_PROSE] * 100), "go", "coder")
    assert prims.get_last_inference_meta()["guard_fired"] is True
    out = prims._call_caching_backend(_backend(["done"]), "go", "coder")
    assert out == "done"
    assert prims.get_last_inference_meta()["guard_fired"] is False
