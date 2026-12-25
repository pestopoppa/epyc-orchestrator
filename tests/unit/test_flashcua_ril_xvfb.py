# SPDX-License-Identifier: Apache-2.0
import json
import os
import shutil
from dataclasses import replace

import pytest

from src.tools import flashcua_ril as ril

ACTIONS = (
    ril.RilAction("click", x=511, y=413, button="left"),
    ril.RilAction("click", x=511, y=413, button="right"),
    ril.RilAction("click", x=511, y=413, button="middle"),
    ril.RilAction("move", x=512, y=414),
    ril.RilAction("type", text="hello"),
    ril.RilAction("key", combo="Ctrl+a"),
    ril.RilAction("wait", ms=100),
)


def parse(*chunks):
    parser = ril.RilStreamParser()
    actions = [action for chunk in chunks for action in parser.feed(chunk)]
    parser.finish()
    return tuple(actions)


def test_all_primitives_round_trip():
    assert parse(*(ril.encode_ril(action) for action in ACTIONS)) == ACTIONS
    assert ril.encode_ril(replace(ACTIONS[0], button=None)) == "[c511,413]"


@pytest.mark.parametrize("as_bytes", [False, True])
def test_every_chunk_boundary(as_bytes):
    actions = (*ACTIONS, ril.RilAction("type", text='東京 [w42] «» \\ " \n\t\x00'))
    stream = " \n".join(map(ril.encode_ril, actions))
    if as_bytes:
        stream = stream.encode()
    for cut in range(len(stream) + 1):
        assert parse(stream[:cut], stream[cut:]) == actions
    assert parse(*(stream[i : i + 1] for i in range(len(stream)))) == actions


@pytest.mark.parametrize(
    "frame",
    [
        "[c-1,2]",
        "[m1920,0]",
        "[c0,1080]",
        "[c01,0]",
        "[c1,0,r]",
        "[m1,2,3]",
        "[w10001]",
        "[w-1]",
        "[w1.5]",
        "[w١]",
        "[bogus]",
        '[t"bad\\q"]',
        '[t"bad\n"]',
        '[t"\\ud800"]',
        '[t"hi""there"]',
        '[k"Ctrl++a"]',
        '[t"unfinished',
        "[w2",
        "garbage",
        b"\xe2",
        b"\xff",
        '[t"' + "x" * 65536 + '"]',
    ],
)
def test_rejects_malformed_or_out_of_bounds(frame):
    with pytest.raises(ril.RilParseError):
        parse(frame)


@pytest.mark.parametrize(
    "action",
    [
        ril.RilAction("click", x=True, y=2),
        ril.RilAction("click", x=0, y=0, button="bad"),
        ril.RilAction("move", x=0, y=0, text="extraneous"),
        ril.RilAction("wait", ms=10001),
        ril.RilAction("type", text="\ud800"),
    ],
)
def test_encoder_rejects_invalid_actions(action):
    with pytest.raises(ril.RilParseError):
        ril.encode_ril(action)


def test_custom_bounds_are_inclusive_only_for_wait():
    parser = ril.RilStreamParser(width=2, height=3, max_wait_ms=5)
    assert list(parser.feed("[m1,2][w5][w0]")) == [
        ril.RilAction("move", x=1, y=2),
        ril.RilAction("wait", ms=5),
        ril.RilAction("wait", ms=0),
    ]
    with pytest.raises(ril.RilParseError):
        list(parser.feed("[m1,3]"))
    with pytest.raises(ril.RilParseError):
        ril.encode_ril(ril.RilAction("wait", ms=6), max_wait_ms=5)


def test_bad_suffix_preserves_emitted_prefix_and_closes_parser():
    parser = ril.RilStreamParser()
    actions = parser.feed(b"[w1]\xff[w2]")
    assert next(actions) == ril.RilAction("wait", ms=1)
    with pytest.raises(ril.RilParseError):
        next(actions)
    with pytest.raises(ril.RilParseError):
        list(parser.feed(b"[w2]"))


def test_elapsed_metadata_and_frame_gate():
    now = 0.0
    state = ril.DesktopLoopStateWrapper(
        clock=lambda: now, idle_heartbeat_ms=1000, pixel_delta_threshold=0.5, channels=2
    )
    assert state.prompt_metadata() == "elapsed_ms_since_last_action: 0"
    assert state.should_emit_frame(b"0000")
    now = 0.125
    assert state.prompt_metadata() == "elapsed_ms_since_last_action: 125"
    state.record_action()
    assert not state.should_emit_frame(b"0000")
    assert not state.should_emit_frame(b"1100")
    assert state.should_emit_frame(b"1122")
    now = 1.124
    assert not state.should_emit_frame(b"1122")
    now = 1.125
    assert state.should_emit_frame(b"1122")
    assert state.prompt_metadata() == "elapsed_ms_since_last_action: 1000"
    with pytest.raises(ValueError):
        state.should_emit_frame(b"123")


def test_mock_replay_matches_chunked_and_default_backend():
    trace = "".join(map(ril.encode_ril, ACTIONS))
    mock = ril.run_xvfb_dry_run(trace, width=640, height=480, use_xvfb=False)
    assert mock.actions == ACTIONS
    assert mock.pointer == (512, 414)
    assert mock.clicks == ((511, 413, "left"), (511, 413, "right"), (511, 413, "middle"))
    assert (mock.typed_text, mock.key_combos, mock.elapsed_ms) == ("hello", ("Ctrl+a",), 100)
    actual = ril.run_xvfb_dry_run(iter(trace.encode()[i : i + 1] for i in range(len(trace))))
    assert actual.backend == ("xvfb" if shutil.which("Xvfb") else "mock")
    chunked = ril.run_xvfb_dry_run(iter(trace), width=640, height=480)
    assert replace(chunked, backend="mock") == mock


def test_malformed_script_never_opens_backend(monkeypatch):
    def unexpected_start(*args):
        pytest.fail("Launched backend for an invalid trace")

    monkeypatch.setattr(ril.shutil, "which", unexpected_start)
    with pytest.raises(ril.RilParseError):
        ril.run_xvfb_dry_run("[w1][c1920,0]")


def test_token_measurement_counts_complete_equivalent_replies():
    replies = []

    def tokenize(text):
        replies.append(text)
        return text.encode()

    action = ril.RilAction("type", text='東京 "\\')
    report = ril.measure_ril_vs_json_token_savings([action], tokenize=tokenize)
    compact, verbose = replies
    assert parse(compact) == (action,)
    assert json.loads(verbose)["tool_call"]["function"]["arguments"] == {
        "action": "type",
        "parameters": {"text": action.text},
    }
    assert report.ril_counts == (len(compact.encode()),)
    assert report.json_counts == (len(verbose.encode()),)
    assert report.savings_percent == pytest.approx(
        100 * (1 - len(compact.encode()) / len(verbose.encode()))
    )


def test_qwen_model_token_reduction():
    from tokenizers import Tokenizer

    model_path = os.environ.get("FLASHCUA_TEST_TOKENIZER")
    if not model_path:
        pytest.skip("Set FLASHCUA_TEST_TOKENIZER to the local Qwen tokenizer.json")
    tokenizer = Tokenizer.from_file(model_path)
    report = ril.measure_ril_vs_json_token_savings(
        ACTIONS, tokenize=lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    )
    assert max(report.ril_counts) < 10
    assert report.savings_percent >= 60
