"""HARNESS-PHASE-SAMPLER-SEAM-1: phase temperature seam."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

try:
    from src.llm_primitives import LLMPrimitives
    from src.llm_primitives import phase_sampler as ps
except ModuleNotFoundError as exc:
    # Sparse checkouts lack the package's dependencies; the seam itself is stdlib only.
    if not (exc.name or "").startswith("src."):
        raise
    LLMPrimitives = None
    _path = Path(__file__).parents[2] / "src/llm_primitives/phase_sampler.py"
    _spec = importlib.util.spec_from_file_location("_phase_sampler_under_test", _path)
    ps = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = ps
    _spec.loader.exec_module(ps)

OPEN, CLOSE = 9001, 9002
T_THINK, T_ANSWER = 0.93, 0.6

THINK_ON = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
THINK_OFF = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
CLOSED = THINK_OFF + "<think>\n\n</think>\n\n"
QUOTED = "<|im_start|>user\nwhat is <think>?<|im_end|>\n<|im_start|>assistant\n"


def _cfg(**kw):
    base = dict(
        enabled=True,
        thinking_temperature=T_THINK,
        answer_temperature=T_ANSWER,
        think_open_token_ids=(OPEN,),
        think_close_token_ids=(CLOSE,),
    )
    return ps.PhaseSamplerConfig(**{**base, **kw})


@pytest.mark.parametrize(
    "payload", [{"prompt": THINK_ON, "temperature": 0.2, "top_k": 20}, {"prompt": "x"}]
)
@pytest.mark.parametrize("cfg", [None, ps.PhaseSamplerConfig(), _cfg(enabled=False)])
def test_disabled_payload_is_byte_identical(payload, cfg):
    before, before_bytes = dict(payload), json.dumps(payload).encode()
    state = ps.PhaseSamplerState(cfg or ps.PhaseSamplerConfig(), THINK_ON, 0.2)
    out = ps.apply_phase_sampler_payload(payload, cfg, state)
    assert out is payload and out == before
    assert json.dumps(out).encode() == before_bytes


def test_disabled_stepping_is_inert():
    state = ps.PhaseSamplerState(ps.PhaseSamplerConfig(), THINK_ON, 0.2)
    assert state.step_speculative_batch([CLOSE]) == ps.PhaseStep(True, 0.2)


@pytest.mark.parametrize(
    "prompt,in_think",
    [
        (THINK_ON, True),
        (THINK_OFF, False),
        (CLOSED, False),
        (QUOTED, False),
        ("plain <think>", True),
        ("", False),
        (CLOSED + "<think>", True),
    ],
)
def test_initial_phase(prompt, in_think):
    state = ps.PhaseSamplerState(_cfg(), prompt)
    assert state.in_think is in_think
    assert state.temperature == (T_THINK if in_think else T_ANSWER)
    out = ps.apply_phase_sampler_payload({"prompt": prompt}, _cfg(), state)
    assert out == {
        "prompt": prompt,
        "temperature": state.temperature,
        "thinking_temperature": T_THINK,
        "answer_temperature": T_ANSWER,
        "think_open_token_ids": [OPEN],
        "think_close_token_ids": [CLOSE],
        "prompt_in_think": in_think,
    }


@pytest.mark.parametrize("prompt", [THINK_ON, THINK_OFF, CLOSED])
def test_token_transitions(prompt):
    state = ps.PhaseSamplerState(_cfg(), prompt)
    if not state.in_think:
        assert state.step_token(OPEN).temperature == T_THINK
    assert state.step_token(5).transitions == ()
    step = state.step_token(CLOSE)
    assert (step.in_think, step.temperature) == (False, T_ANSWER)
    assert step.transitions == (ps.PhaseTransition(0, CLOSE, False, T_ANSWER),)


@pytest.mark.parametrize("client", [0.0, 1.5])
def test_client_temperature_never_clobbers_thinking(client):
    cfg = _cfg(answer_temperature=None)
    payload = {"temperature": client}
    thinking = ps.PhaseSamplerState(cfg, THINK_ON, client)
    out = ps.apply_phase_sampler_payload(payload, cfg, thinking)
    assert out["temperature"] == T_THINK
    assert out["thinking_temperature"] == T_THINK
    assert "answer_temperature" not in out
    assert thinking.step_token(CLOSE).temperature == client
    assert payload == {"temperature": client}  # input not mutated


def test_answer_temperature_beats_client_and_unset_leaves_payload():
    state = ps.PhaseSamplerState(_cfg(), THINK_OFF, 1.5)
    assert state.temperature == T_ANSWER
    bare = ps.PhaseSamplerConfig(enabled=True)
    assert ps.apply_phase_sampler_payload({}, bare, ps.PhaseSamplerState(bare)) == {
        "prompt_in_think": False
    }


@pytest.mark.parametrize("offset", [0, 2, 4])
def test_speculative_batch_crossing_close(offset):
    batch = [1, 2, 3, 4]
    batch.insert(offset, CLOSE)
    step = ps.PhaseSamplerState(_cfg(), THINK_ON).step_speculative_batch(batch)
    assert (step.in_think, step.temperature) == (False, T_ANSWER)
    assert step.transitions == (ps.PhaseTransition(offset, CLOSE, False, T_ANSWER),)


def test_speculative_multiple_and_redundant_tags():
    state = ps.PhaseSamplerState(_cfg(), THINK_ON)
    step = state.step_speculative_batch([OPEN, CLOSE, CLOSE, 7, OPEN, OPEN, CLOSE, OPEN])
    assert [(t.offset, t.in_think) for t in step.transitions] == [
        (1, False),
        (4, True),
        (6, False),
        (7, True),
    ]
    assert (step.in_think, step.temperature) == (True, T_THINK)
    assert state.step_speculative_batch([]) == ps.PhaseStep(True, T_THINK)


def test_stepping_without_token_ids_fails_loudly():
    state = ps.PhaseSamplerState(ps.PhaseSamplerConfig(enabled=True), THINK_ON)
    with pytest.raises(ValueError):
        state.step_token(CLOSE)


def _sent_request(monkeypatch, phase_cfg, prompt, temperature):
    primitives = LLMPrimitives(mock_mode=False)
    if phase_cfg is not None:
        primitives.phase_sampler = phase_cfg
    seen = []

    class _Stop(Exception):
        pass

    def _capture(lease, *, request, **_):
        seen.append(request)
        raise _Stop

    monkeypatch.setattr(primitives, "_acquire_admissions", _capture)
    # The capture aborts dispatch; whatever the error path wraps it in is irrelevant.
    with pytest.raises(Exception):
        primitives._call_caching_backend(MagicMock(), prompt, "worker", 16, temperature=temperature)
    return seen[0]


@pytest.mark.skipif(LLMPrimitives is None, reason="needs a full checkout")
@pytest.mark.parametrize(
    "phase_cfg,prompt,expected",
    [
        (None, THINK_ON, 0.2),
        (ps.PhaseSamplerConfig(), THINK_ON, 0.2),
        (_cfg(), THINK_ON, T_THINK),
        (_cfg(), CLOSED, T_ANSWER),
        (_cfg(answer_temperature=None), THINK_OFF, 0.2),
    ],
)
def test_inference_wiring(monkeypatch, phase_cfg, prompt, expected):
    assert _sent_request(monkeypatch, phase_cfg, prompt, 0.2).temperature == expected


def test_wire_fields_and_server_auto_inference():
    cfg = _cfg(think_open_token_ids=(9, 2), think_close_token_ids=(8, 1))
    payload = {"temperature": 0.2, "prompt": "hello"}
    out = ps.apply_phase_sampler_payload(payload, cfg)
    assert out is not payload
    assert out == {
        **payload,
        "thinking_temperature": T_THINK,
        "answer_temperature": T_ANSWER,
        "think_open_token_ids": [2, 9],
        "think_close_token_ids": [1, 8],
    }
    assert payload == {"temperature": 0.2, "prompt": "hello"}


def test_empty_wire_fields_omitted_and_explicit_prompt_preserved():
    payload = {"temperature": 0.4, "prompt_in_think": True}
    assert ps.apply_phase_sampler_payload(payload, ps.PhaseSamplerConfig(enabled=True)) == payload


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {"timings": None},
        {"timings": {"phase_sampler": []}},
        {"timings": {"phase_sampler": {"in_think": True, "transitions": True, "temperature": 0.5}}},
        {"timings": {"phase_sampler": {"in_think": True, "transitions": 1}}},
    ],
)
def test_malformed_telemetry(response):
    assert ps.parse_phase_sampler_telemetry(response) is None


def test_parse_telemetry():
    phase = {"in_think": False, "transitions": 2, "temperature": 0.6}
    assert ps.parse_phase_sampler_telemetry({"timings": {"phase_sampler": phase}}) == phase
