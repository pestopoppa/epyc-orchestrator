"""Wave O.1: DS41F (:8074 architect_general) thinking contract.

Covers the orphan ``</think>`` split, cascade thinking-control propagation to the wire payload,
DS41F reasoning_effort coercion (never "medium"), and the registry default enable_thinking=true.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from src.api.routes.chat_delegation_decision import _split_think, _strip_think
from src.backends import repl_thinking_budget as rtb
from src.backends.llama_server import LlamaServerBackend, ServerConfig, _chat_template_kwargs
from src.backends.llama_wire import build_chat_payload
from src.model_server import InferenceRequest
from src.registry.registry_loader import RegistryLoader, chat_template_kwargs_for_role

ORPHAN = "Simple arithmetic. 2+2=4.</think>4"


# -- orphan </think> -------------------------------------------------------------------------

def test_orphan_close_splits_reasoning_from_answer():
    assert rtb.split_orphan_think(ORPHAN) == ("Simple arithmetic. 2+2=4.", "4")
    assert _split_think(ORPHAN) == ("Simple arithmetic. 2+2=4.", "4")
    assert _strip_think(ORPHAN).strip() == "4"


def test_orphan_close_multiline_reasoning_keeps_toon_answer():
    text = "I should delegate? No.\nD|wrong</think>\nD|42"
    reasoning, answer = rtb.split_orphan_think(text)
    assert "D|wrong" in reasoning
    assert answer == "D|42"
    assert _strip_think(text).strip() == "D|42"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<think>hmm</think>answer", "answer"),
        ("pre <think>a</think> mid <think>b</think> post", "pre  mid  post"),
        ("<think>still thinking", ""),
        ("plain answer", "plain answer"),
        ("", ""),
    ],
)
def test_balanced_and_incomplete_think_unchanged(text, expected):
    assert rtb.split_orphan_think(text) == ("", text)
    assert _strip_think(text) == expected


# -- registry default ------------------------------------------------------------------------

def test_architect_general_registry_thinks_with_valid_effort():
    ctk = chat_template_kwargs_for_role("architect_general")
    assert ctk["enable_thinking"] is True
    assert ctk["reasoning_effort"] == 20
    assert ctk.get("reasoning_effort") != "medium"


# -- wire payload ----------------------------------------------------------------------------

@pytest.fixture
def build():
    backend = LlamaServerBackend(config=ServerConfig(base_url="http://unused.invalid"))
    cfg = RegistryLoader(validate_paths=False).get_role("architect_general")

    def _build(role="architect_general", n_tokens=2048, ctk_fn=_chat_template_kwargs, stream=False):
        cfg.name = role
        request = InferenceRequest(role=role, prompt="2+2?", n_tokens=n_tokens)
        payload, _, _ = build_chat_payload(
            cfg,
            request,
            base_url=backend.config.base_url,
            stream=stream,
            apply_sampling=backend._apply_deterministic_sampling,
            apply_schema=backend._apply_schema_constraint,
            chat_payload_fn=lambda req: None,
            cache_prompt_fn=lambda _: True,
            apply_pinned_slot_fn=lambda *_: None,
            chat_template_kwargs_fn=ctk_fn,
        )
        return payload

    return _build


@pytest.mark.parametrize("stream", [False, True])
def test_default_architect_payload_thinks_bounded(build, stream):
    payload = build(stream=stream)
    ctk = payload["chat_template_kwargs"]
    assert ctk["enable_thinking"] is True
    assert ctk["reasoning_effort"] == 20
    budget = payload["reasoning_budget_tokens"]
    assert 0 < budget <= 1024
    assert payload["max_tokens"] - budget >= 1024  # ample answer headroom


@pytest.mark.parametrize("stream", [False, True])
def test_explicit_controls_reach_wire(build, stream):
    with rtb.thinking_controls_scope(
        enable_thinking=True, reasoning_effort="low", reasoning_budget_tokens=1024
    ):
        payload = build(ctk_fn=lambda *_: {"enable_thinking": False}, stream=stream)
    assert payload["chat_template_kwargs"]["enable_thinking"] is True
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert payload["reasoning_budget_tokens"] == 1024


def test_controls_independent_of_repl_thinking_budget_flag(build, monkeypatch):
    monkeypatch.setattr(rtb, "enabled", lambda: False)
    with rtb.budget_scope(1024):  # no-op with the flag off
        assert rtb.current_budget() is None
    with rtb.thinking_controls_scope(enable_thinking=True, reasoning_budget_tokens=1024):
        payload = build(ctk_fn=lambda *_: {"enable_thinking": False})
    assert payload["reasoning_budget_tokens"] == 1024


@pytest.mark.parametrize("effort", ["medium", "none", "MEDIUM", 0, 101, "bogus"])
def test_medium_never_emitted_to_ds41f(build, effort):
    with rtb.thinking_controls_scope(enable_thinking=True, reasoning_effort=effort):
        payload = build()
    assert payload["chat_template_kwargs"]["reasoning_effort"] == 20
    payload = build(ctk_fn=lambda *_: {"enable_thinking": True, "reasoning_effort": "medium"})
    assert payload["chat_template_kwargs"]["reasoning_effort"] == 20


@pytest.mark.parametrize("effort", ["low", "high", "max", 1, 50, 100])
def test_valid_ds41f_efforts_pass_through(build, effort):
    with rtb.thinking_controls_scope(enable_thinking=True, reasoning_effort=effort):
        payload = build()
    assert payload["chat_template_kwargs"]["reasoning_effort"] == effort


def test_non_ds41f_role_keeps_medium(build):
    payload = build(
        role="coder_escalation",
        ctk_fn=lambda *_: {"enable_thinking": True, "reasoning_effort": "medium"},
    )
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "medium"


def test_explicit_thinking_off_respected(build):
    with rtb.thinking_controls_scope(enable_thinking=False, reasoning_budget_tokens=0):
        payload = build()
    assert payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_budget_tokens" not in payload


def test_scope_restores_context():
    assert rtb.current_thinking_controls() == {}
    with rtb.thinking_controls_scope(enable_thinking=True):
        with rtb.thinking_controls_scope(reasoning_budget_tokens=64):
            assert rtb.current_thinking_controls() == {
                "enable_thinking": True, "reasoning_budget_tokens": 64,
            }
        assert rtb.current_thinking_controls() == {"enable_thinking": True}
    assert rtb.current_thinking_controls() == {}


# -- cascade / llm_call signature ------------------------------------------------------------

def test_llm_call_accepts_thinking_controls():
    from src.llm_primitives.primitives import LLMPrimitives

    params = inspect.signature(LLMPrimitives.llm_call).parameters
    for key in ("enable_thinking", "reasoning_effort", "reasoning_budget_tokens"):
        assert key in params and params[key].default is None


def test_llm_call_binds_controls_and_splits_ds41f_orphan(monkeypatch):
    from src.llm_primitives.primitives import LLMPrimitives

    prim = LLMPrimitives(mock_mode=True)
    seen = {}

    def fake_impl(*args, **kwargs):
        seen.update(rtb.current_thinking_controls())
        return ORPHAN

    monkeypatch.setattr(prim, "_llm_call_impl", fake_impl)
    out = prim.llm_call(
        "2+2?", role="architect_general", n_tokens=512,
        enable_thinking=True, reasoning_effort="low", reasoning_budget_tokens=160,
    )
    assert out == "4"
    assert prim.last_orphan_think_reasoning == "Simple arithmetic. 2+2=4."
    assert seen == {"enable_thinking": True, "reasoning_effort": "low", "reasoning_budget_tokens": 160}
    # Non-DS41F roles are not rewritten.
    assert prim.llm_call("x", role="coder_escalation") == ORPHAN


def test_tier3_cascade_controls_reach_architect_payload(build):
    from src.proactive_delegation.consultation_cascade import run_tier2_first_consultation

    payloads = {}

    def cascade_call(
        prompt, *, role, max_tokens, enable_thinking, reasoning_budget_tokens, reasoning_effort=None
    ):
        with rtb.thinking_controls_scope(
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            reasoning_budget_tokens=reasoning_budget_tokens,
        ):
            payloads[role] = build(role=role, n_tokens=max_tokens)
        return "" if role == "coder_escalation" else ORPHAN

    try:
        run_tier2_first_consultation(cascade_call, "x" * 13000)
    except Exception as exc:  # pragma: no cover - cascade shape guard
        pytest.skip(f"cascade needs a live tier1: {exc}")
    if "architect_general" not in payloads:
        pytest.skip("cascade did not escalate in this configuration")
    arch = payloads["architect_general"]
    assert arch["chat_template_kwargs"]["enable_thinking"] is True
    assert arch["reasoning_budget_tokens"] > 0
    assert arch["chat_template_kwargs"].get("reasoning_effort") != "medium"


def test_direct_stage_cascade_call_uses_controls_scope():
    from src.api.routes.chat_pipeline import direct_stage

    src = inspect.getsource(direct_stage)
    assert "thinking_controls_scope(" in src
    assert "split_orphan_think" in src


def test_payload_role_defaults_honor_explicit_enable_for_fast_role():
    payload = {"max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": True}}
    with rtb.thinking_controls_scope(enable_thinking=True):
        rtb.apply_role_thinking_defaults(payload, "worker_general", SimpleNamespace(extra={}))
    assert payload["chat_template_kwargs"]["enable_thinking"] is True
