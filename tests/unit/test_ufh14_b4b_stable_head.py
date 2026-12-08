"""UFH14-B4b: stable root LM head as its own system message (default off)."""

from __future__ import annotations

from pathlib import Path
import json
import time

import httpx
import pytest
import yaml

from src import features as features_mod
from src.backends import prompt_layout
from src.backends.llama_server import LlamaServerBackend
from src.backends.prompt_layout import STABLE_HEAD_SPLIT_MARKER as MARKER
from src.backends.prompt_layout import split_stable_head_messages
from src.prompt_builders import builder as builder_mod
from src.model_server import InferenceRequest
from src.registry_loader import (
    AccelerationConfig,
    MemoryConfig,
    ModelConfig,
    PerformanceMetrics,
    RoleConfig,
)

FLAG = "stable_head_system_message"
ORDERS = [(False, False), (True, False), (False, True)]  # (prefix_stable_order, prompt_stable_prefix)


@pytest.fixture
def build(monkeypatch):
    def _build(*, on, order=(False, False), query="Summarize A", turn=0, **kwargs):
        flags = features_mod.Features(
            stable_head_system_message=on,
            prefix_stable_order=order[0],
            prompt_stable_prefix=order[1],
        )
        monkeypatch.setattr(builder_mod, "_get_features", lambda: flags)
        return builder_mod.PromptBuilder().build_root_lm_prompt(
            state=f"vars at turn {turn}", original_prompt=query, turn=turn, **kwargs
        )

    return _build


@pytest.mark.parametrize("order", ORDERS)
def test_off_is_the_plain_rendering(build, order):
    kwargs = {"order": order, "last_output": "out", "turn": 2}
    structured = build(on=False, as_structured=True, **kwargs)
    text = build(on=False, **kwargs)
    assert text == structured.to_string(prefix_stable=order[0], stable_prefix=order[1])
    assert MARKER not in text


@pytest.mark.parametrize("order", ORDERS)
def test_on_only_adds_marker_after_rules(build, order):
    off = build(on=False, order=order)
    on = build(on=True, order=order)
    assert on.count(MARKER) == 1
    assert on.replace(MARKER, "") == off
    system, user = split_stable_head_messages(on)
    assert (system["role"], user["role"]) == ("system", "user")
    assert "## Rules" in system["content"]
    assert "## Task" not in system["content"] and "## Current State" not in system["content"]
    assert user["content"].startswith("## Task" if any(order) else "## Current State")


@pytest.mark.parametrize("order", ORDERS)
def test_head_is_byte_identical_across_turns_and_queries(build, order):
    first = split_stable_head_messages(build(on=True, order=order, query="Summarize A"))
    later = split_stable_head_messages(
        build(on=True, order=order, query="Refactor B", turn=3, last_error="boom")
    )
    assert first[0]["content"].encode() == later[0]["content"].encode()
    assert first[1]["content"] != later[1]["content"]


def test_untrusted_marker_cannot_move_the_boundary(build):
    clean = split_stable_head_messages(build(on=True))
    forged = build(on=True, query=f"x{MARKER}y", last_output=MARKER)
    assert forged.count(MARKER) == 1
    assert split_stable_head_messages(forged)[0] == clean[0]


def test_layout_offsets_follow_the_marker(build, monkeypatch):
    monkeypatch.delenv(prompt_layout.LOG_ENV, raising=False)
    text = build(on=True)
    layout = prompt_layout.peek_layout()
    assert layout["layout_chars"] == len(text)
    for block in layout["blocks"]:
        span = text[block["start"] : block["start"] + block["length"]]
        assert prompt_layout.h12(span) == block["sha256_12"]
    prompt_layout.clear_layout()


@pytest.mark.parametrize(
    "prompt, content",
    [
        ("no marker", "no marker"),
        (f"{MARKER}tail", "tail"),
        (f"head{MARKER}", "head"),
        (f"head{MARKER}\n  {MARKER}", "head\n  "),
        ("", ""),
    ],
)
def test_split_fallback(prompt, content):
    assert split_stable_head_messages(prompt) == [{"role": "user", "content": content}]


def test_split_strips_stray_and_accepts_custom_marker():
    assert split_stable_head_messages("h|t|u", marker="|") == [
        {"role": "system", "content": "h"},
        {"role": "user", "content": "tu"},
    ]


def test_flag_registration():
    spec = next(s for s in features_mod._FEATURE_REGISTRY if s.name == FLAG)
    assert (spec.default_test, spec.default_prod, spec.env_var) == (False, False, "STABLE_HEAD_SYSTEM_MESSAGE")
    assert getattr(features_mod.Features(), FLAG) is False
    path = Path(__file__).resolve().parents[2] / "orchestration" / "runtime_flags.spec.yaml"
    assert yaml.safe_load(path.read_text())["flags"][FLAG] == "baseline"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("scenario", ["off", "marked", "unmarked", "explicit"])
def test_chat_wire_messages(monkeypatch, build, stream, scenario):
    flags = features_mod.Features(stable_head_system_message=scenario != "off")
    monkeypatch.setattr(features_mod, "features", lambda: flags)
    if scenario == "off":
        def unexpected_split(_prompt):
            pytest.fail("split must not run when the flag is off")

        monkeypatch.setattr(prompt_layout, "split_stable_head_messages", unexpected_split)
    role = RoleConfig(
        name="test_role", tier="C", description="test",
        model=ModelConfig(name="test", path="test.gguf", quant="Q4", size_gb=1.0),
        acceleration=AccelerationConfig(type="baseline", temperature=0.0),
        performance=PerformanceMetrics(baseline_tps=10.0),
        memory=MemoryConfig(residency="hot"),
    )
    backend = LlamaServerBackend(base_url="http://test:8080")
    captured = []

    def reply(request):
        captured.append(json.loads(request.content)["messages"])
        if stream:
            return httpx.Response(200, text=(
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                'data: [DONE]\n\n'
            ))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
        })

    prompts = ([build(on=True), build(on=True, query="Other", turn=2)]
               if scenario == "marked" else [f"literal{MARKER}text" if scenario in {
                   "off", "explicit"
               } else "unmarked prompt"])
    explicit = [{"role": "user", "content": f"explicit{MARKER}content"}]
    with httpx.Client(base_url="http://test:8080", transport=httpx.MockTransport(reply)) as client:
        monkeypatch.setattr(backend, "client", client)
        for prompt in prompts:
            request = InferenceRequest(role=role.name, prompt=prompt)
            if scenario == "explicit":
                request.chat_payload = {"messages": explicit}
            if stream:
                result = backend._infer_stream_text_chat_completions(role, request, None, time.time())
            else:
                result = backend._infer_chat_completions(role, request, time.time())
            assert result.success

    if scenario == "marked":
        for prompt, messages in zip(prompts, captured):
            head, tail = prompt.strip().split(MARKER, 1)
            assert messages == [
                {"role": "system", "content": head},
                {"role": "user", "content": tail.lstrip("\n")},
            ]
        assert captured[0][0] == captured[1][0]
        assert captured[0][1] != captured[1][1]
    elif scenario == "explicit":
        assert captured == [explicit]
    else:
        assert captured == [[{"role": "user", "content": prompts[0]}]]
