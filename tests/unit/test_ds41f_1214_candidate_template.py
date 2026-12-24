"""Offline byte parity for the opt-in DS41F-1214 chat template."""

import hashlib
import json
import os
from pathlib import Path

import pytest
from jinja2 import Environment

from src.runtime import ds41f_render_diff as diff
from tests.unit.test_ds41f_render_and_pier_allowlist import GOLDEN_SHA256

TEMPLATE = (
    Path(__file__).resolve().parents[2] / "orchestration/templates/ds41f_1214_candidate_v2.jinja"
)
TEXT_CASES = [
    (case, digest)
    for case, digest in zip(diff.conversations(), GOLDEN_SHA256, strict=True)
    if case.feature != "multimodal"
]


@pytest.fixture(scope="module")
def candidate():
    env = Environment(autoescape=False)
    # Match llama.cpp's tojson filter, which emits JSON without HTML escaping.
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    return env.from_string(TEMPLATE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def encoder():
    path = os.environ.get("DS41F_ENCODER")
    return diff.load_encoder(Path(path)) if path else None


@pytest.mark.parametrize(("case", "digest"), TEXT_CASES, ids=[case.name for case, _ in TEXT_CASES])
def test_candidate_matches_pinned_encoder(candidate, encoder, case, digest):
    request = case.request()
    messages = request["messages"]
    # llama.cpp parses OpenAI argument strings before invoking the template.
    for message in messages:
        for call in message.get("tool_calls", ()):
            function = call["function"]
            function["arguments"] = json.loads(function["arguments"])

    actual = candidate.render(
        messages=messages,
        tools=request.get("tools"),
        add_generation_prompt=True,
        **request["chat_template_kwargs"],
    ).encode("utf-8")
    if encoder is not None:
        assert actual == case.golden(encoder).encode("utf-8")
    assert hashlib.sha256(actual).hexdigest() == digest
