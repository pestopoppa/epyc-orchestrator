"""Opt-in DS41F-1214 golden prompt comparison, with no inference calls."""

import argparse
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ENCODER_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
ENCODER_SHA256 = "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f"
MODEL = "DeepSeek-V4.1-Flash-1214"

Message = dict[str, Any]


@dataclass(frozen=True)
class Conversation:
    name: str
    feature: str
    messages: tuple[Message, ...]
    thinking: bool = True
    preserve_thinking: bool = True
    effort: int | str | None = 20
    tools: tuple[Message, ...] = ()
    stop: tuple[str, ...] = ()

    def request(self) -> Message:
        kwargs = {
            "enable_thinking": self.thinking,
            "preserve_thinking": self.preserve_thinking,
        }
        if self.effort is not None:
            kwargs["reasoning_effort"] = self.effort
        body = {"messages": deepcopy(list(self.messages)), "chat_template_kwargs": kwargs}
        if self.tools:
            body.update(tools=deepcopy(list(self.tools)), parallel_tool_calls=True)
        if self.stop:
            body["stop"] = list(self.stop)
        return body

    def golden(self, encode) -> str:
        messages = deepcopy(list(self.messages))
        if self.tools:
            if messages[0]["role"] != "system":
                messages.insert(0, _message("system", ""))
            messages[0]["tools"] = deepcopy(list(self.tools))
        return encode(
            messages,
            thinking_mode="thinking" if self.thinking else "chat",
            drop_thinking=not self.preserve_thinking,
            reasoning_effort=self.effort,
        )


def _message(role: str, content: Any, **fields: Any) -> Message:
    return {"role": role, "content": content, **fields}


def _tool(name: str, parameter: str, kind: str) -> Message:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Look up {name}.",
            "parameters": {
                "type": "object",
                "properties": {parameter: {"type": kind}},
                "required": [parameter],
            },
        },
    }


def _call(call_id: str, name: str, **arguments: Any) -> Message:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def conversations() -> tuple[Conversation, ...]:
    """Build fresh fixtures so renderers can mutate their inputs independently."""
    history = (
        _message("user", "What did the meter show?"),
        _message("assistant", "It read 12.", reasoning_content="Read the first value."),
    )
    followup = _message("user", "Compare that with 15.")
    dialogue = (*history, followup)
    system = _message("system", "Keep units in the answer.")
    mid_system = _message("system", "Use metric units from here on.")
    tools = (_tool("weather", "city", "string"), _tool("stock", "symbols", "array"))
    ask = (*history, _message("user", "Get weather and prices."))
    weather = _call("call_a", "weather", city="Zürich")
    stock = _call("call_b", "stock", symbols=["A", "B"])
    planned = _message(
        "assistant", "", reasoning_content="Fetch both.", tool_calls=[weather, stock]
    )
    a = _message("tool", "17 °C", tool_call_id="call_a")
    b = _message("tool", '{"A":7,"B":9}', tool_call_id="call_b")
    eos = "<｜end▁of▁sentence｜>"
    media = {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR"
            "4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC",
        },
    }
    return (
        Conversation("chat", "thinking-mode", (*history, followup), thinking=False),
        Conversation("think-drop", "thinking-history", dialogue, preserve_thinking=False),
        Conversation("think-keep", "thinking-history", dialogue),
        Conversation(
            "effort-default",
            "reasoning-effort",
            (system, *dialogue),
            effort=None,
            preserve_thinking=False,
        ),
        Conversation("effort-min", "reasoning-effort", dialogue, effort=1, preserve_thinking=False),
        Conversation(
            "effort-max", "reasoning-effort", dialogue, effort=100, preserve_thinking=False
        ),
        Conversation(
            "effort-alias",
            "reasoning-effort",
            (system, *dialogue),
            effort="low",
            preserve_thinking=False,
        ),
        Conversation(
            "mid-system",
            "system-transition",
            (*history, mid_system, followup),
            preserve_thinking=False,
        ),
        Conversation(
            "system-tail",
            "system-transition",
            (system, *history, mid_system),
            preserve_thinking=False,
        ),
        Conversation("parallel", "parallel-tool-calls", (system, *ask, planned, a, b), tools=tools),
        Conversation("reverse-results", "tool-result-order", (*ask, planned, b, a), tools=tools),
        Conversation(
            "tool-results-followup",
            "tool-result-merge",
            (*ask, planned, a, b, followup),
            tools=tools,
        ),
        Conversation(
            "tool-results-next-round",
            "tool-result-transition",
            (*ask, planned, a, b, _message("assistant", "Both fetched."), followup),
            tools=tools,
            preserve_thinking=False,
        ),
        Conversation(
            "single-tool",
            "tool-arguments",
            (*ask, _message("assistant", "", tool_calls=[weather]), a),
            tools=tools,
            thinking=False,
        ),
        Conversation(
            "nested-arguments",
            "tool-arguments",
            (
                *ask,
                _message(
                    "assistant",
                    "",
                    tool_calls=[
                        _call("call_b", "stock", symbols=[{"z": 1, "a": [True, None, "Δ"]}]),
                    ],
                ),
                b,
            ),
            tools=tools,
        ),
        Conversation(
            "argument-stop",
            "literal-stop",
            (
                *ask,
                _message(
                    "assistant",
                    "",
                    tool_calls=[
                        _call("call_a", "weather", city=f"A{eos}</think>B"),
                    ],
                ),
                a,
            ),
            tools=tools,
            stop=(eos, "</think>"),
        ),
        Conversation(
            "user-stop",
            "literal-stop",
            (*history, _message("user", f"Keep {eos}</think> literally.")),
            stop=(eos, "</think>"),
            preserve_thinking=False,
        ),
        Conversation(
            "tool-stop",
            "literal-stop",
            (*ask, planned, a, _message("tool", f"x{eos}\ny", tool_call_id="call_b")),
            tools=tools,
            stop=(eos, "\ny"),
        ),
        Conversation(
            "unicode-and-whitespace",
            "literal-text",
            (*history, _message("user", "  東京 e\u0301\r\n\tfin  ")),
            thinking=False,
        ),
        Conversation(
            "interleaved-image",
            "multimodal",
            (
                *history,
                _message(
                    "user",
                    [
                        {"type": "text", "text": "Before"},
                        media,
                        {"type": "text", "text": "After"},
                    ],
                ),
            ),
        ),
    )


class TemplateRejection(Exception):
    """The render route returned a structured client error for a fixture."""

    def __init__(self, status: int, body: dict):
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class LlamaTemplate:
    """Use the chat server's real template route, with direct connections only."""

    def __init__(self, base: str):
        url = urlsplit(base)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or url.path not in {"", "/"}
        ):
            raise ValueError("server must be an HTTP(S) origin")
        self.base = base.rstrip("/")
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _json(self, route: str, body: Message | None = None) -> Message:
        data = json.dumps(body).encode() if body is not None else None
        request = Request(self.base + route, data, {"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=15) as response:
                return json.load(response)
        except HTTPError as exc:
            with exc:
                if route == "/apply-template" and exc.code in {400, 422}:
                    result = json.load(exc)
                    if isinstance(result, dict) and isinstance(result.get("error"), dict):
                        raise TemplateRejection(exc.code, result) from exc
            raise

    def identity(self) -> Message:
        props = self._json("/props")
        model = props.get("model_path") or props.get("model_alias")
        template = props.get("chat_template")
        if (
            not isinstance(model, str)
            or MODEL not in model
            or not isinstance(template, str)
            or not template
        ):
            raise ValueError("server /props must identify a DS41F-1214 model and its chat template")
        return {
            "model": model,
            "build": props.get("build_info"),
            "vision": props.get("modalities", {}).get("vision"),
            "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        }

    def __call__(self, body: Message) -> str:
        prompt = self._json("/apply-template", body)["prompt"]
        if not isinstance(prompt, str):
            raise ValueError("llama.cpp /apply-template prompt must be a string")
        return prompt


def load_encoder(path: Path):
    """Use the pinned 1214 implementation. Compile verified bytes without a pyc."""
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != ENCODER_SHA256:
        raise ValueError(f"{path} does not match the pinned {MODEL} encoder ({ENCODER_REVISION})")
    namespace = {"__name__": "ds41f_1214_encoding"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace["encode_messages"]


def compare(case: Conversation, encode, render, *, vision: bool | None = None) -> Message:
    """Emit complete, JSON-round-trippable prompts and a UTF-8 byte offset on drift."""
    receipt = {"fixture": case.name, "feature": case.feature}
    golden = case.golden(encode)
    if not isinstance(golden, str):
        raise ValueError("encoder prompt must be a string")
    if case.feature == "multimodal" and vision is False:
        return dict(receipt, status="unsupported-modality", modality="vision", golden=golden)
    try:
        actual = render(case.request())
    except TemplateRejection as exc:
        return dict(
            receipt,
            status="template-rejection",
            http_status=exc.status,
            error=exc.body,
            golden=golden,
        )
    expected_bytes, actual_bytes = golden.encode(), actual.encode()
    if expected_bytes == actual_bytes:
        return dict(receipt, status="match")
    common = next(
        (i for i, (left, right) in enumerate(zip(expected_bytes, actual_bytes)) if left != right),
        min(len(expected_bytes), len(actual_bytes)),
    )
    return dict(
        receipt,
        status="byte-mismatch",
        first_byte=common,
        golden=golden,
        rendered=actual,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--server", required=True, help="DS41F-1214 llama.cpp server origin")
    parser.add_argument(
        "--receipt-only", action="store_true", help="emit gaps without a nonzero exit"
    )
    args = parser.parse_args(argv)

    encode = load_encoder(args.encoder)
    render = LlamaTemplate(args.server)
    identity = render.identity()
    results = [compare(case, encode, render, vision=identity["vision"]) for case in conversations()]
    if render.identity() != identity:
        raise RuntimeError("llama.cpp model, build, or template changed during the render run")
    print(
        json.dumps(
            {"encoder_revision": ENCODER_REVISION, "llama_cpp": identity, "results": results}
        )
    )
    return int(not args.receipt_only and any(row["status"] != "match" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
