"""Shared payload builders, chat-template stripping, and timeout helpers (A2-06, A2-20)."""

from __future__ import annotations

import json
from typing import Any, Callable

import httpx

from src import spec_policy


def sanitize_json_schema_for_llama_gbnf(schema: Any) -> Any:
    """Copy of ``schema`` without large repetition bounds (llama-server GBNF 500s on them)."""
    if isinstance(schema, dict):
        out: dict[str, Any] = {}
        for k, v in schema.items():
            lim = 64 if k in ("maxLength", "minLength") else 16 if k in ("maxItems", "minItems") else None
            if lim is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and v > lim:
                continue
            out[k] = sanitize_json_schema_for_llama_gbnf(v)
        return out
    if isinstance(schema, list):
        return [sanitize_json_schema_for_llama_gbnf(v) for v in schema]
    return schema


def strip_chat_template(prompt: str | None) -> str:
    """Strip defensive prior chat-template wrappers so /v1/chat/completions sees raw user text."""
    user_content = prompt or ""
    for marker in ("<|im_start|>user\n", "<|im_start|>user "):
        if user_content.startswith(marker):
            user_content = user_content[len(marker):]
            for closer in ("<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>"):
                idx = user_content.rfind(closer)
                if idx > 0:
                    user_content = user_content[:idx]
            break
    if user_content.startswith("<start_of_turn>user\n"):
        user_content = user_content[len("<start_of_turn>user\n"):]
        for closer in ("<end_of_turn>\n<start_of_turn>model\n", "<end_of_turn>"):
            idx = user_content.rfind(closer)
            if idx > 0:
                user_content = user_content[:idx]
    return user_content.strip()


def request_timeout(
    request: Any,
    config: Any,
    *,
    stream: bool,
) -> tuple[httpx.Timeout, float]:
    """Build an httpx.Timeout covering the full request budget (EV-BASELINE-E7).

    Zero bytes arrive during long prompt eval (streaming) or full generation
    (non-streaming), so ``read`` must cover the full request budget rather than
    a fixed 120s cap (EV-BASELINE-E7 saw 11/12 timeouts at 119-120s on
    reasoning/long-context suites under a 420s eval budget). Interactive calls
    stay bounded because their overall budget is short (60s SLA).

    Returns:
        (timeout, overall_seconds)
    """
    overall = float(request.timeout or config.timeout)
    pool_timeout = overall if stream else 30.0
    return (
        httpx.Timeout(
            connect=config.connect_timeout,
            read=overall,
            write=overall,
            pool=pool_timeout,
        ),
        overall,
    )


def build_chat_payload(
    role_config: Any,
    request: Any,
    *,
    base_url: str,
    stream: bool,
    apply_sampling: Callable[[dict[str, Any], Any, Any], None],
    apply_schema: Callable[[dict[str, Any], Any], None],
    chat_payload_fn: Callable[[Any], dict[str, Any] | None],
    cache_prompt_fn: Callable[[Any], bool],
    apply_pinned_slot_fn: Callable[[dict[str, Any], Any], None],
    chat_template_kwargs_fn: Callable[[Any, Any], dict[str, Any] | None],
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    """Build a /v1/chat/completions payload shared by batch and streaming lanes.

    Returns:
        (payload, user_content_for_logging, chat_payload)
    """
    user_content = strip_chat_template(request.prompt)
    chat_payload = chat_payload_fn(request)
    if chat_payload is not None:
        messages = [dict(m) for m in chat_payload.get("messages") or []]
        if not stream:
            user_content = json.dumps(messages, sort_keys=True)
    else:
        messages = [{"role": "user", "content": user_content}]

    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": request.n_tokens if request.n_tokens > 0 else 4096,
        "stream": stream,
        "cache_prompt": cache_prompt_fn(request),
    }
    apply_pinned_slot_fn(payload, request)
    if chat_payload is not None:
        if not stream and chat_payload.get("tools"):
            # v10 exposes raw generated text only in this transient field.
            payload["verbose"] = True
        if chat_payload.get("tools") is not None:
            payload["tools"] = chat_payload["tools"]
        if chat_payload.get("tool_choice") is not None:
            payload["tool_choice"] = chat_payload["tool_choice"]

    apply_sampling(payload, role_config, request)
    from src.routing.stopharm_control import apply_stopharm_to_payload

    apply_stopharm_to_payload(payload, request)

    if not stream:
        # Translate request.n_probs (or rtg_ask_telemetry) to OpenAI logprobs/top_logprobs.
        _req_probs = getattr(request, "n_probs", None)
        _n_probs = int(_req_probs) if _req_probs else None
        if not _n_probs:
            from src.features import features as _ask_chat_features

            if (
                _ask_chat_features().rtg_ask_telemetry
                and not str(role_config.name).startswith("architect")
            ):
                from src.orchestration.ask_telemetry import ask_telemetry_n_probs

                _ask_n_probs = ask_telemetry_n_probs()
                if _ask_n_probs > 0:
                    _n_probs = _ask_n_probs
        if _n_probs and _n_probs > 0:
            payload["logprobs"] = True
            payload["top_logprobs"] = max(1, min(int(_n_probs), 128))
            if getattr(request, "post_sampling_probs", False):
                payload["post_sampling_probs"] = True

    if request.stop_sequences:
        payload["stop"] = request.stop_sequences
    apply_schema(payload, request)
    spec_policy.apply_to_payload(payload, getattr(request, "speculative_n_max", None))
    # UFH-CDOPD: per-request LoRA mode (0.0|1.0) only for LoRA backends (:8070); else no-op.
    from src.ufh_controls import apply_lora_to_payload

    apply_lora_to_payload(payload, base_url)

    ctk = chat_template_kwargs_fn(role_config, request)
    if ctk:
        payload["chat_template_kwargs"] = ctk

    from src.backends.repl_thinking_budget import (
        apply_role_thinking_defaults,
        apply_thinking_controls,
        clamp_payload_thinking_budget,
        request_fields,
    )

    _role = getattr(request, "role", None) or getattr(role_config, "name", "")
    payload.update(request_fields(request, ctk))
    # Wave O.1: explicit caller controls (cascade enable_thinking / reasoning_effort /
    # reasoning_budget_tokens) win over registry defaults independently of repl_thinking_budget,
    # and DS41F reasoning_effort is coerced to a template-valid value (never "medium").
    apply_thinking_controls(payload, _role)
    clamp_payload_thinking_budget(
        payload, role_name=str(getattr(role_config, "name", "") or "") or None
    )
    apply_role_thinking_defaults(
        payload, getattr(request, "role", None) or getattr(role_config, "name", ""), request
    )

    from src.security.special_token_defang import defang_chat_payload

    defang_chat_payload(payload, base_url)

    if stream:
        payload["stream_options"] = {"include_usage": True}

    return payload, user_content, chat_payload
