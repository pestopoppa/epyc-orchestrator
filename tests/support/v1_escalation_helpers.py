"""Shared fakes/helpers for /v1 escalation tests."""

from __future__ import annotations

from typing import Any

from src.features import reset_features

MCQ = (
    "Which gas makes up most of Earth's atmosphere?\n"
    "A) Oxygen\nB) Nitrogen\nC) Argon\nD) Carbon dioxide\nAnswer with the letter."
)
FRONTDOOR_ANSWER = "The answer is A) Oxygen, because it is what we breathe in every single breath."
QUALITY_ANSWER = "B) Nitrogen."
READ_TOOL = {
    "type": "function",
    "function": {"name": "read", "parameters": {"type": "object", "properties": {}}},
}
TOOL_CALL = {
    "id": "call_abc",
    "type": "function",
    "function": {"name": "read", "arguments": "{}"},
}

# (prompt_ms, gen_ms, tokens, prompt_tokens) per role — what llama-server's
# timings/usage would report for one call.
TIMINGS = {
    "frontdoor": (40.0, 160.0, 17, 91),
    "architect_general": (1250.0, 3750.5, 12, 300),
    "architect_critic": (1250.0, 3750.5, 12, 300),
    "coder_escalation": (900.0, 2100.0, 40, 280),
    "worker_general": (100.0, 400.0, 30, 150),
}


class FakePrimitives:
    """The seam /v1 calls, with LLMPrimitives' per-request accumulators."""

    def __init__(
        self,
        *,
        server_urls: dict[str, str],
        registry: Any,
        answers: dict[str, Any],
        client_result: dict[str, Any] | None = None,
    ) -> None:
        self.server_urls = dict(server_urls)
        self.registry = registry
        self.answers = answers
        self.client_result = client_result
        self.calls: list[dict[str, Any]] = []
        self.total_calls = 0
        self.total_tokens_generated = 0
        self.total_prompt_eval_ms = 0.0
        self.total_generation_ms = 0.0
        self.total_prompt_tokens_reported = 0
        self._request_id: str | None = None
        self._trace: dict[str, Any] = {}
        self._last: dict[str, Any] | None = None

    def bind_request_usage(self, request_id: str | None = None) -> None:
        """Mirror the request-owned usage binding used by the real primitive."""
        self._request_id = request_id

    def get_request_usage(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.total_prompt_tokens_reported,
            "completion_tokens": self.total_tokens_generated,
            "total_tokens": self.total_prompt_tokens_reported + self.total_tokens_generated,
            "usage_status": "reported",
            "usage_provenance": ["server_reported"] if self.calls else [],
            "prompt_tokens_details": None,
        }

    def set_request_trace_keys(self, keys):
        self._trace = {k: v for k, v in (keys or {}).items() if v is not None}

    def get_request_trace_keys(self):
        return dict(self._trace)

    def get_last_inference_meta(self):
        return self._last

    def _account(self, kind: str, role: str, prompt: Any, kwargs: dict[str, Any]) -> None:
        self.total_calls += 1
        prompt_ms, gen_ms, tokens, prompt_tokens = TIMINGS.get(role, (0.0, 0.0, 0, 0))
        self.total_prompt_eval_ms += prompt_ms
        self.total_generation_ms += gen_ms
        self.total_tokens_generated += tokens
        self.total_prompt_tokens_reported += prompt_tokens
        self._last = {"role": role, "completion_reason": "stop"}
        self.calls.append(
            {
                "kind": kind,
                "role": role,
                "url": self.server_urls.get(role),
                "trace": dict(self._trace),
                "prompt": prompt,
                "kwargs": kwargs,
            }
        )

    def llm_call(self, prompt, role="worker", n_tokens=None, raise_parked_errors=False, **kwargs):
        role = str(role)
        self._account("llm", role, prompt, {"n_tokens": n_tokens, **kwargs})
        answer = self.answers.get(role, "")
        return answer(prompt) if callable(answer) else answer

    def chat_completion_call(
        self, messages, role, tools=None, tool_choice=None, n_tokens=None, **kw
    ):
        role = str(role)
        self._account("chat", role, messages, {"n_tokens": n_tokens, **kw})
        prompt_ms, gen_ms, tokens, prompt_tokens = TIMINGS[role]
        return {
            **self.client_result,
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": tokens},
        }

    def consultant_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["url"] == self.server_urls["architect_general"]]


def _install(env, *, client_result=None, answers=None) -> dict[str, Any]:
    holder: dict[str, Any] = {}
    default_answers = {
        "architect_general": QUALITY_ANSWER,
        "coder_escalation": QUALITY_ANSWER,
        "frontdoor": '"the answer"',
    }
    if answers:
        default_answers.update(answers)

    def _factory(**kwargs):
        holder["kwargs"] = kwargs
        holder["fake"] = FakePrimitives(
            server_urls=kwargs["server_urls"],
            registry=kwargs.get("registry"),
            answers=default_answers,
            client_result=client_result
            or {"content": FRONTDOOR_ANSWER, "tool_calls": [], "finish_reason": "stop"},
        )
        return holder["fake"]

    import src.llm_primitives as llm_primitives_module

    env.monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", _factory)
    return holder


def _body(**overrides) -> dict[str, Any]:
    body = {
        "model": "orchestrator",
        "messages": [{"role": "user", "content": MCQ}],
        "tools": [READ_TOOL],
        "x_tool_mode": "client",
        "x_session_id": "ses_te1",
        "x_show_routing": True,
    }
    body.update(overrides)
    return body


def _force_quality_issue(env) -> None:
    env.monkeypatch.setenv("ORCHESTRATOR_GENERATION_MONITOR", "1")
    reset_features()
    import src.api.routes.chat_pipeline.stages as stages

    env.monkeypatch.setattr(stages, "_detect_output_quality_issue", lambda answer: "repetition")
