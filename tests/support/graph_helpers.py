"""Shared graph test helpers/doubles (mock REPL, mock primitives, deps/state factories)."""

from __future__ import annotations

from dataclasses import dataclass

from src.graph.state import GraphConfig, TaskDeps, TaskState
from src.roles import Role


@dataclass
class MockREPLResult:
    output: str = ""
    is_final: bool = False
    error: str | None = None


@dataclass
class MockREPLConfig:
    timeout_seconds: int = 30


class MockREPL:
    def __init__(self, results: list[MockREPLResult] | None = None):
        self._results = results or [MockREPLResult(output="hello", is_final=True)]
        self._idx = 0
        self.config = MockREPLConfig()
        self.artifacts = {}
        self._tool_invocations = 0

    def execute(self, code: str) -> MockREPLResult:
        if self._idx < len(self._results):
            result = self._results[self._idx]
            self._idx += 1
            return result
        return MockREPLResult(output="", is_final=True)

    def get_state(self) -> dict:
        return {"files": {}, "vars": {}}


class MockPrimitives:
    def __init__(self, responses: list[str] | None = None):
        self._responses = responses or ["FINAL('hello')"]
        self._idx = 0

    def llm_call(self, prompt, role=None, n_tokens=None, **kwargs) -> str:
        if self._idx < len(self._responses):
            resp = self._responses[self._idx]
            self._idx += 1
            return resp
        return "FINAL('done')"


def make_deps(
    repl_results: list[MockREPLResult] | None = None,
    llm_responses: list[str] | None = None,
    config: GraphConfig | None = None,
) -> TaskDeps:
    return TaskDeps(
        primitives=MockPrimitives(llm_responses),
        repl=MockREPL(repl_results),
        config=config or GraphConfig(max_retries=2, max_escalations=2, max_turns=10),
    )


def make_state(**kwargs) -> TaskState:
    defaults = {
        "task_id": "test-001",
        "prompt": "test prompt",
        "current_role": Role.FRONTDOOR,
        "role_history": ["frontdoor"],
        "max_turns": 10,
    }
    defaults.update(kwargs)
    return TaskState(**defaults)
