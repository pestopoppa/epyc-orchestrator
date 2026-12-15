"""Deterministic extract/verify/fix pattern inspired by microsoft/interwhen (MIT).

Feedback is advisory SSE metadata, never execution authorization or an automatic repair.
Only complete fenced blocks and newline-terminated CALL/TOOL records are checked.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from functools import wraps
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from src.features import features


@dataclass(frozen=True)
class ExtractedStep:
    kind: str
    content: str
    start: int = 0
    end: int = 0


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    verifier_name: str
    diagnostic: str
    elapsed_ms: float


def is_verify_monitor_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_INTERWHEN_VERIFY_MONITOR") == "1" or bool(
        getattr(features(), "interwhen_verify_monitor", False)
    )


class VerifyMonitor(ABC):
    @abstractmethod
    def step_extractor(self, buffer: str) -> list[ExtractedStep]: ...

    @abstractmethod
    def verify(self, step: ExtractedStep) -> VerificationResult: ...

    @abstractmethod
    def fix(self, step: ExtractedStep, result: VerificationResult) -> str: ...


class PythonSyntaxVerifier:
    kind = "python"

    def check(self, content: str) -> None:
        compile(ast.parse(content), "<monitor>", "exec")


class JsonSchemaVerifier:
    kind = "json"

    def __init__(self, required_keys=(), types=None):
        self.required_keys = tuple(required_keys)
        self.types = dict(types or {})

    def check(self, content: str) -> None:
        value = json.loads(content)
        if self.required_keys or self.types:
            if not isinstance(value, dict):
                raise ValueError("expected an object")
            for key in self.required_keys:
                if key not in value:
                    raise ValueError(f"missing required key: {key}")
            for key, expected in self.types.items():
                if key in value and type(value[key]) is not expected:
                    raise ValueError(f"incorrect type for key: {key}")


class ToolPolicyVerifier:
    kind = "tool"

    def __init__(
        self, allowlist=(), argument_types=None, banned_commands=("rm", "sudo", "shutdown")
    ):
        self.allowlist = frozenset(allowlist)
        self.argument_types = dict(argument_types or {})
        self.banned_commands = frozenset(banned_commands)

    def check(self, content: str) -> None:
        record = json.loads(content)
        if not isinstance(record, dict) or set(record) != {"name", "arguments"}:
            raise ValueError("expected name and arguments")
        if not isinstance(record["name"], str) or record["name"] not in self.allowlist:
            raise ValueError("tool is not allowed")
        arguments = record["arguments"]
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        expected = self.argument_types.get(record["name"], {})
        for key, kind in expected.items():
            if key not in arguments or type(arguments[key]) is not kind:
                raise ValueError(f"invalid argument: {key}")
        words = re.findall(r"[\w]+", json.dumps(arguments).lower())
        if self.banned_commands.intersection(words):
            raise ValueError("banned command")


class PytestVerifier:
    """Explicit trusted-tests only; a subprocess/temp directory is NOT a security sandbox.

    Candidates accept only literal assignments, preventing executable payloads;
    supplied trusted test source runs against those values, with plugin autoload disabled and a timeout.
    """

    kind = "pytest"

    def __init__(self, *, enabled=False, trusted_test_source="", timeout=2.0):
        self.enabled = enabled
        self.source = trusted_test_source
        self.timeout = min(max(timeout, 0.1), 5.0)

    def check(self, content: str) -> None:
        if not self.enabled:
            raise ValueError("pytest verifier is disabled")
        tree = ast.parse(content)
        for statement in tree.body:
            if not isinstance(statement, ast.Assign) or not all(
                isinstance(target, ast.Name) for target in statement.targets
            ):
                raise ValueError("pytest candidates require literal assignments only")
            ast.literal_eval(statement.value)
        with tempfile.TemporaryDirectory(prefix="verify-monitor-") as directory:
            target = Path(directory) / "test_trusted.py"
            target.write_text(content + "\n" + self.source, encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-p",
                    "no:cacheprovider",
                    "-o",
                    "addopts=",
                    "-q",
                    str(target),
                ],
                cwd=directory,
                env={"PATH": os.defpath, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self.timeout,
                check=False,
            )
            if result.returncode:
                raise ValueError("trusted targeted pytest failed")


class CompositeVerifyMonitor(VerifyMonitor):
    def __init__(self, verifiers=None):
        self.verifiers = (
            tuple(verifiers)
            if verifiers is not None
            else (
                PythonSyntaxVerifier(),
                JsonSchemaVerifier(),
                ToolPolicyVerifier(),
            )
        )

    def step_extractor(self, buffer: str) -> list[ExtractedStep]:
        if not isinstance(buffer, str):
            return []
        steps = []
        spans = []
        for match in re.finditer(r"```(python|py|json|pytest)[ \t]*\n(.*?)\n```", buffer, re.S):
            kind = "python" if match[1] == "py" else match[1]
            steps.append(ExtractedStep(kind, match[2], match.start(), match.end()))
            spans.append((match.start(), match.end()))
        for match in re.finditer(r"^(?:CALL|TOOL)[ \t]+([^\n]*)\n", buffer, re.M):
            if not any(start <= match.start() < end for start, end in spans):
                # Ignore invocations inside an unfinished fenced block too.
                if buffer[: match.start()].count("```") % 2 == 0:
                    steps.append(ExtractedStep("tool", match[1], match.start(), match.end()))
        return sorted(steps, key=lambda step: step.start)

    def verify(self, step: ExtractedStep) -> VerificationResult:
        start = time.perf_counter()
        names = []
        diagnostic = ""
        for verifier in self.verifiers:
            if verifier.kind != step.kind:
                continue
            names.append(type(verifier).__name__)
            try:
                verifier.check(step.content)
            except Exception as exc:
                diagnostic = f"{type(exc).__name__}: {exc}"[:240]
                break
        return VerificationResult(
            not diagnostic,
            "+".join(names) or "NoApplicableVerifier",
            diagnostic,
            (time.perf_counter() - start) * 1000,
        )

    def fix(self, step: ExtractedStep, result: VerificationResult) -> str:
        return f"Correct the {step.kind} step: {result.diagnostic}" if not result.passed else ""


class VerifyMonitorRunner:
    def __init__(self, monitor=None, *, max_interventions=3, max_buffer_chars=262144):
        self.monitor = monitor if monitor is not None else CompositeVerifyMonitor()
        self.max_interventions = max(0, max_interventions)
        self.max_buffer_chars = max_buffer_chars
        self.buffer = ""
        self.seen = set()
        self.results = []
        self.feedback = []
        self.latencies_ms = []
        self.exhausted = False

    def feed(self, chunk) -> list[dict]:
        if not isinstance(chunk, str) or self.exhausted:
            return []
        if len(self.buffer) + len(chunk) > self.max_buffer_chars:
            self.exhausted = True
            return []
        self.buffer += chunk
        events = []
        start = time.perf_counter()
        try:
            for step in self.monitor.step_extractor(self.buffer):
                key = (step.start, step.end, step.kind)
                if key in self.seen:
                    continue
                self.seen.add(key)
                result = self.monitor.verify(step)
                self.results.append(result)
                hint = ""
                if not result.passed and len(self.feedback) < self.max_interventions:
                    hint = self.monitor.fix(step, result)
                    self.feedback.append(hint)
                events.append(
                    {
                        "event": "verification",
                        "data": json.dumps({**asdict(result), "feedback": hint}),
                    }
                )
        except Exception:
            # Monitoring is advisory and must never break the response stream.
            self.exhausted = True
        self.latencies_ms.append((time.perf_counter() - start) * 1000)
        return events


def monitor_stream(generate):
    """Wrap only the public stream entry point; OFF forwards original event objects."""

    @wraps(generate)
    async def wrapped(*args, monitor=None, **kwargs):
        runner = None
        if monitor is not None or is_verify_monitor_enabled():
            runner = (
                monitor
                if isinstance(monitor, VerifyMonitorRunner)
                else VerifyMonitorRunner(monitor)
            )
        async for event in generate(*args, **kwargs):
            yield event
            if runner is not None and isinstance(event, dict) and event.get("event") == "token":
                try:
                    data = event.get("data")
                    data = json.loads(data) if isinstance(data, str) else data
                    chunk = data.get("content") if isinstance(data, dict) else None
                except (ValueError, TypeError):
                    chunk = None
                for outcome in runner.feed(chunk):
                    yield outcome

    return wrapped
