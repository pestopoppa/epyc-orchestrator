"""Wave-78 unified runtime hooks facade (P11 + P12 + P7 + P6).

One default-OFF switch (``ORCHESTRATOR_RUNTIME_HOOKS`` or an explicit
``enabled=``) over the already-landed per-box primitives:

* P11 ``wrap_tool_output`` / ``scan_attestation_canary`` / ``preexec_gate``
* P12 ``sandwich_shared_blocks`` / ``filter_notes``
* P7  ``bind_output_variable`` / ``install_repl_bindings``
* P6  ``clamp_shell_timeout`` / ``attach_turn_resource_meter``

Flag OFF: every hook is a byte-identical no-op (inputs returned unchanged, the
same object where possible; namespaces/state untouched; underlying primitives
are always called with ``enabled=False`` so their per-box feature flags cannot
leak in).  Flag ON: each primitive is forced ON and the P11 chain composes as
``raw tool output -> canary scan -> turn taint -> preexec_gate`` with the
envelope wrap applied to the text handed back to the model.

Live dispatch uses ``for_tool_dispatch`` to snapshot only the three independent
A2 flags. It never consults the legacy master switch or enables P12/P7/P6.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from inspect import signature
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Sequence

from src.security.peer_note_sandwich import (
    FilteredBlock,
    RoleProhibitions,
    SharedBlock,
    filter_notes,
    sandwich_shared_blocks,
)
from src.security.tool_output_envelope import (
    CanaryVerdict,
    GateDecision,
    preexec_gate,
    scan_attestation_canary,
    wrap_tool_output,
)

ENV_FLAG = "ORCHESTRATOR_RUNTIME_HOOKS"
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_ACTIVE_TOOL_HOOKS: ContextVar[RuntimeHooks | None] = ContextVar("tool_runtime_hooks", default=None)


def active_tool_hooks() -> RuntimeHooks | None:
    """Request-local hooks while a REPL dispatch is running; never registry-global."""
    return _ACTIVE_TOOL_HOOKS.get()


def runtime_hooks_enabled(enabled: bool | None = None) -> bool:
    """Explicit argument wins, else env, else False."""
    if enabled is not None:
        return bool(enabled)
    return os.environ.get(ENV_FLAG, "").strip().lower() in _TRUTHY


@dataclass(frozen=True)
class ToolOutputResult:
    """Outcome of ingesting one tool output through the P11 chain."""

    text: str
    verdict: CanaryVerdict
    tainted: bool


class RuntimeHooks:
    """Per-turn facade; the enable decision is snapshotted at construction."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        approved_post_targets: Iterable[str] = (),
        tool_output_envelope: bool | None = None,
        tool_output_attest_canary: bool | None = None,
        tool_preexec_gate: bool | None = None,
    ) -> None:
        self.enabled = runtime_hooks_enabled(enabled)
        self.tool_output_envelope = (
            self.enabled if tool_output_envelope is None else tool_output_envelope
        )
        self.tool_output_attest_canary = (
            self.enabled if tool_output_attest_canary is None else tool_output_attest_canary
        )
        self.tool_preexec_gate = self.enabled if tool_preexec_gate is None else tool_preexec_gate
        self.approved_post_targets = tuple(approved_post_targets)
        self.tainted = False
        self.canary_reasons: tuple[str, ...] = ()

    @classmethod
    def for_tool_dispatch(cls, flags: Any) -> RuntimeHooks:
        """Use only the three A2 flags, independent of the legacy master switch."""
        return cls(
            enabled=False,
            tool_output_envelope=flags.tool_output_envelope,
            tool_output_attest_canary=flags.tool_output_attest_canary,
            tool_preexec_gate=flags.tool_preexec_gate,
        )

    def process_tool_result(
        self, result: Any, *, surface: str, source: str, wrap: bool = True
    ) -> Any:
        """Envelope text only; retain native objects and scan their string leaves.

        Structured consumers must keep dictionaries/lists/ToolOutput objects rather
        than receive their repr inside a string envelope.
        """
        if isinstance(result, str):
            return self.ingest_tool_output(result, surface=surface, source=source, wrap=wrap).text
        from src.registry.tool_registry import ToolOutput

        if isinstance(result, ToolOutput) and isinstance(result.output, str):
            text = self.ingest_tool_output(
                result.output, surface=surface, source=source, wrap=wrap
            ).text
            return replace(result, output=text) if text is not result.output else result
        if self.tool_output_attest_canary:
            seen: set[int] = set()

            def scan(value: Any) -> None:
                if isinstance(value, str):
                    self.ingest_tool_output(value, surface=surface, source=source, wrap=False)
                elif id(value) not in seen:
                    seen.add(id(value))
                    if isinstance(value, ToolOutput):
                        scan(value.output)
                    elif isinstance(value, Mapping):
                        for item in value.values():
                            scan(item)
                    elif isinstance(value, (list, tuple)):
                        for item in value:
                            scan(item)

            scan(result)
        return result

    def wrap_dispatch(
        self, dispatch: Callable[..., Any], *, tool_name: str | None = None, wrap: bool = True
    ) -> Callable[..., Any]:
        """Install only when A2 is enabled, leaving default dispatch untouched."""
        parameters = signature(dispatch) if tool_name is not None else None

        @wraps(dispatch)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            name = tool_name if tool_name is not None else args[0]
            arguments = parameters.bind(*args, **kwargs).arguments if parameters else kwargs
            decision = self.gate(name, arguments)
            if not decision.allowed:
                raise PermissionError(decision.reason)
            # Nested registry calls gate too, but the outer boundary owns output
            # processing so strings get exactly one envelope.
            nested = active_tool_hooks() is self
            token = _ACTIVE_TOOL_HOOKS.set(self)
            try:
                result = dispatch(*args, **kwargs)
                return (
                    result
                    if nested
                    else self.process_tool_result(
                        result, surface="cli" if name == "run_shell" else "tool", source=name,
                        wrap=wrap,
                    )
                )
            finally:
                _ACTIVE_TOOL_HOOKS.reset(token)

        return guarded

    # ------------------------------------------------------------------ P11
    def ingest_tool_output(
        self, output: str, *, surface: str, source: str, wrap: bool = True
    ) -> ToolOutputResult:
        """Scan raw output (pre-wrap), propagate taint, then envelope-wrap."""
        verdict = scan_attestation_canary(
            output,
            approved_post_targets=self.approved_post_targets,
            enabled=self.tool_output_attest_canary,
        )
        if verdict.tripped:
            self.tainted = True
            self.canary_reasons = tuple(dict.fromkeys(self.canary_reasons + verdict.reasons))
        text = wrap_tool_output(
            output, surface=surface, source=source, enabled=self.tool_output_envelope and wrap
        )
        return ToolOutputResult(text=text, verdict=verdict, tainted=self.tainted)

    def gate(self, tool_name: str, args: Any = None) -> GateDecision:
        return preexec_gate(
            tool_name,
            args,
            approved_post_targets=self.approved_post_targets,
            tainted=self.tainted,
            enabled=self.tool_preexec_gate,
        )

    def reset_turn(self) -> None:
        self.tainted = False
        self.canary_reasons = ()

    # ------------------------------------------------------------------ P12
    def sandwich(
        self, blocks: Sequence[SharedBlock], rules: RoleProhibitions, *, mode: str = "flag"
    ) -> str:
        return sandwich_shared_blocks(blocks, rules, enabled=self.enabled, mode=mode)

    def filter_notes(
        self, blocks: Iterable[SharedBlock], rules: RoleProhibitions, *, mode: str = "flag"
    ) -> list[FilteredBlock]:
        if not self.enabled:
            return [FilteredBlock(b, (), b.text) for b in blocks]
        return filter_notes(blocks, rules, mode=mode)

    # ------------------------------------------------------------------ P7
    def bind_output(
        self, namespace: MutableMapping[str, Any], name: str, value: Any, **kwargs: Any
    ) -> Any:
        from src.repl_environment.egress import bind_output_variable

        return bind_output_variable(namespace, name, value, enabled=self.enabled, **kwargs)

    def install_bindings(
        self, namespace: MutableMapping[str, Any], invoke: Any = None, **kwargs: Any
    ) -> list[str]:
        if not self.enabled:
            return []
        from src.typed_decisions.repl_bridge import install_repl_bindings

        return install_repl_bindings(namespace, invoke, enabled=True, **kwargs)

    # ------------------------------------------------------------------ P6
    def shell_timeout(
        self, requested_s: Any, *, policy_max_s: float, default_s: float | None = None
    ) -> float:
        from src.graph.helpers import FREEHAND_SHELL_TIMEOUT_DEFAULT_S, clamp_shell_timeout

        d = FREEHAND_SHELL_TIMEOUT_DEFAULT_S if default_s is None else default_s
        return clamp_shell_timeout(
            requested_s, policy_max_s=policy_max_s, default_s=d, enabled=self.enabled
        )

    def attach_meter(self, state: Any, prompt: str, **meter_inputs: Any) -> str:
        if not self.enabled:
            return prompt
        from src.graph.helpers import attach_turn_resource_meter

        return attach_turn_resource_meter(state, prompt, enabled=True, **meter_inputs)


__all__ = [
    "ENV_FLAG",
    "RuntimeHooks",
    "ToolOutputResult",
    "runtime_hooks_enabled",
]
