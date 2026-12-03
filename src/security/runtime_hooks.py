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
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable, MutableMapping, Sequence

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
    ) -> None:
        self.enabled = runtime_hooks_enabled(enabled)
        self.approved_post_targets = tuple(approved_post_targets)
        self.tainted = False
        self.canary_reasons: tuple[str, ...] = ()

    # ------------------------------------------------------------------ P11
    def ingest_tool_output(self, output: str, *, surface: str, source: str) -> ToolOutputResult:
        """Scan raw output (pre-wrap), propagate taint, then envelope-wrap."""
        on = self.enabled
        verdict = scan_attestation_canary(
            output, approved_post_targets=self.approved_post_targets, enabled=on
        )
        if verdict.tripped:
            self.tainted = True
            self.canary_reasons = tuple(dict.fromkeys(self.canary_reasons + verdict.reasons))
        text = wrap_tool_output(output, surface=surface, source=source, enabled=on)
        return ToolOutputResult(text=text, verdict=verdict, tainted=self.tainted)

    def gate(self, tool_name: str, args: Any = None) -> GateDecision:
        return preexec_gate(
            tool_name,
            args,
            approved_post_targets=self.approved_post_targets,
            tainted=self.tainted,
            enabled=self.enabled,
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
