"""HARNESS-PHASE-SAMPLER-SEAM-1: reasoning-state phase temperature seam (default OFF).

The optional wire fields let llama-server switch temperatures during generation.
The local state also supports decoders that step over accepted token IDs.

Stdlib only.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_TURN_MARKER = "<|im_start|>"


@dataclass(frozen=True)
class PhaseSamplerConfig:
    """Opt-in phase temperatures.

    Each token-ID tuple lists alternative single-token IDs for one tag. The IDs are
    model specific, so there is no default; token stepping requires both.
    """

    enabled: bool = False
    thinking_temperature: float | None = None
    answer_temperature: float | None = None
    think_open_token_ids: tuple[int, ...] = ()
    think_close_token_ids: tuple[int, ...] = ()

    def temperature_for(self, in_think: bool, client_temperature: float | None) -> float | None:
        """Phase temperature, else the client's (``None`` = leave the role default)."""
        if not self.enabled:
            return client_temperature
        phase = self.thinking_temperature if in_think else self.answer_temperature
        return client_temperature if phase is None else phase

    def cache_key(self) -> str:
        """Response-cache key suffix; empty when disabled."""
        if not self.enabled:
            return ""
        temps = [self.thinking_temperature, self.answer_temperature]
        return "|phase_sampler=" + json.dumps(temps)


def prompt_in_think(prompt: str) -> bool:
    """True when the prompt ends inside an unclosed ``<think>`` block.

    With ChatML markers only the last turn counts, so a tag quoted in an earlier
    message does not open a phase.
    """
    start = max(prompt.rfind(_TURN_MARKER), 0)
    return prompt.rfind(_OPEN_TAG, start) > prompt.rfind(_CLOSE_TAG, start)


@dataclass(frozen=True)
class PhaseTransition:
    offset: int  # index of the tag token in the batch; the new phase starts after it
    token_id: int
    in_think: bool
    temperature: float | None


@dataclass(frozen=True)
class PhaseStep:
    in_think: bool  # state after the whole step
    temperature: float | None  # temperature for the next sampled token
    transitions: tuple[PhaseTransition, ...] = ()


class PhaseSamplerState:
    """Boolean think/answer state for one generation (tags do not nest)."""

    def __init__(
        self,
        cfg: PhaseSamplerConfig,
        prompt: str = "",
        client_temperature: float | None = None,
    ) -> None:
        self.cfg = cfg
        self.client_temperature = client_temperature
        self.in_think = prompt_in_think(prompt)

    @property
    def temperature(self) -> float | None:
        return self.cfg.temperature_for(self.in_think, self.client_temperature)

    def step_token(self, token_id: int) -> PhaseStep:
        return self.step_speculative_batch((token_id,))

    def step_speculative_batch(self, accepted_token_ids: Iterable[int]) -> PhaseStep:
        """Advance over accepted tokens only; rejected draft tokens must not be passed.

        A transition at ``offset`` means tokens after it were drafted and verified
        under the previous phase's temperature. A decoder wanting exact per-token
        switching must truncate the accept at ``offset + 1`` and resample.
        """
        if not self.cfg.enabled:
            return PhaseStep(self.in_think, self.temperature)
        opens = self.cfg.think_open_token_ids
        closes = self.cfg.think_close_token_ids
        if not opens or not closes:
            raise ValueError("phase stepping needs think_open_token_ids and think_close_token_ids")
        transitions = []
        for offset, token_id in enumerate(accepted_token_ids):
            if token_id in (closes if self.in_think else opens):
                self.in_think = not self.in_think
                transitions.append(
                    PhaseTransition(offset, token_id, self.in_think, self.temperature)
                )
        return PhaseStep(self.in_think, self.temperature, tuple(transitions))


def apply_phase_sampler_payload(
    payload: dict[str, Any],
    cfg: PhaseSamplerConfig | None,
    state: PhaseSamplerState | None = None,
) -> dict[str, Any]:
    """Return llama-server request fields for the state's current phase.

    Disabled: ``payload`` itself, untouched. Enabled: a copy whose ``temperature``
    follows the phase; the payload's own ``temperature`` is the client value.
    """
    if cfg is None or not cfg.enabled:
        return payload
    result = dict(payload)
    if state is not None:
        temperature = cfg.temperature_for(state.in_think, payload.get("temperature"))
        if temperature is not None:
            result["temperature"] = temperature
        result["prompt_in_think"] = bool(state.in_think)
    if cfg.thinking_temperature is not None:
        result["thinking_temperature"] = cfg.thinking_temperature
    if cfg.answer_temperature is not None:
        result["answer_temperature"] = cfg.answer_temperature
    if cfg.think_open_token_ids:
        result["think_open_token_ids"] = sorted(cfg.think_open_token_ids)
    if cfg.think_close_token_ids:
        result["think_close_token_ids"] = sorted(cfg.think_close_token_ids)
    return result


_CLIENT_BUDGET_KEYS = ("reasoning_budget", "reasoning_budget_tokens", "thinking_budget_tokens")


def apply_reasoning_budget_payload(
    payload: dict[str, Any],
    reasoning_budget: int | None = None,
    budget_message: str | None = None,
) -> dict[str, Any]:
    """Add llama-server reasoning budget request fields; unconfigured is a no-op.

    The budget is sent as ``reasoning_budget_tokens``: llama-server ignores a request
    field named ``reasoning_budget``. 0 ends thinking immediately. -1 is unrestricted,
    though the chat lane then falls back to the server's ``--reasoning-budget``.
    A budget or message already in ``payload`` is kept.
    """
    if reasoning_budget is None and budget_message is None:
        return payload
    result = dict(payload)
    if reasoning_budget is not None:
        if type(reasoning_budget) is not int or reasoning_budget < -1:
            raise ValueError(f"reasoning_budget must be an int >= -1, got {reasoning_budget!r}")
        if all(payload.get(key) is None for key in _CLIENT_BUDGET_KEYS):
            result["reasoning_budget_tokens"] = reasoning_budget
    if budget_message is not None and payload.get("reasoning_budget_message") is None:
        result["reasoning_budget_message"] = budget_message
    return result


def parse_phase_sampler_telemetry(response: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract well-formed llama-server phase sampler telemetry."""
    if not isinstance(response, dict) or not isinstance(response.get("timings"), dict):
        return None
    phase = response["timings"].get("phase_sampler")
    if not isinstance(phase, dict):
        return None
    if (
        not isinstance(phase.get("in_think"), bool)
        or type(phase.get("transitions")) is not int
        or type(phase.get("temperature")) not in (int, float)
    ):
        return None
    return phase


def role_reasoning_budget(role: str) -> int | None:
    """Default-off soft budget; per-role override accepts -1, 0, or positive tokens."""
    if os.environ.get("ORCHESTRATOR_QWEN4_REASONING_BUDGET") != "1":
        return None
    override = os.environ.get(f"ORCHESTRATOR_QWEN4_REASONING_BUDGET_{role.upper()}")
    if override is not None:
        try:
            budget = int(override)
            if budget >= -1:
                return budget
        except ValueError:
            pass
    if role.startswith("architect_") or role == "coder_escalation":
        return 16384
    if role == "frontdoor" or role == "worker" or role.startswith("worker_"):
        return 8192
    return None
