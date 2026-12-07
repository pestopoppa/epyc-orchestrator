"""HARNESS-PHASE-SAMPLER-SEAM-1: reasoning-state phase temperature seam (default OFF).

A request carries one ``temperature``: the one for the phase the prompt leaves the
model in. Switching inside a generation needs the decoder to drive
:class:`PhaseSamplerState` with its sampled / accepted token IDs; sending a payload
to llama-server does not do that.

Stdlib only.
"""

from __future__ import annotations

import json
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
    state: PhaseSamplerState | None,
) -> dict[str, Any]:
    """Return llama-server request fields for the state's current phase.

    Disabled: ``payload`` itself, untouched. Enabled: a copy whose ``temperature``
    follows the phase; the payload's own ``temperature`` is the client value.
    """
    if cfg is None or not cfg.enabled or state is None:
        return payload
    temperature = cfg.temperature_for(state.in_think, payload.get("temperature"))
    if temperature is None:
        return dict(payload)
    return {**payload, "temperature": temperature}
