"""Validated model capabilities, independent of role and deployment wiring."""

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

NonEmpty = Annotated[str, Field(min_length=1)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ContextKV(StrictModel):
    ctx_size: Annotated[int, Field(gt=0)] | None
    kv_cache_type: dict[NonEmpty, NonEmpty] | None
    cache_ram_policy: NonEmpty | None


class SpecRecipe(StrictModel):
    method: NonEmpty | None
    n_max: Annotated[int, Field(ge=0)] | None
    p_min: Probability | None
    accept_rates: dict[NonEmpty, Probability] | None


class SwapCost(StrictModel):
    median: NonNegative
    interval: Annotated[list[NonNegative], Field(min_length=2, max_length=2)]
    n: Annotated[int, Field(gt=0)]
    receipt_refs: list[NonEmpty]

    @model_validator(mode="after")
    def ordered_interval(self):
        if not self.interval[0] <= self.median <= self.interval[1]:
            raise ValueError("interval must contain median")
        return self


class OffloadPoint(StrictModel):
    ngl_fraction: Probability
    decode_tps: NonNegative


class SamplerDefaults(StrictModel):
    temperature: NonNegative
    top_p: Probability
    top_k: Annotated[int, Field(ge=0)]
    min_p: Probability


class ModelCapability(StrictModel):
    sampler: SamplerDefaults | None = None
    sampler_source: NonEmpty | None = None
    device: NonEmpty | None = None
    slot_decode_tps: dict[NonEmpty, Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(
        default_factory=dict
    )
    model_id: NonEmpty
    quant: NonEmpty | None
    family: NonEmpty
    arch_type: NonEmpty | None
    optimal_solo_shape: NonEmpty | None
    numa_splitting_potential: NonEmpty | None
    per_shape_np_optima: dict[NonEmpty, Annotated[int, Field(gt=0)]]
    ctx_kv_config: ContextKV
    spec_dec_recipe: SpecRecipe
    platform_top_specs: dict[NonEmpty, NonEmpty]
    policy_quirks: list[NonEmpty]
    swap_cost_hot_s: SwapCost | None
    partial_offload_curve: dict[NonEmpty, list[OffloadPoint]] | None


class CapabilityCards(StrictModel):
    models: dict[NonEmpty, ModelCapability]
    role_references: dict[NonEmpty, NonEmpty]

    @model_validator(mode="after")
    def validate_references(self):
        for key, card in self.models.items():
            if key != card.model_id:
                raise ValueError(f"model key {key!r} does not match model_id")
        for role, model_id in self.role_references.items():
            if model_id not in self.models:
                raise ValueError(f"role {role!r} references unknown model {model_id!r}")
        return self

    def resolve_role_capability(
        self, role: str, override_model_id: str | None = None
    ) -> ModelCapability:
        model_id = (
            override_model_id if override_model_id is not None else self.role_references[role]
        )
        if role not in self.role_references:
            raise KeyError(role)
        return self.models[model_id]

    def simulate_role_swap(self, role: str, model_id: str) -> "CapabilityCards":
        """Return a validated copy with only the role reference changed."""
        self.resolve_role_capability(role, model_id)
        data = self.model_dump()
        data["role_references"][role] = model_id
        return type(self).model_validate(data)


def load_model_capability_cards(path: Path | None = None) -> CapabilityCards:
    if path is None:
        from src.config import get_config

        path = Path(get_config().paths.registry_path).parent / "model_capability_cards.yaml"
    with path.open(encoding="utf-8") as handle:
        return CapabilityCards.model_validate(yaml.safe_load(handle))


def resolve_role_capability(role: str, override_model_id: str | None = None) -> ModelCapability:
    return load_model_capability_cards().resolve_role_capability(role, override_model_id)


def contention_pair_key(
    model_a: str, shape_a: str, model_b: str, shape_b: str
) -> tuple[tuple[str, str], tuple[str, str]]:
    """Canonical, unambiguous pair of model/shape identities."""
    return tuple(sorted(((model_a, shape_a), (model_b, shape_b))))


def get_model_sampler(model_id: str) -> SamplerDefaults | None:
    """Official sampler metadata, or None for cards without published defaults."""
    return load_model_capability_cards().models[model_id].sampler
