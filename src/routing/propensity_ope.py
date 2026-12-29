"""RTG-PROPENSITY-IPS-OPE-1: boundary-band propensity logging + off-policy evaluation.

Actions are binary ints: 1 = act (p >= tau), 0 = hold. Outside the band
|p - tau| <= delta routing is fully deterministic (propensity 1.0).
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np


@dataclass
class PropensityRecord:
    ts: float
    request_id: str
    edge: str
    chosen_action: int
    greedy_action: int
    propensity: float
    prob: float
    tau: float
    in_band: bool
    reward: float | None = None
    episode_id: str | None = None
    # Conditional tool-action probability at the logged history. None means unknown.
    target_action: str | None = None
    target_action_propensity: float | None = None

    def __post_init__(self) -> None:
        if self.target_action_propensity is not None and (
            self.target_action is None or not 0 <= self.target_action_propensity <= 1
        ):
            raise ValueError("target_action_propensity requires an action and probability")

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


class BoundaryPropensitySampler:
    def __init__(
        self,
        tau: float,
        delta: float = 0.08,
        epsilon: float = 0.10,
        min_propensity: float = 0.05,
        seed: int = 0,
        enabled: bool = True,
    ):
        self.tau, self.delta, self.epsilon = tau, delta, epsilon
        self.min_propensity, self.enabled = min_propensity, enabled
        self._rng = random.Random(seed)

    def decide(
        self,
        prob: float,
        request_id: str = "",
        edge: str = "",
        reward: float | None = None,
        ts: float | None = None,
        *,
        episode_id: str | None = None,
    ) -> PropensityRecord:
        greedy = int(prob >= self.tau)
        in_band = abs(prob - self.tau) <= self.delta
        chosen, propensity = greedy, 1.0
        if self.enabled and in_band:
            p_alt = min(1.0, max(self.epsilon, self.min_propensity))
            if self._rng.random() < p_alt:
                chosen, propensity = 1 - greedy, p_alt
            else:
                propensity = 1.0 - p_alt
        return PropensityRecord(
            time.time() if ts is None else ts,
            request_id,
            edge,
            chosen,
            greedy,
            propensity,
            prob,
            self.tau,
            in_band,
            reward,
            episode_id,
        )


class PropensityLogger:
    """Append-only JSONL writer; performs zero disk I/O when disabled."""

    def __init__(self, path: str | Path, enabled: bool = False):
        self.path, self.enabled = Path(path), enabled

    def log(self, rec: PropensityRecord) -> bool:
        if not self.enabled:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(rec.to_json() + "\n")
        return True


def load_records(path: str | Path) -> list[PropensityRecord]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(PropensityRecord(**json.loads(line)))
    return out


class OffPolicyEvaluator:
    def __init__(
        self,
        records: list[PropensityRecord],
        clip: float = 20.0,
        n_boot: int = 500,
        seed: int = 0,
        n_bins: int = 10,
    ):
        self.records = tuple(records)
        self.recs = [r for r in records if r.reward is not None]
        self.clip, self.n_boot, self.seed, self.n_bins = clip, n_boot, seed, n_bins
        self.p = np.array([r.prob for r in self.recs], float)
        self.a = np.array([r.chosen_action for r in self.recs], int)
        self.r = np.array([r.reward for r in self.recs], float)
        self.mu = np.maximum(np.array([r.propensity for r in self.recs], float), 1e-12)

    def _qhat(self, idx: np.ndarray) -> np.ndarray:
        """Per-(prob-bin, action) mean reward fitted on idx; returns table [bins,2]."""
        bins = np.minimum((self.p[idx] * self.n_bins).astype(int), self.n_bins - 1)
        tab = np.full((self.n_bins, 2), np.nan)
        for b in range(self.n_bins):
            for act in (0, 1):
                m = (bins == b) & (self.a[idx] == act)
                if m.any():
                    tab[b, act] = self.r[idx][m].mean()
        overall = self.r[idx].mean() if len(idx) else 0.0
        for act in (0, 1):
            col = tab[:, act]
            col[np.isnan(col)] = np.nanmean(col) if not np.all(np.isnan(col)) else overall
        return tab

    def _estimates(self, idx: np.ndarray, tau: float) -> tuple[float, float, float, float]:
        p, a, r, mu = self.p[idx], self.a[idx], self.r[idx], self.mu[idx]
        pi = (p >= tau).astype(int)
        w = np.minimum((a == pi) / mu, self.clip)
        ips = float(np.mean(w * r))
        sn = float(np.sum(w * r) / np.sum(w)) if np.sum(w) > 0 else float("nan")
        ess = float(np.sum(w) ** 2 / np.sum(w**2)) if np.sum(w**2) > 0 else 0.0
        tab = self._qhat(idx)
        bins = np.minimum((p * self.n_bins).astype(int), self.n_bins - 1)
        q_pi = tab[bins, pi]
        q_a = tab[bins, a]
        dr = float(np.mean(q_pi + w * (r - q_a)))
        return ips, sn, dr, ess

    def _support(self, tau: float) -> dict:
        episodes = _episode_blocks(self.records)
        route_support = []
        deterministic_disagreements = 0
        for record in self.records:
            matches = int(record.prob >= tau) == record.chosen_action
            deterministic_disagreements += not record.in_band and not matches
            route_support.append(
                0 < record.propensity <= 1
                if matches
                else record.in_band and 0 < record.propensity < 1
            )
        target_support = [record.target_action_propensity for record in self.records]
        supported_episodes = sum(
            all(route_support[i] and (target_support[i] or 0) > 0 for i in block)
            for block in episodes
        )
        return {
            "n_episodes": len(episodes),
            "binary_route_overlap": sum(route_support) / len(route_support)
            if route_support
            else None,
            "deterministic_out_of_band_disagreements": deterministic_disagreements,
            "unsupported_route_steps": route_support.count(False),
            "target_action_known_steps": sum(p is not None for p in target_support),
            "target_action_unsupported_steps": target_support.count(0),
            "target_action_supported_episodes": supported_episodes,
            "target_action_trajectory_coverage": supported_episodes / len(episodes)
            if episodes
            else None,
        }

    def evaluate(self, tau: float) -> dict:
        """Estimate binary routing value and separately audit logged trajectory support."""
        n = len(self.recs)
        support = self._support(tau)
        result = {"tau": tau, "n": n, "support": support, "evaluable": False}
        if support["deterministic_out_of_band_disagreements"]:
            return {**result, "reason": "deterministic_out_of_band_disagreement"}
        if support["unsupported_route_steps"]:
            return {**result, "reason": "unsupported_target_route"}
        if support["target_action_unsupported_steps"]:
            return {**result, "reason": "unsupported_target_action"}
        if n == 0:
            return {**result, "reason": "no_rewards"}

        ips, sn, dr, ess = self._estimates(np.arange(n), tau)
        blocks = _episode_blocks(self.recs)
        rng = np.random.default_rng(self.seed)
        boots = []
        for _ in range(self.n_boot):
            draws = rng.integers(0, len(blocks), len(blocks))
            idx = draws if len(blocks) == n else np.concatenate([blocks[i] for i in draws])
            boots.append(self._estimates(idx, tau)[:3])
        samples = np.asarray(boots, dtype=float).reshape(-1, 3)

        def ci(col: int) -> list[float | None]:
            v = samples[:, col]
            v = v[~np.isnan(v)]
            return (
                [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                if len(v)
                else [None, None]
            )

        return {
            **result,
            "evaluable": True,
            "ess": ess,
            "ips": ips,
            "ips_ci95": ci(0),
            "snips": sn if math.isfinite(sn) else None,
            "snips_ci95": ci(1),
            "dr": dr,
            "dr_ci95": ci(2),
        }


def _episode_blocks(records: Sequence[PropensityRecord]) -> list[list[int]]:
    groups: dict[str | int, list[int]] = {}
    for i, record in enumerate(records):
        key = record.episode_id if record.episode_id is not None else i
        groups.setdefault(key, []).append(i)
    return list(groups.values())


@dataclass(frozen=True)
class RolloutStepCost:
    step: int
    prompt_tokens: int
    completion_tokens: int
    wall_time_s: float

    def __post_init__(self) -> None:
        counts = (self.step, self.prompt_tokens, self.completion_tokens)
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("step and token counts must be nonnegative integers")
        if not math.isfinite(self.wall_time_s) or self.wall_time_s < 0:
            raise ValueError("wall_time_s must be finite and nonnegative")


@dataclass(frozen=True)
class BranchCaptureRecord:
    """Immutable fork identity and ordered per-step costs for one branch."""

    VERSION: ClassVar[int] = 1

    episode_id: str
    branch_id: str
    fork_step: int
    container_state_digest: str
    tool_state_digest: str
    message_prefix_hash: str
    endpoint_id: str
    model_id: str
    model_config_digest: str
    rollout_costs: tuple[RolloutStepCost, ...] = ()
    schema_version: int = VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != self.VERSION:
            raise ValueError("unsupported branch capture schema version")
        if type(self.fork_step) is not int or self.fork_step < 0:
            raise ValueError("fork_step must be a nonnegative integer")
        for value in (
            self.episode_id,
            self.branch_id,
            self.container_state_digest,
            self.tool_state_digest,
            self.message_prefix_hash,
            self.endpoint_id,
            self.model_id,
            self.model_config_digest,
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("branch capture identity fields must be nonempty strings")
        costs = tuple(self.rollout_costs)
        if any(not isinstance(cost, RolloutStepCost) for cost in costs):
            raise ValueError("rollout_costs must contain RolloutStepCost records")
        steps = [cost.step for cost in costs]
        if steps != sorted(set(steps)) or any(step < self.fork_step for step in steps):
            raise ValueError("rollout costs must have increasing steps at or after the fork")
        object.__setattr__(self, "rollout_costs", costs)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, payload: str) -> BranchCaptureRecord:
        data = json.loads(payload)
        if data.get("schema_version") != cls.VERSION:
            raise ValueError("unsupported branch capture schema version")
        data["rollout_costs"] = tuple(RolloutStepCost(**cost) for cost in data["rollout_costs"])
        return cls(**data)


def _commands(messages: list[dict], fork_step: int) -> list[str]:
    assistant_turns = [message for message in messages if message["role"] == "assistant"]
    return [
        action["command"]
        for message in assistant_turns[fork_step - 1 :]
        for action in (message.get("extra") or {}).get("actions", [])
    ]


def _action_edit_distance(base: list[str], branch: list[str]) -> int:
    previous = list(range(len(branch) + 1))
    for i, action in enumerate(base, 1):
        current = [i]
        for j, other_action in enumerate(branch, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (action != other_action))
            )
        previous = current
    return previous[-1]


def replay_gap_metrics(base: dict, branch: dict, *, stitched_resolved: bool | None = None) -> dict:
    """Compare Replay Gap rollout rows at the one-based assistant fork turn.

    First divergence is a zero-based suffix action index. Stitch validity counts
    only the matching prefix of the base suffix. Unscored outcomes remain null.
    """
    if (
        base["arm"] != "base"
        or branch["arm"] != "branch"
        or any(base[key] != branch[key] for key in ("run", "direction", "instance_id"))
    ):
        raise ValueError("expected a base and branch from the same run and instance")
    fork_step = branch["fork_step"]
    if type(fork_step) is not int or fork_step < 1:
        raise ValueError("fork_step must be a positive assistant turn number")
    base_actions = _commands(base["messages"], fork_step)
    branch_actions = _commands(branch["messages"], fork_step)
    shared_length = min(len(base_actions), len(branch_actions))
    prefix = next(
        (i for i in range(shared_length) if base_actions[i] != branch_actions[i]), shared_length
    )
    diverged = prefix < shared_length or len(base_actions) != len(branch_actions)
    distance = _action_edit_distance(base_actions, branch_actions)
    actual = branch["resolved"]
    fidelity = branch.get("replay_fidelity")
    return {
        "edit_distance": distance,
        "normalized_edit_distance": distance / max(len(base_actions), len(branch_actions), 1),
        "first_divergent_action": prefix if diverged else None,
        "n_actions_base": len(base_actions),
        "n_actions_branch": len(branch_actions),
        "stitch_valid_actions": prefix,
        "stitch_valid_fraction": prefix / len(base_actions) if base_actions else None,
        "replay_prefix_actions": len(fidelity) if fidelity is not None else None,
        "replay_prefix_match_fraction": sum(step["match"] for step in fidelity) / len(fidelity)
        if fidelity
        else None,
        "replay_mismatches": branch.get("replay_mismatches"),
        "stitch_outcome_agreement": stitched_resolved == actual
        if stitched_resolved is not None and actual is not None
        else None,
    }
