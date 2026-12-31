"""HC-A1/HC-B1: read-only host-control boundary, checkpoint envelope, branch-point replay.

Pure CPU. Host authority (limits, rate budgets, allowlists) lives in ``ImmutableHostControls``
(outer, read-only); agent state is a plain snapshot. Restoring a snapshot can never change
controls or replenish consumption (consumption lives in the host-owned ``HostConsumption``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

_ATOMIC = (str, bytes, int, float, bool, type(None), frozenset, tuple, range)


def _freeze(v: Any) -> Any:
    if isinstance(v, Mapping):
        return MappingProxyType({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, (set, frozenset)):
        return frozenset(_freeze(x) for x in v)
    return v


class ImmutableHostControls:
    """Deep read-only view of host limits / rate budgets / security allowlists."""

    __slots__ = ("_data",)

    def __init__(self, controls: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_data", _freeze(dict(controls)))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("host controls are read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("host controls are read-only")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def keys(self) -> list[str]:
        return sorted(self._data)

    def view(self) -> Mapping[str, Any]:
        return self._data


class HostConsumption:
    """Host-owned authoritative spend counter; agent data may only observe it."""

    def __init__(self, controls: ImmutableHostControls) -> None:
        self._controls = controls
        self._used: dict[str, int] = {}

    def used(self, key: str) -> int:
        return self._used.get(key, 0)

    def remaining(self, key: str) -> int:
        return max(0, int(self._controls[key]) - self.used(key))

    def consume(self, key: str, n: int = 1) -> bool:
        if n < 0 or self.used(key) + n > int(self._controls[key]):
            return False
        self._used[key] = self.used(key) + n
        return True


@dataclass
class BoundaryAudit:
    mutable_paths: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


def _is_mutable(o: Any) -> bool:
    return not isinstance(o, _ATOMIC) and not isinstance(o, MappingProxyType)


def audit_sandbox_boundary(
    sandbox_globals: Mapping[str, Any],
    sandbox_locals: Mapping[str, Any] | None = None,
    host_controls: ImmutableHostControls | None = None,
    protected: tuple[Any, ...] = (),
    max_depth: int = 6,
) -> BoundaryAudit:
    """Map mutable objects reachable from sandbox namespaces; flag any that alias protected state.

    Violations: a protected/host-control object (or a mutable one inside controls) reachable from
    the sandbox, or a non-read-only control container.
    """
    audit = BoundaryAudit()
    forbidden: dict[int, str] = {id(p): f"protected[{i}]" for i, p in enumerate(protected)}
    if host_controls is not None:
        forbidden[id(host_controls)] = "host_controls"
        forbidden[id(host_controls.view())] = "host_controls.view"
        stack = [("controls", host_controls.view())]
        while stack:
            path, o = stack.pop()
            if isinstance(o, MappingProxyType):
                forbidden[id(o)] = path
                stack.extend((f"{path}.{k}", v) for k, v in o.items())
            elif isinstance(o, (tuple, frozenset)):
                stack.extend((f"{path}[]", v) for v in o)
            elif _is_mutable(o):
                audit.violations.append(f"mutable host control at {path}")
    seen: set[int] = set()

    def walk(path: str, o: Any, depth: int) -> None:
        if id(o) in forbidden:
            audit.violations.append(f"{path} aliases {forbidden[id(o)]}")
        if not _is_mutable(o) and not isinstance(o, (tuple, frozenset, MappingProxyType)):
            return
        if id(o) in seen or depth > max_depth:
            return
        seen.add(id(o))
        if _is_mutable(o):
            audit.mutable_paths.append(path)
        if isinstance(o, Mapping):
            for k, v in list(o.items()):
                walk(f"{path}[{k!r}]", v, depth + 1)
        elif isinstance(o, (list, tuple, set, frozenset)):
            for i, v in enumerate(list(o)):
                walk(f"{path}[{i}]", v, depth + 1)
        elif hasattr(o, "__dict__") and not isinstance(o, type):
            for k, v in list(vars(o).items()):
                walk(f"{path}.{k}", v, depth + 1)
        for cell in getattr(o, "__closure__", None) or ():
            try:
                walk(f"{path}.<closure>", cell.cell_contents, depth + 1)
            except ValueError:
                pass

    for name, ns in (("globals", sandbox_globals), ("locals", sandbox_locals or {})):
        for k, v in ns.items():
            walk(f"{name}[{k!r}]", v, 0)
    audit.mutable_paths.sort()
    return audit


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True)
class ConjugacyCheckpointEnvelope:
    interpreter_state: Mapping[str, Any]
    payload_meta: Mapping[str, Any]
    encoder_identity: str
    branch_point_id: str
    committed_side_effects: Mapping[str, Any]

    def _body(self) -> dict[str, Any]:
        return {
            "interpreter_state": self.interpreter_state,
            "payload_meta": self.payload_meta,
            "encoder_identity": self.encoder_identity,
            "branch_point_id": self.branch_point_id,
            "committed_side_effects": self.committed_side_effects,
        }

    def digest(self) -> str:
        return hashlib.sha256(_canon(self._body()).encode()).hexdigest()

    def save(self) -> str:
        return _canon({"body": self._body(), "sha256": self.digest()})

    @classmethod
    def restore(cls, blob: str) -> "ConjugacyCheckpointEnvelope":
        doc = json.loads(blob)
        body = doc["body"]
        if hashlib.sha256(_canon(body).encode()).hexdigest() != doc.get("sha256"):
            raise ValueError("checkpoint digest mismatch")
        return cls(**body)


class BranchPointReplayExecutor:
    """Runs side-effecting tools once per (branch_point_id, idempotency_key); replays reuse results."""

    def __init__(self, branch_point_id: str, encoder_identity: str,
                 committed: Mapping[str, Any] | None = None) -> None:
        self.branch_point_id = branch_point_id
        self.encoder_identity = encoder_identity
        self.committed: dict[str, Any] = dict(committed or {})
        self.invocations = 0

    def call(self, idem_key: str, tool: Callable[..., Any], *args: Any) -> Any:
        key = f"{self.branch_point_id}:{idem_key}"
        if key in self.committed:
            return self.committed[key]
        result = tool(*args)
        self.invocations += 1
        self.committed[key] = result
        return result

    def checkpoint(self, interpreter_state: Mapping[str, Any],
                   payload_meta: Mapping[str, Any] | None = None) -> ConjugacyCheckpointEnvelope:
        return ConjugacyCheckpointEnvelope(
            json.loads(_canon(interpreter_state)), json.loads(_canon(payload_meta or {})),
            self.encoder_identity, self.branch_point_id, json.loads(_canon(self.committed)))

    @classmethod
    def from_checkpoint(cls, env: ConjugacyCheckpointEnvelope) -> "BranchPointReplayExecutor":
        return cls(env.branch_point_id, env.encoder_identity, env.committed_side_effects)
