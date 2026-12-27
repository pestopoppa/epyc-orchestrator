"""P1: ``epyc.dispatch_plan.v1`` schema, validator (design §7) and TaskIR projection.

A library: nothing here calls a model or reads the environment. Reuses
``parallel_step_executor.compute_waves`` for graph checks and ``TaskScope.read_denial`` for
path confinement (the same confinement the scouts use).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

SCHEMA_ID = "epyc.dispatch_plan.v1"
SUBTASK_TYPES = ("read", "search", "summarize", "code", "reason", "verify")
ID_RE = re.compile(r"^S[1-9][0-9]{0,2}$")
JSON_SCHEMA_MAX_BYTES = 2048
INSTRUCTION_MAX_CHARS = 4000

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "orchestration" / "dispatch_plan.v1.schema.json"


@lru_cache(maxsize=1)
def _load_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def load_dispatch_plan_schema() -> dict[str, Any]:
    """A private deep copy of the literal schema (callers may mutate it)."""
    return copy.deepcopy(_load_schema())


def build_dispatch_plan_response_format(max_subtasks: int = 8) -> dict[str, Any]:
    """OpenAI-style ``response_format`` (llama.cpp compiles it to GBNF), ``maxItems=max_subtasks``."""
    schema = load_dispatch_plan_schema()
    schema["properties"]["subtasks"]["maxItems"] = int(max_subtasks)
    return {"type": "json_schema",
            "json_schema": {"name": "dispatch_plan", "strict": True, "schema": schema}}


def _structural_schema() -> dict[str, Any]:
    """The literal schema minus the constraints that carry their own typed reject reason."""
    s = load_dispatch_plan_schema()
    sub = s["properties"]["subtasks"]
    sub.pop("minItems", None)
    sub.pop("maxItems", None)
    item = sub["items"]["properties"]
    item["id"].pop("pattern", None)
    item["type"].pop("enum", None)
    item["instruction"].pop("minLength", None)
    item["instruction"].pop("maxLength", None)
    item["expects"]["properties"]["max_chars"].pop("maximum", None)
    return s


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    plan: dict[str, Any] | None = None
    reject_reason: str | None = None
    detail: str = ""


def _reject(reason: str, detail: str = "") -> ValidationResult:
    return ValidationResult(False, None, reason, detail)


def plan_sha256(plan: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _has_external_ref(node: Any) -> bool:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and not ref.startswith("#"):
            return True
        return any(_has_external_ref(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_external_ref(v) for v in node)
    return False


def critical_path_depth(subtasks: list[dict[str, Any]]) -> int:
    """Longest ``depends_on`` chain, counted in subtasks (a lone subtask is depth 1)."""
    from src.parallel_step_executor import compute_waves

    return len(compute_waves([{"id": s["id"], "depends_on": list(s.get("depends_on", []))}
                              for s in subtasks]))


def validate_dispatch_plan(payload: Any, *, n_total: int = 8, max_depth: int = 3,
                           per_subtask_max_chars: int = 4000, scope: Any = None) -> ValidationResult:
    """Enforce all 10 §7 rules. Any failure rejects the whole plan with a typed reason."""
    # 1. literal schema, no extra keys at any level
    if not isinstance(payload, dict):
        return _reject("schema_violation", "plan is not an object")
    if payload.get("schema") != SCHEMA_ID:
        return _reject("schema_violation", f"schema must equal {SCHEMA_ID!r}")
    try:
        import jsonschema

        err = jsonschema.exceptions.best_match(
            jsonschema.Draft202012Validator(_structural_schema()).iter_errors(payload))
    except Exception as exc:  # noqa: BLE001
        return _reject("schema_violation", f"validator error: {exc}")
    if err is not None:
        path = "/".join(str(p) for p in err.absolute_path)
        return _reject("schema_violation", f"{path}: {err.message}"[:300])
    subs = payload["subtasks"]
    # 2. count
    if len(subs) < 2:
        return _reject("single_subtask", f"{len(subs)} subtask(s)")
    if len(subs) > n_total:
        return _reject("too_many", f"{len(subs)} > {n_total}")
    ids: set[str] = set()
    for s in subs:
        # 3. ids
        if not ID_RE.match(s["id"]):
            return _reject("bad_id", s["id"])
        if s["id"] in ids:
            return _reject("duplicate_id", s["id"])
        ids.add(s["id"])
        # 4. closed type enum
        if s["type"] not in SUBTASK_TYPES:
            return _reject("bad_type", f"{s['id']}: {s['type']}")
    for s in subs:
        deps = s["depends_on"]
        # 5a. dangling / self references
        for d in deps:
            if d not in ids or d == s["id"]:
                return _reject("graph_invalid", f"{s['id']} depends_on {d}")
        # 6. data edge implies ordering edge
        for inp in s["inputs"]:
            if inp["kind"] == "subtask" and inp["ref"] not in deps:
                return _reject("input_not_in_depends_on", f"{s['id']} input {inp['ref']}")
    # 5b. acyclic via compute_waves (ValueError -> graph_invalid)
    try:
        depth = critical_path_depth(subs)
    except ValueError as exc:
        return _reject("graph_invalid", str(exc)[:200])
    # 7. critical path
    if depth > max_depth:
        return _reject("too_deep", f"critical path {depth} > {max_depth}")
    # 8. path inputs inside the request's scope
    if scope is not None:
        for s in subs:
            for inp in s["inputs"]:
                if inp["kind"] != "path":
                    continue
                p = inp["value"]
                if not os.path.isabs(p):
                    p = os.path.join(scope.root, p)
                denial = scope.read_denial(os.path.realpath(p))
                if denial:
                    return _reject("scope_denied", f"{s['id']}: {denial}"[:300])
    seen: dict[str, str] = {}
    for s in subs:
        # 9. instruction + expects bounds
        n = len(s["instruction"])
        if not 1 <= n <= INSTRUCTION_MAX_CHARS:
            return _reject("bad_instruction", f"{s['id']}: {n} chars")
        exp = s["expects"]
        if exp["max_chars"] > per_subtask_max_chars:
            return _reject("expects_too_large", f"{s['id']}: {exp['max_chars']} > {per_subtask_max_chars}")
        js = exp.get("json_schema")
        if js is not None:
            if len(json.dumps(js).encode()) > JSON_SCHEMA_MAX_BYTES:
                return _reject("bad_json_schema", f"{s['id']}: > {JSON_SCHEMA_MAX_BYTES} bytes")
            if _has_external_ref(js):
                return _reject("bad_json_schema", f"{s['id']}: external $ref")
            try:
                import jsonschema

                jsonschema.Draft202012Validator.check_schema(js)
            except Exception as exc:  # noqa: BLE001
                return _reject("bad_json_schema", f"{s['id']}: {str(exc)[:150]}")
        # 10. duplicate work
        h = hashlib.sha256(f"{s['type']}\0{s['instruction'].strip()}".encode()).hexdigest()
        if h in seen:
            return _reject("duplicate_subtask", f"{s['id']} duplicates {seen[h]}")
        seen[h] = s["id"]
    return ValidationResult(True, payload)


def project_to_task_ir(plan: dict[str, Any], *, selected_roles: dict[str, str] | None = None,
                       task_id: str = "dispatch", priority: str = "interactive") -> dict[str, Any]:
    """Lossless-one-way TaskIR projection. ``actor`` is filled after Select."""
    roles = selected_roles or {}
    steps = []
    for s in plan["subtasks"]:
        ins, edges = [], []
        for inp in s["inputs"]:
            if inp["kind"] == "request":
                ins.append("request")
            elif inp["kind"] == "path":
                ins.append(f"path:{inp['value']}")
            else:
                ins.append(f"{inp['ref']}.result")
                edges.append({"to": inp["ref"], "type": "data", "artifact": f"{inp['ref']}.result"})
        step = {"id": s["id"], "action": s["instruction"], "inputs": ins,
                "outputs": [f"{s['id']}.result"], "depends_on": list(s["depends_on"]),
                "actor": roles.get(s["id"], "unassigned")}
        if edges:
            step["call_edges"] = edges
        steps.append(step)
    ir_inputs = [{"type": "path", "value": i["value"]} for s in plan["subtasks"]
                 for i in s["inputs"] if i["kind"] == "path"]
    return {"task_id": task_id, "task_type": "chat", "priority": priority,
            "objective": plan["objective"], "inputs": ir_inputs, "constraints": [],
            "assumptions": [], "agents": [{"tier": "A", "role": "frontdoor"}],
            "plan": {"steps": steps}, "gates": ["schema"],
            "definition_of_done": [plan["aggregate"]["instruction"]],
            "escalation": {"max_level": "B1", "on_second_failure": False}}
