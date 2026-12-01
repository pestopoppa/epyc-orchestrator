"""TD-12 (RTG-09): one-call tool + argument arm over ``ToolRegistry.list_tools(role)``.

One typed-decision call asks, over the role's permitted tools, (a) which tool to use (the
``__op__`` CHOICE) and (b) one argument head set PER candidate tool, namespaced
``<tool>::<arg>`` and worded "Assuming the chosen tool is '<tool>': ..." (the catalogue is built
by ``tool_choice_args.build_joint_catalogue``; this module does not fork it).

What this module adds over ``tool_choice_args`` is the CONDITIONAL RESPONSE SCHEMA:

* The general runner's strict all-questions schema (``schema.build_response_schema``) is the
  base. The envelope stays strict: ``additionalProperties: false`` at every level, every
  question id required, ``__op__`` a strict answer. Nothing outside the branch heads changes.
* Each branch head may be EITHER its strict answer object OR an explicitly permitted failure
  record ``{"unanswerable": true, "reason": <one of PERMITTED_FAILURE_REASONS>}`` (itself
  ``additionalProperties: false``). Any other object (an out-of-enum value, an extra key, an
  unknown reason, a half-answer) is malformed and fails the whole envelope, used branch or not.
* An ``if``/``then`` per tool says: when ``__op__`` chose this tool, every head of this tool
  MUST be a strict answer. A failure record in the selected branch is a schema violation.

The emission is validated with the general runner's own parse/validate path
(``runner._parse_attempt`` with a ``Draft202012Validator`` over the adapted schema) and answers
are decoded with ``runner._decision_from_entry``. The runner's validation is not bypassed; only
the schema handed to it is the conditional one.

Exactly ONE model call is made (no corrective retry): a repair pass would re-run every head,
unused branches included, and the spec forbids repairing/re-running unused branches. Any
envelope failure, a failure on ``__op__``, a failed / incomplete / schema-invalid selected
branch, or a transport error yields ``status="abstained"`` with ``fallback="incumbent"``.
Ignored unused-branch failure records are listed (``ignored_unused_failures``), never repaired.

Shadow-only and default-off (``TYPED_DECISIONS_TOOL_CHOICE_ARGS``, shared with
``tool_choice_args``). The proposal never changes the executed tool: ``operation_differs`` is
recorded for the TD-29 shadow receipt; prepared-action authority, the eligible menu, freshness
and read-set revalidation stay with the host. Joint probabilities are not presumed independent
(TD-13). JSON mode only: the conditional schema is a JSON-schema construct; native mode is not
offered here. Zero inference in this module's tests.
"""

from __future__ import annotations

import copy
import hashlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from jsonschema import Draft202012Validator

from src.typed_decisions.schema import _answer_schema, build_response_schema
from src.typed_decisions.tool_args import ToolArgumentError, assemble_arguments
from src.typed_decisions.tool_choice_args import (
    OP_ID,
    JointCatalogue,
    build_joint_catalogue,
    tool_choice_enabled,
)
from src.typed_decisions.types import Decision, ParseFailure

FAILURE_KEY = "unanswerable"
PERMITTED_FAILURE_REASONS: tuple[str, ...] = ("not_applicable", "insufficient_state")
INCUMBENT = "incumbent"
_FAILURE_RECORD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [FAILURE_KEY, "reason"],
    "properties": {
        FAILURE_KEY: {"const": True},
        "reason": {"type": "string", "enum": list(PERMITTED_FAILURE_REASONS)},
    },
}
_CONDITIONAL_NOTE = (
    "\nCONDITIONAL ARGUMENT HEADS: each '<tool>::<arg>' question assumes '__op__' chose "
    "<tool>. For heads of a tool you did NOT choose you may answer "
    f'{{"{FAILURE_KEY}": true, "reason": "<{"|".join(PERMITTED_FAILURE_REASONS)}>"}} '
    "instead of a value. Heads of the chosen tool must be answered normally.\n"
)


# --------------------------------------------------------------------------- registry bridge


@dataclass(frozen=True)
class RegistryCatalogue:
    tools: Mapping[str, Mapping[str, Any]]  # tool -> full JSON-schema parameters object
    descriptions: Mapping[str, str]
    excluded: Mapping[str, str] = field(default_factory=dict)  # tool -> reason


_EMPTY_OBJECT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {},
    "additionalProperties": False,
    "required": [],
}


def tools_from_registry(
    registry: Any, role: str, *, context: Mapping[str, Any] | None = None
) -> RegistryCatalogue:
    """Read the role's permitted tools via ``registry.list_tools(role)`` (the permission
    cascade is the registry's) and project each ``Tool.parameters`` map losslessly to a full
    JSON schema. A tool whose parameters cannot be projected losslessly is excluded with the
    reason recorded, never guessed."""
    from src.typed_decisions.tool_args_integration import registry_parameters_to_full_schema

    listed = registry.list_tools(role, context=dict(context) if context is not None else None)
    tools: dict[str, Mapping[str, Any]] = {}
    descriptions: dict[str, str] = {}
    excluded: dict[str, str] = {}
    for info in listed:
        name = info.get("name") if isinstance(info, Mapping) else None
        if not isinstance(name, str) or not name:
            continue
        params = info.get("parameters")
        if params in (None, {}):
            schema: Mapping[str, Any] | None = copy.deepcopy(_EMPTY_OBJECT_SCHEMA)
        else:
            schema = registry_parameters_to_full_schema(params)
        if schema is None:
            excluded[name] = "parameters not losslessly projectable to a JSON schema"
            continue
        tools[name] = schema
        desc = info.get("description")
        if isinstance(desc, str) and desc.strip():
            descriptions[name] = desc
    return RegistryCatalogue(tools, descriptions, excluded)


def build_registry_joint_catalogue(
    registry: Any, role: str, *, context: Mapping[str, Any] | None = None
) -> JointCatalogue:
    """``tools_from_registry`` + ``build_joint_catalogue``; both exclusion maps are merged."""
    reg = tools_from_registry(registry, role, context=context)
    catalogue = build_joint_catalogue(reg.tools, descriptions=reg.descriptions)
    return replace(catalogue, excluded={**reg.excluded, **dict(catalogue.excluded)})


# --------------------------------------------------------------------------- conditional schema


def build_conditional_schema(
    catalogue: JointCatalogue, *, value_only: bool = True
) -> dict[str, Any]:
    """Adapt the runner's strict all-questions schema to the operation-conditional shape."""
    schema = build_response_schema(catalogue.questions, value_only=value_only)
    by_id = {q.id: q for q in catalogue.questions}
    answer_props = schema["properties"]["answers"]["properties"]
    for nid in catalogue.id_map:
        strict = answer_props[nid]
        answer_props[nid] = {"anyOf": [strict, copy.deepcopy(_FAILURE_RECORD_SCHEMA)]}
    conditions: list[dict[str, Any]] = []
    for tool in catalogue.tools:
        heads = [nid for nid, (t, _orig) in catalogue.id_map.items() if t == tool]
        if not heads:
            continue
        conditions.append(
            {
                "if": {
                    "properties": {
                        "answers": {
                            "properties": {OP_ID: {"properties": {"choice": {"const": tool}}}}
                        }
                    }
                },
                "then": {
                    "properties": {
                        "answers": {
                            "properties": {
                                nid: _answer_schema(by_id[nid], value_only=value_only)
                                for nid in heads
                            }
                        }
                    }
                },
            }
        )
    if conditions:
        schema["allOf"] = conditions
    Draft202012Validator.check_schema(schema)
    return schema


def _is_failure_record(entry: Any) -> bool:
    return (
        isinstance(entry, Mapping)
        and set(entry) == {FAILURE_KEY, "reason"}
        and entry.get(FAILURE_KEY) is True
        and entry.get("reason") in PERMITTED_FAILURE_REASONS
    )


# --------------------------------------------------------------------------- run + resolve


@dataclass(frozen=True)
class JointOutcome:
    status: str  # "proposed" | "abstained"
    tool: str | None
    arguments: dict[str, Any] | None
    reason: str | None
    fallback: str | None = None  # INCUMBENT when abstained
    operation_differs: bool | None = None
    ignored_unused_failures: tuple[tuple[str, str], ...] = ()  # (head id, permitted reason)
    unused_answered: tuple[str, ...] = ()  # unused heads that carried a valid answer
    failures: tuple[ParseFailure, ...] = ()
    llm_calls: int = 0
    raw_text: str = ""
    elapsed_ms: float = 0.0
    prompt_sha256: str | None = None


def _abstain(reason: str, **kw: Any) -> JointOutcome:
    return JointOutcome("abstained", None, None, reason, fallback=INCUMBENT, **kw)


def resolve_conditional(
    catalogue: JointCatalogue,
    parsed: Mapping[str, Any],
    *,
    executed_tool: str | None = None,
    value_only: bool = True,
    mode: str = "json",
) -> JointOutcome:
    """Consume only the resolved operation's branch of an ALREADY schema-valid object.

    Defence in depth: everything the conditional schema guarantees is re-checked here, so a
    caller that skipped validation still cannot get a proposal out of a malformed object."""
    from src.typed_decisions.runner import _decision_from_entry

    answers = parsed.get("answers") if isinstance(parsed, Mapping) else None
    if not isinstance(answers, Mapping):
        return _abstain("malformed_envelope: 'answers' is not an object")
    known = {q.id for q in catalogue.questions}
    extra = sorted(set(answers) - known)
    if extra:
        return _abstain(f"malformed_envelope: unknown question id(s) {extra}")
    missing = sorted(known - set(answers))
    if missing:
        return _abstain(f"malformed_envelope: missing question id(s) {missing}")
    by_id = {q.id: q for q in catalogue.questions}
    try:
        op = _decision_from_entry(answers[OP_ID], by_id[OP_ID], mode, value_only=value_only)
    except (ValueError, AttributeError, TypeError):
        return _abstain("operation_failed")
    tool = op.value
    if not isinstance(tool, str) or tool not in catalogue.branches:
        return _abstain("operation_not_in_catalogue")

    ignored: list[tuple[str, str]] = []
    unused_answered: list[str] = []
    branch: dict[str, Decision] = {}
    for nid, (t, orig) in catalogue.id_map.items():
        entry = answers[nid]
        if t != tool:
            # Unused branch: never decoded into the proposal, never repaired or re-run.
            if _is_failure_record(entry):
                ignored.append((nid, str(entry["reason"])))
                continue
            try:
                _decision_from_entry(entry, by_id[nid], mode, value_only=value_only)
            except (ValueError, AttributeError, TypeError):
                return _abstain(f"malformed_unused_head: {nid}")
            unused_answered.append(nid)
            continue
        if _is_failure_record(entry):
            return _abstain(f"selected_branch_failure: {nid}")
        try:
            decision = _decision_from_entry(entry, by_id[nid], mode, value_only=value_only)
        except (ValueError, AttributeError, TypeError):
            return _abstain(f"selected_branch_failure: {nid}")
        branch[orig] = replace(decision, question_id=orig)

    questions, schema = catalogue.branches[tool]
    try:
        args = assemble_arguments(questions, branch, dict(schema))
    except ToolArgumentError as exc:
        return _abstain(
            "selected_branch_invalid: " + "; ".join(exc.reasons),
            ignored_unused_failures=tuple(ignored),
        )
    return JointOutcome(
        "proposed",
        tool,
        args,
        None,
        operation_differs=None if executed_tool is None else tool != executed_tool,
        ignored_unused_failures=tuple(ignored),
        unused_answered=tuple(unused_answered),
    )


def run_joint_tool_args(
    primitives: Any,
    *,
    catalogue: JointCatalogue,
    state: str,
    role: str,
    executed_tool: str | None = None,
    value_only: bool = True,
    n_tokens: int | None = None,
) -> JointOutcome:
    """ONE model call validated through the general runner's parse/validate path against the
    conditional schema. No corrective retry (it would re-run unused branches)."""
    from src.typed_decisions import runner as _runner

    questions = _runner._validated_catalogue(catalogue.questions)
    schema = build_conditional_schema(catalogue, value_only=value_only)
    prompt = (
        _runner._build_prompt(state, questions, schema, value_only=value_only)
        + _CONDITIONAL_NOTE
    )
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if n_tokens is None:
        n_tokens = _runner._default_n_tokens(questions)
    validator = Draft202012Validator(schema)
    started = time.perf_counter()
    raw_text = str(
        primitives.llm_call(
            prompt,
            role=role,
            n_tokens=n_tokens,
            json_schema=schema,
            temperature=0.0,
            seed=_runner._DECODE_SEED,
        )
        or ""
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    meta = {"llm_calls": 1, "raw_text": raw_text, "elapsed_ms": elapsed_ms,
            "prompt_sha256": prompt_sha256}
    failure, obj = _runner._parse_attempt(raw_text, validator, 1, 1)
    if failure is not None:
        return _abstain(f"envelope_rejected:{failure.reason}", failures=(failure,), **meta)
    outcome = resolve_conditional(
        catalogue, obj, executed_tool=executed_tool, value_only=value_only
    )
    return replace(outcome, **meta)


def propose_joint_from_registry(
    *,
    registry: Any,
    role: str,
    primitives: Any,
    state: str,
    executed_tool: str | None = None,
    context: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> JointOutcome:
    """Shadow-only entry point: registry catalogue -> one conditional typed call -> outcome.
    Fails open to the incumbent on flag-off, empty state, unbuildable catalogue or any error."""
    if not tool_choice_enabled(environ):
        return _abstain("flag_off")
    if not isinstance(state, str) or not state.strip():
        return _abstain("invalid_state")
    try:
        catalogue = build_registry_joint_catalogue(registry, role, context=context)
    except ValueError as exc:
        return _abstain(f"catalogue_unbuildable: {exc}")
    try:
        return run_joint_tool_args(
            primitives, catalogue=catalogue, state=state, role=role, executed_tool=executed_tool
        )
    except Exception as exc:  # fail open to the incumbent
        return _abstain(f"{type(exc).__name__}: {exc}")


def shadow_receipt_fields(outcome: JointOutcome, executed_tool: str | None) -> dict[str, Any]:
    """TD-29 shadow-receipt fields: the typed pick sits BESIDE the executed tool."""
    return {
        "joint_status": outcome.status,
        "joint_reason": outcome.reason,
        "joint_fallback": outcome.fallback,
        "proposed_tool": outcome.tool,
        "executed_tool": executed_tool,
        "operation_differs": outcome.operation_differs,
        "proposed_arguments": outcome.arguments,
        "ignored_unused_failures": [list(x) for x in outcome.ignored_unused_failures],
        "llm_calls": outcome.llm_calls,
    }


__all__: Sequence[str] = (
    "FAILURE_KEY",
    "INCUMBENT",
    "PERMITTED_FAILURE_REASONS",
    "JointOutcome",
    "RegistryCatalogue",
    "build_conditional_schema",
    "build_registry_joint_catalogue",
    "propose_joint_from_registry",
    "resolve_conditional",
    "run_joint_tool_args",
    "shadow_receipt_fields",
    "tools_from_registry",
)
