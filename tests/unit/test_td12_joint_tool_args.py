"""TD-12 (RTG-09): conditional-schema joint tool + argument arm. Fake primitives; zero inference."""

from __future__ import annotations

import json
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from src.registry.tool_registry import Tool, ToolCategory, ToolPermissions, ToolRegistry
from src.typed_decisions import joint_tool_args as jt
from src.typed_decisions.tool_choice_args import OP_ID, build_joint_catalogue

SEARCH = {
    "type": "object",
    "properties": {"scope": {"type": "string", "enum": ["web", "repo"]}, "deep": {"type": "boolean"}},
    "required": ["scope"],
    "additionalProperties": False,
}
DEPLOY = {
    "type": "object",
    "properties": {"env": {"type": "string", "enum": ["dev", "prod"]}, "dry_run": {"type": "boolean"}},
    "required": ["env", "dry_run"],
    "additionalProperties": False,
}
TOOLS = {"search": SEARCH, "deploy": DEPLOY}
ON = {"TYPED_DECISIONS_TOOL_CHOICE_ARGS": "1"}
FAIL = {"unanswerable": True, "reason": "not_applicable"}


class FakePrimitives:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def llm_call(self, prompt: str, **kw: Any) -> str:
        self.calls.append({"prompt": prompt, **kw})
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)


def _cat():
    return build_joint_catalogue(TOOLS)


def _answers(op="deploy", **over):
    a = {
        OP_ID: {"choice": op},
        "search::scope": {"choice": "repo"},
        "search::deep": {"noul": True},
        "deploy::env": {"choice": "prod"},
        "deploy::dry_run": {"noul": False},
    }
    a.update(over)
    return {"answers": a}


def _run(reply, executed_tool=None):
    prims = FakePrimitives([reply])
    out = jt.run_joint_tool_args(
        prims, catalogue=_cat(), state="ship it", role="worker", executed_tool=executed_tool
    )
    return out, prims


# ---------------------------------------------------------------- schema shape


def test_conditional_schema_keeps_envelope_strict_and_is_valid_draft_2020_12():
    schema = jt.build_conditional_schema(_cat())
    Draft202012Validator.check_schema(schema)
    assert schema["additionalProperties"] is False
    answers = schema["properties"]["answers"]
    assert answers["additionalProperties"] is False
    assert set(answers["required"]) == {OP_ID, "search::scope", "search::deep", "deploy::env", "deploy::dry_run"}
    # operation head stays a strict answer (no failure-record alternative)
    assert "anyOf" not in answers["properties"][OP_ID]
    for nid in ("search::scope", "deploy::env"):
        assert len(answers["properties"][nid]["anyOf"]) == 2
    assert len(schema["allOf"]) == 2


def test_heads_name_the_tool_they_assume():
    cat = _cat()
    for q in cat.questions[1:]:
        tool = q.id.split("::")[0]
        assert f"Assuming the chosen tool is {tool!r}" in q.text


# ---------------------------------------------------------------- acceptance


def test_valid_joint_selection_consumes_only_selected_branch():
    out, prims = _run(_answers("deploy"), executed_tool="search")
    assert out.status == "proposed" and out.tool == "deploy"
    assert out.arguments == {"env": "prod", "dry_run": False}
    assert out.operation_differs is True and out.fallback is None
    assert set(out.unused_answered) == {"search::scope", "search::deep"}
    assert out.llm_calls == 1 and len(prims.calls) == 1
    call = prims.calls[0]
    assert call["json_schema"]["allOf"] and call["temperature"] == 0.0
    assert "CONDITIONAL ARGUMENT HEADS" in call["prompt"]


def test_selecting_other_tool_consumes_its_branch():
    out, _ = _run(_answers("search"), executed_tool="search")
    assert out.status == "proposed" and out.tool == "search"
    assert out.arguments == {"scope": "repo", "deep": True}
    assert out.operation_differs is False


def test_permitted_unused_failure_records_are_ignored_and_listed():
    reply = _answers("deploy", **{"search::scope": FAIL,
                                  "search::deep": {"unanswerable": True, "reason": "insufficient_state"}})
    out, prims = _run(reply)
    assert out.status == "proposed" and out.arguments == {"env": "prod", "dry_run": False}
    assert out.ignored_unused_failures == (
        ("search::scope", "not_applicable"), ("search::deep", "insufficient_state"),
    )
    assert len(prims.calls) == 1  # no repair / rerun of the unused branch


@pytest.mark.parametrize(
    "bad",
    [
        {"choice": "nowhere"},  # out-of-enum value
        {"choice": "repo", "extra": 1},  # extra key
        {"unanswerable": True, "reason": "made_up"},  # unpermitted reason
        {"unanswerable": False, "reason": "not_applicable"},  # not a failure record
        {"unanswerable": True},  # incomplete record
        {"unanswerable": True, "reason": "not_applicable", "choice": "repo"},  # hybrid
        {},
        "repo",
        None,
    ],
)
def test_malformed_unused_head_rejects_whole_envelope(bad):
    out, prims = _run(_answers("deploy", **{"search::scope": bad}))
    assert out.status == "abstained" and out.fallback == jt.INCUMBENT
    assert out.reason == "envelope_rejected:schema_violation"
    assert out.tool is None and out.arguments is None
    assert len(prims.calls) == 1  # no corrective retry


@pytest.mark.parametrize(
    "reply,reason",
    [
        ("not json at all", "envelope_rejected:no_json"),
        ("[1, 2]", "envelope_rejected:no_json"),
        ({"answers": _answers()["answers"], "extra": 1}, "envelope_rejected:schema_violation"),
        ({"answers": {**_answers()["answers"], "ghost::x": {"choice": "a"}}}, "envelope_rejected:schema_violation"),
        ({"answers": {k: v for k, v in _answers()["answers"].items() if k != "search::deep"}},
         "envelope_rejected:schema_violation"),
        ({"answers": []}, "envelope_rejected:schema_violation"),
        ({}, "envelope_rejected:schema_violation"),
        ("[ERROR: backend down]", "envelope_rejected:transport_error"),
    ],
)
def test_malformed_envelopes_reject(reply, reason):
    out, prims = _run(reply)
    assert out.status == "abstained" and out.reason == reason
    assert out.fallback == jt.INCUMBENT and len(prims.calls) == 1


@pytest.mark.parametrize(
    "op_entry", [FAIL, {"choice": "rm_rf"}, {"choice": "deploy", "probabilities": {}}]
)
def test_operation_failure_rejects(op_entry):
    out, _ = _run(_answers(**{OP_ID: op_entry}))
    assert out.status == "abstained" and out.fallback == jt.INCUMBENT


def test_selected_branch_failure_record_rejects_to_incumbent():
    out, prims = _run(_answers("deploy", **{"deploy::env": FAIL}))
    assert out.status == "abstained" and out.fallback == jt.INCUMBENT
    assert out.reason == "envelope_rejected:schema_violation"
    assert len(prims.calls) == 1


def test_selected_branch_failure_rejected_by_resolver_even_without_schema():
    # defence in depth: resolve_conditional re-checks what the schema guarantees
    out = jt.resolve_conditional(_cat(), _answers("deploy", **{"deploy::dry_run": FAIL}))
    assert out.status == "abstained" and out.reason == "selected_branch_failure: deploy::dry_run"
    out = jt.resolve_conditional(_cat(), _answers("deploy", **{"deploy::env": {"choice": "moon"}}))
    assert out.reason == "selected_branch_failure: deploy::env"
    out = jt.resolve_conditional(_cat(), _answers("deploy", **{"search::scope": {"choice": "moon"}}))
    assert out.reason == "malformed_unused_head: search::scope"
    out = jt.resolve_conditional(_cat(), {"answers": {OP_ID: {"choice": "deploy"}}})
    assert out.reason.startswith("malformed_envelope: missing")
    out = jt.resolve_conditional(_cat(), {"answers": "x"})
    assert out.reason.startswith("malformed_envelope")


def test_unresolved_selected_branch_falls_back_to_incumbent():
    # schema-valid but assembly-invalid selected branch (catalogue with a required arg whose
    # value the branch cannot provide): simulate by dropping the decision via a resolver call
    cat = _cat()
    questions, schema = cat.branches["deploy"]
    stricter = dict(schema, required=["env", "dry_run"], properties=dict(schema["properties"]))
    stricter["properties"]["env"] = {"type": "string", "enum": ["dev", "prod"], "const": "dev"}
    cat2 = type(cat)(cat.questions, cat.tools, {**cat.branches, "deploy": (questions, stricter)},
                     cat.id_map, cat.excluded)
    out = jt.resolve_conditional(cat2, _answers("deploy"))
    assert out.status == "abstained" and out.fallback == jt.INCUMBENT
    assert out.reason.startswith("selected_branch_invalid")


def test_zero_repair_or_rerun_on_any_failure_path():
    for reply in ("garbage", _answers(**{"search::scope": {"choice": "nope"}}),
                  _answers(**{"deploy::env": FAIL}), _answers(**{"search::scope": FAIL})):
        prims = FakePrimitives([reply, _answers()])  # a second reply would be a repair
        jt.run_joint_tool_args(prims, catalogue=_cat(), state="s", role="worker")
        assert len(prims.calls) == 1 and len(prims.replies) == 1


# ---------------------------------------------------------------- registry integration


def _registry():
    reg = ToolRegistry()
    for name, params in {
        "search": {"scope": {"type": "string", "enum": ["web", "repo"], "required": True},
                   "deep": {"type": "boolean"}},
        "deploy": {"env": {"type": "string", "enum": ["dev", "prod"], "required": True},
                   "dry_run": {"type": "boolean", "required": True}},
        "freeform": {"query": {"type": "string", "required": True}},
        "secret": {"flag": {"type": "boolean", "required": True}},
    }.items():
        reg.register_tool(Tool(name=name, description=f"{name} tool", category=ToolCategory.CODE,
                               parameters=params))
    reg.set_role_permissions(
        "worker",
        ToolPermissions(allowed_tools=["search", "deploy", "freeform"], forbidden_tools=["secret"]),
    )
    return reg


def test_registry_catalogue_uses_list_tools_role_and_excludes_unmappable(monkeypatch):
    reg = _registry()
    seen: list[Any] = []
    orig = reg.list_tools
    monkeypatch.setattr(reg, "list_tools", lambda role=None, context=None: seen.append(role) or orig(role, context))
    cat = jt.build_registry_joint_catalogue(reg, "worker")
    assert seen == ["worker"]
    assert set(cat.tools) == {"search", "deploy"}
    assert "freeform" in cat.excluded and "secret" not in cat.tools
    assert cat.questions[0].option_descriptions == ("search tool", "deploy tool")


def test_propose_from_registry_end_to_end_and_receipt():
    reg = _registry()
    prims = FakePrimitives([_answers("search", **{"deploy::env": FAIL})])
    out = jt.propose_joint_from_registry(registry=reg, role="worker", primitives=prims,
                                         state="find it", executed_tool="deploy", environ=ON)
    assert out.status == "proposed" and out.tool == "search"
    assert out.arguments == {"scope": "repo", "deep": True}
    assert out.ignored_unused_failures == (("deploy::env", "not_applicable"),)
    rec = jt.shadow_receipt_fields(out, "deploy")
    assert rec["executed_tool"] == "deploy" and rec["operation_differs"] is True
    assert rec["llm_calls"] == 1 and rec["joint_fallback"] is None


def test_propose_from_registry_fails_open():
    reg = _registry()
    prims = FakePrimitives([])
    assert jt.propose_joint_from_registry(registry=reg, role="worker", primitives=prims,
                                          state="x", environ={}).reason == "flag_off"
    assert jt.propose_joint_from_registry(registry=reg, role="worker", primitives=prims,
                                          state="  ", environ=ON).reason == "invalid_state"
    out = jt.propose_joint_from_registry(registry=reg, role="nobody", primitives=prims,
                                         state="x", environ=ON)
    assert out.reason.startswith("catalogue_unbuildable") and out.fallback == jt.INCUMBENT

    class Boom:
        def llm_call(self, *a, **k):
            raise RuntimeError("down")

    out = jt.propose_joint_from_registry(registry=reg, role="worker", primitives=Boom(),
                                         state="x", environ=ON)
    assert out.status == "abstained" and out.reason == "RuntimeError: down"
    assert prims.calls == []
