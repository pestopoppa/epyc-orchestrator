"""HS-19d P1: dispatch plan schema, validator (one test per §7 rule), TaskIR projection."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from src.dispatch import plan as dp
from src.repl_environment.task_root import TaskScope


def sub(i, typ="read", instr=None, deps=(), inputs=None, **kw):
    s = {
        "id": f"S{i}",
        "type": typ,
        "instruction": instr if instr is not None else f"do thing {i}",
        "inputs": inputs if inputs is not None else [{"kind": "request"}],
        "depends_on": list(deps),
        "expects": {"format": "text", "max_chars": 1000},
    }
    s.update(kw)
    return s


def mk(*subs):
    return {
        "schema": dp.SCHEMA_ID,
        "objective": "obj",
        "subtasks": list(subs or (sub(1), sub(2))),
        "aggregate": {"instruction": "merge"},
    }


def reason(payload, **kw):
    r = dp.validate_dispatch_plan(payload, **kw)
    return None if r.ok else r.reject_reason


def test_valid_plan_ok():
    r = dp.validate_dispatch_plan(mk())
    assert r.ok and r.plan["subtasks"][0]["id"] == "S1" and r.reject_reason is None


def test_response_format_max_items_and_closed():
    rf = dp.build_dispatch_plan_response_format(5)
    sch = rf["json_schema"]["schema"]
    assert rf["type"] == "json_schema" and sch["properties"]["subtasks"]["maxItems"] == 5
    assert (
        dp.load_dispatch_plan_schema()["properties"]["subtasks"]["maxItems"] == 8
    )  # copy, not shared
    jsonschema.Draft202012Validator.check_schema(sch)
    assert not jsonschema.Draft202012Validator(sch).is_valid(
        mk(*[sub(i) for i in range(1, 7)]) | {"x_a": 1}
    )


def test_schema_file_additional_properties_false_everywhere():
    def walk(n, path=""):
        if isinstance(n, dict):
            if n.get("type") == "object" and "properties" in n:
                assert n.get("additionalProperties") is False, path
            for k, v in n.items():
                walk(v, f"{path}/{k}")
        elif isinstance(n, list):
            for i, v in enumerate(n):
                walk(v, f"{path}[{i}]")

    walk(json.loads((Path(dp._SCHEMA_PATH)).read_text()))


# rule 1
@pytest.mark.parametrize(
    "mut",
    [
        lambda p: p.update(schema="other"),
        lambda p: p.update(model="x"),
        lambda p: p.update(x_force_role="a"),
        lambda p: p["subtasks"][0].update(role="coder"),
        lambda p: p["subtasks"][0].update(actor="a"),
        lambda p: p["subtasks"][0]["expects"].update(extra=1),
        lambda p: p["aggregate"].update(model="m"),
        lambda p: p["subtasks"][0]["inputs"].append({"kind": "request", "x": 1}),
        lambda p: p.pop("objective"),
    ],
)
def test_rule1_schema_and_no_extra_keys(mut):
    p = mk()
    mut(p)
    assert reason(p) == "schema_violation"


def test_rule1_non_object():
    assert reason([1]) == "schema_violation"


# rule 2
def test_rule2_single_subtask():
    assert reason(mk(sub(1))) == "single_subtask"


def test_rule2_too_many_and_boundary():
    assert reason(mk(*[sub(i) for i in range(1, 10)])) == "too_many"
    assert reason(mk(*[sub(i) for i in range(1, 9)])) is None
    assert reason(mk(*[sub(i) for i in range(1, 5)]), n_total=3) == "too_many"


# rule 3
@pytest.mark.parametrize("bad", ["S0", "s1", "S01", "S1000", "T1", "S"])
def test_rule3_bad_id(bad):
    p = mk()
    p["subtasks"][0]["id"] = bad
    assert reason(p) == "bad_id"


def test_rule3_duplicate_id():
    p = mk(sub(1), sub(1, instr="other"))
    assert reason(p) == "duplicate_id"


# rule 4
def test_rule4_closed_type_enum():
    p = mk()
    p["subtasks"][1]["type"] = "delete"
    assert reason(p) == "bad_type"
    for t in dp.SUBTASK_TYPES:
        q = mk(sub(1, t), sub(2, "read"))
        assert reason(q) is None


# rule 5
def test_rule5_dangling_and_self_ref():
    assert reason(mk(sub(1, deps=["S9"]), sub(2))) == "graph_invalid"
    assert reason(mk(sub(1, deps=["S1"]), sub(2))) == "graph_invalid"


def test_rule5_cycle_via_compute_waves():
    assert reason(mk(sub(1, deps=["S2"]), sub(2, deps=["S1"]))) == "graph_invalid"


# rule 6
def test_rule6_subtask_input_must_be_in_depends_on():
    p = mk(sub(1), sub(2, inputs=[{"kind": "subtask", "ref": "S1"}], deps=[]))
    assert reason(p) == "input_not_in_depends_on"
    ok = mk(sub(1), sub(2, inputs=[{"kind": "subtask", "ref": "S1"}], deps=["S1"]))
    assert reason(ok) is None


# rule 7
def test_rule7_critical_path_depth():
    chain = mk(sub(1), sub(2, deps=["S1"]), sub(3, deps=["S2"]), sub(4, deps=["S3"]))
    assert reason(chain) == "too_deep"
    assert reason(chain, max_depth=4) is None
    assert dp.critical_path_depth(chain["subtasks"]) == 4


# rule 8
def test_rule8_scope_denial(tmp_path):
    root = tmp_path / "w"
    root.mkdir()
    scope = TaskScope(root=str(root.resolve()))
    ok = mk(sub(1, inputs=[{"kind": "path", "value": "a.py"}]), sub(2))
    assert reason(ok, scope=scope) is None
    bad = mk(sub(1, inputs=[{"kind": "path", "value": "/etc/passwd"}]), sub(2))
    assert reason(bad, scope=scope) == "scope_denied"
    esc = mk(sub(1, inputs=[{"kind": "path", "value": "../../etc/passwd"}]), sub(2))
    assert reason(esc, scope=scope) == "scope_denied"
    assert reason(bad) is None  # no scope supplied -> not checked


# rule 9
def test_rule9_instruction_bounds():
    assert reason(mk(sub(1, instr="x" * 4001), sub(2))) == "bad_instruction"
    assert reason(mk(sub(1, instr="x" * 4000), sub(2))) is None
    assert reason(mk(sub(1, instr=""), sub(2))) == "bad_instruction"


def test_rule9_expects_max_chars():
    p = mk()
    p["subtasks"][0]["expects"]["max_chars"] = 3000
    assert reason(p, per_subtask_max_chars=2000) == "expects_too_large"
    assert reason(p) is None


def test_rule9_json_schema_validity_size_ref():
    def with_js(js):
        p = mk()
        p["subtasks"][0]["expects"].update(format="json", json_schema=js)
        return p

    assert reason(with_js({"type": "object"})) is None
    assert reason(with_js({"type": "bogus"})) == "bad_json_schema"
    assert reason(with_js({"type": "object", "description": "x" * 3000})) == "bad_json_schema"
    assert reason(with_js({"properties": {"a": {"$ref": "http://x/y"}}})) == "bad_json_schema"
    assert (
        reason(
            with_js(
                {"$defs": {"a": {"type": "string"}}, "properties": {"a": {"$ref": "#/$defs/a"}}}
            )
        )
        is None
    )


# rule 10
def test_rule10_duplicate_subtask():
    assert reason(mk(sub(1, instr="same"), sub(2, instr="same"))) == "duplicate_subtask"
    assert reason(mk(sub(1, "read", "same"), sub(2, "search", "same"))) is None


def test_validation_does_not_mutate():
    p = mk()
    before = copy.deepcopy(p)
    dp.validate_dispatch_plan(p)
    assert p == before


def test_projection_task_ir_shape_and_schema():
    plan = mk(
        sub(1, inputs=[{"kind": "path", "value": "a.py"}]),
        sub(2, "summarize", deps=["S1"], inputs=[{"kind": "subtask", "ref": "S1"}]),
    )
    ir = dp.project_to_task_ir(plan, selected_roles={"S1": "worker_general"})
    s1, s2 = ir["plan"]["steps"]
    assert s1["actor"] == "worker_general" and s2["actor"] == "unassigned"
    assert s1["outputs"] == ["S1.result"] and s2["depends_on"] == ["S1"]
    assert s2["call_edges"] == [{"to": "S1", "type": "data", "artifact": "S1.result"}]
    schema = json.loads((Path(dp._SCHEMA_PATH).parent / "task_ir.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(ir)


def test_projection_canonicalizes():
    from src.task_ir import canonicalize_task_ir

    ir = dp.project_to_task_ir(mk(), selected_roles={"S1": "a", "S2": "b"})
    assert canonicalize_task_ir(ir)["plan"]["steps"][0]["id"] == "S1"


def test_plan_sha_stable():
    assert dp.plan_sha256(mk()) == dp.plan_sha256(json.loads(json.dumps(mk())))
