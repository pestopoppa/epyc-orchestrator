"""HIL-15: unit tests for src/runtime/tool_dependency_logger.py."""
from __future__ import annotations

import json

import pytest

from src.runtime.tool_dependency_logger import (
    CATEGORY,
    EDGE_RAW,
    EDGE_WAW,
    GRADE_OBSERVED,
    SCHEMA,
    DependencyEdge,
    DependencyRecord,
    ToolDependencyLogger,
    artifact_resource,
    find_cycle,
    iter_jsonl,
    normalize_resource,
    topological_order,
)


# ---------------------------------------------------------------- normalization
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("/tmp/a/../b.txt", "file:/tmp/b.txt"),
        ("file:/tmp/./x", "file:/tmp/x"),
        ("rel/dir/../f.py", "file:rel/f.py"),
        ("url:https://x.org/a", "url:https://x.org/a"),
        ("doc:42", "doc:42"),
        ("artifact:abc", "artifact:abc"),
        ("s3://bucket/key", "s3://bucket/key"),
        ("  /tmp/x  ", "file:/tmp/x"),
    ],
)
def test_normalize_resource(raw, expected):
    assert normalize_resource(raw) == expected


@pytest.mark.parametrize("bad", ["", "   ", None, 3])
def test_normalize_resource_rejects_empty(bad):
    with pytest.raises(ValueError):
        normalize_resource(bad)


def test_artifact_resource():
    assert artifact_resource("h1") == "artifact:h1"
    assert artifact_resource("artifact:h1") == "artifact:h1"
    with pytest.raises(ValueError):
        artifact_resource("")


# ---------------------------------------------------------------- core acceptance
def test_two_step_dependency_reconstructed():
    log = ToolDependencyLogger(run_id="r1")
    log.record("s1", "write_file", writes=["/w/out.txt"])
    rec = log.record("s2", "read_file", reads=["/w/out.txt"])
    assert rec.read_from == {"file:/w/out.txt": "s1"}
    assert log.edges() == [DependencyEdge("s1", "s2", "file:/w/out.txt", EDGE_RAW, GRADE_OBSERVED)]
    assert log.ancestors("s2") == {"s1"}


def test_read_of_unseen_resource_is_external():
    log = ToolDependencyLogger()
    rec = log.record("s1", "read_file", reads=["/etc/hosts"])
    assert rec.read_from == {"file:/etc/hosts": None}
    assert log.edges() == []


def test_read_resolves_before_own_write():
    log = ToolDependencyLogger()
    log.record("s1", "write", writes=["f"])
    rec = log.record("s2", "edit", reads=["f"], writes=["f"])
    assert rec.read_from == {"file:f": "s1"}
    assert rec.overwrites == {"file:f": "s1"}
    kinds = sorted(e.kind for e in log.edges())
    assert kinds == [EDGE_RAW, EDGE_WAW]
    assert log.last_writer("f") == "s2"


def test_last_writer_wins_and_provenance_chain():
    log = ToolDependencyLogger()
    log.record("a", "write", writes=["f"])
    log.record("b", "write", writes=["f"])
    log.record("c", "write", writes=["f"])
    rec = log.record("d", "read", reads=["f"])
    assert rec.read_from["file:f"] == "c"
    assert log.provenance("f") == ["a", "b", "c"]
    assert log.ancestors("d") == {"c"}
    assert log.ancestors("d", kinds=(EDGE_RAW, EDGE_WAW)) == {"a", "b", "c"}


def test_artifact_handles_flow():
    log = ToolDependencyLogger()
    log.record("gen", "python_exec", artifacts_out=["plot-1"])
    rec = log.record("use", "summarize", artifacts_in=["plot-1"], reads=["doc:7"])
    assert rec.read_from == {"artifact:plot-1": "gen", "doc:7": None}
    assert log.last_writer("artifact:plot-1") == "gen"


def test_failed_call_does_not_become_writer():
    log = ToolDependencyLogger()
    log.record("s1", "write", writes=["f"])
    bad = log.record("s2", "write", writes=["f"], ok=False)
    assert bad.writes == ["file:f"] and bad.overwrites == {}
    rec = log.record("s3", "read", reads=["f"])
    assert rec.read_from["file:f"] == "s1"


def test_failed_call_still_records_reads():
    log = ToolDependencyLogger()
    log.record("s1", "write", writes=["f"])
    log.record("s2", "read", reads=["f"], ok=False)
    assert [(e.src, e.dst) for e in log.edges()] == [("s1", "s2")]


def test_dedupes_resources_and_normalizes_aliases():
    log = ToolDependencyLogger()
    rec = log.record("s1", "read", reads=["/a/b", "/a/./b", "file:/a/c/../b"])
    assert rec.reads == ["file:/a/b"]


def test_self_read_write_no_self_edge():
    log = ToolDependencyLogger()
    log.record("s1", "write", writes=["f"])
    log.record("s2", "touch", writes=["f"])
    assert all(e.src != e.dst for e in log.edges())


def test_duplicate_step_id_rejected():
    log = ToolDependencyLogger()
    log.record("s1", "x")
    with pytest.raises(ValueError):
        log.record("s1", "y")
    with pytest.raises(ValueError):
        log.record("", "y")


def test_disabled_logger_is_inert():
    calls = []
    log = ToolDependencyLogger(sink=calls.append, enabled=False)
    assert log.record("s1", "write", writes=["f"]) is None
    assert calls == [] and log.records == [] and log.edges() == []


# ---------------------------------------------------------------- events / sinks
def test_observe_event_aliases():
    log = ToolDependencyLogger()
    log.observe_event({"id": 1, "name": "write_file", "writes": ["f"]})
    rec = log.observe_event({"step_id": "2", "tool": "read_file", "reads": ["f"], "meta": {"t": 1}})
    assert rec.read_from == {"file:f": "1"} and rec.meta == {"t": 1}
    with pytest.raises(ValueError):
        log.observe_event({"tool": "x"})


def test_sink_receives_structured_record():
    got = []
    log = ToolDependencyLogger(run_id="r", sink=got.append)
    log.record("s1", "write", writes=["f"])
    log.record("s2", "read", reads=["f"])
    assert len(got) == 2
    r = got[1]
    assert r["schema"] == SCHEMA and r["category"] == CATEGORY and r["grade"] == GRADE_OBSERVED
    assert r["run_id"] == "r" and r["seq"] == 1
    assert r["edges"] == [{"src": "s1", "dst": "s2", "resource": "file:f",
                           "kind": "raw", "grade": "observed"}]
    json.dumps(r)  # serialisable


def test_jsonl_file_sink_and_roundtrip(tmp_path):
    path = tmp_path / "sub" / "deps.jsonl"
    log = ToolDependencyLogger(run_id="r9", jsonl_path=path)
    log.record("s1", "write", writes=["f"], artifacts_out=["h"])
    log.record("s2", "edit", reads=["f"], writes=["f"])
    log.record("s3", "read", reads=["f"], artifacts_in=["h"])
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    assert path.read_text() == log.to_jsonl()

    back = ToolDependencyLogger.from_jsonl(path)
    assert back.run_id == "r9"
    assert back.edges() == log.edges()
    assert back.last_writer("f") == "s2"
    assert back.export_dag() == log.export_dag()
    # continued logging after reload resolves against restored state
    rec = back.record("s4", "read", reads=["f", "artifact:h"])
    assert rec.read_from == {"file:f": "s2", "artifact:h": "s1"}


def test_iter_jsonl_skips_blank_and_foreign_and_rejects_garbage(tmp_path):
    p = tmp_path / "x.jsonl"
    rec = DependencyRecord("s1", 0, "t", [], [], {}, {}).to_dict()
    p.write_text("\n" + json.dumps({"category": "other"}) + "\n" + json.dumps(rec) + "\n")
    assert [d["step_id"] for d in iter_jsonl(p)] == ["s1"]
    p.write_text("{not json\n")
    with pytest.raises(ValueError):
        list(iter_jsonl(p))


def test_from_dict_rejects_unknown_schema():
    with pytest.raises(ValueError):
        DependencyRecord.from_dict({"schema": "v0", "step_id": "a", "seq": 0})


def test_from_records_orders_by_seq_and_rejects_duplicates():
    log = ToolDependencyLogger()
    log.record("s1", "write", writes=["f"])
    log.record("s2", "read", reads=["f"])
    dicts = [r.to_dict() for r in log.records]
    back = ToolDependencyLogger.from_records(list(reversed(dicts)))
    assert [r.step_id for r in back.records] == ["s1", "s2"]
    with pytest.raises(ValueError):
        ToolDependencyLogger.from_records(dicts + dicts[:1])


# ---------------------------------------------------------------- DAG / cycles
def _diamond() -> ToolDependencyLogger:
    log = ToolDependencyLogger(run_id="d")
    log.record("src", "fetch", writes=["doc:1"])
    log.record("left", "summarize", reads=["doc:1"], writes=["l.txt"])
    log.record("right", "extract", reads=["doc:1"], writes=["r.txt"])
    log.record("join", "merge", reads=["l.txt", "r.txt"], artifacts_out=["report"])
    return log


def test_export_dag_shape():
    dag = _diamond().export_dag()
    assert dag["schema"] == "tool_dependency_dag/v1" and dag["acyclic"] is True
    assert [n["id"] for n in dag["nodes"]] == ["src", "left", "right", "join"]
    assert {(e["src"], e["dst"]) for e in dag["edges"]} == {
        ("src", "left"), ("src", "right"), ("left", "join"), ("right", "join")}
    json.dumps(dag)


def test_export_dag_kind_filter():
    log = ToolDependencyLogger()
    log.record("a", "w", writes=["f"])
    log.record("b", "w", writes=["f"])
    assert log.export_dag(kinds=(EDGE_RAW,))["edges"] == []
    assert len(log.export_dag(kinds=(EDGE_WAW,))["edges"]) == 1


def test_topological_order_and_no_cycle():
    log = _diamond()
    assert log.find_cycle() is None
    assert log.topological_order() == ["src", "left", "right", "join"]
    assert log.ancestors("join") == {"src", "left", "right"}


def test_to_dot():
    dot = _diamond().to_dot()
    assert dot.startswith("digraph") and '"src" -> "left"' in dot and "doc:1" in dot


def test_find_cycle_detects_tampered_records():
    log = ToolDependencyLogger()
    log.record("a", "w", writes=["x"])
    log.record("b", "rw", reads=["x"], writes=["y"])
    dicts = [r.to_dict() for r in log.records]
    dicts[0]["read_from"] = {"file:y": "b"}  # forged back-edge b -> a
    back = ToolDependencyLogger.from_records(dicts)
    cyc = back.find_cycle()
    assert cyc is not None and cyc[0] == cyc[-1] and set(cyc) == {"a", "b"}
    assert back.export_dag()["acyclic"] is False
    with pytest.raises(ValueError, match="cycle"):
        back.topological_order()


def test_find_cycle_generic_graphs():
    assert find_cycle(["a"], []) is None
    assert find_cycle(["a"], [{"src": "a", "dst": "a"}]) == ["a", "a"]
    edges = [{"src": "a", "dst": "b"}, {"src": "b", "dst": "c"}, {"src": "c", "dst": "a"}]
    assert find_cycle(["a", "b", "c"], edges) == ["a", "b", "c", "a"]
    # nodes only reachable via edges are still visited
    assert find_cycle([], [{"src": "p", "dst": "q"}]) is None


def test_find_cycle_deep_chain_no_recursion_limit():
    n = 5000
    edges = [{"src": str(i), "dst": str(i + 1)} for i in range(n)]
    assert find_cycle([], edges) is None
    edges.append({"src": str(n), "dst": "0"})
    assert len(find_cycle([], edges)) == n + 2


def test_topological_order_generic_with_generator_edges():
    edges = (DependencyEdge(s, d, "r") for s, d in [("b", "c"), ("a", "b")])
    assert topological_order(["c", "b", "a"], edges) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        topological_order([], (e for e in [DependencyEdge("x", "y", "r"), DependencyEdge("y", "x", "r")]))
