"""Tests for AEI-KB-BREADCRUMB-AB offline prep."""

import importlib.util
import sys
from pathlib import Path

_p = Path(__file__).resolve().parents[2] / "scripts/benchmark/aei_kb_breadcrumb_ab.py"
_s = importlib.util.spec_from_file_location("aei_kb_breadcrumb_ab", _p)
m = importlib.util.module_from_spec(_s)
sys.modules[_s.name] = m
_s.loader.exec_module(m)


def test_breadcrumb_format():
    assert m.format_breadcrumb_chunk("a/b.md", ["A", "B"], "x") == "path: a/b.md | section: A > B\nx"


def test_heading_stack_sibling_and_fence():
    md = "# A\n## B\ntext b\n### C\ntext c\n## D\ntext d\n```\n# not heading\n```\n"
    cs = m.chunk_markdown("f.md", md)
    stacks = [c.heading_stack for c in cs]
    assert ("A", "B", "C") in stacks and ("A", "D") in stacks
    assert all("not heading" not in s for st in stacks for s in st)
    assert all(c.encoded.endswith(c.text) and c.text in c.encoded for c in cs)
    assert cs == m.chunk_markdown("f.md", md)


def test_recall_and_verdict():
    q = [{"id": "a", "relevant": ["x"]}, {"id": "b", "relevant": ["y"]}]
    base = {"a": ["z"] * 10 + ["x"], "b": ["y"]}
    bc = {"a": ["x"], "b": ["y"]}
    r = m.evaluate_breadcrumb_ab(q, base, bc, {"b"})
    assert r["full_pool"]["recall@10"]["delta"] == 0.5
    assert r["full_pool"]["recall@3"]["wins"] == 1 and r["full_pool"]["recall@3"]["ties"] == 1
    assert r["in_document"]["recall@10"]["delta"] == 0.0
    assert r["verdict"] == "keep"
    assert m.evaluate_breadcrumb_ab(q, bc, base, {"b"})["verdict"] == "drop"


def test_fixture_end_to_end_deterministic():
    r = m.run_fixture()
    assert r == m.run_fixture()
    assert r["full_pool"]["n"] == 3 and r["in_document"]["n"] == 2
    assert r["full_pool"]["recall@3"]["delta"] > 0
    # tiny pool saturates recall@10, so the default rule correctly says drop
    assert r["full_pool"]["recall@10"]["delta"] == 0.0
    assert r["verdict"] == "drop"
