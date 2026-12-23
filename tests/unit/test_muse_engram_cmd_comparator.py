import pytest

from orchestration.repl_memory import muse_engram_cmd_recall as m


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(m.ENABLE_ENV, "1")


def test_default_off():
    c = m.CommandCollector()
    assert c.record("pytest -q", 0, "/r", "h") is None
    assert c.hints("pytest", "/r", "h") == []


def test_allowlist_and_filters(on):
    c = m.CommandCollector()
    assert c.record("rm -rf x", 0, "/r", "h") is None
    assert c.record("pytest -q", 1, "/r", "h") is None
    assert c.record("pytest -q", 0, "/r", "h", foreground=False) is None
    assert c.record("python -m pytest tests/a", 0, "/r", "h").tool == "pytest"


def test_cap_and_invalidation(on):
    c = m.CommandCollector()
    for cmd in ("pytest a", "pytest b", "pytest c", "ruff check"):
        c.record(cmd, 0, "/r", "h1")
    assert len(c.hints("run pytest", "/r", "h1")) == 2
    assert c.hints("run pytest", "/r", "h2") == []
    assert c.hints("run pytest", "/other", "h1") == []


def test_comparator(on):
    ev = [m.CmdEvent("pytest tests/unit", "pytest", "/r", "h1"),
          m.CmdEvent("cargo test", "cargo", "/r", "h1")]
    cases = [
        m.TraceCase("paraphrased", "how to run pytest", "/r", "h1", "pytest tests/unit"),
        m.TraceCase("absent", "deploy kubernetes", "/r", "h1", None),
        m.TraceCase("stale", "run pytest", "/r", "h2", None),
        m.TraceCase("swapped", "run cargo", "/r", "h1", "cargo test"),
    ]
    res = m.evaluate(m.Trace(ev, cases), skillbank=lambda q: ["cargo test"])
    assert res["empty"]["stale"] == 1.0 and res["empty"]["paraphrased"] == 0.0
    assert res["catalogue"]["overall"] == 1.0
    assert res["exact_last_success"]["stale"] == 0.0
    assert res["skillbank"]["absent"] == 0.0
