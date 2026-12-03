"""UFH-FREEHAND-METER-AND-TIMEOUT-1: per-turn resource meter + clamped shell timeout (flags default OFF)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.features import _FEATURE_REGISTRY, Features, reset_features, set_features
from src.graph import helpers as h

FLAGS = ("freehand_turn_resource_meter", "freehand_clamped_shell_timeout")

LOCAL_SCAFFOLD = (
    "You are a coding agent.\n"
    "RULES:\n"
    "1. Always emit exactly one ```python fence.\n"
    "2. Call FINAL(answer) when done.\n"
    "3. Never invent tool names.\n"
)

METER_KW = dict(
    context_tokens=4200, context_window=10000, cached_prefix_tokens=800, prompt_tokens=1000,
    started_at=100.0, now=112.34, token_budget=2000, tokens_used=800,
)


@pytest.fixture(autouse=True)
def _clean():
    reset_features()
    yield
    reset_features()


def _enable(**kw):
    set_features(Features(**kw))


def _state():
    return SimpleNamespace(artifacts={})


# --- flag registration -------------------------------------------------------

def test_flags_registered_default_off():
    specs = {s.name: s for s in _FEATURE_REGISTRY}
    for name in FLAGS:
        assert name in specs
        assert specs[name].default_test is False and specs[name].default_prod is False
        assert getattr(Features(), name) is False


# --- shell timeout clamp -----------------------------------------------------

def test_timeout_flag_off_returns_fixed_default():
    for req in (1, 7, 300, None, "abc"):
        assert h.clamp_shell_timeout(req, policy_max_s=120) == 30.0
    assert h.clamp_shell_timeout(90, policy_max_s=120, default_s=45.0) == 45.0


@pytest.mark.parametrize("req,expected", [
    (1, 5.0), (0, 5.0), (-10, 5.0), (4.99, 5.0),
    (5, 5.0), (60, 60.0), ("75", 75.0), (120, 120.0),
    (121, 120.0), (10_000, 120.0), (float("inf"), 30.0),
])
def test_timeout_clamped_below_and_above(req, expected):
    assert h.clamp_shell_timeout(req, policy_max_s=120, enabled=True) == expected


def test_timeout_invalid_request_uses_clamped_default():
    assert h.clamp_shell_timeout(None, policy_max_s=120, enabled=True) == 30.0
    assert h.clamp_shell_timeout("nope", policy_max_s=120, enabled=True) == 30.0
    assert h.clamp_shell_timeout(float("nan"), policy_max_s=120, enabled=True) == 30.0
    assert h.clamp_shell_timeout(None, policy_max_s=20, enabled=True) == 20.0


def test_timeout_degenerate_policy_max_floors_to_min():
    assert h.clamp_shell_timeout(60, policy_max_s=2, enabled=True) == 5.0
    assert h.clamp_shell_timeout(60, policy_max_s=float("nan"), enabled=True) == 5.0


def test_timeout_reads_global_flag():
    _enable(freehand_clamped_shell_timeout=True)
    assert h.clamp_shell_timeout(200, policy_max_s=90) == 90.0
    assert h.clamp_shell_timeout(2, policy_max_s=90) == 5.0


# --- meter computation / formatting ------------------------------------------

def test_compute_meter_values():
    m = h.compute_turn_resource_meter(**METER_KW)
    assert m == {"context_pct": 42, "cached_prefix_pct": 80, "elapsed_s": 12.3, "remaining_tokens": 1200}


def test_compute_meter_clamps_and_unknowns():
    m = h.compute_turn_resource_meter(context_tokens=20000, context_window=10000, token_budget=100,
                                      tokens_used=500, started_at=10, now=5)
    assert m == {"context_pct": 100, "cached_prefix_pct": None, "elapsed_s": 0.0, "remaining_tokens": 0}
    assert h.compute_turn_resource_meter(context_tokens=1, context_window=0)["context_pct"] is None


def test_format_meter_compact():
    line = h.format_turn_resource_meter(h.compute_turn_resource_meter(**METER_KW))
    assert line == "[meter ctx=42% cache=80% t=12.3s left=1200tok]"
    assert "\n" not in line and len(line) < 64
    assert h.format_turn_resource_meter(h.compute_turn_resource_meter()) == "[meter ctx=? cache=? t=? left=?]"


# --- attach (flag-off byte identical / flag-on append-only) ------------------

def test_attach_flag_off_byte_identical_and_state_untouched():
    st = _state()
    out = h.attach_turn_resource_meter(st, LOCAL_SCAFFOLD, **METER_KW)
    assert out is LOCAL_SCAFFOLD
    assert st.artifacts == {}


def test_attach_flag_on_appends_and_records():
    _enable(freehand_turn_resource_meter=True)
    st = _state()
    out = h.attach_turn_resource_meter(st, LOCAL_SCAFFOLD, **METER_KW)
    assert out == LOCAL_SCAFFOLD + "[meter ctx=42% cache=80% t=12.3s left=1200tok]"
    rec = st.artifacts[h.FREEHAND_METER_ARTIFACT_KEY]
    assert rec["context_pct"] == 42 and rec["line"].startswith("[meter ")


def test_attach_adds_separator_when_needed():
    out = h.attach_turn_resource_meter(_state(), "no newline", enabled=True)
    assert out == "no newline\n[meter ctx=? cache=? t=? left=?]"


def test_attach_tolerates_state_without_artifacts():
    out = h.attach_turn_resource_meter(object(), "p\n", enabled=True, token_budget=10)
    assert out == "p\n[meter ctx=? cache=? t=? left=10tok]"


# --- local Qwen prescriptive scaffolding preserved ---------------------------

@pytest.mark.parametrize("model", ["Qwen3-Coder-30B-A3B", "qwen2.5-7b-instruct", "QWEN3-4B"])
def test_local_qwen_scaffolding_flagged_and_never_stripped(model):
    assert h.preserves_prescriptive_scaffolding("worker", model) is True
    _enable(freehand_turn_resource_meter=True, freehand_clamped_shell_timeout=True)
    out = h.attach_turn_resource_meter(_state(), LOCAL_SCAFFOLD, **METER_KW)
    assert out.startswith(LOCAL_SCAFFOLD)
    for line in LOCAL_SCAFFOLD.splitlines():
        assert line in out


def test_non_qwen_not_flagged():
    assert h.preserves_prescriptive_scaffolding("architect", "claude-opus") is False
    assert h.preserves_prescriptive_scaffolding(None, None) is False
    assert h.preserves_prescriptive_scaffolding(SimpleNamespace(value="qwen_worker")) is True
