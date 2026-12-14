import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "autopilot"))
sys.path.insert(0, str(ROOT))

from controller_io import _unwrap_planner_scalar_params as unwrap  # noqa: E402
from controller_io import validate_single_variable  # noqa: E402


def test_typed_wrapper_unwrapped():
    a = unwrap({"type": "consult_gate_probe", "turns": {"value": 10, "type": "integer"}})
    assert a["turns"] == 10 and a["type"] == "consult_gate_probe"
    assert validate_single_variable(a) is None


def test_other_metadata_keys():
    for k in ("description", "reason", "source"):
        a = {"type": "consult_gate_probe", "tier": {"value": 3, k: "x"}}
        assert validate_single_variable(a) is None and a["tier"] == 3


def test_nested_params_hoisted():
    a = {"type": "consult_gate_probe", "params": {"turns": {"value": 10, "type": "integer"}}}
    assert validate_single_variable(a) is None
    assert a["turns"] == 10 and "params" not in a


def test_top_level_wins_and_numeric_string():
    a = {"type": "consult_gate_probe", "turns": "12", "params": {"turns": 5}}
    assert validate_single_variable(a) is None and a["turns"] == 12


def test_bad_turns_still_rejected():
    assert "turns" in validate_single_variable({"type": "consult_gate_probe", "turns": "abc"})
    assert "turns" in validate_single_variable({"type": "consult_gate_probe", "turns": 99})


def test_reload_guard_refuses_foreign_bench(monkeypatch):
    from scripts.server import orchestrator_stack as st

    monkeypatch.setattr(st, "detect_running_cpu_bench", lambda: [(999999, "run_benchmark.py")])
    monkeypatch.setenv(st.AUTOPILOT_RELOAD_ENV, "1")
    monkeypatch.setattr(st, "_autopilot_ancestors", lambda pid: {1234} if pid == os.getpid() else set())
    assert st.guard_against_running_bench("reload", False) is False


def test_reload_guard_allows_autopilot_owned_bench(monkeypatch):
    from scripts.server import orchestrator_stack as st

    monkeypatch.setattr(st, "detect_running_cpu_bench", lambda: [(999999, "run_benchmark.py")])
    monkeypatch.setenv(st.AUTOPILOT_RELOAD_ENV, "1")
    monkeypatch.setattr(st, "_autopilot_ancestors", lambda pid: {1234})
    assert st.guard_against_running_bench("reload", False) is True


def test_reload_guard_without_env_still_refuses(monkeypatch):
    from scripts.server import orchestrator_stack as st

    monkeypatch.setattr(st, "detect_running_cpu_bench", lambda: [(999999, "run_benchmark.py")])
    monkeypatch.delenv(st.AUTOPILOT_RELOAD_ENV, raising=False)
    monkeypatch.setattr(st, "_autopilot_ancestors", lambda pid: {1234})
    assert st.guard_against_running_bench("reload", False) is False


def test_real_wave6_min_max_range():
    a = {"type": "consult_gate_probe", "task_suite": "targeted", "tier": 3,
         "turns": {"min": 10, "max": 10}}
    assert validate_single_variable(a) is None and a["turns"] == 10


def test_real_wave6_min_max_unequal_untouched():
    a = unwrap({"type": "consult_gate_probe", "turns": {"min": 5, "max": 10}})
    assert a["turns"] == {"min": 5, "max": 10}


def test_real_wave6_self_nested_action():
    a = {"type": "consult_gate_probe", "task_suite": "targeted", "tier": 3,
         "turns": {"type": "consult_gate_probe", "task_suite": "targeted", "turns": 10, "tier": 3}}
    assert validate_single_variable(a) is None and a["turns"] == 10


def test_reload_orchestrator_ignores_offline_cpu_test(monkeypatch):
    from scripts.server import orchestrator_stack as st

    bench = [(7, "nice -n 19 test-qsa-gvr-topk --cpu-only")]
    monkeypatch.setattr(st, "detect_running_cpu_bench", lambda: list(bench))
    monkeypatch.setenv(st.AUTOPILOT_RELOAD_ENV, "1")
    monkeypatch.setattr(st, "_autopilot_ancestors", lambda pid: set())
    assert st.guard_against_running_bench("reload", False, ["orchestrator"]) is True
    assert st.guard_against_running_bench("reload", False, ["embedders"]) is False
    monkeypatch.setattr(st, "detect_running_cpu_bench", lambda: [(8, "llama-bench --cpu-only test-x")])
    assert st.guard_against_running_bench("reload", False, ["orchestrator"]) is False


def test_menu_blocks_blacklisted_consult_probe():
    import autopilot as ap

    bl = [{"pattern": {"type": "consult_gate_probe", "tier": 3}, "reason": "auto"}]
    txt, _, sel = ap._build_action_availability(
        journal=None, known_actions=["seed_batch", "consult_gate_probe"], memory_count=1000,
        converged=True, slot_memory_text="", blacklist=bl,
    )
    assert "consult_gate_probe" not in sel
