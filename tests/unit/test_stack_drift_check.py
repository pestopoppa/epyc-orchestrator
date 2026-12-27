"""Drift checks for the v14 prefill and thread settings."""

from scripts.server import stack_drift_check as drift
from scripts.server.v14_cutover_flags import apply_v14


def test_v14_prefill_and_thread_drift():
    budget = "--prefill-budget-target-ms"
    commands = {
        port: apply_v14(
            ["llama-server", "--port", str(port), f"{budget}=100"], port, enabled=True
        )
        for port in (8070, 8074, 8083)
    }
    for port in (8070, 8083):
        assert drift.launch_options(commands[port])[budget] == "150"

    hybrid = commands[8074]
    assert budget not in drift.launch_options(hybrid)
    assert hybrid[-4:] == ["-tb", "48", "--threads-http", "8"]
    assert drift.compare_processes({1: hybrid}, commands) == []
    old_hybrid = [*hybrid[:-4], f"{budget}=150"]
    assert {row["flag"] for row in drift.compare_processes({1: old_hybrid}, commands)} == {
        budget,
        "-tb",
        "--threads-http",
    }
