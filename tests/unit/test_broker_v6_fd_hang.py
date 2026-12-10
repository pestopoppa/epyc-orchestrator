"""Regression tests for broker subprocess pipe lifetime."""

import os
import time

from src.repl_environment import broker_v6


def test_background_child_does_not_hold_output_open(monkeypatch, tmp_path):
    monkeypatch.setattr(
        broker_v6, "probe_broker_v6_capabilities", lambda: {"broker_v6_ready": True}
    )
    monkeypatch.setattr(broker_v6, "build_broker_v6_landlock_rules", lambda *a, **kw: [])
    monkeypatch.setattr(broker_v6, "_write_spec", lambda spec: "unused")
    monkeypatch.setattr(
        broker_v6,
        "shim_source",
        lambda: (
            "import os,sys; os.read(int(os.environ['EPYC_BROKER_V6_SYNC_FD']), 1); os.execvp(sys.argv[3], sys.argv[3:])"
        ),
    )
    start = time.monotonic()
    result = broker_v6.run_contained(
        ["/bin/sh", "-c", "sleep 10 & echo done"],
        policy=broker_v6.BrokerV6Policy(use_cgroup_v2=False),
        cwd=str(tmp_path),
        env=dict(os.environ),
        timeout=5,
    )
    elapsed = time.monotonic() - start
    assert not result.timed_out
    assert result.returncode == 0
    assert result.stdout == "done\n"
    assert elapsed < 0.5


def test_output_input_and_timeout(monkeypatch, tmp_path):
    monkeypatch.setattr(
        broker_v6, "probe_broker_v6_capabilities", lambda: {"broker_v6_ready": True}
    )
    monkeypatch.setattr(broker_v6, "build_broker_v6_landlock_rules", lambda *a, **kw: [])
    monkeypatch.setattr(broker_v6, "_write_spec", lambda spec: "unused")
    monkeypatch.setattr(
        broker_v6,
        "shim_source",
        lambda: (
            "import os,sys; os.read(int(os.environ['EPYC_BROKER_V6_SYNC_FD']), 1); os.execvp(sys.argv[3], sys.argv[3:])"
        ),
    )
    kwargs = dict(
        policy=broker_v6.BrokerV6Policy(use_cgroup_v2=False),
        cwd=str(tmp_path),
        env=dict(os.environ),
    )
    result = broker_v6.run_contained(
        ["/bin/sh", "-c", "cat; echo error >&2; exit 7"],
        stdin_data="one\ntwo\n",
        timeout=5,
        **kwargs,
    )
    assert (result.stdout, result.stderr, result.returncode, result.timed_out) == (
        "one\ntwo\n",
        "error\n",
        7,
        False,
    )
    result = broker_v6.run_contained(
        ["/bin/sh", "-c", "echo started; sleep 10"], timeout=0.1, **kwargs
    )
    assert result.timed_out and result.stdout == "started\n"
