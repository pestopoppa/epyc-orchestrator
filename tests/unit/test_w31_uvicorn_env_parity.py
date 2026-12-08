"""W-31 uvicorn worker env-parity verifier, against fake /proc trees."""

import json

import pytest

from scripts.server import uvicorn_env_parity as parity

MASTER = 100
WORKERS = list(range(201, 207))
BASE = {"ORCHESTRATOR_TOOLS": "1", "HF_HOME": "/hf", "PYTHONPATH": "/p", "SHLVL": "1"}
SPAWN = ["python", "-c", "from multiprocessing.spawn import spawn_main; spawn_main()"]


def _proc(root, pid, ppid, cmdline, env=None):
    d = root / str(pid)
    d.mkdir()
    (d / "stat").write_text(f"{pid} (py) thon) S {ppid} 1 1 0\n")
    (d / "cmdline").write_bytes("\0".join(cmdline).encode() + b"\0")
    if env is not None:
        (d / "environ").write_bytes("".join(f"{k}={v}\0" for k, v in env.items()).encode())


def _tree(root, overrides=None, workers=WORKERS):
    master = ["python", "-m", "uvicorn", "src.api:app", "--workers", "6"]
    _proc(root, MASTER, 1, master, BASE)
    tracker = ["python", "-c", "from multiprocessing.resource_tracker import main;main(3)"]
    _proc(root, 150, MASTER, tracker, {"ORCHESTRATOR_TOOLS": "other"})
    for pid in workers:
        _proc(root, pid, MASTER, SPAWN, (overrides or {}).get(pid, BASE))
    return root


def _run(root, capsys, *args):
    code = parity.main(["--json", *args], proc_root=root)
    return code, json.loads(capsys.readouterr().out)


def test_parse_ignores_malformed_entries():
    raw = b"A=1\0\0junk\0=nokey\0B=x=y\0C=\0A=2\0D=\xff\0"
    assert parity.parse_proc_environ(raw) == {"A": "1", "B": "x=y", "C": "", "D": "\udcff"}


def test_discovery_selects_only_spawn_children(tmp_path):
    _tree(tmp_path)
    _proc(tmp_path, 300, WORKERS[0], SPAWN, BASE)  # grandchild
    _proc(tmp_path, 301, 1, ["zsh", "-c", "python -m uvicorn src.api:app"])
    assert parity.discover_uvicorn_worker_pids(proc_root=tmp_path) == WORKERS
    assert parity.discover_uvicorn_worker_pids(MASTER, tmp_path) == WORKERS


def test_six_identical_workers_pass(tmp_path, capsys):
    code, result = _run(_tree(tmp_path), capsys)
    assert code == 0 and result["ok"]
    assert result["worker_count"] == result["expected_workers"] == 6
    assert result["checked_keys"] == ["HF_HOME", "ORCHESTRATOR_TOOLS", "PYTHONPATH"]
    assert result["diffs"] == {} and result["unreadable_pids"] == []


@pytest.mark.parametrize("value", ["0", None])
def test_drift_or_missing_key_fails_with_exact_diff(tmp_path, capsys, value):
    env = dict(BASE)
    if value is None:
        del env["ORCHESTRATOR_TOOLS"]
    else:
        env["ORCHESTRATOR_TOOLS"] = value
    code, result = _run(_tree(tmp_path, {203: env}), capsys)
    expected = {str(pid): "1" for pid in WORKERS} | {"203": value}
    assert code == 1 and not result["ok"]
    assert result["diffs"] == {"ORCHESTRATOR_TOOLS": expected}


def test_volatile_vars_ignored(tmp_path, capsys):
    code, _ = _run(_tree(tmp_path, {202: BASE | {"SHLVL": "9", "_": "/x"}}), capsys)
    assert code == 0


@pytest.mark.parametrize("workers", [WORKERS[:5], [*WORKERS, 207]])
def test_wrong_worker_count_fails(tmp_path, capsys, workers):
    code, result = _run(_tree(tmp_path, workers=workers), capsys)
    assert code == 1 and result["worker_count"] == len(workers) and not result["diffs"]


@pytest.mark.parametrize("breakage", ["missing", "empty"])
def test_unreadable_pid_fails_closed(tmp_path, capsys, breakage):
    environ = _tree(tmp_path) / "204" / "environ"
    environ.unlink() if breakage == "missing" else environ.write_bytes(b"")
    code, result = _run(tmp_path, capsys)
    assert code == 1 and result["unreadable_pids"] == [204]
    assert result["worker_count"] == 6


def test_zero_workers_fails(tmp_path, capsys):
    code, result = _run(tmp_path, capsys, "--expected-workers", "0")
    assert code == 1 and result["error"] == "no uvicorn workers found"


def test_ambiguous_master_fails(tmp_path, capsys):
    _proc(_tree(tmp_path), 900, 1, ["/v/bin/uvicorn", "src.api:app"])
    code, result = _run(tmp_path, capsys)
    assert code == 1 and "multiple uvicorn masters" in result["error"]
    assert _run(tmp_path, capsys, "--master-pid", str(MASTER))[0] == 0


def test_explicit_pids_are_deduplicated(tmp_path, capsys):
    code, result = _run(_tree(tmp_path), capsys, "--pids", *["201"] * 6)
    assert code == 1 and result["worker_count"] == 1


def test_prefixes_override(tmp_path, capsys):
    _tree(tmp_path, {201: BASE | {"CUSTOM_A": "1"}})
    assert _run(tmp_path, capsys)[0] == 0
    code, result = _run(tmp_path, capsys, "--prefixes", "CUSTOM_")
    assert code == 1 and list(result["diffs"]) == ["CUSTOM_A"]


def test_text_report_redacts_secrets(tmp_path, capsys):
    _tree(tmp_path, {201: BASE | {"HF_TOKEN": "hunter2"}})
    assert parity.main([], proc_root=tmp_path) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "DIFF HF_TOKEN" in out and "<missing>" in out
    assert "<redacted sha256:" in out and "hunter2" not in out
