"""EV-33: unit tests for the bubblewrap isolation wrapper."""

from __future__ import annotations

import subprocess

import pytest

from src.runtime import bwrap_isolation as bw

CMD = ["python", "-c", "print(1)"]
ALL_EXIST = lambda p: True  # noqa: E731


def _pairs(argv, flag, width=2):
    out = []
    for i, tok in enumerate(argv):
        if tok == flag:
            out.append(tuple(argv[i + 1 : i + 1 + width]))
    return out


def _sandbox_part(argv):
    return argv[: argv.index("--")]


def _ok_runner(rc=0, stderr=""):
    calls = []

    def run(argv, **kw):
        calls.append((argv, kw))
        return subprocess.CompletedProcess(argv, rc, "", stderr)

    run.calls = calls
    return run


# ---------------------------------------------------------------- argv builder


def test_core_namespace_flags_present():
    argv = bw.build_bwrap_argv(CMD, base_env={}, path_exists=ALL_EXIST)
    assert argv[0] == "bwrap"
    head = _sandbox_part(argv)
    for flag in ("--unshare-net", "--unshare-pid", "--die-with-parent", "--new-session", "--clearenv"):
        assert flag in head


def test_command_appended_after_separator_verbatim():
    argv = bw.build_bwrap_argv(CMD, base_env={}, path_exists=ALL_EXIST)
    assert argv[argv.index("--") + 1 :] == CMD


def test_command_lookalike_flags_are_not_interpreted():
    cmd = ["python", "--bind", "/", "/"]
    argv = bw.build_bwrap_argv(cmd, base_env={}, path_exists=ALL_EXIST)
    head = _sandbox_part(argv)
    assert ("/", "/") not in _pairs(head, "--bind")


def test_empty_command_rejected():
    with pytest.raises(ValueError):
        bw.build_bwrap_argv([], base_env={})


def test_root_binds_are_read_only():
    argv = bw.build_bwrap_argv(CMD, base_env={}, path_exists=ALL_EXIST)
    head = _sandbox_part(argv)
    ro = _pairs(head, "--ro-bind")
    assert ("/usr", "/usr") in ro and ("/etc", "/etc") in ro
    # The only writable host bind is the scratch dir; none configured here.
    assert _pairs(head, "--bind") == []
    assert ("/", "/") not in ro


def test_missing_root_paths_skipped():
    argv = bw.build_bwrap_argv(CMD, base_env={}, path_exists=lambda p: p != "/lib32")
    assert ("/lib32", "/lib32") not in _pairs(argv, "--ro-bind")


def test_venv_bound_read_only_and_on_path():
    cfg = bw.BwrapConfig(venv="/opt/venv")
    argv = bw.build_bwrap_argv(CMD, cfg, base_env={}, path_exists=ALL_EXIST)
    assert ("/opt/venv", "/opt/venv") in _pairs(argv, "--ro-bind")
    env = dict(_pairs(argv, "--setenv"))
    assert env["PATH"].startswith("/opt/venv/bin:")
    assert env["VIRTUAL_ENV"] == "/opt/venv"


def test_scratch_is_private_writable_bind_and_cwd():
    cfg = bw.BwrapConfig(scratch_dir="/var/tmp/run-123")
    argv = bw.build_bwrap_argv(CMD, cfg, base_env={}, path_exists=ALL_EXIST)
    assert _pairs(argv, "--bind") == [("/var/tmp/run-123", bw.SANDBOX_SCRATCH)]
    assert _pairs(argv, "--chdir", 1) == [(bw.SANDBOX_SCRATCH,)]


def test_tmpfs_tmp_proc_dev():
    argv = bw.build_bwrap_argv(CMD, base_env={}, path_exists=ALL_EXIST)
    assert ("/tmp",) in _pairs(argv, "--tmpfs", 1)
    assert ("/proc",) in _pairs(argv, "--proc", 1)
    assert ("/dev",) in _pairs(argv, "--dev", 1)
    assert _pairs(argv, "--chdir", 1) == [("/tmp",)]


def test_tmpfs_size_precedes_tmpfs():
    cfg = bw.BwrapConfig(tmpfs_size_bytes=64 << 20)
    argv = bw.build_bwrap_argv(CMD, cfg, base_env={}, path_exists=ALL_EXIST)
    i = argv.index("--size")
    assert argv[i + 1] == str(64 << 20) and argv[i + 2] == "--tmpfs"


@pytest.mark.parametrize("size", [0, -1])
def test_bad_tmpfs_size_rejected(size):
    with pytest.raises(ValueError):
        bw.build_bwrap_argv(CMD, bw.BwrapConfig(tmpfs_size_bytes=size), base_env={})


@pytest.mark.parametrize(
    "cfg",
    [
        bw.BwrapConfig(scratch_dir="relative/dir"),
        bw.BwrapConfig(scratch_dir="/"),
        bw.BwrapConfig(scratch_dir="/usr"),
        bw.BwrapConfig(venv="venv"),
        bw.BwrapConfig(extra_ro_binds=("data",)),
        bw.BwrapConfig(chdir="x"),
    ],
)
def test_invalid_paths_rejected(cfg):
    with pytest.raises(ValueError):
        bw.build_bwrap_argv(CMD, cfg, base_env={}, path_exists=ALL_EXIST)


def test_duplicate_binds_deduplicated():
    cfg = bw.BwrapConfig(extra_ro_binds=("/usr", "/data/"), venv="/usr")
    argv = bw.build_bwrap_argv(CMD, cfg, base_env={}, path_exists=ALL_EXIST)
    ro = _pairs(argv, "--ro-bind")
    assert ro.count(("/usr", "/usr")) == 1
    assert ("/data", "/data") in ro


def test_share_net_escape_hatch():
    argv = bw.build_bwrap_argv(CMD, bw.BwrapConfig(share_net=True), base_env={}, path_exists=ALL_EXIST)
    assert "--unshare-net" not in argv
    assert "--unshare-pid" in argv


def test_clearenv_precedes_setenv():
    argv = bw.build_bwrap_argv(CMD, base_env={"LANG": "C"}, path_exists=ALL_EXIST)
    assert argv.index("--clearenv") < argv.index("--setenv")


# ---------------------------------------------------------------- env sanitize


def test_env_only_allowlisted_passed():
    base = {"LANG": "C.UTF-8", "SECRET_THING": "x", "HOME": "/home/me", "PATH": "/evil", "FOO": "1"}
    env = bw.sanitize_env(base)
    assert env["LANG"] == "C.UTF-8"
    assert "SECRET_THING" not in env and "FOO" not in env
    assert env["HOME"] == bw.SANDBOX_HOME
    assert env["PATH"] == bw.SAFE_PATH
    assert env["PYTHONNOUSERSITE"] == "1"


@pytest.mark.parametrize(
    "name",
    ["LD_PRELOAD", "PYTHONPATH", "PYTHONSTARTUP", "HF_TOKEN", "OPENAI_API_KEY", "MY_PASSWORD", "AWS_REGION", "https_proxy"],
)
def test_forbidden_env_dropped_even_if_requested(name):
    env = bw.sanitize_env({name: "v"}, allowlist=(name,), extra_env={name: "v"})
    assert name not in env


def test_extra_env_added():
    env = bw.sanitize_env({}, extra_env={"OMP_NUM_THREADS": "1", "SEED": "7"})
    assert env["SEED"] == "7" and env["OMP_NUM_THREADS"] == "1"


@pytest.mark.parametrize("extra", [{"A=B": "x"}, {"": "x"}, {"A": "x\0y"}])
def test_invalid_extra_env_rejected(extra):
    with pytest.raises(ValueError):
        bw.sanitize_env({}, extra_env=extra)


def test_sanitize_defaults_to_os_environ(monkeypatch):
    monkeypatch.setenv("LANG", "xx_YY")
    monkeypatch.setenv("LD_PRELOAD", "/evil.so")
    env = bw.sanitize_env()
    assert env["LANG"] == "xx_YY" and "LD_PRELOAD" not in env


# ---------------------------------------------------------------- policy


def test_policy_default_fail_closed():
    assert bw.resolve_policy(None, {}) == bw.POLICY_FAIL_CLOSED


def test_policy_from_env_and_explicit_override():
    env = {bw.BWRAP_POLICY_ENV: "ALLOW_FALLBACK"}
    assert bw.resolve_policy(None, env) == bw.POLICY_ALLOW_FALLBACK
    assert bw.resolve_policy("fail_closed", env) == bw.POLICY_FAIL_CLOSED


def test_policy_unknown_rejected():
    with pytest.raises(ValueError):
        bw.resolve_policy("yolo", {})


# ---------------------------------------------------------------- probe


def test_probe_missing_binary():
    r = bw.probe_bwrap(which=lambda n: None, runner=_ok_runner(), env={})
    assert not r.available and r.binary is None and "not found" in r.reason


def test_probe_success_runs_smoke_with_netns():
    runner = _ok_runner()
    r = bw.probe_bwrap(which=lambda n: "/usr/bin/bwrap", runner=runner, env={})
    assert r.available and r.binary == "/usr/bin/bwrap"
    argv, kw = runner.calls[0]
    assert argv[0] == "/usr/bin/bwrap" and "--unshare-net" in argv and "--unshare-pid" in argv
    assert kw["timeout"] > 0 and kw["check"] is False


def test_probe_userns_restricted_failure():
    runner = _ok_runner(rc=1, stderr="bwrap: setting up uid map: Permission denied\n")
    r = bw.probe_bwrap(which=lambda n: "/usr/bin/bwrap", runner=runner, env={})
    assert not r.available and r.binary == "/usr/bin/bwrap"
    assert "Permission denied" in r.reason and "apparmor" in r.reason


def test_probe_timeout_and_oserror():
    def to(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 1)

    def oe(argv, **kw):
        raise PermissionError("nope")

    assert "timed out" in bw.probe_bwrap(which=lambda n: "/b", runner=to, env={}).reason
    assert "failed to exec" in bw.probe_bwrap(which=lambda n: "/b", runner=oe, env={}).reason


def test_probe_binary_env_override():
    seen = []
    bw.probe_bwrap(which=lambda n: seen.append(n), runner=_ok_runner(), env={bw.BWRAP_BINARY_ENV: "/opt/bwrap"})
    assert seen == ["/opt/bwrap"]


# ---------------------------------------------------------------- plan


AVAIL = bw.ProbeResult(True, "/usr/bin/bwrap", "ok")
UNAVAIL = bw.ProbeResult(False, None, "bwrap binary 'bwrap' not found on PATH")


def test_plan_isolated_when_available():
    plan = bw.plan_isolation(CMD, probe=AVAIL, base_env={}, path_exists=ALL_EXIST)
    assert plan.isolated and plan.backend == bw.BACKEND_BWRAP
    assert plan.argv[0] == "/usr/bin/bwrap" and plan.argv[-3:] == CMD
    assert plan.env is None


def test_plan_fail_closed_raises():
    with pytest.raises(bw.BwrapUnavailableError, match="fail-closed"):
        bw.plan_isolation(CMD, probe=UNAVAIL, base_env={})


def test_plan_fail_closed_is_default_even_with_bogus_probe_binary():
    with pytest.raises(bw.BwrapUnavailableError):
        bw.plan_isolation(CMD, probe=bw.ProbeResult(True, None, "weird"), base_env={})


def test_plan_explicit_fallback_is_attested_and_env_sanitized():
    plan = bw.plan_isolation(
        CMD,
        bw.BwrapConfig(venv="/opt/venv"),
        policy=bw.POLICY_ALLOW_FALLBACK,
        probe=UNAVAIL,
        base_env={"LD_PRELOAD": "x", "LANG": "C"},
    )
    assert not plan.isolated and plan.backend == bw.BACKEND_NONE
    assert plan.argv == CMD
    assert "UNISOLATED" in plan.reason and "not found" in plan.reason
    assert "LD_PRELOAD" not in plan.env and plan.env["LANG"] == "C"
    assert plan.env["PATH"].startswith("/opt/venv/bin:")


def test_plan_fallback_via_env_policy():
    plan = bw.plan_isolation(CMD, probe=UNAVAIL, base_env={bw.BWRAP_POLICY_ENV: "allow_fallback"})
    assert not plan.isolated and plan.policy == bw.POLICY_ALLOW_FALLBACK


def test_plan_uses_probe_fn_when_no_probe_given():
    called = []

    def pf():
        called.append(1)
        return AVAIL

    plan = bw.plan_isolation(CMD, base_env={}, probe_fn=pf, path_exists=ALL_EXIST)
    assert called == [1] and plan.isolated


def test_plan_empty_command_rejected():
    with pytest.raises(ValueError):
        bw.plan_isolation([], probe=AVAIL, base_env={})
