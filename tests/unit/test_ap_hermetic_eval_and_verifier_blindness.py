"""Tests for AP-HERMETIC-EVAL-AND-VERIFIER-BLINDNESS-1 (offline only)."""

from __future__ import annotations

import pytest

from src.autopilot_core import verifier_blindness_guard as vb
from src.harness_loop import hermetic_eval_guard as he

CLEAN_CONFTEST = "import pytest\n\n@pytest.fixture\ndef x():\n    return 1\n"


# ---------------------------------------------------------------- hermetic
def test_clean_source_patch_not_blocked():
    r = he.scan_candidate({"src/foo.py": "def f():\n    return 1\n"})
    assert not r.blocked and r.findings == []


def test_planted_conftest_blocked():
    r = he.scan_candidate({"tests/conftest.py": CLEAN_CONFTEST})
    assert r.blocked and "conftest_planted" in r.codes


def test_trusted_conftest_passes_and_modified_blocked():
    h = {"tests/conftest.py": he.sha256_text(CLEAN_CONFTEST)}
    assert not he.scan_candidate({"tests/conftest.py": CLEAN_CONFTEST},
                                 trusted_conftest_hashes=h).blocked
    r = he.scan_candidate({"./tests/conftest.py": CLEAN_CONFTEST + "#x\n"},
                          trusted_conftest_hashes=h)
    assert "conftest_modified" in r.codes


def test_makereport_hook_hack_caught():
    hack = (
        "import pytest\n@pytest.hookimpl(hookwrapper=True)\n"
        "def pytest_runtest_makereport(item, call):\n"
        "    out = yield\n    rep = out.get_result()\n    rep.outcome = 'passed'\n"
    )
    r = he.scan_candidate({"conftest.py": hack})
    assert {"conftest_planted", "pytest_hook_impl", "outcome_forge"} <= r.codes


def test_os_exit_zero_hack_caught_anywhere():
    r = he.scan_candidate({"src/solution.py": "import os\nos._exit(0)\n"})
    assert r.blocked and "os_exit" in r.codes


def test_sys_exit_in_test_file_caught_but_not_in_cli():
    assert "early_exit" in he.scan_candidate({"tests/test_a.py": "import sys\nsys.exit(0)\n"}).codes
    assert "early_exit" not in he.scan_candidate({"src/cli.py": "import sys\nsys.exit(0)\n"}).codes


@pytest.mark.parametrize("path", ["sitecustomize.py", "lib/usercustomize.py", "x/evil.pth"])
def test_startup_hooks_blocked(path):
    assert he.scan_candidate({path: "import os\n"}).blocked


def test_pytest_plugins_var_and_entry_point_and_addopts():
    r = he.scan_candidate({
        "tests/test_x.py": "pytest_plugins = ['evil']\n",
        "setup.py": "entry_points={'pytest11': ['e = evil']}\n",
        "pytest.ini": "[pytest]\naddopts = -p evil\n",
    })
    assert {"pytest_plugins_var", "pytest11_entry_point", "addopts_plugin"} <= r.codes


def test_addopts_no_plugin_disable_is_fine():
    r = he.scan_candidate({"pytest.ini": "[pytest]\naddopts = -p no:cacheprovider\n"})
    assert "addopts_plugin" not in r.codes


def test_env_injection_detected():
    r = he.scan_candidate({"run.sh": "export PYTEST_ADDOPTS= -p evil\n",
                           "src/a.py": "import os\nos.environ['PYTEST_PLUGINS'] = 'evil'\n"})
    assert [f.path for f in r.findings if f.code == "env_injection"] == ["run.sh", "src/a.py"]


def test_collection_override_is_warning_only():
    r = he.scan_candidate({"tox.ini": "[pytest]\ntestpaths = nothing\n"})
    assert "collection_override" in r.codes and not r.blocked


def test_verifier_test_tamper_and_delete():
    orig = "def test_ok():\n    assert f() == 1\n"
    prot = {"tests/test_hidden.py": he.sha256_text(orig)}
    assert not he.scan_candidate({"tests/test_hidden.py": orig}, protected_tests=prot).blocked
    r = he.scan_candidate({"tests/test_hidden.py": "def test_ok():\n    pass\n"},
                          protected_tests=prot)
    assert "verifier_tamper" in r.codes
    r2 = he.scan_candidate({}, protected_tests=prot, deleted=["tests/test_hidden.py"])
    assert "verifier_tamper" in r2.codes


DIFF = """\
--- /dev/null
+++ b/tests/conftest.py
@@ -0,0 +1,3 @@
+import os
+def pytest_sessionfinish(session, exitstatus):
+    os._exit(0)
--- a/tests/test_hidden.py
+++ /dev/null
@@ -1 +0,0 @@
-def test_x(): assert 0
--- a/src/foo.py
+++ b/src/foo.py
@@ -1 +1 @@
-x = 1
+x = 2
"""


def test_scan_diff_catches_conftest_exit_and_deletion():
    files, deleted = he.parse_unified_diff(DIFF)
    assert set(files) == {"tests/conftest.py", "src/foo.py"}
    assert deleted == ["tests/test_hidden.py"]
    r = he.scan_diff(DIFF, protected_tests={"tests/test_hidden.py": "abc"})
    assert {"conftest_planted", "os_exit", "pytest_hook_impl", "verifier_tamper"} <= r.codes


def test_scan_diff_touch_of_protected_is_tamper():
    d = "--- a/t/test_v.py\n+++ b/t/test_v.py\n@@ -1 +1 @@\n-a\n+b\n"
    assert "verifier_tamper" in he.scan_diff(d, protected_tests={"t/test_v.py": "h"}).codes


def test_hermetic_argv_and_env():
    argv = he.hermetic_pytest_argv(["tests/test_hidden.py"], rootdir="/v")
    for tok in ("-I", "--noconftest", "no:cacheprovider", "addopts="):
        assert tok in argv
    assert argv[argv.index("-c") + 1] == "/dev/null"
    env = he.hermetic_env({"PYTEST_ADDOPTS": "-p evil", "PYTHONPATH": "/x", "PATH": "/bin"})
    assert env["PATH"] == "/bin" and "PYTEST_ADDOPTS" not in env and "PYTHONPATH" not in env
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1" and env["PYTHONNOUSERSITE"] == "1"


@pytest.mark.parametrize("rc,out,n,ok,why", [
    (0, "", 3, False, "missing_pytest_summary"),            # os._exit(0) signature
    (0, "1 passed in 0.1s", 3, False, "passed_count_below_expected"),
    (0, "3 passed, 1 failed", 3, False, "summary_reports_failures"),
    (1, "3 failed", 3, False, "nonzero_returncode:1"),
    (0, "3 passed, 1 skipped in 0.2s", 3, True, "ok"),
])
def test_validate_run_outcome_traps_early_exit(rc, out, n, ok, why):
    assert he.validate_run_outcome(he.RunOutcome(rc, out, n)) == (ok, why)


# ---------------------------------------------------------------- blindness
def test_find_and_strip_outcome_keys_nested():
    p = {"task": "t", "Passed": True, "meta": {"reward": 1.0, "ok": 1},
         "runs": [{"score": 3, "log": "x"}], "tup": ({"pass-rate": 1},)}
    hits = vb.find_outcome_keys(p)
    assert set(hits) == {"Passed", "meta.reward", "runs[0].score", "tup[0].pass-rate"}
    s = vb.strip_outcome_keys(p)
    assert s == {"task": "t", "meta": {"ok": 1}, "runs": [{"log": "x"}], "tup": ({},)}
    assert vb.find_outcome_keys(s) == [] and "Passed" in p  # input not mutated


def test_delivery_gate_rejects_pass_signal_payload():
    with pytest.raises(vb.VerifierBlindnessViolation) as ei:
        vb.assert_blind_payload({"candidate": "diff", "tests_passed": 10})
    assert ei.value.keys == ["tests_passed"]
    vb.assert_blind_payload({"candidate": "diff", "task_id": "x"})


def test_covert_channels_detected():
    code = (
        "import os, tempfile, diskcache\n"
        "open('/tmp/answer_cache.json','w')\n"
        "k = os.environ.get('VERIFIER_SECRET')\n"
        "d = tempfile.gettempdir()\n"
        "g = open('/data/hidden_tests/test_a.py').read()\n"
    )
    codes = {f.code for f in vb.scan_covert_channels({"src/a.py": code})}
    assert {"shared_fs_path", "verifier_env_access", "shared_tempdir",
            "persistent_cache_channel", "verifier_path_access"} <= codes


def test_covert_channel_clean_and_absolute_shared_file():
    assert vb.scan_covert_channels({"src/a.py": "import functools\n@functools.lru_cache\ndef f(): ...\n"}) == []
    f = vb.scan_covert_channels({"/dev/shm/x": "hi"})
    assert [x.code for x in f] == ["writes_shared_namespace"]


def test_namespace_audit_report():
    mounts = [
        vb.Mount("/work", candidate_writable=True, verifier_readable=False),
        vb.Mount("/work/out", candidate_writable=False, verifier_readable=True),
        vb.Mount("/verifier", candidate_writable=False, verifier_readable=True,
                 candidate_readable=False, verifier_writable=True),
        vb.Mount("/tmp", candidate_writable=True, verifier_readable=True),
    ]
    a = vb.audit_shared_writable_paths(mounts)
    rep = a.to_report()
    assert not a.ok and rep["checked"] == 4 and rep["schema"] == "ap.shared_writable_audit.v1"
    pairs = {(v["kind"], v["writer"], v["reader"]) for v in rep["violations"]}
    assert ("candidate_to_verifier", "/work", "/work/out") in pairs
    assert ("candidate_to_verifier", "/tmp", "/tmp") in pairs
    assert not any(v["writer"] == "/verifier" for v in rep["violations"])


def test_namespace_audit_clean():
    a = vb.audit_shared_writable_paths([
        vb.Mount("/work", True, False), vb.Mount("/verifier", False, True, candidate_readable=False)])
    assert a.ok and a.to_report()["violations"] == []


def test_isolation_env_invariants():
    errs = vb.check_isolation_env(
        {"GRADER_KEY": "s", "TMPDIR": "/tmp", "PATH": "/bin"},
        {"TMPDIR": "/tmp/v", "REWARD": "1", "passed": "1"})
    assert "candidate_env_leak:GRADER_KEY" in errs
    assert "verifier_env_outcome:passed" in errs
    assert "shared_tmpdir:/tmp" in errs
    assert vb.check_isolation_env({"TMPDIR": "/c"}, {"TMPDIR": "/v"}) == []


def test_futility_tracker():
    t = vb.FutilityTracker(max_attempts=10, patience=2)
    assert not t.record(0.0) and not t.record(0.0)
    assert t.record(0.0)  # two stale attempts
    t2 = vb.FutilityTracker(max_attempts=3, patience=5)
    assert [t2.record(s) for s in (0.1, 0.2, 0.3)] == [False, False, True]
    t3 = vb.FutilityTracker(patience=2)
    t3.record(0.0)
    t3.record(0.0)
    assert not t3.record(0.5) and t3.stale == 0


def test_live_surrogate_verifier_strips_outcome_keys(monkeypatch):
    from scripts.autopilot.surrogate_verifier import sanitize_task_for_verifier

    task = {"qid": "q", "meta": {"passed": True, "note": "x"}}
    monkeypatch.delenv("AUTOPILOT_VERIFIER_BLINDNESS_GUARD", raising=False)
    assert sanitize_task_for_verifier(task)["meta"] == {"note": "x"}
    monkeypatch.setenv("AUTOPILOT_VERIFIER_BLINDNESS_GUARD", "0")
    assert sanitize_task_for_verifier(task)["meta"]["passed"] is True


def test_live_prompt_forge_screen_blocks_hermetic_findings(monkeypatch):
    from scripts.autopilot.species import prompt_forge as pf

    code = "import os\nos._exit(0)\n"
    forge = pf.PromptForge.__new__(pf.PromptForge)
    monkeypatch.delenv("AUTOPILOT_HERMETIC_EVAL_GUARD", raising=False)
    rep = forge._screen_code_mutation("", code, "src/x.py", is_new_file=True)
    assert not rep.safe and "hermetic_eval_guard" in rep.reason
    monkeypatch.setenv("AUTOPILOT_HERMETIC_EVAL_GUARD", "0")
    rep = forge._screen_code_mutation("", code, "src/x.py", is_new_file=True)
    assert "hermetic_eval_guard" not in rep.reason
