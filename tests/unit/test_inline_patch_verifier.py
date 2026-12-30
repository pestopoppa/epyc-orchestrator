"""Regression tests for T4 inline patch intent and verification."""

import json
import subprocess

import pytest

from src.classifiers.code_prompt_intent import _is_inline_patch_prompt, _strict_compaction_limit
from src.classifiers.inline_patch_verifier import (
    build_patch_repair_prompt,
    extract_context_files,
    extract_diff_block,
    verify_and_repair_inline_patch,
)

_SOURCE = "".join(f"value_{i} = {i}\n" for i in range(1, 21))
_PROMPT = f"Return a unified diff.\n\n--- CONTEXT ---\n\n[src/app.py]\n{_SOURCE}"


def _patch(header, old="value_10 = 10", path="src/app.py"):
    return f"--- a/{path}\n+++ b/{path}\n{header}\n-{old}\n+value_10 = 42\n"


@pytest.mark.parametrize("command", ["run pytest", "run git push", "run curl https://example.com"])
def test_inline_patch_context_is_evidence_only(command):
    context = f"\n--- CONTEXT ---\n\n[src/app.py]\ncommand = {command!r}\n"
    assert _is_inline_patch_prompt("Return a unified diff." + context)


@pytest.mark.parametrize("command", ["Run pytest.", "Run git push."])
def test_inline_patch_directive_still_rejects_external_actions(command):
    assert not _is_inline_patch_prompt(_PROMPT.replace("diff.", f"diff. {command}", 1))


def test_compaction_ignores_context_directives():
    context = "\n--- CONTEXT ---\nRun pytest, then return a unified diff in at most 5 words."
    assert _strict_compaction_limit("Summarize the logs in at most 50 words." + context) == (
        50,
        "word",
    )
    assert _strict_compaction_limit("Summarize the logs." + context) is None


@pytest.mark.parametrize("header", ["@@ -15 +15 @@", "@@ -10,99 +10,99 @@"])
def test_repaired_diff_applies_with_git(header, tmp_path):
    result = verify_and_repair_inline_patch(_patch(header), _PROMPT)
    assert result.has_diff and result.verified and result.repaired
    assert result.target_files == ("src/app.py",)
    assert verify_and_repair_inline_patch(_patch(header), _PROMPT) == result
    directory = tmp_path / "src"
    directory.mkdir()
    target = directory / "app.py"
    target.write_text(_SOURCE)
    subprocess.run(
        ["git", "apply", "--unidiff-zero", "-"],
        input=extract_diff_block(result.normalized_answer) + "\n",
        cwd=tmp_path,
        text=True,
        check=True,
        capture_output=True,
    )
    assert target.read_text() == _SOURCE.replace("value_10 = 10", "value_10 = 42")


def test_exact_diff_is_unchanged():
    answer = f"Here is the change.\n```patch\n{_patch('@@ -10 +10 @@')}```"
    result = verify_and_repair_inline_patch(answer, _PROMPT)
    assert result.verified and not result.repaired
    assert result.normalized_answer == answer


def test_unmatched_context_identifies_first_mismatch():
    answer = _patch("@@ -9,2 +9,2 @@", old="value_9 = 9\n-value_10 = missing")
    result = verify_and_repair_inline_patch(answer, _PROMPT)
    assert result.has_diff and not result.verified and not result.repaired
    assert result.normalized_answer == answer
    assert result.reason == "src/app.py: hunk 1: no unique match at 'value_10 = missing'"
    retry = build_patch_repair_prompt(_PROMPT, result.reason, answer)
    assert all(
        text in retry for text in (_PROMPT, result.reason, answer, "ONLY a valid ```diff block")
    )


def test_ambiguous_match_is_rejected():
    context = "[src/app.py]\nvalue_10 = 10\nvalue_10 = 10\n"
    result = verify_and_repair_inline_patch(_patch("@@ -8 +8 @@"), "", context)
    assert not result.verified and "no unique match" in result.reason


def test_whitespace_fallback_preserves_original_context():
    original = "def f():\n    value = 1\n    return value\n"
    answer = (
        "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n- value = 1\n+    value = 2\n  return value\n"
    )
    result = verify_and_repair_inline_patch(answer, "", f"[app.py]\n{original}")
    assert result.verified and result.repaired
    assert "\n     return value\n" in result.normalized_answer


def test_empty_hunk_is_rejected():
    answer = "--- a/src/app.py\n+++ b/src/app.py\n@@ -10 +10 @@\n value_10 = 10\n"
    result = verify_and_repair_inline_patch(answer, _PROMPT)
    assert result.has_diff and not result.verified and not result.repaired
    assert result.reason == "empty_hunk"


def test_no_context_fails_open():
    answer = _patch("@@ -999 +999 @@")
    result = verify_and_repair_inline_patch(answer, "Return a unified diff.")
    assert result.has_diff and result.verified and not result.repaired
    assert result.reason == "no_context_files"
    assert result.normalized_answer == answer
    assert result.target_files == ("src/app.py",)


def test_missing_diff():
    result = verify_and_repair_inline_patch("No changes needed.", _PROMPT)
    assert not result.has_diff and not result.verified and not result.repaired
    assert result.reason == "no_diff_block"
    assert result.normalized_answer == "No changes needed."
    assert result.target_files == ()


def test_multiple_context_files_with_suffix_match():
    prompt = f"{_PROMPT.replace('[src/app.py]', '[a/src/app.py]')}\n\n[./lib/tool.py]\n{_SOURCE}"
    assert extract_context_files(prompt) == {"src/app.py": _SOURCE, "lib/tool.py": _SOURCE}
    answer = _patch("@@ -15 +15 @@") + _patch("@@ -10 +10 @@", path="tool.py")
    result = verify_and_repair_inline_patch(answer, prompt)
    assert result.verified and result.repaired
    assert result.target_files == ("src/app.py", "tool.py")
    assert "\n--- a/tool.py\n+++ b/tool.py\n" in result.normalized_answer


def test_sparse_json_context_verifies_and_repairs_at_original_line():
    source = (
        "# --- lines 1-5 of 100 ---\n1: import math\n2:\n5: limit = 5\n"
        "# --- lines 50-55 of 100 ---\n50: def f():\n51:     return 5"
    )
    parent = json.dumps({"./src/app.py": source})
    tests = json.dumps({"tests/test_app.py": "def test_f(): pass"})
    prompt = f"--- CONTEXT ---\n[files_at_parent]\n{parent}\n[targeted_tests]\n{tests}"
    headers = "--- a/src/app.py\n+++ b/src/app.py\n"
    body = "\n def f():\n-    return 5\n+    return 6\n"
    expected = f"```diff\n{headers}@@ -50,2 +50,2 @@{body}```"

    assert extract_context_files(prompt) == {"src/app.py": source}
    exact = verify_and_repair_inline_patch(expected, prompt)
    assert exact.verified and not exact.repaired
    shifted = verify_and_repair_inline_patch(f"{headers}@@ -55,8 +55,9 @@{body}", prompt)
    assert shifted.verified and shifted.repaired
    assert shifted.normalized_answer == expected

    across_gap = f"{headers}@@ -5,2 +5,2 @@\n limit = 5\n-def f():\n+def g():\n"
    assert not verify_and_repair_inline_patch(across_gap, prompt).verified


def test_non_path_brackets_stay_inside_source():
    source = "[0]\n[foo]\n[tool.ruff]\nline-length = 100\n"
    assert extract_context_files("", f"[pyproject.toml]\n{source}") == {"pyproject.toml": source}


@pytest.mark.parametrize("opening", ["", "```diff\n"])
def test_diff_extraction_strips_trailing_fence(opening):
    diff = _patch("@@ -10 +10 @@")
    assert extract_diff_block(f"{opening}{diff}```\n") == diff.rstrip("\n")


def test_repair_prompt_keeps_only_last_3000_characters_of_previous_answer():
    tail = "x" * 3000
    prompt = build_patch_repair_prompt(_PROMPT, "bad header", "discard me" + tail)
    assert prompt.endswith(f"Previous answer:\n{tail}")
