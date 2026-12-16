"""Wave AT-3: direct-stage hygiene."""

from src.api.routes.chat_pipeline import direct_stage as ds

_MCQ = "\nWhich is right?\nA) one\nB) two\nC) three\nD) four\n"


def test_long_multi_question_hint():
    body = "".join(f"\nQuestion {i}: filler text.\n" + "x" * 300 for i in range(1, 15))
    h = ds._concise_lookup_hint(body + _MCQ)
    assert h.startswith("Answer ONLY the final question")


def test_short_mcq_unchanged():
    assert ds._concise_lookup_hint("Pick one." + _MCQ) == ds._CONCISE_HINT


def test_long_single_question_unchanged():
    assert ds._concise_lookup_hint("y" * 5000 + _MCQ) == ds._CONCISE_HINT


def test_debug_task_no_hint():
    p = "Bug fixing: find and fix the bug in this C++ code.\n" + _MCQ
    assert ds._DEBUG_TASK_RE.search(p)
    assert ds._concise_lookup_hint(p) == ""


def test_debug_regex_negative():
    assert not ds._DEBUG_TASK_RE.search("What is the capital of France?")


def test_python_code_task_no_hint():
    assert ds._concise_lookup_hint("Write a Python function def f(x): return x") == ""


def test_stop_default_has_no_triple_newline():
    import inspect

    src = inspect.getsource(ds._execute_direct_with_budget)
    assert 'stop_seqs = [QWEN_STOP, "</answer>"]' in src
