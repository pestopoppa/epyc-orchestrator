import inspect

from src.api.routes import chat
from src.api.routes.chat_pipeline import direct_stage as ds
from src.graph.helpers import normalize_format_prefix as nz

P = "Return the answers in the format: solution = [a, b]."


def test_closed_book_budget_env_default_and_override():
    src = inspect.getsource(ds._execute_direct_with_budget)
    assert 'ORCHESTRATOR_DS41F_CLOSED_BOOK_MAX_TOKENS", "1536"' in src
    assert "default_tokens = 768" not in src
    assert "reasoning_effort=15 if _closed_book_fast" in src
    assert 'n_tokens=1536 if target == "architect_general"' in inspect.getsource(ds)


def _finalize_fn():
    src = inspect.getsource(chat)
    i = src.index("def _finalize(resp: ChatResponse)")
    return src[i : i + 900]


def test_finalize_normalizes_with_guards():
    body = _finalize_fn()
    assert "normalize_format_prefix(_ans, request.prompt)" in body
    assert '[ERROR:' in body and "except Exception" in body


def test_normalize_semantics_for_direct_delegated():
    assert nz("[1, 2]", P) == "solution = [1, 2]"
    assert nz("solution = [1, 2]", P) == "solution = [1, 2]"
    assert nz(nz("[1]", P), P) == "solution = [1]"
    assert nz("[ERROR: x]", P) == "[ERROR: x]"
    assert nz("[1]", "plain") == "[1]"
