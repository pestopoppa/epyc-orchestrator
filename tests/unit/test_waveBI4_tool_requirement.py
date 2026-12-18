import pytest

from src.api.routes.chat_routing import detect_tool_requirement


@pytest.mark.parametrize("phrase", ["compute", "calculate", "search for", "find in", "look up"])
def test_generic_prose_does_not_require_tools(phrase: str) -> None:
    assert detect_tool_requirement(f"Please {phrase} the answer.") == (False, None)


@pytest.mark.parametrize("phrase", ["egrep", "grep_handler", "computed"])
def test_keyword_boundaries(phrase: str) -> None:
    assert detect_tool_requirement(phrase) == (False, None)


def test_explicit_directives() -> None:
    assert detect_tool_requirement("Please grep for the handler") == (True, "grep")
    assert detect_tool_requirement("web search") == (True, "web_search")


def test_long_prompt_directives() -> None:
    document = "x" * 3000 + " web search " + "x" * 7000
    assert detect_tool_requirement(document) == (False, None)
    assert detect_tool_requirement("web search\n" + document) == (True, "web_search")
    assert detect_tool_requirement(document + "\nweb search") == (True, "web_search")


def test_explicit_tool_call_in_long_prompt() -> None:
    prompt = "You must call the tool. " + "x" * 3000 + " CALL('get_eval_secret') " + "x" * 7000
    assert detect_tool_requirement(prompt) == (True, "get_eval_secret")
