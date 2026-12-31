from src.api.routes.chat_pipeline import routing_decision as rd


def test_bare_implement_not_code():
    assert not rd._CODE_WRITING_OR_FIXING_RE.search("they implement policy reforms slowly")
    assert rd._CODE_WRITING_OR_FIXING_RE.search("Implement a sorting function in Python")
    assert rd._CODE_WRITING_OR_FIXING_RE.search("implement this algorithm")


def test_conservative_tokens_ascii_and_cjk():
    assert rd._conservative_prompt_tokens(None, 300) == 100
    assert rd._conservative_prompt_tokens("a" * 300, 300) == 100
    assert rd._conservative_prompt_tokens("中" * 300, 300) == 375


def test_long_prose_with_implement_stays_off_coder():
    prompt = "Summarize the document."
    ctx = ("The council will implement new policy. " * 800)
    r = rd._refine_architect_pre_route(prompt, ctx, {}, {"frontdoor", "coder_escalation"})
    assert r is None or r[0] != "coder_escalation"
