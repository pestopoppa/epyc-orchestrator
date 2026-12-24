"""Verify selection of the open-source-hardened root REPL prompt."""

import pytest

from src.prompt_builders.resolver import PROMPT_DIR, resolve_prompt

PROMPT_NAME = "root_lm_system"
SELECTOR = "PROMPT_VARIANT__root_lm_system"
ARM = "os_hardened"
FALLBACK = "fallback"


@pytest.mark.parametrize("variant", [None, "unknown_rlm_arm"])
def test_default_prompt_is_used_without_a_known_variant(monkeypatch, variant):
    monkeypatch.delenv("PROMPT_VARIANT", raising=False)
    if variant is None:
        monkeypatch.delenv(SELECTOR, raising=False)
    else:
        monkeypatch.setenv(SELECTOR, variant)

    assert resolve_prompt(PROMPT_NAME, FALLBACK) == (PROMPT_DIR / f"{PROMPT_NAME}.md").read_text()


def test_os_hardened_arm_returns_verbatim_slice_instruction(monkeypatch):
    monkeypatch.setenv(SELECTOR, ARM)
    monkeypatch.setenv("PROMPT_VARIANT", "s4_omega")

    prompt = resolve_prompt(PROMPT_NAME, FALLBACK)

    assert prompt == (PROMPT_DIR / f"{PROMPT_NAME}.{ARM}.md").read_text()
    assert "return the verbatim slice directly from the source variable" in prompt
    assert 'artifacts["answer"] = context[start:end]' in prompt
    assert 'FINAL_VAR("answer")' in prompt
    assert "ask for only a source identifier and start/end offsets" in prompt
