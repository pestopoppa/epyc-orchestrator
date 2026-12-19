from src.api.routes import chat_delegation_decision as m


def test_schema_order_and_caps():
    props = m._decision_repair_schema()["properties"]
    keys = list(props)
    assert keys[-1] == "answer"
    assert keys.index("brief") < keys.index("answer")
    # Wave BY: maxLength triggers llama-server GBNF repetition-limit 500s; omit it.
    assert "maxLength" not in props["brief"]
    assert "maxLength" not in props["answer"]


def test_cap_default_and_clamp(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_REPAIR_MAX_TOKENS", raising=False)
    assert m._repair_max_tokens() == 1536
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_REPAIR_MAX_TOKENS", "10")
    assert m._repair_max_tokens() == 256


def test_instruction_forbids_cot():
    assert "NEVER copy chain-of-thought" in m._DECISION_REPAIR_INSTRUCTION
