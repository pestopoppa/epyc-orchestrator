from src.api.routes import chat_delegation as cd
from src.api.routes import chat_delegation_config as cfgm
from src.api.routes.chat_delegation_decision import _apply_decision_guards


def test_ds41f_lifted_constants(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_DS41F_ARCHITECT_INVESTIGATION_BUDGET_TOKENS", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_DS41F_ARCHITECT_SYNTHESIS_BUDGET_TOKENS", raising=False)
    assert cfgm.DS41F_INVESTIGATION_EFFORT == 40
    assert cfgm.DS41F_SYNTHESIS_EFFORT == 35
    assert cd._ds41f_think_tokens("architect_general", False) == 3072
    assert cd._ds41f_think_tokens("architect_general", True) == 2048


def test_config_defaults(monkeypatch):
    for k in ("SPECIALIST_TURN_N_TOKENS", "SPECIALIST_TURN_N_TOKENS_DEFAULT", "SUMMARIZE_N_TOKENS"):
        monkeypatch.delenv("ORCHESTRATOR_DELEGATION_" + k, raising=False)
    c = cfgm.DelegationConfig.from_env()
    assert (c.specialist_turn_n_tokens, c.specialist_turn_n_tokens_default) == (1024, 1024)
    assert c.summarize_n_tokens == 384


def test_fast_synthesis_gate(monkeypatch):
    import src.registry.stack_priors_reader as r

    monkeypatch.setattr(r, "live_stack_role_records", lambda: {"architect_critic": {}})
    role = next(iter(cd.DS41F_ROLES))
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_FAST_SYNTHESIS_FALLBACK", raising=False)
    assert cd._gpu_fast_synthesis_available(role, 60.0)
    assert not cd._gpu_fast_synthesis_available(role, 10.0)
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_FAST_SYNTHESIS_FALLBACK", "0")
    assert not cd._gpu_fast_synthesis_available(role, 60.0)
    assert not cd._gpu_fast_synthesis_available("architect_critic", 60.0)


def _d(ans):
    return {"mode": "direct", "answer": ans, "brief": "", "delegate_to": "", "delegate_mode": "react"}


def test_memo_guard():
    out = _apply_decision_guards(_d("Delegate to worker_math to compute it"), "q", 0, None, "architect_general")
    assert out["mode"] == "investigate" and out["delegate_to"] == "worker_math"
    keep = _apply_decision_guards(_d("delegate to worker_math: x = 2"), "q", 0, None, "architect_general")
    assert keep["mode"] == "direct"
