from scripts.autopilot.config_applicator import ENV_PARAMS
from scripts.autopilot.species import numeric_swarm as ns


def _specs():
    out = {}
    for v in vars(ns).values():
        if isinstance(v, dict):
            for specs in v.values():
                if isinstance(specs, list):
                    for sp in specs:
                        if hasattr(sp, "name"):
                            out[sp.name] = sp
    return out


def test_params_bounds_types():
    s = _specs()
    for name, lo, hi, t in [
        ("delegation.ds41f_max_unclosed_think_chars", 1536, 6144, "int"),
        ("delegation.min_synthesis_remaining_s", 30.0, 180.0, "float"),
        ("chat.long_doc_min_chars", 6000, 32000, "int"),
    ]:
        sp = s[name]
        assert (sp.low, sp.high, sp.param_type) == (lo, hi, t)


def test_env_params():
    assert ENV_PARAMS["delegation"]["ds41f_max_unclosed_think_chars"] == "ORCHESTRATOR_DS41F_MAX_UNCLOSED_THINK_CHARS"
    assert ENV_PARAMS["delegation"]["min_synthesis_remaining_s"] == "ORCHESTRATOR_DELEGATION_MIN_SYNTHESIS_REMAINING_S"
    assert ENV_PARAMS["chat"]["long_doc_min_chars"] == "ORCHESTRATOR_LONG_DOC_MIN_CHARS"
