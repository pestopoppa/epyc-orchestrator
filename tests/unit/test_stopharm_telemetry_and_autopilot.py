"""StopHarm v15.0 default-OFF payload control, SSE telemetry, AutoPilot surface."""

from __future__ import annotations

import importlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.backends import serving_calls
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.model_server import InferenceRequest
from src.routing import stopharm_control as sc

ROOT = Path(__file__).resolve().parents[2]
numeric_swarm = importlib.import_module("scripts.autopilot.species.numeric_swarm")
config_applicator = importlib.import_module("scripts.autopilot.config_applicator")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "DEFAULT_STOPHARM_MANIFEST_PATH", str(tmp_path / "absent_default.json"))
    monkeypatch.delenv(sc.STOPHARM_ALPHA_ENV, raising=False)
    monkeypatch.delenv(sc.STOPHARM_MANIFEST_ENV, raising=False)


def _manifest(path: Path, **over) -> Path:
    data = {
        "hidden_size": 16,
        "layer_index": 3,
        "close_suffix": "</think>",
        "thresholds": {
            "0.01": {"certified": True, "tau": 0.9},
            "0.02": {"certified": True, "tau": 0.7},
            "0.05": {"certified": False, "tau": 0.5},
        },
    }
    data.update(over)
    path.write_text(json.dumps(data))
    return path


# ---- parse ---------------------------------------------------------------
def test_parse_defaults_and_canonical():
    assert sc.parse_stopharm_alpha(None) == "off"
    assert sc.parse_stopharm_alpha("  ") == "off"
    for lvl in sc.STOPHARM_ALPHA_LEVELS:
        assert sc.parse_stopharm_alpha(f" {lvl.upper()} ") == lvl


@pytest.mark.parametrize("i", range(5))
def test_parse_ordinals(i):
    assert sc.parse_stopharm_alpha(i) == sc.STOPHARM_ALPHA_LEVELS[i]
    assert sc.parse_stopharm_alpha(str(i)) == sc.STOPHARM_ALPHA_LEVELS[i]
    assert sc.alpha_to_level(sc.level_to_alpha(i)) == i


@pytest.mark.parametrize("bad", [True, False, 5, -1, "0.03", "abc", 1.5])
def test_parse_invalid(bad):
    with pytest.raises(ValueError):
        sc.parse_stopharm_alpha(bad)
    assert sc.parse_stopharm_alpha(bad, strict=False) == "off"


# ---- manifest ------------------------------------------------------------
def test_manifest_thresholds(tmp_path):
    m = _manifest(tmp_path / "m.json")
    assert sc.resolve_stopharm_override("0.01", manifest_path=m)["stopharm_tau"] == 0.9
    assert sc.resolve_stopharm_override("0.02", manifest_path=m) == {
        "stopharm_mode": "enforce", "stopharm_alpha": "0.02", "stopharm_tau": 0.7,
    }
    assert sc.resolve_stopharm_override("0.05", manifest_path=m) is None  # uncertified
    with pytest.raises(ValueError):
        sc.resolve_stopharm_override("0.05", manifest_path=m, strict=True)
    m2 = _manifest(tmp_path / "m2.json", thresholds={"0.01": {"certified": True, "tau": 1.5}})
    assert sc.resolve_stopharm_override("0.01", manifest_path=m2) is None
    assert sc.resolve_stopharm_override("0.02", manifest_path=m2) is None  # missing alpha


def test_manifest_corrupt_missing_and_cache(tmp_path):
    assert sc.resolve_stopharm_override("shadow", manifest_path=tmp_path / "nope.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert sc.resolve_stopharm_override("0.01", manifest_path=bad) is None
    with pytest.raises(ValueError):
        sc.load_stopharm_manifest(bad)
    for over in ({"hidden_size": 0}, {"layer_index": True}, {"close_suffix": ""}, {"thresholds": {}}):
        with pytest.raises(ValueError):
            sc.load_stopharm_manifest(_manifest(tmp_path / "x.json", **over))
    m = _manifest(tmp_path / "c.json")
    assert sc.load_stopharm_manifest(m) is sc.load_stopharm_manifest(m)  # cached
    _manifest(m, thresholds={"0.01": {"certified": True, "tau": 0.123}})
    os.utime(m, ns=(10**18, 10**18))
    assert sc.resolve_stopharm_override("0.01", manifest_path=m)["stopharm_tau"] == 0.123


# ---- payload -------------------------------------------------------------
def test_payload_off_is_noop():
    p = {"a": 1}
    assert sc.apply_stopharm_to_payload(p, None) is None
    assert sc.apply_stopharm_to_payload(p, SimpleNamespace(stopharm_alpha=None)) is None
    assert sc.apply_stopharm_to_payload(p, SimpleNamespace(stopharm_alpha="garbage")) is None
    assert p == {"a": 1}


def test_payload_shadow_enforce_precedence(monkeypatch, tmp_path):
    p: dict = {}
    sc.apply_stopharm_to_payload(p, SimpleNamespace(stopharm_alpha="shadow"))
    assert p == {"stopharm_mode": "shadow"}
    q: dict = {}
    sc.apply_stopharm_to_payload(q, SimpleNamespace(stopharm_alpha="0.02"))
    assert q == {"stopharm_mode": "enforce", "stopharm_alpha": "0.02"}
    monkeypatch.setenv(sc.STOPHARM_ALPHA_ENV, "0.05")
    monkeypatch.setenv(sc.STOPHARM_MANIFEST_ENV, str(_manifest(tmp_path / "m.json")))
    r: dict = {}
    assert sc.apply_stopharm_to_payload(r, None) is None  # 0.05 uncertified, fails closed
    assert r == {}
    s: dict = {}
    sc.apply_stopharm_to_payload(s, SimpleNamespace(stopharm_alpha="0.01"))  # request wins
    assert s["stopharm_tau"] == 0.9
    t: dict = {}
    sc.apply_stopharm_to_payload(t, SimpleNamespace(stopharm_alpha="off"))
    assert t == {}


def test_request_field_trailing():
    assert InferenceRequest(role="r").stopharm_alpha is None


# ---- SSE -----------------------------------------------------------------
def _resp(events):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self):
            for e in events:
                yield "data: " + json.dumps(e)
            yield "data: [DONE]"

    return Response()


def _chat(t, extra=None):
    e = {"choices": [{"delta": {"content": t}}]}
    e.update(extra or {})
    return e


def _run(endpoint, events, caplog):
    backend = LlamaServerBackend(ServerConfig(base_url="http://localhost:8080"))
    role = SimpleNamespace(name="test_role")
    req = InferenceRequest(
        role=role.name, prompt="p", n_tokens=8,
        chat_payload={"messages": [{"role": "user", "content": "q"}]} if endpoint == "chat" else None,
    )
    notes: list = []
    patches = [
        patch.object(backend.client, "stream", return_value=_resp(events)),
        patch.object(serving_calls, "note_stopharm", side_effect=notes.append),
    ]
    if endpoint == "chat":
        patches.append(patch(
            "src.backends.llama_server.build_chat_payload",
            return_value=({"stream": True, "max_tokens": 8}, "", {}),
        ))
    else:
        patches.append(patch.object(backend, "_build_payload", return_value={"prompt": "p"}))
    with caplog.at_level(logging.INFO, logger="src.backends.llama_server"):
        from contextlib import ExitStack
        with ExitStack() as st:
            for pt in patches:
                st.enter_context(pt)
            result = backend.infer_stream_text(role, req, lambda _c: None)
    logs = [r for r in caplog.records if "stopharm telemetry" in r.getMessage()]
    return result, notes, logs


def _events(endpoint, probs):
    out = []
    for i, (p, trig) in enumerate(probs):
        x = {"stop_harm_prob": p, "stop_harm_triggered": trig} if p is not None else {}
        out.append(_chat(f"t{i}", x) if endpoint == "chat" else {"content": f"t{i}", **x})
    if endpoint == "completion":
        out.append({"content": "", "stop": True, "tokens_predicted": 3, "tokens_evaluated": 2})
    return out


@pytest.mark.parametrize("endpoint", ["chat", "completion"])
def test_sse_absent(endpoint, caplog):
    result, notes, logs = _run(endpoint, _events(endpoint, [(None, False)] * 3), caplog)
    assert result.stopharm_telemetry is None and notes == [] and logs == []


@pytest.mark.parametrize("endpoint", ["chat", "completion"])
def test_sse_shadow(endpoint, caplog):
    result, notes, logs = _run(endpoint, _events(endpoint, [(0.2, False), (0.1, False), (0.4, False)]), caplog)
    tel = result.stopharm_telemetry
    assert tel["checkpoints"] == 3 and tel["min_prob"] == 0.1 and tel["max_prob"] == 0.4
    assert tel["last_prob"] == 0.4 and tel["triggered"] is False
    assert len(notes) == 1 and notes[0]["checkpoints"] == 3 and len(logs) == 1


@pytest.mark.parametrize("endpoint", ["chat", "completion"])
def test_sse_enforce_trigger(endpoint, caplog):
    result, _, _ = _run(endpoint, _events(endpoint, [(0.2, False), (0.95, True), (0.97, True)]), caplog)
    tel = result.stopharm_telemetry
    assert tel["triggered"] is True and tel["trigger_checkpoint_idx"] == 1 and tel["trigger_prob"] == 0.95


def test_extract_and_tracker_edges():
    assert sc.extract_stopharm_sse_fields({"x": 1}) is None
    assert sc.extract_stopharm_sse_fields({"stop_harm_prob": True}) is None
    assert sc.extract_stopharm_sse_fields({"stop_harm_prob": float("nan")}) is None
    assert sc.extract_stopharm_sse_fields({"stop_harm_prob": 0.3}) == (0.3, False)
    t = sc.StopHarmStreamTracker()
    assert t.to_dict() is None and t.observe_event("x") is False
    serving_calls.note_stopharm(None)
    serving_calls.note_stopharm({"checkpoints": 0})


# ---- AutoPilot -----------------------------------------------------------
def test_autopilot_surface():
    spec = numeric_swarm.SURFACES["stopharm.alpha"][0]
    assert (spec.name, spec.low, spec.high) == ("stopharm.alpha", 0, 4)
    assert config_applicator.ENV_PARAMS["stopharm"]["alpha"] == sc.STOPHARM_ALPHA_ENV
    assert "stopharm.alpha" in config_applicator.classify_params({"stopharm.alpha": 2})["env_restart"]


@pytest.mark.parametrize("value, expect", [(3, "3"), ("0.02", "0.02")])
def test_autopilot_apply_and_restore(value, expect):
    ap = config_applicator.EnvRestartApplicator(restart=False)
    env = ap.env_changes_for({"stopharm.alpha": value})
    assert env == {sc.STOPHARM_ALPHA_ENV: expect}
    assert sc.parse_stopharm_alpha(env[sc.STOPHARM_ALPHA_ENV]) in sc.STOPHARM_ALPHA_LEVELS
    live = {sc.STOPHARM_ALPHA_ENV: "shadow"}
    with patch.object(config_applicator, "_live_api_env", return_value=live), \
         patch.object(config_applicator.httpx, "get") as g:
        g.return_value.json.return_value = {"flags": {}, "pid": 1}
        g.return_value.raise_for_status.return_value = None
        pre = config_applicator.capture_reversible_param_preimage({"stopharm.alpha": value})
    if pre.get("status") == "ok":
        assert pre["env"][sc.STOPHARM_ALPHA_ENV] == {"present": True, "value": "shadow"}


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": [{"type": "function", "function": {"name": "get_weather"}}]},
        {"tool_choice": "required"},
        {"grammar": 'root ::= "yes" | "no"'},
        {"json_schema": {"type": "object"}},
        {"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}},
        {"response_format": {"type": "json_object"}},
    ],
)
def test_stopharm_enforce_bypassed_for_tools_and_structured_outputs(monkeypatch, extra):
    monkeypatch.setenv(sc.STOPHARM_ALPHA_ENV, "0.05")
    monkeypatch.delenv(sc.STOPHARM_MANIFEST_ENV, raising=False)
    payload = {"messages": [{"role": "user", "content": "hi"}], **extra}
    assert sc.apply_stopharm_to_payload(payload) is None
    assert "stopharm_mode" not in payload
    # Shadow mode remains allowed for passive telemetry
    monkeypatch.setenv(sc.STOPHARM_ALPHA_ENV, "shadow")
    assert sc.apply_stopharm_to_payload(payload) == {"stopharm_mode": "shadow"}


def test_stopharm_enforce_allowed_for_plain_and_text_response_format(monkeypatch):
    monkeypatch.setenv(sc.STOPHARM_ALPHA_ENV, "0.02")
    monkeypatch.delenv(sc.STOPHARM_MANIFEST_ENV, raising=False)
    payload = {"messages": [{"role": "user", "content": "solve"}], "response_format": {"type": "text"}}
    out = sc.apply_stopharm_to_payload(payload)
    assert out == {"stopharm_mode": "enforce", "stopharm_alpha": "0.02"}
    assert payload["stopharm_mode"] == "enforce"


def test_default_manifest_auto_enables_alpha_002(monkeypatch, tmp_path):
    m = _manifest(tmp_path / "default.json")
    monkeypatch.setattr(sc, "DEFAULT_STOPHARM_MANIFEST_PATH", str(m))
    out = sc.resolve_stopharm_override()
    assert out["stopharm_mode"] == "enforce" and out["stopharm_alpha"] == "0.02"
    for off in ("off", "0"):
        monkeypatch.setenv(sc.STOPHARM_ALPHA_ENV, off)
        assert sc.resolve_stopharm_override() is None
    monkeypatch.setenv(sc.STOPHARM_ALPHA_ENV, "shadow")
    assert sc.resolve_stopharm_override() == {"stopharm_mode": "shadow"}


def test_no_manifest_no_alpha_fails_closed():
    assert sc.resolve_stopharm_override() is None


def test_reload_preserves_go_env(monkeypatch):
    monkeypatch.setattr(
        config_applicator, "_live_api_go_env",
        lambda: {"ORCHESTRATOR_DM_V7_UTILITY_ROUTER": "1", "ORCHESTRATOR_STOPHARM_ALPHA": "0.02"},
    )
    monkeypatch.setenv("ORCHESTRATOR_STOPHARM_ALPHA", "off")
    seen = {}
    monkeypatch.setattr(config_applicator.subprocess, "run", lambda *a, **k: seen.update(k) or None)
    monkeypatch.setattr(config_applicator, "health_check", lambda url: True)
    monkeypatch.setattr(config_applicator.time, "sleep", lambda s: None)
    config_applicator._reload_api_via_stack({"ORCHESTRATOR_DM_V7_UTILITY_ROUTER": "0"}, "http://x")
    assert seen["env"]["ORCHESTRATOR_DM_V7_UTILITY_ROUTER"] == "0"
    assert seen["env"]["ORCHESTRATOR_STOPHARM_ALPHA"] == "off"
