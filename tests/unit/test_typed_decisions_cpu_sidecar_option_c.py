"""Unit tests for TD-19 Option C unified CPU Q8_0 typed-decision sidecar wiring.

Covers:
  1. Feature flag ``typed_decisions_cpu_sidecar`` (default OFF in test & prod,
     env toggles, ``orchestration/runtime_flags.spec.yaml`` baseline entry).
  2. Exact Option C profile specs (``elephant-1`` Q8_0 8.9 GiB +
     ``KnowLine-4B-Gen5.5`` Q8_0 4.3 GiB = 13.2 GiB RAM, 0 MiB VRAM) and exact
     cross-check against ``orchestration/model_registry.yaml`` ``c26_20261130``.
  3. Question-family resolver across all 12 families, aliases, mixed-batch
     splitting, and fail-closed validation on unknown families & bad Euler specs.
  4. All 7 typed-decision entry points with flag OFF (100% legacy behavior) and
     flag ON (exact Option C role, ``LLAMA_QWEN35_EULER_LOOP`` spec, and causal
     ``--header`` vs non-causal two-block ``openjev`` posture):
       - EP1: ``routing.py`` / ``shadow.py``
       - EP2: ``typed_judge.py`` / ``coherence_judge.py``
       - EP3: ``tool_selector.py`` / ``tool_picker.py``
       - EP4: ``context.py`` / ``prepared_action.py`` / ``tool_args_integration.py`` / ``tool_choice_args.py``
       - EP5: ``codemode_tools.py``
       - EP6: ``native.py`` / ``runner.py`` / ``decision_backend_pin.py``
       - EP7: ``pilot_run.py`` / ``credibility_judge.py``

Zero live ``llama-server`` processes, zero network calls, zero GPU/CPU inference.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.api.routes.typed_judge import CoherenceJudgeBody
from src.features import (
    Features,
    _FEATURE_REGISTRY,
    features,
    get_features,
    reset_features,
    set_features,
)
from src.harness_loop import credibility_judge as cj_hl
from src.harness_loop import pilot_run
from src.harness_loop.interfaces import Candidate
from src.prompt_builders.tool_selector import OneShotToolSelector, make_native_provider
from src.repl_environment import codemode_tools
from src.typed_decisions import (
    ELEPHANT1_PROFILE,
    KNOWLINE4B_PROFILE,
    OPTION_C_PROFILES,
    QUESTION_FAMILY_TO_ROLE,
    ROLE_DOMAIN,
    ROLE_PRIORITY,
    EulerLoopSpec,
    Question,
    QuestionFamily,
    QuestionKind,
    get_sidecar_profile,
    option_c_summary,
    resolve_sidecar_route,
    run_typed_decisions,
    run_typed_decisions_native,
    split_questions_by_sidecar,
)
from src.typed_decisions.sidecar_profiles import (
    COMBINED_RAM_GIB,
    DOMAIN_FAMILIES,
    ELEPHANT1_EULER_LOOP_SPEC,
    EULER_LOOP_ENV,
    KNOWLINE4B_EULER_LOOP_SPEC,
    PRIORITY_FAMILIES,
    VRAM_MIB,
    classify_question_family,
    load_registry_sidecar_profiles,
    normalize_question_family,
    resolve_surface_family,
    validate_option_c_pin,
)
from src.typed_decisions import coherence_judge as coh
from src.typed_decisions import decision_backend_pin as pin
from src.typed_decisions import prepared_action as pa
from src.typed_decisions import shadow
from src.typed_decisions import tool_args_integration as tai
from src.typed_decisions import tool_choice_args as tca
from src.typed_decisions.native import HEADER_HEAD
from src.typed_decisions.types import Decision, DecisionResult


@pytest.fixture(autouse=True)
def _reset_flags():
    reset_features()
    shadow._reset_for_tests()
    yield
    shadow._reset_for_tests()
    reset_features()


def _enable_option_c(**extra: bool) -> None:
    set_features(Features(typed_decisions_cpu_sidecar=True, **extra))


class _FakePrimitives:
    """Minimal fake primitives recording role/prompt/kwargs per llm_call."""

    def __init__(self, response: str | list[str], *, meta: dict[str, Any] | None = None):
        self._responses = [response] if isinstance(response, str) else list(response)
        self.calls: list[dict[str, Any]] = []
        self._last_inference_meta = meta
        self.server_urls = {
            "worker": "http://127.0.0.1:8070",
            "worker_general": "http://127.0.0.1:8070",
            ROLE_DOMAIN: "http://127.0.0.1:8197",
            ROLE_PRIORITY: "http://127.0.0.1:8198",
        }
        self.usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
        self.last_usage = {"prompt_tokens": 12, "completion_tokens": 8}

    def llm_call(self, prompt: str, **kwargs: Any) -> str:
        self.calls.append({"prompt": prompt, **kwargs})
        self.usage_total["prompt_tokens"] += 12
        self.usage_total["completion_tokens"] += 8
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx]


def _make_gguf(path: Path, kv_pairs: list[tuple[str, int, Any]]) -> Path:
    """Write a minimal valid GGUF v3 header for decision_backend_pin tests."""
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kv_pairs))
    for key, kind, val in kv_pairs:
        kb = key.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", kind)
        if kind == 8:
            vb = val.encode("utf-8")
            buf += struct.pack("<Q", len(vb)) + vb
        elif kind == 7:
            buf += struct.pack("<?", bool(val))
        elif kind == 6:
            buf += struct.pack("<f", float(val))
        else:
            raise ValueError(f"unsupported kind {kind}")
    path.write_bytes(bytes(buf))
    return path


# ── 1. Feature flag & runtime spec ────────────────────────────────────────


class TestFeatureFlag:
    def test_default_false_everywhere(self, monkeypatch):
        monkeypatch.delenv("ORCHESTRATOR_TYPED_DECISIONS_CPU_SIDECAR", raising=False)
        monkeypatch.delenv("ORCHESTRATOR_FEATURE_TYPED_DECISIONS_CPU_SIDECAR", raising=False)
        assert Features().typed_decisions_cpu_sidecar is False
        assert features().typed_decisions_cpu_sidecar is False
        assert get_features(production=True).typed_decisions_cpu_sidecar is False
        assert get_features(production=False).typed_decisions_cpu_sidecar is False
        spec = next(s for s in _FEATURE_REGISTRY if s.name == "typed_decisions_cpu_sidecar")
        assert spec.default_test is False
        assert spec.default_prod is False
        assert spec.env_var == "TYPED_DECISIONS_CPU_SIDECAR"
        assert Features(typed_decisions_cpu_sidecar=True).validate() == []

    def test_env_var_enables_flag(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_TYPED_DECISIONS_CPU_SIDECAR", "1")
        assert get_features().typed_decisions_cpu_sidecar is True

    def test_declared_in_runtime_flags_spec(self):
        spec_path = Path(__file__).resolve().parents[2] / "orchestration" / "runtime_flags.spec.yaml"
        assert "  typed_decisions_cpu_sidecar: baseline" in spec_path.read_text(encoding="utf-8")


# ── 2. Option C profiles, Euler specs & model_registry.yaml parity ────────


class TestOptionCProfilesAndRegistryParity:
    def test_exact_option_c_constants(self):
        assert VRAM_MIB == 0
        assert COMBINED_RAM_GIB == pytest.approx(13.2)
        assert ELEPHANT1_PROFILE.ram_gib + KNOWLINE4B_PROFILE.ram_gib == pytest.approx(13.2)

        assert ELEPHANT1_PROFILE.role == ROLE_DOMAIN == "routing_decider_domain"
        assert ELEPHANT1_PROFILE.model_name == "elephant-1"
        assert ELEPHANT1_PROFILE.model_file == "elephant-1.Q8_0.gguf"
        assert ELEPHANT1_PROFILE.quant == "Q8_0"
        assert ELEPHANT1_PROFILE.ram_gib == pytest.approx(8.9)
        assert ELEPHANT1_PROFILE.vram_mib == 0
        assert ELEPHANT1_PROFILE.attention_causal is False
        assert ELEPHANT1_PROFILE.use_header is False
        assert ELEPHANT1_PROFILE.euler_loop_spec == "14:18:2:block:0.0:overwrite"
        assert ELEPHANT1_PROFILE.env_dict() == {
            "LLAMA_QWEN35_EULER_LOOP": "14:18:2:block:0.0:overwrite"
        }
        assert "858ab4376" in ELEPHANT1_PROFILE.kernel_commits
        assert "59536262b" in ELEPHANT1_PROFILE.kernel_commits
        assert "--ctx-checkpoints" in ELEPHANT1_PROFILE.launch_cli_flags()

        assert KNOWLINE4B_PROFILE.role == ROLE_PRIORITY == "routing_decider_priority"
        assert KNOWLINE4B_PROFILE.model_name == "KnowLine-4B-Gen5.5"
        assert KNOWLINE4B_PROFILE.model_file == "KnowLine-4B-Gen5.5.Q8_0.gguf"
        assert KNOWLINE4B_PROFILE.quant == "Q8_0"
        assert KNOWLINE4B_PROFILE.ram_gib == pytest.approx(4.3)
        assert KNOWLINE4B_PROFILE.vram_mib == 0
        assert KNOWLINE4B_PROFILE.attention_causal is True
        assert KNOWLINE4B_PROFILE.use_header is True
        assert KNOWLINE4B_PROFILE.folded_norm_temperature == pytest.approx(1.50)
        assert KNOWLINE4B_PROFILE.external_temperature == pytest.approx(1.0)
        assert KNOWLINE4B_PROFILE.euler_loop_spec == "12:16:2:block:0.0:overwrite"
        assert KNOWLINE4B_PROFILE.env_dict() == {
            "LLAMA_QWEN35_EULER_LOOP": "12:16:2:block:0.0:overwrite"
        }

    def test_matches_model_registry_c26_20261130(self):
        reg = load_registry_sidecar_profiles()
        assert set(reg) == {ROLE_DOMAIN, ROLE_PRIORITY}

        for role_name, profile in OPTION_C_PROFILES.items():
            entry = reg[role_name]
            assert entry["model"] == profile.model_file
            assert entry["device"] == profile.device == "CPU"
            assert entry["recommended_topology"] == profile.recommended_topology
            assert entry["env"][EULER_LOOP_ENV] == profile.euler_loop_spec
            assert tuple(entry["cli_flags"]) == profile.cli_flags
            assert entry["evidence_20261130"]["vram_mib"] == 0

    @pytest.mark.parametrize(
        "family",
        [
            QuestionFamily.DOMAIN,
            QuestionFamily.COHERENCE,
            QuestionFamily.TOOL_SELECTION,
            QuestionFamily.ROUTING,
            QuestionFamily.PREPARED_ACTION,
            QuestionFamily.TOOL_ARGS,
            QuestionFamily.CODEMODE_TOOLS,
            QuestionFamily.CREDIBILITY_JUDGE,
        ],
    )
    def test_domain_families_map_to_elephant1(self, family: QuestionFamily):
        assert family in DOMAIN_FAMILIES
        assert QUESTION_FAMILY_TO_ROLE[family] == ROLE_DOMAIN
        prof = get_sidecar_profile(family)
        assert prof is ELEPHANT1_PROFILE
        assert prof.euler_loop_spec == ELEPHANT1_EULER_LOOP_SPEC
        assert prof.use_header is False

    @pytest.mark.parametrize(
        "family",
        [
            QuestionFamily.PRIORITY,
            QuestionFamily.TRIAGE,
            QuestionFamily.OOD,
            QuestionFamily.FAST_GATE,
        ],
    )
    def test_priority_families_map_to_knowline4b(self, family: QuestionFamily):
        assert family in PRIORITY_FAMILIES
        assert QUESTION_FAMILY_TO_ROLE[family] == ROLE_PRIORITY
        prof = get_sidecar_profile(family)
        assert prof is KNOWLINE4B_PROFILE
        assert prof.euler_loop_spec == KNOWLINE4B_EULER_LOOP_SPEC
        assert prof.use_header is True

    def test_aliases_surface_and_fail_closed(self):
        assert normalize_question_family("tool-selection") is QuestionFamily.TOOL_SELECTION
        assert normalize_question_family("fast-gate") is QuestionFamily.FAST_GATE
        assert normalize_question_family("pfc") is QuestionFamily.PRIORITY
        assert normalize_question_family("pwu") is QuestionFamily.PRIORITY
        assert normalize_question_family("tier_ablated") is QuestionFamily.OOD
        assert normalize_question_family("fresh_known") is QuestionFamily.DOMAIN
        assert resolve_surface_family("chat_pipeline.routing") is QuestionFamily.ROUTING
        assert resolve_surface_family("triage_gate") is QuestionFamily.TRIAGE
        with pytest.raises(ValueError, match="unknown question_family"):
            normalize_question_family("nonexistent_family")

    def test_split_questions_by_sidecar_partitions_mixed_batch(self):
        qs = (
            Question(id="queue", kind=QuestionKind.CHOICE, text="Queue?", options=("billing", "tech")),
            Question(
                id="priority",
                kind=QuestionKind.CHOICE,
                text="Priority?",
                options=("Low", "Normal", "High", "Critical"),
            ),
            Question(id="requires_escalation", kind=QuestionKind.NOUL, text="Escalate?"),
        )
        assert classify_question_family(qs[0]) is QuestionFamily.DOMAIN
        assert classify_question_family(qs[1]) is QuestionFamily.PRIORITY
        assert classify_question_family(qs[2]) is QuestionFamily.TRIAGE

        split = split_questions_by_sidecar(qs)
        assert [q.id for q in split[ROLE_DOMAIN]] == ["queue"]
        assert [q.id for q in split[ROLE_PRIORITY]] == ["priority", "requires_escalation"]

    @pytest.mark.parametrize(
        "bad_spec",
        [
            "",
            "14:18:2:block:0.0",
            "18:14:2:block:0.0:overwrite",
            "14:18:0:block:0.0:overwrite",
            "14:18:2:anderson:0.0:overwrite",
            "14:18:2:block:0.6:overwrite",
            "14:18:2:block:0.0:none",
        ],
    )
    def test_euler_loop_spec_fails_closed(self, bad_spec: str):
        with pytest.raises(ValueError):
            EulerLoopSpec.parse(bad_spec)

    def test_resolve_sidecar_route_respects_feature_flag(self):
        off = resolve_sidecar_route(QuestionFamily.PRIORITY, fallback_role="worker_general")
        assert off.enabled is False
        assert off.role == "worker_general"
        assert off.profile is None
        assert off.euler_loop_spec is None
        assert off.use_header is False

        _enable_option_c()
        on = resolve_sidecar_route(QuestionFamily.PRIORITY, fallback_role="worker_general")
        assert on.enabled is True
        assert on.role == ROLE_PRIORITY
        assert on.model_name == "KnowLine-4B-Gen5.5"
        assert on.euler_loop_spec == KNOWLINE4B_EULER_LOOP_SPEC
        assert on.use_header is True
        summary = option_c_summary()
        assert summary["enabled"] is True
        assert len(summary["family_mapping"]) == 12


# ── 3. EP1: routing.py / shadow.py ────────────────────────────────────────


class TestEntryPoint1RoutingShadow:
    @staticmethod
    def _route_json() -> str:
        return json.dumps(
            {
                "answers": {
                    "role": {
                        "choice": "frontdoor",
                        "probabilities": {
                            "frontdoor": 0.6,
                            "worker_general": 0.1,
                            "coder_escalation": 0.1,
                            "architect_general": 0.1,
                            "ingest_long_context": 0.1,
                        },
                        "confidence": 0.6,
                    },
                    "requires_escalation": {
                        "noul": False,
                        "probabilities": {"true": 0.2, "false": 0.8},
                        "confidence": 0.8,
                    },
                }
            }
        )

    def test_flag_off_keeps_legacy_worker_general(self, tmp_path: Path, monkeypatch):
        log_path = tmp_path / "shadow_off.jsonl"
        set_features(Features(typed_decisions_shadow=True, typed_decisions_cpu_sidecar=False))
        monkeypatch.setenv(shadow.ENV_LOG_PATH, str(log_path))
        prim = _FakePrimitives(self._route_json())
        assert shadow.submit_route_shadow(
            prim, prompt="write a unit test", incumbent_roles=["frontdoor"], task_id="t1"
        )
        shadow.drain_shadow()
        assert prim.calls[0]["role"] == "worker_general"
        rec = json.loads(log_path.read_text(encoding="utf-8").strip())
        assert rec["role"] == "worker_general"
        assert "sidecar_profile" not in rec

    def test_flag_on_routes_routing_to_elephant1_and_triage_to_knowline4b(
        self, tmp_path: Path, monkeypatch
    ):
        log_path = tmp_path / "shadow_on.jsonl"
        _enable_option_c(typed_decisions_shadow=True)
        monkeypatch.setenv(shadow.ENV_LOG_PATH, str(log_path))
        prim = _FakePrimitives(self._route_json())
        assert shadow.submit_route_shadow(
            prim,
            prompt="write a unit test",
            incumbent_roles=["frontdoor"],
            task_id="t2",
            question_family="routing",
        )
        shadow.drain_shadow()
        assert prim.calls[0]["role"] == ROLE_DOMAIN
        rec = json.loads(log_path.read_text(encoding="utf-8").strip())
        assert rec["role"] == ROLE_DOMAIN
        assert rec["sidecar_profile"]["model_name"] == "elephant-1"
        assert rec["sidecar_profile"]["euler_loop_spec"] == ELEPHANT1_EULER_LOOP_SPEC

        triage_log = tmp_path / "shadow_triage.jsonl"
        triage_q = (Question(id="urgent", kind=QuestionKind.NOUL, text="Urgent triage?"),)
        triage_resp = json.dumps(
            {
                "answers": {
                    "urgent": {
                        "noul": True,
                        "probabilities": {"true": 0.9, "false": 0.1},
                        "confidence": 0.9,
                    }
                }
            }
        )
        triage_prim = _FakePrimitives(triage_resp)
        shadow.shadow_decision(
            triage_prim,
            surface="triage_gate",
            state="production outage",
            questions=triage_q,
            incumbent={"priority": "high"},
            role="worker_general",
            log_path=triage_log,
            question_family="triage",
        )
        assert triage_prim.calls[0]["role"] == ROLE_PRIORITY
        trec = json.loads(triage_log.read_text(encoding="utf-8").strip())
        assert trec["sidecar_profile"]["model_name"] == "KnowLine-4B-Gen5.5"
        assert trec["sidecar_profile"]["euler_loop_spec"] == KNOWLINE4B_EULER_LOOP_SPEC


# ── 4. EP2: typed_judge.py / coherence_judge.py ───────────────────────────


class TestEntryPoint2TypedCoherenceJudge:
    @staticmethod
    def _fake_verdict_run(captured: list[dict[str, Any]]):
        def _run(primitives: Any, **kwargs: Any) -> DecisionResult:
            captured.append(dict(kwargs))
            probs = {v: (0.85 if v == "COHERENT_EQUIVALENT" else 0.05) for v in coh.VERDICTS}
            return DecisionResult(
                decisions=(
                    Decision(
                        question_id=coh.QUESTION_ID,
                        kind=QuestionKind.CHOICE,
                        value="COHERENT_EQUIVALENT",
                        probabilities=probs,
                        confidence=0.85,
                        mode=kwargs["mode"],
                    ),
                ),
                failures=(),
                raw_text="",
                mode=kwargs["mode"],
                elapsed_ms=1.0,
                prompt_sha256="0" * 64,
            )

        return _run

    def test_flag_off_refuses_cpu_sidecar_and_preserves_legacy(self, tmp_path: Path):
        req = coh.JudgeRequest(
            prompt="2+2?",
            base_output="4",
            candidate_output="4",
            backend=coh.CPU_SIDECAR_BACKEND,
            allow_uncalibrated=True,
        )
        with pytest.raises(ValueError, match="typed_decisions_cpu_sidecar"):
            req.validate()

        captured: list[dict[str, Any]] = []
        judge = coh.CoherenceJudge(
            primitives_fn=lambda: _FakePrimitives("{}"),
            holds_fn=lambda: [],
            store=coh.CalibrationStore(tmp_path / "cal"),
            served_model_fn=lambda _p, _r: "incumbent.gguf",
            served_build_fn=lambda _p, _r: "v10",
            token_counter_fn=lambda _p, _r: None,
            typed_run_fn=self._fake_verdict_run(captured),
            log_path=tmp_path / "calls.jsonl",
        )
        verdict = judge.judge(
            coh.JudgeRequest(
                prompt="2+2?",
                base_output="4",
                candidate_output="4",
                backend="local",
                scoring="json",
                allow_uncalibrated=True,
            )
        )
        assert verdict.backend == "local"
        assert verdict.model == "worker_general"
        assert "question_family" not in captured[0]

    def test_flag_on_routes_coherence_to_elephant1_and_fast_gate_to_knowline4b(self, tmp_path: Path):
        _enable_option_c()
        body = CoherenceJudgeBody(
            prompt="2+2?",
            base_output="4",
            candidate_output="4",
            backend="auto",
            allow_uncalibrated=True,
            question_family="coherence",
        )
        captured: list[dict[str, Any]] = []
        judge = coh.CoherenceJudge(
            primitives_fn=lambda: _FakePrimitives("{}"),
            holds_fn=lambda: [],
            store=coh.CalibrationStore(tmp_path / "cal"),
            served_model_fn=lambda _p, _r: None,
            served_build_fn=lambda _p, _r: "c26-858ab4376",
            token_counter_fn=lambda _p, _r: None,
            typed_run_fn=self._fake_verdict_run(captured),
            log_path=tmp_path / "calls.jsonl",
        )
        verdict = judge.judge(coh.JudgeRequest(**body.model_dump()))
        assert verdict.backend == coh.CPU_SIDECAR_BACKEND
        assert verdict.model == ROLE_DOMAIN
        assert verdict.served_model == "elephant-1.Q8_0.gguf"
        assert verdict.backend_selection["sidecar_profile"]["euler_loop_spec"] == ELEPHANT1_EULER_LOOP_SPEC
        assert captured[0]["role"] == ROLE_DOMAIN
        assert captured[0]["question_family"] == "coherence"

        fg_verdict = judge.judge(
            coh.JudgeRequest(
                prompt="2+2?",
                base_output="4",
                candidate_output="4",
                backend="local:cpu_sidecar",
                allow_uncalibrated=True,
                question_family="fast_gate",
            )
        )
        assert fg_verdict.model == ROLE_PRIORITY
        assert fg_verdict.served_model == "KnowLine-4B-Gen5.5.Q8_0.gguf"
        assert fg_verdict.backend_selection["sidecar_profile"]["euler_loop_spec"] == KNOWLINE4B_EULER_LOOP_SPEC
        assert captured[1]["role"] == ROLE_PRIORITY
        assert captured[1]["question_family"] == "fast_gate"


# ── 5. EP3: tool_selector.py / tool_picker.py ─────────────────────────────


class TestEntryPoint3ToolSelector:
    def test_flag_off_and_on_routing(self):
        tools = [
            {"name": "read_file", "description": "Read a file", "parameters": {"path": {}}},
            {"name": "run_shell", "description": "Run shell command", "parameters": {"cmd": {}}},
        ]
        groups = {"files": ["read_file"], "shell": ["run_shell"]}
        desc = {"files": "File I/O", "shell": "Shell execution"}
        resp = json.dumps({"answers": {"needs_files": {"noul": True}, "needs_shell": {"noul": False}}})

        # Flag OFF -> legacy role "worker", no sidecar_profile detail.
        prim_off = _FakePrimitives(resp)
        sel_off = OneShotToolSelector(prim_off, tools, groups, desc).select("read config.yaml", k=1)
        assert prim_off.calls[0]["role"] == "worker"
        assert sel_off.selected == ["read_file"]
        assert "sidecar_profile" not in sel_off.detail

        # Flag ON -> routing_decider_domain (elephant-1, 14:18:2:block:0.0:overwrite).
        _enable_option_c()
        prim_on = _FakePrimitives(resp)
        sel_on = OneShotToolSelector(prim_on, tools, groups, desc).select("read config.yaml", k=1)
        assert prim_on.calls[0]["role"] == ROLE_DOMAIN
        assert sel_on.detail["sidecar_profile"]["model_name"] == "elephant-1"
        assert sel_on.detail["sidecar_profile"]["euler_loop_spec"] == ELEPHANT1_EULER_LOOP_SPEC

        # Explicit fast_gate override via make_native_provider -> KnowLine-4B.
        prim_fg = _FakePrimitives(
            json.dumps({"answers": {"needs_read_file": {"noul": True}, "needs_run_shell": {"noul": False}}})
        )
        provider = make_native_provider("oneshot", primitives=prim_fg, question_family="fast_gate")
        picked = provider("read config.yaml", tools, 1)
        assert picked == ["read_file"]
        assert prim_fg.calls[0]["role"] == ROLE_PRIORITY


# ── 6. EP4: context.py / prepared_action / tool_args / tool_choice_args ───


class TestEntryPoint4PreparedActionAndToolArgs:
    _SCHEMA = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "mode": {"type": "string", "enum": ["fast", "safe"]},
            "dry_run": {"type": "boolean"},
        },
        "required": ["mode", "dry_run"],
    }

    def test_prepared_action_and_tool_args_flag_off_vs_on(self):
        # Flag OFF: prepare_action leaves requested/resolved untouched.
        p_off = pa.prepare_action(
            task_revision="rev1",
            catalog={"deploy": {"parameters": {}}},
            read_set={"role": "worker"},
            expires_at_ns=10**18,
            question_family="prepared_action",
        )
        assert p_off.requested_model is None
        assert p_off.resolved_model is None

        # Flag ON: prepare_action resolves to elephant-1 / routing_decider_domain.
        _enable_option_c(typed_decisions_tool_args=True)
        p_on = pa.prepare_action(
            task_revision="rev1",
            catalog={"deploy": {"parameters": {}}},
            read_set={"role": "worker"},
            expires_at_ns=10**18,
            question_family="prepared_action",
        )
        assert p_on.requested_model == f"role:{ROLE_DOMAIN}"
        assert p_on.resolved_model == "elephant-1.Q8_0.gguf"

        # maybe_typed_arguments (JSON mode) routes to routing_decider_domain.
        resp = json.dumps(
            {
                "answers": {
                    "mode": {
                        "choice": "safe",
                        "probabilities": {"fast": 0.1, "safe": 0.9},
                        "confidence": 0.9,
                    },
                    "dry_run": {
                        "noul": True,
                        "probabilities": {"true": 0.9, "false": 0.1},
                        "confidence": 0.9,
                    },
                }
            }
        )
        prim = _FakePrimitives(resp)
        args = tai.maybe_typed_arguments(
            tool_name="deploy",
            parameters=self._SCHEMA,
            state="deploy safely with dry run",
            primitives=prim,
            role="worker",
            mode="json",
        )
        assert args == {"mode": "safe", "dry_run": True}
        assert prim.calls[0]["role"] == ROLE_DOMAIN

        # propose_shadow_typed_arguments routes to routing_decider_domain.
        val_only = json.dumps({"answers": {"mode": {"choice": "safe"}, "dry_run": {"noul": True}}})
        prim_sh = _FakePrimitives(val_only)
        prop = tai.propose_shadow_typed_arguments(
            tool_name="deploy",
            full_schema=self._SCHEMA,
            original_kwargs={"mode": "fast", "dry_run": False},
            primitives=prim_sh,
            role="worker",
            state="deploy safely",
            mode="json",
            exactness_critical_only=False,
        )
        assert prop.status == "proposed"
        assert prop.proposed == {"mode": "safe", "dry_run": True}
        assert prim_sh.calls[0]["role"] == ROLE_DOMAIN

        # propose_joint_tool_call routes to routing_decider_domain.
        joint_tools = {
            "deploy": self._SCHEMA,
            "rollback": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"dry_run": {"type": "boolean"}},
                "required": ["dry_run"],
            },
        }
        joint_resp = json.dumps(
            {
                "answers": {
                    "__op__": {"choice": "deploy"},
                    "deploy::mode": {"choice": "safe"},
                    "deploy::dry_run": {"noul": True},
                    "rollback::dry_run": {"noul": False},
                }
            }
        )
        prim_joint = _FakePrimitives(joint_resp)
        jp = tca.propose_joint_tool_call(
            tools=joint_tools,
            primitives=prim_joint,
            state="deploy safely",
            role="worker",
            executed_tool="deploy",
            mode="json",
            environ={tca.ENV_FLAG: "1"},
        )
        assert jp.status == "proposed"
        assert jp.tool == "deploy"
        assert prim_joint.calls[0]["role"] == ROLE_DOMAIN

    def test_context_typed_tool_arguments_routes_to_elephant1_when_enabled(self, monkeypatch):
        from src.repl_environment.context import _ContextMixin
        from src.typed_decisions import native

        monkeypatch.setattr(native, "_resolve_tokenize_fn", lambda *_: None)

        class _FakeEnv(_ContextMixin):
            def __init__(self, primitives: Any):
                self.role = "worker_general"
                self.context = "deploy safely with dry run"
                self.llm_primitives = primitives
                self.tool_registry = SimpleNamespace(
                    _tools={
                        "deploy": SimpleNamespace(
                            parameters={
                                "mode": {"type": "string", "enum": ["fast", "safe"], "required": True},
                                "dry_run": {"type": "boolean", "required": True},
                            }
                        )
                    }
                )

        resp = json.dumps(
            {
                "answers": {
                    "mode": {
                        "choice": "safe",
                        "probabilities": {"fast": 0.1, "safe": 0.9},
                        "confidence": 0.9,
                    },
                    "dry_run": {
                        "noul": True,
                        "probabilities": {"true": 0.9, "false": 0.1},
                        "confidence": 0.9,
                    },
                }
            }
        )
        _enable_option_c(typed_decisions_tool_args=True)
        prim = _FakePrimitives(resp)
        env = _FakeEnv(prim)
        # Native fails closed without a tokenizer, falling back to JSON on ROLE_DOMAIN.
        selected = env._typed_tool_arguments("deploy")
        assert selected == {"mode": "safe", "dry_run": True}
        assert prim.calls[0]["role"] == ROLE_DOMAIN


# ── 7. EP5: codemode_tools.py ─────────────────────────────────────────────


class TestEntryPoint5CodemodeTools:
    def test_classify_items_flag_off_vs_on(self):
        resp = json.dumps({"answers": {"label": {"choice": "bug"}}})

        prim_off = _FakePrimitives(resp)
        out_off = codemode_tools.classify_items(prim_off, ["crash on boot"], ["bug", "feature"])
        assert out_off == ["bug"]
        assert prim_off.calls[0]["role"] == "worker"

        _enable_option_c()
        prim_dom = _FakePrimitives(resp)
        out_dom = codemode_tools.classify_items(prim_dom, ["crash on boot"], ["bug", "feature"])
        assert out_dom == ["bug"]
        assert prim_dom.calls[0]["role"] == ROLE_DOMAIN

        prio_resp = json.dumps({"answers": {"label": {"choice": "Critical"}}})
        prim_prio = _FakePrimitives(prio_resp)
        out_prio = codemode_tools.classify_items(
            prim_prio,
            ["prod down"],
            ["Low", "Critical"],
            question_family="priority",
        )
        assert out_prio == ["Critical"]
        assert prim_prio.calls[0]["role"] == ROLE_PRIORITY


# ── 8. EP6: native.py / runner.py / decision_backend_pin.py ───────────────


class TestEntryPoint6NativeRunnerAndPin:
    @staticmethod
    def _tok(text: str) -> list[int]:
        table = {
            "Low": [10],
            " Low": [11],
            "High": [12],
            " High": [13],
            "billing": [20],
            " billing": [21],
            "shipping": [22],
            " shipping": [23],
            "\npriority: ": [100],
            "\nqueue: ": [101],
        }
        return table.get(text, [999, 998])

    def test_native_header_auto_for_knowline4b_and_openjev_for_elephant1(self):
        q_prio = Question(id="priority", kind=QuestionKind.CHOICE, text="Priority?", options=("Low", "High"))
        q_dom = Question(id="queue", kind=QuestionKind.CHOICE, text="Queue?", options=("billing", "shipping"))

        meta_prio = {
            "completion_probabilities": [
                {"id": 100, "token": "priority: ", "top_probs": [{"id": 100, "token": "priority: ", "prob": 1.0}]},
                {
                    "id": 12,
                    "token": "High",
                    "top_probs": [
                        {"id": 12, "token": "High", "prob": 0.9},
                        {"id": 10, "token": "Low", "prob": 0.1},
                    ],
                },
            ]
        }
        meta_dom = {
            "completion_probabilities": [
                {"id": 101, "token": "queue: ", "top_probs": [{"id": 101, "token": "queue: ", "prob": 1.0}]},
                {
                    "id": 20,
                    "token": "billing",
                    "top_probs": [
                        {"id": 20, "token": "billing", "prob": 0.8},
                        {"id": 22, "token": "shipping", "prob": 0.2},
                    ],
                },
            ]
        }

        # Flag OFF -> no header, legacy role, no sidecar_profile in layout.
        prim_off = _FakePrimitives("High", meta=meta_prio)
        res_off = run_typed_decisions_native(
            prim_off,
            state="ticket",
            questions=[q_prio],
            role="worker",
            tokenize_fn=self._tok,
            question_family="priority",
        )
        assert res_off.decisions[0].value == "High"
        assert prim_off.calls[0]["role"] == "worker"
        assert HEADER_HEAD not in prim_off.calls[0]["prompt"]
        assert "sidecar_profile" not in prim_off._last_native_layout

        # Flag ON -> KnowLine-4B priority auto-enables MIT --header; elephant-1 domain keeps header=False.
        _enable_option_c()
        prim_prio = _FakePrimitives("High", meta=meta_prio)
        res_prio = run_typed_decisions(
            prim_prio,
            state="ticket",
            questions=[q_prio],
            role="worker",
            mode="native",
            tokenize_fn=self._tok,
            question_family="priority",
        )
        assert res_prio.decisions[0].value == "High"
        assert prim_prio.calls[0]["role"] == ROLE_PRIORITY
        assert HEADER_HEAD in prim_prio.calls[0]["prompt"]
        assert prim_prio._last_native_layout["sidecar_profile"]["euler_loop_spec"] == KNOWLINE4B_EULER_LOOP_SPEC

        prim_dom = _FakePrimitives("billing", meta=meta_dom)
        res_dom = run_typed_decisions(
            prim_dom,
            state="ticket",
            questions=[q_dom],
            role="worker",
            mode="native",
            tokenize_fn=self._tok,
            question_family="domain",
        )
        assert res_dom.decisions[0].value == "billing"
        assert prim_dom.calls[0]["role"] == ROLE_DOMAIN
        assert HEADER_HEAD not in prim_dom.calls[0]["prompt"]
        assert prim_dom._last_native_layout["sidecar_profile"]["euler_loop_spec"] == ELEPHANT1_EULER_LOOP_SPEC

        # Native parallel also honors Option C priority --header and role routing.
        from src.typed_decisions.native import run_typed_decisions_native_parallel

        meta_par = {
            "completion_probabilities": [
                {
                    "id": 12,
                    "token": "High",
                    "top_probs": [
                        {"id": 12, "token": "High", "prob": 0.9},
                        {"id": 10, "token": "Low", "prob": 0.1},
                    ],
                }
            ]
        }
        prim_par = _FakePrimitives("High", meta=meta_par)
        res_par = run_typed_decisions_native_parallel(
            [prim_par],
            state="ticket",
            questions=[q_prio],
            role="worker",
            tokenize_fn=self._tok,
            question_family="priority",
        )
        assert res_par.decisions[0].value == "High"
        assert prim_par.calls[0]["role"] == ROLE_PRIORITY
        assert HEADER_HEAD in prim_par.calls[0]["prompt"]
        assert prim_par._last_native_layout["sidecar_profile"]["euler_loop_spec"] == KNOWLINE4B_EULER_LOOP_SPEC

    def test_decision_backend_pin_validates_option_c_pair(self, tmp_path: Path):
        e1_path = _make_gguf(
            tmp_path / "elephant-1.Q8_0.gguf",
            [
                ("general.architecture", 8, "qwen35"),
                ("general.name", 8, "elephant-1-Q8_0"),
                ("qwen35.attention.causal", 7, False),
            ],
        )
        e1_pin = pin.capture_decision_backend_pin(
            e1_path,
            ["llama-server", "-np", "1", "-b", "2048", "-ub", "2048", "--ctx-checkpoints", "0"],
            "858ab4376",
            expected_attention_causal=False,
            euler_loop_spec=ELEPHANT1_EULER_LOOP_SPEC,
            expected_euler_loop_spec=ELEPHANT1_EULER_LOOP_SPEC,
        )
        assert validate_option_c_pin(e1_pin, QuestionFamily.ROUTING) is ELEPHANT1_PROFILE
        assert e1_pin["euler_loop_spec"] == ELEPHANT1_EULER_LOOP_SPEC

        kl_path = _make_gguf(
            tmp_path / "KnowLine-4B-Gen5.5.Q8_0.gguf",
            [
                ("general.architecture", 8, "qwen35"),
                ("general.name", 8, "KnowLine-4B-Gen5.5"),
                ("qwen35.attention.causal", 7, True),
            ],
        )
        kl_pin = pin.capture_decision_backend_pin(
            kl_path,
            ["llama-server", "-np", "1", "-b", "2048", "-ub", "512"],
            "59536262b",
            expected_attention_causal=True,
            external_temperature=1.0,
            euler_loop_spec=KNOWLINE4B_EULER_LOOP_SPEC,
            expected_euler_loop_spec=KNOWLINE4B_EULER_LOOP_SPEC,
        )
        assert validate_option_c_pin(kl_pin, QuestionFamily.PRIORITY) is KNOWLINE4B_PROFILE
        assert kl_pin["folded_norm_guard"] == "identity_only"
        assert kl_pin["euler_loop_spec"] == KNOWLINE4B_EULER_LOOP_SPEC

        # Cross-wiring mismatch fails closed.
        with pytest.raises(ValueError, match="attention_causal"):
            validate_option_c_pin(e1_pin, QuestionFamily.PRIORITY)
        with pytest.raises(ValueError, match="LLAMA_QWEN35_EULER_LOOP mismatch"):
            pin.capture_decision_backend_pin(
                e1_path,
                ["llama-server", "-np", "1", "-b", "2048", "-ub", "2048", "--ctx-checkpoints", "0"],
                "858ab4376",
                euler_loop_spec=KNOWLINE4B_EULER_LOOP_SPEC,
                expected_euler_loop_spec=ELEPHANT1_EULER_LOOP_SPEC,
            )


# ── 9. EP7: credibility_judge.py / pilot_run.py ───────────────────────────


class TestEntryPoint7CredibilityJudgeAndPilotRun:
    def test_flag_off_refuses_local_option_c_judge(self):
        assert pilot_run.resolve_pilot_judge_spec() == {
            "use_cpu_sidecar": False,
            "judge_entry": pilot_run.JUDGE_ENTRY,
            "sidecar_profile": None,
        }
        with pytest.raises(cj_hl.JudgeRefused, match="typed_decisions_cpu_sidecar"):
            cj_hl.CredibilityMatrixJudge(
                transport=cj_hl.local_sidecar_judge_transport(_FakePrimitives("{}")),
                proposer_models=["Qwen3.6-35B-A3B-MTP-Q8_0"],
                local_editor_model="Qwen3.6-35B-A3B-MTP-Q8_0",
                egress_clearance=None,
                judge_name=cj_hl.LOCAL_OPTION_C_JUDGE,
            )

    def test_flag_on_routes_credibility_judge_to_elephant1_local_cpu_sidecar(self):
        _enable_option_c()
        spec = pilot_run.resolve_pilot_judge_spec()
        assert spec["use_cpu_sidecar"] is True
        assert spec["judge_entry"] == cj_hl.LOCAL_OPTION_C_JUDGE
        assert spec["sidecar_profile"]["role"] == ROLE_DOMAIN
        assert spec["sidecar_profile"]["model_file"] == "elephant-1.Q8_0.gguf"
        assert spec["sidecar_profile"]["euler_loop_spec"] == ELEPHANT1_EULER_LOOP_SPEC

        reply = json.dumps(
            {
                "rows": [
                    {
                        "candidate_id": "cand-1",
                        "cells": [
                            {"instance_id": "i1", "verdict": "credible", "reason": "clear gain"}
                        ],
                    }
                ],
                "chosen": "cand-1",
            }
        )
        prim = _FakePrimitives(reply)
        judge = cj_hl.CredibilityMatrixJudge(
            transport=cj_hl.local_sidecar_judge_transport(prim),
            proposer_models=["Qwen3.6-35B-A3B-MTP-Q8_0", "gpt-5.6-luna"],
            local_editor_model="Qwen3.6-35B-A3B-MTP-Q8_0",
            reference_editor_model="gpt-5.6-luna",
            egress_clearance=None,
            judge_name=cj_hl.LOCAL_OPTION_C_JUDGE,
        )
        cand = Candidate(
            candidate_id="cand-1",
            feature_id="HS4-3.5-architect-investigate-prompt",
            home="3.5",
            target_path="orchestration/prompts/architect_investigate.md",
            target_kind="prompt",
            original_text="old",
            mutated_text="new",
            proposer_model="Qwen3.6-35B-A3B-MTP-Q8_0",
            rationale="r",
        )
        matrix = judge.judge([cand], ["i1"])
        assert matrix.chosen == "cand-1"
        assert matrix.judge_model == "elephant-1.Q8_0.gguf"
        assert prim.calls[0]["role"] == ROLE_DOMAIN
        assert judge.call_log[0]["egress"] == "local"
        assert judge.call_log[0]["sidecar_profile"]["euler_loop_spec"] == ELEPHANT1_EULER_LOOP_SPEC
        assert any(ELEPHANT1_EULER_LOOP_SPEC in c for c in judge.caveats)
