"""Unit tests for RI-25a replayable delegation record capture and RI-25 replay reader."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis import ri25_delegation_replay as replay
from src.features import Features, get_features, reset_features
from src.orchestration.delegation_records import (
    DELEGATION_RECORD_SCHEMA,
    HANDOFF_CONTEXT_CAP_CHARS,
    RECORDS_PATH_ENV,
    delegation_record_capture_enabled,
)
from src.repl_environment import REPLEnvironment


@pytest.fixture(autouse=True)
def _reset_feature_singleton(monkeypatch, tmp_path):
    """Isolate feature flags and RI-25 output path for every test."""
    monkeypatch.delenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_RI25_DELEGATION_RECORD_CAPTURE", raising=False)
    monkeypatch.setenv(
        "ORCHESTRATOR_RUNTIME_FLAGS_PATH",
        str(tmp_path / "missing-runtime-flags.json"),
    )
    monkeypatch.setenv(RECORDS_PATH_ENV, str(tmp_path / "delegation_records.jsonl"))
    reset_features()
    yield
    reset_features()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TestFeatureFlagContract:
    """Verify default-False flag registration and environment toggles."""

    def test_defaults_off_in_dataclass_test_and_prod(self):
        assert Features().ri25_delegation_record_capture is False
        assert get_features(production=False).ri25_delegation_record_capture is False
        assert get_features(production=True).ri25_delegation_record_capture is False
        assert delegation_record_capture_enabled() is False

    @pytest.mark.parametrize(
        "env_name",
        [
            "ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE",
            "ORCHESTRATOR_FEATURE_RI25_DELEGATION_RECORD_CAPTURE",
        ],
    )
    def test_env_var_enables_flag(self, monkeypatch, env_name):
        monkeypatch.setenv(env_name, "1")
        reset_features()
        assert get_features(production=False).ri25_delegation_record_capture is True
        assert get_features(production=True).ri25_delegation_record_capture is True
        assert delegation_record_capture_enabled() is True


class TestFlagOffZeroSideEffectParity:
    """Flag OFF writes zero files and preserves byte-identical legacy delegate() behavior."""

    def test_flag_off_writes_zero_files_and_matches_legacy_behavior(self, monkeypatch, tmp_path):
        records_file = tmp_path / "nested_uncreated" / "delegation_records.jsonl"
        monkeypatch.setenv(RECORDS_PATH_ENV, str(records_file))
        reset_features()

        short_ctx = "alpha " * 50  # 300 chars (<4000)
        long_ctx = "B" * 5200  # >4000 chars

        mock_llm_off = Mock()
        mock_llm_off.llm_call = Mock(side_effect=["ans_short", "ans_long", "ans_retry"])

        repl_off = REPLEnvironment(
            context=short_ctx,
            llm_primitives=mock_llm_off,
            role="frontdoor",
            task_id="parity-task-1",
        )
        r1_off = repl_off.execute("out1 = delegate('Solve 2+2', to='worker_math', reason='math')")
        repl_off.context = long_ctx
        r2_off = repl_off.execute("out2 = delegate('Summarize context', to='worker_summarize')")
        r3_off = repl_off.execute(
            "out3 = delegate('Re-check 2+2 answer', to='worker_math', reason='verify')"
        )
        r4_off = repl_off.execute("escalate('still unsure')")
        r5_off = repl_off.execute("FINAL('done')")

        assert r1_off.error is None
        assert r2_off.error is None
        assert r3_off.error is None
        assert r4_off.error is None
        assert r5_off.is_final is True
        assert not records_file.exists()
        assert not records_file.parent.exists()
        assert not hasattr(repl_off, "_ri25_delegation_tracker")

        # Compare against identical run with flag ON: prompts, answers, and _delegations match
        monkeypatch.setenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", "1")
        reset_features()

        mock_llm_on = Mock()
        mock_llm_on.llm_call = Mock(side_effect=["ans_short", "ans_long", "ans_retry"])
        repl_on = REPLEnvironment(
            context=short_ctx,
            llm_primitives=mock_llm_on,
            role="frontdoor",
            task_id="parity-task-1",
        )
        repl_on.execute("out1 = delegate('Solve 2+2', to='worker_math', reason='math')")
        repl_on.context = long_ctx
        repl_on.execute("out2 = delegate('Summarize context', to='worker_summarize')")
        repl_on.execute("out3 = delegate('Re-check 2+2 answer', to='worker_math', reason='verify')")
        repl_on.execute("escalate('still unsure')")
        repl_on.execute("FINAL('done')")

        # Prompts forwarded to llm_call must be byte-identical between OFF and ON
        off_prompts = [call.args[0] for call in mock_llm_off.llm_call.call_args_list]
        on_prompts = [call.args[0] for call in mock_llm_on.llm_call.call_args_list]
        assert off_prompts == on_prompts

        # _delegations artifact shape (ignoring wall-clock timestamp/elapsed_sec) must match
        assert len(repl_off.artifacts["_delegations"]) == len(repl_on.artifacts["_delegations"])
        for d_off, d_on in zip(
            repl_off.artifacts["_delegations"],
            repl_on.artifacts["_delegations"],
            strict=True,
        ):
            assert set(d_off.keys()) == set(d_on.keys())
            for k in ("from_role", "to_role", "reason", "persona", "prompt_preview", "parallel", "success", "result_len"):
                assert d_off[k] == d_on[k]

        assert records_file.is_file()


class TestEndToEndCaptureAndReplay:
    """Real delegate() calls across worker_math/general/summarize -> RI-25 replay reader."""

    def test_capture_all_core_roles_truncation_and_reask_then_replay(self, monkeypatch, tmp_path):
        records_file = tmp_path / "ri25_records.jsonl"
        monkeypatch.setenv(RECORDS_PATH_ENV, str(records_file))
        monkeypatch.setenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", "1")
        reset_features()

        # Session 1: worker_math with <4000 context (1000 chars) + caller follow-up re-ask
        math_ctx = "M" * 1000
        math_llm = Mock()
        math_llm.llm_call = Mock(
            side_effect=[
                "The definite integral equals 9.",
                "Confirmed: integral of x^2 from 0 to 3 is exactly 9.",
            ]
        )
        math_repl = REPLEnvironment(
            context=math_ctx,
            llm_primitives=math_llm,
            role="frontdoor",
            task_id="sess-math-1",
        )
        res_m1 = math_repl.execute(
            "ans1 = delegate('Compute the definite integral of x^2 from 0 to 3', to='worker_math', reason='symbolic math')"
        )
        res_m2 = math_repl.execute(
            "ans2 = delegate('Re-check the definite integral of x^2 from 0 to 3; confirm whether 9 is exact', to='worker_math', reason='verify prior answer')"
        )
        assert res_m1.error is None
        assert res_m2.error is None

        # Session 2: worker_general with >4000 context (6000 chars) via alias + FINAL()
        gen_ctx = "G" * 6000
        gen_llm = Mock()
        gen_llm.llm_call = Mock(return_value="Extracted 3 config keys from header.")
        gen_repl = REPLEnvironment(
            context=gen_ctx,
            llm_primitives=gen_llm,
            role="architect_general",
            task_id="sess-gen-1",
        )
        res_g1 = gen_repl.execute(
            "out = delegate('Extract configuration keys', to='researcher_agent', reason='alias lookup')"
        )
        res_g_final = gen_repl.execute("FINAL('Extracted 3 config keys from header.')")
        assert res_g1.error is None
        assert res_g_final.is_final is True

        # Session 3: worker_summarize with <4000 context (2000 chars), clean no-reask/no-truncation
        sum_ctx = "S" * 2000
        sum_llm = Mock()
        sum_llm.llm_call = Mock(return_value="Concise two-sentence summary.")
        sum_repl = REPLEnvironment(
            context=sum_ctx,
            llm_primitives=sum_llm,
            role="frontdoor",
            task_id="sess-sum-1",
        )
        res_s1 = sum_repl.execute(
            "summary = delegate('Summarize this section concisely', to='worker_summarize')"
        )
        assert res_s1.error is None

        # Inspect raw emitted JSONL records directly
        raw_lines = [
            json.loads(line)
            for line in records_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # 2 math calls + 1 general call + 1 FINAL followup + 1 summarize call = 5 records
        assert len(raw_lines) == 5

        rec_m1, rec_m2, rec_g1, rec_g_final, rec_s1 = raw_lines

        # Verify record 1 (worker_math, <4000 chars, first in session)
        assert rec_m1["schema"] == DELEGATION_RECORD_SCHEMA
        assert rec_m1["record_type"] == "delegation_call"
        assert rec_m1["session_id"] == "sess-math-1"
        assert rec_m1["task_id"] == "sess-math-1"
        assert rec_m1["turn_index"] == 1
        assert rec_m1["call_seq_in_session"] == 1
        assert rec_m1["caller_role"] == "frontdoor"
        assert rec_m1["target_role"] == "worker_math"
        assert rec_m1["strategy"] == "delegate:worker_math"
        assert rec_m1["handoff_cap_chars"] == HANDOFF_CONTEXT_CAP_CHARS == 4000
        assert rec_m1["context_full_chars"] == 1000
        assert rec_m1["context_delivered_chars"] == 1000
        assert rec_m1["handoff_truncated"] is False
        assert rec_m1["handoff_cap_utilization"] == 0.25
        assert rec_m1["context_retained_fraction"] == 1.0
        assert rec_m1["input_full_chars"] == rec_m1["input_delivered_chars"]
        assert rec_m1["input_full_sha256"] == rec_m1["input_delivered_sha256"]
        assert rec_m1["input_delivered_sha256"] == _sha256(rec_m1["input_text"])
        assert rec_m1["answer_text"] == "The definite integral equals 9."
        assert rec_m1["answer_chars"] == len("The definite integral equals 9.")
        assert rec_m1["answer_sha256"] == _sha256("The definite integral equals 9.")
        assert rec_m1["outcome"] == "ok"
        assert rec_m1["error"] is None
        assert rec_m1["parent_call_id"] is None
        assert rec_m1["previous_call_id_for_role"] is None
        assert rec_m1["caller_followup_event"] is None

        # Verify record 2 (worker_math caller re-ask linkage to record 1)
        assert rec_m2["turn_index"] == 2
        assert rec_m2["call_seq_in_session"] == 2
        assert rec_m2["parent_call_id"] == rec_m1["record_id"]
        assert rec_m2["previous_call_id_for_role"] == rec_m1["record_id"]
        fup_m2 = rec_m2["caller_followup_event"]
        assert fup_m2 is not None
        assert fup_m2["kind"] == "reask_same_role"
        assert fup_m2["linked_record_id"] == rec_m1["record_id"]
        assert fup_m2["linked_target_role"] == "worker_math"
        assert fup_m2["turn_delta"] == 1
        assert fup_m2["is_reask"] is True
        assert "reask_cue_in_brief_or_reason" in fup_m2["reask_signals"]
        assert "brief_topic_overlap" in fup_m2["reask_signals"]

        # Verify record 3 (worker_general via alias, >4000 chars truncated!)
        assert rec_g1["target_role"] == "worker_general"
        assert rec_g1["target_role_raw"] == "researcher_agent"
        assert rec_g1["strategy"] == "delegate:worker_general"
        assert rec_g1["context_full_chars"] == 6000
        assert rec_g1["context_delivered_chars"] == 4000
        assert rec_g1["handoff_truncated"] is True
        assert rec_g1["handoff_cap_utilization"] == 1.0
        assert rec_g1["context_retained_fraction"] == pytest.approx(4000 / 6000, abs=1e-5)
        assert rec_g1["input_delivered_chars"] < rec_g1["input_full_chars"]
        assert rec_g1["input_delivered_sha256"] != rec_g1["input_full_sha256"]
        assert "... [truncated]" in rec_g1["input_text"]

        # Verify record 4 (FINAL follow-up linked to worker_general)
        assert rec_g_final["record_type"] == "caller_followup"
        assert rec_g_final["parent_call_id"] == rec_g1["record_id"]
        assert rec_g_final["caller_followup_event"]["kind"] == "caller_final_after_delegate"
        assert rec_g_final["caller_followup_event"]["is_reask"] is False
        assert rec_g_final["caller_followup_event"]["references_prior_answer"] is True

        # Verify record 5 (worker_summarize, 2000 chars, untrucated)
        assert rec_s1["target_role"] == "worker_summarize"
        assert rec_s1["handoff_truncated"] is False
        assert rec_s1["handoff_cap_utilization"] == 0.5

        # Replay via Python API AND CLI (--strict)
        report = replay.replay_file(records_file)
        assert report["schema"] == replay.REPLAY_REPORT_SCHEMA
        assert report["validation"]["valid"] is True
        assert report["validation"]["delegation_call_records"] == 4
        assert report["validation"]["caller_followup_records"] == 1
        assert report["validation"]["invalid_lines"] == 0
        assert report["validation"]["hash_mismatches"] == []
        assert report["validation"]["length_mismatches"] == []
        assert report["validation"]["dangling_parent_call_ids"] == []
        assert report["validation"]["dangling_previous_role_call_ids"] == []
        assert report["validation"]["dangling_followup_links"] == []
        assert report["validation"]["sequence_anomalies"] == []

        # Per-role metrics assertions
        wm = report["per_role"]["worker_math"]
        assert wm["n_calls"] == 2
        assert wm["truncation_rate"] == 0.0
        assert wm["mean_delivered_fraction_of_4000_cap"] == 0.25
        assert wm["role_context_need_rate"] == 0.0
        assert wm["n_calls_reasked"] == 1
        assert wm["n_reask_events"] == 1
        assert wm["caller_reask_rate"] == 0.5
        assert len(wm["reask_linkages"]) == 1
        assert wm["reask_linkages"][0]["prior_record_id"] == rec_m1["record_id"]
        assert wm["reask_linkages"][0]["followup_record_id"] == rec_m2["record_id"]
        assert wm["fold_candidate_status"] == "KEEP_SIGNAL_OBSERVED"
        assert "caller_reask_observed" in wm["fold_signal_reasons"]

        wg = report["per_role"]["worker_general"]
        assert wg["n_calls"] == 1
        assert wg["truncation_rate"] == 1.0
        assert wg["mean_delivered_fraction_of_4000_cap"] == 1.0
        assert wg["mean_context_retained_fraction"] == pytest.approx(4000 / 6000, abs=1e-5)
        assert wg["role_context_need_rate"] == 1.0
        assert wg["role_context_signal_counts"]["handoff_truncated_context"] == 1
        assert wg["caller_reask_rate"] == 0.0
        assert wg["n_caller_finals_after"] == 1
        assert wg["fold_candidate_status"] == "KEEP_SIGNAL_OBSERVED"
        assert "handoff_truncation_observed" in wg["fold_signal_reasons"]

        ws = report["per_role"]["worker_summarize"]
        assert ws["n_calls"] == 1
        assert ws["truncation_rate"] == 0.0
        assert ws["mean_delivered_fraction_of_4000_cap"] == 0.5
        assert ws["role_context_need_rate"] == 0.0
        assert ws["caller_reask_rate"] == 0.0
        assert ws["reask_linkages"] == []
        assert ws["fold_candidate_status"] == "CANDIDATE_FOR_COUNTERFACTUAL_EVAL"
        assert ws["counterfactual_repeat_eval_required"] is True

        # Totals & role transitions
        assert report["totals"]["n_sessions"] == 3
        assert report["totals"]["n_calls"] == 4
        assert report["totals"]["truncation_rate"] == 0.25
        assert report["totals"]["mean_delivered_fraction_of_4000_cap"] == 0.5
        assert report["totals"]["caller_reask_rate"] == 0.25
        assert report["role_transitions"] == {"worker_math -> worker_math": 1}
        assert [r["role"] for r in report["fold_candidate_table"]] == [
            "worker_math",
            "worker_general",
            "worker_summarize",
        ]

        # CLI end-to-end verification
        out_json = tmp_path / "replay_report.json"
        rc = replay.main(["--input", str(records_file), "--output", str(out_json), "--strict"])
        assert rc == 0
        cli_report = json.loads(out_json.read_text(encoding="utf-8"))
        assert cli_report["per_role"]["worker_math"]["caller_reask_rate"] == 0.5
        assert "| `worker_math` | 2 |" in cli_report["markdown_table"]


class TestZeroRecordsAndHonesty:
    """Replay reader must never fabricate rates when a role has 0 records."""

    def test_empty_file_reports_unknown_and_none_rates(self, tmp_path):
        empty = tmp_path / "empty.jsonl"
        empty.write_text("", encoding="utf-8")

        report = replay.replay_file(empty)
        assert report["validation"]["valid"] is True
        assert report["totals"]["n_calls"] == 0
        assert report["totals"]["truncation_rate"] is None
        assert report["totals"]["mean_delivered_fraction_of_4000_cap"] is None
        assert report["totals"]["role_context_need_rate"] is None
        assert report["totals"]["caller_reask_rate"] is None

        for role in replay.CORE_RI25_ROLES:
            row = report["per_role"][role]
            assert row["n_calls"] == 0
            assert row["truncation_rate"] is None
            assert row["mean_delivered_fraction_of_4000_cap"] is None
            assert row["role_context_need_rate"] is None
            assert row["caller_reask_rate"] is None
            assert row["success_rate"] is None
            assert row["reask_linkages"] == []
            assert row["fold_candidate_status"] == "UNKNOWN"
            assert "zero_records_observed" in row["fold_signal_reasons"]
            assert f"| `{role}` | 0 | UNKNOWN |" in report["markdown_table"]

    def test_non_core_role_only_preserves_unknown_for_core_roles(self, monkeypatch, tmp_path):
        records_file = tmp_path / "coder_only.jsonl"
        monkeypatch.setenv(RECORDS_PATH_ENV, str(records_file))
        monkeypatch.setenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", "1")
        reset_features()

        mock_llm = Mock()
        mock_llm.llm_call = Mock(return_value="def f(): return 1")
        repl = REPLEnvironment(
            context="x" * 800,
            llm_primitives=mock_llm,
            role="architect_general",
            task_id="coder-only-1",
        )
        repl.execute("delegate('implement f', to='coder_escalation')")

        report = replay.replay_file(records_file)
        assert report["validation"]["valid"] is True
        for core_role in replay.CORE_RI25_ROLES:
            assert report["per_role"][core_role]["n_calls"] == 0
            assert report["per_role"][core_role]["fold_candidate_status"] == "UNKNOWN"
        coder = report["per_role"]["coder_escalation"]
        assert coder["is_core_ri25_role"] is False
        assert coder["n_calls"] == 1
        assert coder["mean_delivered_fraction_of_4000_cap"] == 0.2


class TestErrorsCrossRoleEscalationSchemaAndParallel:
    """Verify error capture, cross-role re-ask, escalation follow-up, persona/schema, and parallel."""

    def test_error_then_cross_role_reask_and_escalation_followup(self, monkeypatch, tmp_path):
        records_file = tmp_path / "cross_role.jsonl"
        monkeypatch.setenv(RECORDS_PATH_ENV, str(records_file))
        monkeypatch.setenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", "1")
        reset_features()

        mock_llm = Mock()
        mock_llm.llm_call = Mock(
            side_effect=[
                RuntimeError("worker timeout"),
                "def solve_recurrence(): return 42",
                "Short partial summary",
            ]
        )
        repl = REPLEnvironment(
            context="Problem context",
            llm_primitives=mock_llm,
            role="frontdoor",
            task_id="cross-role-1",
        )
        # 1) worker_math errors
        r1 = repl.execute(
            "out1 = delegate('Solve the linear recurrence relation for n=20', to='worker_math')"
        )
        # 2) caller re-asks coder_escalation the same question after failure
        r2 = repl.execute(
            "out2 = delegate('Retry solving the linear recurrence relation for n=20 in Python', to='coder_escalation', reason='prior worker failed')"
        )
        # 3) caller delegates to worker_summarize, then escalates
        r3 = repl.execute("out3 = delegate('Summarize findings', to='worker_summarize')")
        r4 = repl.execute("escalate('Summary missed edge cases', 'architect_general')")
        assert r1.error is None
        assert r2.error is None
        assert r3.error is None
        assert r4.error is None

        report = replay.replay_file(records_file)
        assert report["validation"]["valid"] is True

        wm = report["per_role"]["worker_math"]
        assert wm["n_calls"] == 1
        assert wm["n_error"] == 1
        assert wm["success_rate"] == 0.0
        assert wm["caller_reask_rate"] == 1.0
        assert wm["reask_linkages"][0]["kind"] == "reask_cross_role"
        assert wm["reask_linkages"][0]["followup_target_role"] == "coder_escalation"

        ws = report["per_role"]["worker_summarize"]
        assert ws["n_calls"] == 1
        assert ws["n_caller_escalations_after"] == 1
        assert ws["caller_reask_rate"] == 1.0
        assert ws["reask_linkages"][0]["kind"] == "caller_escalated_after_delegate"
        assert ws["reask_linkages"][0]["followup_record_type"] == "caller_followup"

        assert report["role_transitions"] == {
            "coder_escalation -> worker_summarize": 1,
            "worker_math -> coder_escalation": 1,
        }

    def test_persona_and_schema_populate_role_context_signals(self, monkeypatch, tmp_path):
        records_file = tmp_path / "signals.jsonl"
        monkeypatch.setenv(RECORDS_PATH_ENV, str(records_file))
        monkeypatch.setenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", "1")
        reset_features()

        mock_llm = Mock()
        mock_llm.llm_call = Mock(side_effect=["Proof complete", '{"value": 7}'])
        repl = REPLEnvironment(
            context="short ctx",
            llm_primitives=mock_llm,
            role="frontdoor",
            task_id="signals-1",
        )
        repl._delegate("Prove lemma 1", to="worker_math", persona="formal_verifier")
        repl._delegate(
            "Return value",
            to="worker_general",
            schema={
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
            },
        )

        report = replay.replay_file(records_file)
        assert report["validation"]["valid"] is True
        wm = report["per_role"]["worker_math"]
        assert wm["role_context_need_rate"] == 1.0
        assert wm["role_context_signal_counts"]["persona_overlay"] == 1

        wg = report["per_role"]["worker_general"]
        assert wg["role_context_need_rate"] == 1.0
        assert wg["role_context_signal_counts"]["schema_contract"] == 1

    def test_parallel_delegation_captures_items_without_false_sibling_reasks(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr("src.concurrency.is_small_worker_role", lambda _role: True)
        records_file = tmp_path / "parallel.jsonl"
        monkeypatch.setenv(RECORDS_PATH_ENV, str(records_file))
        monkeypatch.setenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", "1")
        reset_features()

        mock_llm = Mock()
        mock_llm.llm_call = Mock(side_effect=lambda prompt, **_kw: f"ok:{len(prompt)}")
        repl = REPLEnvironment(
            context="P" * 400,
            llm_primitives=mock_llm,
            role="architect_general",
            task_id="parallel-1",
        )
        results = repl._delegate(
            "Process files: [alpha.py, beta.py, gamma.py]",
            to="worker_general",
            parallel=True,
            reason="fanout",
        )
        assert len(results) == 3

        rows = [
            json.loads(line)
            for line in records_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == 3
        assert {r["parallel_group_id"] for r in rows} != {None}
        assert len({r["parallel_group_id"] for r in rows}) == 1
        assert [r["call_seq_in_session"] for r in rows] == [1, 2, 3]
        assert all(r["parallel"] is True for r in rows)
        assert all(r["caller_followup_event"] is None for r in rows)

        report = replay.replay_file(records_file)
        assert report["validation"]["valid"] is True
        wg = report["per_role"]["worker_general"]
        assert wg["n_calls"] == 3
        assert wg["caller_reask_rate"] == 0.0
        assert wg["role_context_need_rate"] == 1.0
        assert wg["role_context_signal_counts"]["parallel_isolation"] == 3


class TestValidationAndFailSafeTelemetry:
    """Replay catches corrupted records; capture write failures never break delegate()."""

    def test_replay_detects_hash_tamper_dangling_link_and_bad_json(self, monkeypatch, tmp_path):
        records_file = tmp_path / "corrupt.jsonl"
        monkeypatch.setenv(RECORDS_PATH_ENV, str(records_file))
        monkeypatch.setenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", "1")
        reset_features()

        mock_llm = Mock()
        mock_llm.llm_call = Mock(return_value="legitimate answer")
        repl = REPLEnvironment(
            context="ctx",
            llm_primitives=mock_llm,
            role="frontdoor",
            task_id="corrupt-1",
        )
        repl.execute("delegate('compute x', to='worker_math')")

        rec = json.loads(records_file.read_text(encoding="utf-8").strip())
        # Tamper answer_text without updating answer_sha256, and inject dangling parent_call_id
        rec["answer_text"] = "tampered answer!!"
        rec["parent_call_id"] = "del_nonexistent_parent"
        records_file.write_text(json.dumps(rec) + "\n{not-valid-json\n", encoding="utf-8")

        report = replay.replay_file(records_file)
        assert report["validation"]["valid"] is False
        assert report["validation"]["invalid_lines"] == 1
        assert len(report["validation"]["hash_mismatches"]) == 1
        assert len(report["validation"]["dangling_parent_call_ids"]) == 1
        assert replay.main(["--input", str(records_file), "--strict"]) == 2

    def test_unwritable_records_path_never_breaks_delegate(self, monkeypatch, tmp_path):
        # Point RECORDS_PATH_ENV to an existing directory so open(..., "a") raises IsADirectoryError
        bad_target = tmp_path / "dir_not_file"
        bad_target.mkdir()
        monkeypatch.setenv(RECORDS_PATH_ENV, str(bad_target))
        monkeypatch.setenv("ORCHESTRATOR_RI25_DELEGATION_RECORD_CAPTURE", "1")
        reset_features()

        mock_llm = Mock()
        mock_llm.llm_call = Mock(return_value="safe worker result")
        repl = REPLEnvironment(
            context="ctx",
            llm_primitives=mock_llm,
            role="frontdoor",
            task_id="failsafe-1",
        )
        out = repl._delegate("do work", to="worker_general")
        assert out == "safe worker result"
