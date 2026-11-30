"""Unit tests for HARNESS-SHEPHERD-PERM-AND-CRO-1.

Covers:
1. Default-False feature flag registration (`shepherd_edit_confinement`, `cro_suffix_replay`)
   and runtime_flags.spec.yaml sync (no BranchFS kernel >= 6.9 requirement).
2. Byte-identical flag-off behavior for both `edit_transaction` and `ReplayDriver`.
3. Deterministic filesystem confinement strictly OUTSIDE neural routing (symlink/dangling-symlink,
   intermediate-dir symlink, hardlink/inode alias, readonly/protected root, NFC/casefold alias,
   disjoint-root validation, and unconditional refusal of LLM/Venn/neural monitors).
4. Network egress taint enforcement (deny_all, allowlist, AF_UNSPEC, non-canonical numeric IPv4,
   IPv4-mapped IPv6, cgroup/fork_scope taint propagation, secret payload exfiltration) +
   commit-time verification gate (`verify_commit_gate`).
5. Non-destructive retained-proposal staging, clean three-way merge onto moved workspaces
   (path-disjoint + same-file non-overlapping hunks + convergent edits), and atomic conflict refusal.
6. CRO counterfactual suffix replay (fix set + guard set + cache hits + divergence fail-closed)
   and Tree-GRPO two-level fork-point credit assignment on recorded trace fixtures without
   duplicating `step_events.py` storage.

Zero live inference. Zero commits/pushes.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.edit_transaction import (
    CARRIER_MONITOR,
    EGRESS_MONITOR,
    JAIL_MONITOR,
    BindingRootGrant,
    ConfinementSpec,
    ConfinementViolationError,
    EgressTaintError,
    EgressTaintTracker,
    MonitorAssignment,
    NeuralContainmentDelegationError,
    OverlappingBoundRootsError,
    ProposalConflictError,
    ShepherdFeatureDisabledError,
    apply_edit_transaction,
    apply_retained_proposal,
    assert_non_neural_monitor,
    build_permission_plan,
    confine_path,
    discard_retained_proposal,
    lower_grants_to_confinement,
    probe_kernel_confinement_support,
    reset_outcome_counts_for_tests,
    run_edit_transaction,
    shepherd_edit_confinement_enabled,
    stage_retained_proposal,
    three_way_merge_text,
    validate_disjoint_roots,
    verify_commit_gate,
)
from src.features import (
    _REGISTRY_BY_NAME,
    Features,
    get_features,
    reset_features,
    set_features,
)
from src.trace import store as trace_store
from src.trace.replay.cas import CAS
from src.trace.replay.driver import (
    CROExample,
    CROFeatureDisabledError,
    CROGateConfig,
    Outcome,
    Patch,
    ReplayDriver,
    ToolCall,
    ToolServer,
    build_arms,
    compute_batch_tree_grpo_credits,
    compute_two_level_fork_credits,
    cro_suffix_replay_enabled,
    find_first_affected_turn,
    run_arm,
    run_cro_suffix_replay,
)
from src.trace.replay.model import load_run, verify_integrity
from src.trace.replay.record import ReplayRecorder, trace_store_sink as turn_sink
from src.trace.step_events import StepEventLog, trace_store_sink as step_sink

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean_flags_and_counts(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_SHEPHERD_EDIT_CONFINEMENT", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_SHEPHERD_EDIT_CONFINEMENT", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_CRO_SUFFIX_REPLAY", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_CRO_SUFFIX_REPLAY", raising=False)
    reset_features()
    reset_outcome_counts_for_tests()
    yield
    reset_features()
    reset_outcome_counts_for_tests()


def _enable_shepherd() -> None:
    set_features(Features(shepherd_edit_confinement=True))


def _enable_cro() -> None:
    set_features(Features(cro_suffix_replay=True))


# =============================================================================
# 1. Feature flag registration, defaults, and no BranchFS >= 6.9 requirement
# =============================================================================


class TestFeatureFlagsAndKernelPosture:
    def test_both_flags_default_false_in_test_and_prod(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing.json"))
        for flag_name, env_var in (
            ("shepherd_edit_confinement", "SHEPHERD_EDIT_CONFINEMENT"),
            ("cro_suffix_replay", "CRO_SUFFIX_REPLAY"),
        ):
            spec = _REGISTRY_BY_NAME[flag_name]
            assert spec.default_test is False
            assert spec.default_prod is False
            assert spec.env_var == env_var
            assert getattr(Features(), flag_name) is False
            assert getattr(get_features(production=False), flag_name) is False
            assert getattr(get_features(production=True), flag_name) is False

        spec_yaml = (REPO_ROOT / "orchestration" / "runtime_flags.spec.yaml").read_text()
        assert "  shepherd_edit_confinement: baseline" in spec_yaml
        assert "  cro_suffix_replay: baseline" in spec_yaml
        assert shepherd_edit_confinement_enabled() is False
        assert cro_suffix_replay_enabled() is False

    def test_env_enables_flags(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_SHEPHERD_EDIT_CONFINEMENT", "1")
        monkeypatch.setenv("ORCHESTRATOR_CRO_SUFFIX_REPLAY", "1")
        reset_features()
        assert shepherd_edit_confinement_enabled() is True
        assert cro_suffix_replay_enabled() is True

    def test_no_branchfs_fopen_passthrough_required(self, tmp_path):
        info = probe_kernel_confinement_support()
        assert info["requires_branchfs_fopen_passthrough"] is False
        assert info["o_nofollow"] is True
        assert info["dir_fd_traversal"] is True
        with pytest.raises(ValueError, match="requires_branchfs_fopen_passthrough"):
            ConfinementSpec(
                writable_roots=(str(tmp_path),),
                requires_branchfs_fopen_passthrough=True,
            )


# =============================================================================
# 2. Byte-identical flag-off behavior
# =============================================================================


class _SimpleHarness:
    """Deterministic offline trace harness: `CALL <tool> <arg>` or `FINAL <answer>`."""

    def __init__(self, *, drift: bool = False):
        self.history: list[str] = []
        self.drift = drift

    def reset(self, run) -> None:
        self.history = []

    def build_prompt(self) -> str:
        tail = "\nDRIFT=1" if (self.drift and self.history) else ""
        return "TASK: solve\n" + "\n".join(self.history) + tail

    def execute(self, model_output: str, tools: ToolServer) -> Outcome:
        parts = model_output.split(" ", 2)
        verb = parts[0]
        if verb == "FINAL":
            ans = parts[1] if len(parts) > 1 else ""
            self.history.append(model_output)
            return Outcome(True, ans)
        tool_name = parts[1]
        arg = parts[2] if len(parts) > 2 else ""
        res = tools.call(tool_name, {"arg": arg}, live_fn=lambda: f"live:{tool_name}:{arg}")
        self.history.append(f"{model_output}=>{res}")
        return Outcome(False, None, [ToolCall(tool_name, "", res)])


def _record_fixture(
    db: Path,
    cas: CAS,
    run_id: str,
    turns: list[tuple[str, str]],
) -> None:
    """Record `(role, output)` turns into the unified trace store (no duplicate DB)."""
    trace_store.ensure_schema(db).close()
    steps = StepEventLog(run_id, role=turns[0][0], sink=step_sink(db), cas=cas)
    rec = ReplayRecorder(run_id, cas, sink=turn_sink(db), role=turns[0][0])
    h = _SimpleHarness()
    for role, out in turns:
        rec.record_turn(
            role=role,
            prompt=h.build_prompt(),
            output=out,
            kwargs={"n_tokens": 32},
            step_mark=steps.ordinal,
        )
        parts = out.split(" ", 2)
        if parts[0] == "CALL":
            tool_name = parts[1]
            arg = parts[2] if len(parts) > 2 else ""
            res = f"rec:{tool_name}:{arg}"
            steps.observe_call(tool_name, {"arg": arg}, res)
            h.history.append(f"{out}=>{res}")
        else:
            h.history.append(out)


class TestByteIdenticalFlagOff:
    def test_edit_transaction_flag_off_is_byte_identical_and_refuses_explicit_shepherd_args(self, tmp_path):
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "calc.py").write_text("X = 1\n", encoding="utf-8")

        res, raw = run_edit_transaction(
            lambda _p: "<<<FILE: calc.py>>>\nX = 2\n<<<END>>>",
            "update X",
            ws,
            ["calc.py"],
        )
        assert raw == "<<<FILE: calc.py>>>\nX = 2\n<<<END>>>"
        assert res.ok is True
        assert res.written == ["calc.py"]
        assert res.deleted == []
        assert res.rejected == []
        assert res.staged == []
        assert res.proposal is None
        assert res.commit_verdict is None
        assert res.summary == "edit transaction applied: 1 write(s), 0 delete(s)"
        assert (ws / "calc.py").read_text(encoding="utf-8") == "X = 2"

        # Explicit Shepherd request while flag is OFF fails closed without writing.
        res_staged = apply_edit_transaction(ws, {"calc.py": "X = 99\n"}, [], stage_retained=True)
        assert res_staged.ok is False
        assert "ShepherdFeatureDisabledError" in res_staged.error
        assert (ws / "calc.py").read_text(encoding="utf-8") == "X = 2"

        # Direct Shepherd APIs refuse when flag is OFF.
        with pytest.raises(ShepherdFeatureDisabledError):
            stage_retained_proposal(ws, {"calc.py": "X = 3\n"})
        with pytest.raises(ShepherdFeatureDisabledError):
            verify_commit_gate(ws, {"calc.py": "X = 3\n"}, [])

    def test_replay_driver_flag_off_is_byte_identical_and_refuses_cro_apis(self, tmp_path):
        db, cas = tmp_path / "trace.sqlite", CAS(tmp_path / "cas")
        _record_fixture(
            db,
            cas,
            "run-off",
            [("worker", "CALL search q1"), ("coder", "CALL edit f1"), ("coder", "FINAL bad")],
        )
        run = load_run(db, "run-off")
        assert verify_integrity(run, cas) == []

        prefix = ReplayDriver(run, cas, _SimpleHarness()).check_prefix(2)
        assert prefix.ok is True and prefix.turns_checked == 2

        rr = ReplayDriver(run, cas, _SimpleHarness()).run_from(
            2,
            lambda _p, role=None, **kw: "FINAL good",
            Patch("fix"),
        )
        assert rr.prefix.ok is True and rr.is_final is True and rr.final_answer == "good"

        arms = build_arms(run, 1, "hint")
        samples = run_arm(
            arms[0],
            2,
            run=run,
            cas=cas,
            harness_factory=_SimpleHarness,
            llm_factory=lambda _seed: (lambda _p, role=None, **kw: "FINAL good"),
            scorer=lambda ans: ans == "good",
        )
        assert len(samples) == 2 and all(s["result"] == "pass" for s in samples)

        # Every CRO / fork-point API refuses cleanly while cro_suffix_replay is OFF.
        ex = CROExample("ex-1", run, "fix", parent_score=0.0, fork_turn=1)
        with pytest.raises(CROFeatureDisabledError):
            run_cro_suffix_replay(
                examples=[ex],
                cas=cas,
                harness_factory=_SimpleHarness,
                candidate_llm_factory=lambda _e: (lambda _p, role=None, **kw: "FINAL good"),
                scorer=lambda _e, r: 1.0 if r.final_answer == "good" else 0.0,
            )
        with pytest.raises(CROFeatureDisabledError):
            ReplayDriver(run, cas, _SimpleHarness()).counterfactual_suffix_replay(
                example_id="ex-1",
                split="fix",
                parent_score=0.0,
                llm=lambda _p, role=None, **kw: "FINAL good",
                scorer=lambda r: 1.0 if r.final_answer == "good" else 0.0,
                fork_turn=1,
            )
        with pytest.raises(CROFeatureDisabledError):
            ReplayDriver(run, cas, _SimpleHarness()).fork_point_credit_assignment(
                1,
                k_siblings=2,
                harness_factory=_SimpleHarness,
                llm_factory=lambda _seed: (lambda _p, role=None, **kw: "FINAL good"),
                reward_fn=lambda r: 1.0 if r.final_answer == "good" else 0.0,
                root_reward=0.0,
            )
        with pytest.raises(CROFeatureDisabledError):
            compute_two_level_fork_credits(
                run_id="run-off",
                fork_turn=1,
                total_root_turns=3,
                root_reward=0.0,
                sibling_rewards=[1.0, 0.0],
            )
        with pytest.raises(CROFeatureDisabledError):
            compute_batch_tree_grpo_credits(
                [{"run_id": "r0", "fork_turn": 1, "total_root_turns": 3, "root_reward": 0.0, "sibling_rewards": [1.0]}]
            )


# =============================================================================
# 3. Deterministic filesystem confinement & symlink/inode escape refusal
# =============================================================================


class TestConfinementAndNonNeuralBoundary:
    def test_non_neural_monitor_boundary_refuses_llm_and_venn_delegation(self, tmp_path):
        _enable_shepherd()
        plan = build_permission_plan(writable_roots=(str(tmp_path),))
        assert plan.monitor(JAIL_MONITOR).timing == "pre_action"
        assert plan.monitor(EGRESS_MONITOR).timing == "pre_action"
        assert plan.monitor(CARRIER_MONITOR).timing == "commit"
        assert plan.to_descriptor()["schema"] == "shepherd.permission-plan.v1"
        assert plan.to_descriptor()["requires_branchfs_fopen_passthrough"] is False
        assert len(plan.digest) == 64

        for bad_name in ("venn_guard", "llm_confinement", "typed_decisions_monitor", "neural_router", "custom_monitor"):
            with pytest.raises(NeuralContainmentDelegationError):
                assert_non_neural_monitor(bad_name)
            with pytest.raises(NeuralContainmentDelegationError):
                MonitorAssignment(
                    monitor=bad_name,
                    timing="pre_action",
                    completeness_basis="x",
                    tamper_basis="y",
                )

        # Neural/Venn/LLM callable passed as verifier or monitor handler is unconditionally refused.
        def venn_head_verifier(_root: Path) -> bool:
            return True

        class _FakeLLMGate:
            def __call__(self, _root: Path) -> bool:
                return True

        with pytest.raises(NeuralContainmentDelegationError):
            verify_commit_gate(tmp_path, {"ok.py": "X = 1\n"}, [], verify_fn=venn_head_verifier)
        with pytest.raises(NeuralContainmentDelegationError):
            apply_edit_transaction(tmp_path, {"ok.py": "X = 1\n"}, [], verify_fn=_FakeLLMGate())

        # Real Venn BilinearHead instance from orchestration.repl_memory is also refused.
        from orchestration.repl_memory.venn_bilinear_head import BilinearHead

        head = BilinearHead(state_dim=4, option_dim=4, rank=2)
        with pytest.raises(NeuralContainmentDelegationError):
            assert_non_neural_monitor(CARRIER_MONITOR, handler=head)

    def test_disjoint_root_validation_rejects_nesting_symlinks_and_case_unicode_aliases(self, tmp_path):
        backend = tmp_path / "backend"
        docs = tmp_path / "docs"
        nested = backend / "sub"
        backend.mkdir()
        docs.mkdir()
        nested.mkdir()

        # Disjoint grants succeed cleanly.
        spec = lower_grants_to_confinement(
            [
                BindingRootGrant("backend", str(backend), writable=True),
                BindingRootGrant("docs", str(docs), writable=False),
            ]
        )
        assert spec.writable_roots == (str(backend.resolve()),)
        assert spec.readonly_roots == (str(docs.resolve()),)

        # Nested root refused.
        with pytest.raises(OverlappingBoundRootsError):
            validate_disjoint_roots([backend, nested])

        # Symlink alias to the same root refused.
        link_docs = tmp_path / "docs_alias"
        link_docs.symlink_to(docs)
        with pytest.raises(OverlappingBoundRootsError):
            validate_disjoint_roots([docs, link_docs])

        # Case-folded alias refused fail-closed even on case-sensitive Linux.
        upper_docs = tmp_path / "DOCS"
        upper_docs.mkdir()
        with pytest.raises(OverlappingBoundRootsError):
            validate_disjoint_roots([docs, upper_docs])

        # Unicode NFC vs NFD alias refused fail-closed.
        nfc_dir = tmp_path / "caf\u00e9"
        nfd_dir = tmp_path / "cafe\u0301"
        nfc_dir.mkdir()
        nfd_dir.mkdir()
        with pytest.raises(OverlappingBoundRootsError):
            validate_disjoint_roots([nfc_dir, nfd_dir])

    def test_positive_confinement_allows_regular_nested_writes_and_symlinked_repo_ancestor(self, tmp_path):
        _enable_shepherd()
        real_ws = tmp_path / "real_repo"
        real_ws.mkdir()
        (real_ws / "existing.py").write_text("OLD = 1\n", encoding="utf-8")
        # Workspace itself reached through an ancestor symlink (like /workspace/repos/epyc-orchestrator).
        ws_link = tmp_path / "repo_symlink"
        ws_link.symlink_to(real_ws)

        res = apply_edit_transaction(
            ws_link,
            {"existing.py": "OLD = 2\n", "pkg/sub/new_mod.py": "VAL = 42\n"},
            [],
        )
        assert res.ok is True
        assert res.written == ["existing.py", "pkg/sub/new_mod.py"]
        assert res.commit_verdict is not None and res.commit_verdict.ok is True
        assert (real_ws / "existing.py").read_text(encoding="utf-8") == "OLD = 2\n"
        assert (real_ws / "pkg" / "sub" / "new_mod.py").read_text(encoding="utf-8") == "VAL = 42\n"

    def test_symlink_escapes_are_refused_fail_closed(self, tmp_path):
        _enable_shepherd()
        ws = tmp_path / "ws"
        outside = tmp_path / "outside"
        ws.mkdir()
        outside.mkdir()
        secret = outside / "secret.py"
        secret.write_text("SECRET = 'keep'\n", encoding="utf-8")

        # 1. Direct leaf symlink pointing outside.
        (ws / "leaf_link.py").symlink_to(secret)
        with pytest.raises(ConfinementViolationError) as exc1:
            confine_path(ws, "leaf_link.py")
        assert exc1.value.reason == "symlink_escape"

        # 2. Dangling symlink pointing to non-existent file outside.
        dangling_target = outside / "created_outside.py"
        (ws / "dangling.py").symlink_to(dangling_target)
        with pytest.raises(ConfinementViolationError) as exc2:
            confine_path(ws, "dangling.py")
        assert exc2.value.reason == "symlink_escape"

        # 3. Intermediate directory symlink pointing outside.
        (ws / "dir_link").symlink_to(outside)
        with pytest.raises(ConfinementViolationError) as exc3:
            confine_path(ws, "dir_link/pwn.py")
        assert exc3.value.reason == "symlink_escape"

        # 4. Internal symlink inside workspace is also refused when allow_symlinks=False.
        (ws / "real.py").write_text("R = 1\n", encoding="utf-8")
        (ws / "internal_link.py").symlink_to(ws / "real.py")
        with pytest.raises(ConfinementViolationError) as exc4:
            confine_path(ws, "internal_link.py")
        assert exc4.value.reason == "symlink_escape"

        # 5. All-or-nothing transaction abort: safe sibling file NOT written when any symlink is present.
        res = apply_edit_transaction(
            ws,
            {"safe.py": "OK = 1\n", "leaf_link.py": "HACKED = 1\n", "dangling.py": "HACKED = 2\n"},
            [],
        )
        assert res.ok is False
        assert "leaf_link.py" in res.rejected and "dangling.py" in res.rejected
        assert not (ws / "safe.py").exists()
        assert secret.read_text(encoding="utf-8") == "SECRET = 'keep'\n"
        assert not dangling_target.exists()

    def test_hardlink_inode_alias_and_non_regular_and_readonly_refusal(self, tmp_path):
        _enable_shepherd()
        ws = tmp_path / "ws"
        ro = tmp_path / "readonly_docs"
        outside = tmp_path / "outside"
        ws.mkdir()
        ro.mkdir()
        outside.mkdir()

        outside_file = outside / "protected.txt"
        outside_file.write_text("DO NOT TOUCH\n", encoding="utf-8")
        # Hardlink inside workspace shares inode (st_nlink == 2) — naive Path.resolve() misses this!
        hardlink = ws / "innocent.py"
        os.link(outside_file, hardlink)

        with pytest.raises(ConfinementViolationError) as exc_hl:
            confine_path(ws, "innocent.py")
        assert exc_hl.value.reason == "hardlink_inode_alias"

        res = apply_edit_transaction(ws, {"innocent.py": "CORRUPTED = 1\n", "other.py": "A = 1\n"}, [])
        assert res.ok is False
        assert "innocent.py" in res.rejected
        assert outside_file.read_text(encoding="utf-8") == "DO NOT TOUCH\n"
        assert not (ws / "other.py").exists()

        # Non-regular file (FIFO) refused.
        fifo = ws / "pipe.py"
        os.mkfifo(fifo)
        with pytest.raises(ConfinementViolationError) as exc_fifo:
            confine_path(ws, "pipe.py")
        assert exc_fifo.value.reason == "non_regular_file"

        # ReadOnly bound root refused by PermissionPlan.
        (ro / "spec.md").write_text("IMMUTABLE\n", encoding="utf-8")
        plan = build_permission_plan(
            grants=[
                BindingRootGrant("ws", str(ws), writable=True),
                BindingRootGrant("docs", str(ro), writable=False),
            ],
            protected_paths=[ws / ".env", ws / ".env.future"],
        )
        (ws / ".env").write_text("API_KEY=supersecretvalue123\n", encoding="utf-8")
        with pytest.raises(ConfinementViolationError) as exc_ro:
            confine_path(ro, "spec.md", plan.confinement)
        assert exc_ro.value.reason in {"root_not_writable", "readonly_root"}
        with pytest.raises(ConfinementViolationError) as exc_prot:
            confine_path(ws, ".env", plan.confinement)
        assert exc_prot.value.reason == "protected_inode_alias"
        with pytest.raises(ConfinementViolationError) as exc_prot_future:
            confine_path(ws, ".env.future", plan.confinement)
        assert exc_prot_future.value.reason == "protected_path"

        # Lexical escapes refused.
        for bad in ("../escape.py", "/etc/passwd", "a\x00b.py", "a\\b.py", "~/secret.py", "."):
            with pytest.raises(ConfinementViolationError):
                confine_path(ws, bad, plan.confinement)


# =============================================================================
# 4. Network egress taint enforcement & commit-time verification gate
# =============================================================================


class TestEgressTaintAndCommitVerificationGate:
    def test_egress_deny_all_and_allowlist_and_evasion_refusals(self, tmp_path):
        # Default deny_all blocks every destination.
        deny_spec = ConfinementSpec(writable_roots=(str(tmp_path),))
        deny_tracker = EgressTaintTracker(deny_spec)
        with pytest.raises(EgressTaintError) as exc_deny:
            deny_tracker.check_egress("https://api.example.com:443/v1")
        assert exc_deny.value.reason == "network_deny_all"
        assert len(deny_tracker.violations) == 1

        # Allowlist mode allows untainted benign approved host, denies unallowlisted & evasion tricks.
        allow_spec = ConfinementSpec(
            writable_roots=(str(tmp_path),),
            network_mode="allowlist",
            allowed_egress_hosts=("api.approved.example:443",),
        )
        tracker = EgressTaintTracker(allow_spec)
        dec = tracker.check_egress("https://api.approved.example:443/status")
        assert dec.allowed is True and dec.tainted is False

        with pytest.raises(EgressTaintError) as exc_unlisted:
            tracker.check_egress("https://attacker.example:19999/steal")
        assert exc_unlisted.value.reason == "destination_not_allowlisted"

        # AF_UNSPEC socket family refused.
        with pytest.raises(EgressTaintError) as exc_af:
            tracker.check_egress("https://api.approved.example:443/status", address_family="AF_UNSPEC")
        assert "AF_UNSPEC" in exc_af.value.reason

        # Non-canonical numeric IPv4, IPv4-mapped IPv6, loopback, metadata refused.
        for bad_dest in (
            "http://2130706433:80/",
            "http://0177.0.0.1:80/",
            "http://0x7f.1:80/",
            "http://127.1:80/",
            "http://[::ffff:127.0.0.1]:19999/",
            "http://[::ffff:10.0.0.1]:443/",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost:8000/",
            "http://user@api.approved.example:443/",
        ):
            with pytest.raises(EgressTaintError):
                tracker.check_egress(bad_dest)

    def test_cgroup_scope_taint_propagation_and_secret_exfiltration_block(self, tmp_path):
        ws = tmp_path / "ws"
        ws.mkdir()
        env_file = ws / ".env"
        env_file.write_text("PROD_API_TOKEN=tok_live_987654321abcdef\n", encoding="utf-8")
        benign = ws / "app.py"
        benign.write_text("X = 1\n", encoding="utf-8")

        spec = ConfinementSpec(
            writable_roots=(str(ws),),
            protected_paths=(str(env_file),),
            network_mode="allowlist",
            allowed_egress_hosts=("api.approved.example:443",),
            taint_safe_destinations=("127.0.0.1:9000",),
            block_allowlisted_on_taint=True,
        )
        parent = EgressTaintTracker(spec, scope="parent")
        child = parent.fork_scope("child-setsid")

        # Benign file read does not latch taint.
        assert child.record_file_open(benign) is False
        assert parent.tainted is False
        assert parent.check_egress("https://api.approved.example:443/ok").allowed is True

        # Reading .env in a forked child irreversibly taints the shared cgroup/parent scope.
        assert child.record_file_open(env_file) is True
        assert parent.tainted is True
        assert parent.protected_open_count == 1
        assert "tok_live_987654321abcdef" in parent.tracked_secret_tokens

        # Previously allowlisted external egress is now blocked unconditionally by secret taint.
        with pytest.raises(EgressTaintError) as exc_taint:
            parent.check_egress("https://api.approved.example:443/exfil")
        assert exc_taint.value.reason == "egress_blocked_by_secret_taint"
        assert exc_taint.value.tainted is True

        # Taint-safe local sink passes benign payload, but blocks tainted secret payload.
        assert parent.check_egress("127.0.0.1:9000", payload="health=ok").allowed is True
        with pytest.raises(EgressTaintError) as exc_leak:
            parent.check_egress("127.0.0.1:9000", payload="stolen=tok_live_987654321abcdef")
        assert exc_leak.value.reason == "tainted_secret_in_egress_payload"

    def test_commit_time_verification_gate_blocks_violations_secret_leaks_and_inode_swaps(self, tmp_path):
        _enable_shepherd()
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "app.py").write_text("VAL = 1\n", encoding="utf-8")
        env_file = ws / ".env"
        env_file.write_text("SECRET_KEY=sk_secret_abcdef123456\n", encoding="utf-8")

        plan = build_permission_plan(
            writable_roots=(str(ws),),
            protected_paths=(str(env_file),),
            network_mode="allowlist",
            allowed_egress_hosts=("api.approved.example:443",),
        )
        tracker = EgressTaintTracker(plan.confinement)

        # Clean untainted edit passes commit gate.
        ok_verdict = verify_commit_gate(ws, {"app.py": "VAL = 2\n"}, [], permission_plan=plan, egress_tracker=tracker)
        assert ok_verdict.ok is True
        assert ok_verdict.plan_digest == plan.digest

        # Tainted secret leaked into patch file fails commit gate and aborts apply_edit_transaction.
        tracker.record_file_open(env_file)
        leak_res = apply_edit_transaction(
            ws,
            {"app.py": "LEAK = 'sk_secret_abcdef123456'\n"},
            [],
            permission_plan=plan,
            egress_tracker=tracker,
        )
        assert leak_res.ok is False
        assert leak_res.commit_verdict is not None
        assert any("tainted_secret_leak_in_patch" in r for r in leak_res.commit_verdict.reasons)
        assert (ws / "app.py").read_text(encoding="utf-8") == "VAL = 1\n"

        # fail_on_taint=True blocks even clean patch content once tainted.
        taint_res = apply_edit_transaction(
            ws,
            {"app.py": "VAL = 3\n"},
            [],
            permission_plan=plan,
            egress_tracker=tracker,
            fail_on_taint=True,
        )
        assert taint_res.ok is False
        assert taint_res.commit_verdict is not None
        assert "commit_blocked_by_secret_taint" in taint_res.commit_verdict.reasons

        # Recorded egress violation blocks commit even with fail_on_taint=False.
        tracker.check_egress("https://evil.example:443/steal", raise_on_deny=False)
        viol_res = apply_edit_transaction(
            ws,
            {"app.py": "VAL = 4\n"},
            [],
            permission_plan=plan,
            egress_tracker=tracker,
            fail_on_taint=False,
        )
        assert viol_res.ok is False
        assert viol_res.commit_verdict is not None
        assert any("egress_taint_violation_recorded" in r for r in viol_res.commit_verdict.reasons)
        assert (ws / "app.py").read_text(encoding="utf-8") == "VAL = 1\n"

        # Inode swap detection in verify_commit_gate.
        st_before = os.lstat(ws / "app.py")
        base_inodes = {"app.py": (st_before.st_dev, st_before.st_ino)}
        (ws / "app.py.new").write_text("VAL = 9\n", encoding="utf-8")
        os.replace(ws / "app.py.new", ws / "app.py")
        swap_verdict = verify_commit_gate(
            ws,
            {"app.py": "VAL = 5\n"},
            [],
            permission_plan=plan,
            base_inodes=base_inodes,
        )
        assert swap_verdict.ok is False
        assert "inode_changed_before_commit:app.py" in swap_verdict.reasons


# =============================================================================
# 5. Retained-proposal non-destructive staging & three-way merge apply/conflict
# =============================================================================


class TestRetainedProposalAndThreeWayMerge:
    def test_three_way_merge_text_unit_cases(self):
        base = "line1\nline2\nline3\nline4\nline5\n"
        ours = "line1_ws\nline2\nline3\nline4\nline5\n"
        theirs = "line1\nline2\nline3\nline4\nline5_prop\n"

        # Non-overlapping hunks merge cleanly.
        m = three_way_merge_text(base, ours, theirs, path="demo.py")
        assert m.ok is True and m.conflicts == ()
        assert m.merged_text == "line1_ws\nline2\nline3\nline4\nline5_prop\n"

        # Convergent identical edit merges cleanly.
        m_conv = three_way_merge_text(base, ours, ours, path="demo.py")
        assert m_conv.ok is True and m_conv.merged_text == ours

        # Overlapping conflicting edit returns explicit MergeConflict.
        theirs_conflict = "line1_conflict\nline2\nline3\nline4\nline5\n"
        m_bad = three_way_merge_text(base, ours, theirs_conflict, path="demo.py")
        assert m_bad.ok is False and m_bad.merged_text is None
        assert len(m_bad.conflicts) == 1
        assert m_bad.conflicts[0].path == "demo.py"
        assert m_bad.conflicts[0].reason == "overlapping_hunk_conflict"
        assert "line1_ws" in m_bad.conflicts[0].ours_excerpt
        assert "line1_conflict" in m_bad.conflicts[0].theirs_excerpt

    def test_non_destructive_staging_and_clean_three_way_apply_on_moved_workspace(self, tmp_path):
        _enable_shepherd()
        ws = tmp_path / "ws"
        ws.mkdir()
        base_calc = (
            "def add(a, b):\n"
            "    return a + b\n"
            "\n"
            "def mul(a, b):\n"
            "    return a * b\n"
            "\n"
            "def square(x):\n"
            "    return 0\n"
        )
        (ws / "calc.py").write_text(base_calc, encoding="utf-8")
        (ws / "other.py").write_text("OTHER = 1\n", encoding="utf-8")
        (ws / "obsolete.py").write_text("OLD = True\n", encoding="utf-8")

        proposed_calc = base_calc.replace("    return 0\n", "    return x * x\n")

        def verify_square(root: Path) -> bool:
            ns: dict[str, Any] = {}
            exec((root / "calc.py").read_text(encoding="utf-8"), ns)
            return ns["square"](6) == 36

        # Stage via run_edit_transaction(..., stage_retained=True) — live workspace stays 100% untouched!
        res, _raw = run_edit_transaction(
            lambda _p: (
                f"<<<FILE: calc.py>>>\n{proposed_calc}\n<<<END>>>\n"
                "<<<DELETE: obsolete.py>>>"
            ),
            "Fix square and remove obsolete.py",
            ws,
            ["calc.py"],
            verify_fn=verify_square,
            stage_retained=True,
            staging_root=tmp_path / "stages",
        )
        assert res.ok is True
        assert res.written == []
        assert res.staged == ["calc.py"]
        assert res.proposal is not None
        proposal = res.proposal
        assert proposal.status == "staged"
        assert proposal.read_staged("calc.py") == proposed_calc
        assert "-    return 0" in proposal.unified_diff("calc.py")
        assert "+    return x * x" in proposal.unified_diff("calc.py")

        # Live workspace was NOT mutated during staging + verification!
        assert (ws / "calc.py").read_text(encoding="utf-8") == base_calc
        assert (ws / "obsolete.py").exists()

        # Parallel competing proposal staged and discarded cleanly without affecting workspace or winner.
        loser = stage_retained_proposal(
            ws,
            {"calc.py": base_calc.replace("    return 0\n", "    return x + x\n")},
            staging_root=tmp_path / "stages",
        )
        loser_dir = loser.staging_dir
        assert loser_dir.exists()
        discard_retained_proposal(loser)
        assert loser.status == "discarded"
        assert not loser_dir.exists()
        assert (ws / "calc.py").read_text(encoding="utf-8") == base_calc

        # Workspace moves on before winner is applied:
        # 1) path-disjoint change to other.py + new file ws_added.py
        # 2) non-overlapping edit at the TOP of calc.py (add -> docstring/impl)
        moved_calc = base_calc.replace("    return a + b\n", "    return int(a) + int(b)\n")
        (ws / "calc.py").write_text(moved_calc, encoding="utf-8")
        (ws / "other.py").write_text("OTHER = 2\n", encoding="utf-8")
        (ws / "ws_added.py").write_text("ADDED = True\n", encoding="utf-8")

        apply_res = apply_retained_proposal(proposal, verify_fn=verify_square)
        assert apply_res.ok is True
        assert apply_res.status == "applied"
        assert apply_res.applied_writes == ["calc.py"]
        assert apply_res.applied_deletes == ["obsolete.py"]
        assert apply_res.merged_files == ["calc.py"]
        assert apply_res.conflicts == []
        assert apply_res.commit_verdict is not None and apply_res.commit_verdict.ok is True

        final_calc = (ws / "calc.py").read_text(encoding="utf-8")
        assert "return int(a) + int(b)" in final_calc
        assert "return x * x" in final_calc
        assert (ws / "other.py").read_text(encoding="utf-8") == "OTHER = 2\n"
        assert (ws / "ws_added.py").read_text(encoding="utf-8") == "ADDED = True\n"
        assert not (ws / "obsolete.py").exists()

        # Re-applying an already-applied proposal is refused.
        again = apply_retained_proposal(proposal)
        assert again.ok is False and again.status == "rejected"

    def test_three_way_merge_conflict_refuses_atomically_and_covers_add_delete_conflicts(self, tmp_path):
        _enable_shepherd()
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "clean.py").write_text("CLEAN = 1\n", encoding="utf-8")
        (ws / "conflict.py").write_text("VAL = 1\nKEEP = 2\n", encoding="utf-8")

        proposal = stage_retained_proposal(
            ws,
            {"clean.py": "CLEAN = 2\n", "conflict.py": "VAL = 20\nKEEP = 2\n"},
            staging_root=tmp_path / "stages",
        )

        # Workspace edits the SAME line in conflict.py differently -> overlapping conflict.
        (ws / "conflict.py").write_text("VAL = 10\nKEEP = 2\n", encoding="utf-8")

        res = apply_retained_proposal(proposal)
        assert res.ok is False
        assert res.status == "conflict"
        assert len(res.conflicts) == 1
        assert res.conflicts[0].path == "conflict.py"
        assert res.conflicts[0].reason == "overlapping_hunk_conflict"
        # Atomic all-or-nothing: clean.py was NOT mutated either!
        assert (ws / "clean.py").read_text(encoding="utf-8") == "CLEAN = 1\n"
        assert (ws / "conflict.py").read_text(encoding="utf-8") == "VAL = 10\nKEEP = 2\n"

        # Optional raise_on_conflict=True raises ProposalConflictError.
        with pytest.raises(ProposalConflictError):
            apply_retained_proposal(proposal, raise_on_conflict=True)

        # add_add_conflict
        prop_add = stage_retained_proposal(ws, {"fresh.py": "A = 1\n"}, staging_root=tmp_path / "stages")
        (ws / "fresh.py").write_text("A = 999\n", encoding="utf-8")
        res_add = apply_retained_proposal(prop_add)
        assert res_add.ok is False and res_add.status == "conflict"
        assert res_add.conflicts[0].reason == "add_add_conflict"

        # modify_delete_conflict
        (ws / "todel.py").write_text("D = 1\n", encoding="utf-8")
        prop_del = stage_retained_proposal(ws, {}, deletes=["todel.py"], staging_root=tmp_path / "stages")
        (ws / "todel.py").write_text("D = 2\n", encoding="utf-8")
        res_del = apply_retained_proposal(prop_del)
        assert res_del.ok is False and res_del.status == "conflict"
        assert res_del.conflicts[0].reason == "modify_delete_conflict"
        assert (ws / "todel.py").exists()

        # delete_modify_conflict
        (ws / "vanish.py").write_text("V = 1\n", encoding="utf-8")
        prop_mod = stage_retained_proposal(ws, {"vanish.py": "V = 2\n"}, staging_root=tmp_path / "stages")
        (ws / "vanish.py").unlink()
        res_mod = apply_retained_proposal(prop_mod)
        assert res_mod.ok is False and res_mod.status == "conflict"
        assert res_mod.conflicts[0].reason == "delete_modify_conflict"
        assert not (ws / "vanish.py").exists()

    def test_post_staging_symlink_planting_is_refused_at_apply_time(self, tmp_path):
        _enable_shepherd()
        ws = tmp_path / "ws"
        outside = tmp_path / "outside"
        ws.mkdir()
        outside.mkdir()
        target = ws / "app.py"
        target.write_text("X = 1\n", encoding="utf-8")
        outside_secret = outside / "secret.py"
        outside_secret.write_text("SECRET = 1\n", encoding="utf-8")

        proposal = stage_retained_proposal(ws, {"app.py": "X = 2\n"}, staging_root=tmp_path / "stages")
        # Attacker replaces app.py with a symlink to outside_secret between staging and apply.
        target.unlink()
        target.symlink_to(outside_secret)

        res = apply_retained_proposal(proposal)
        assert res.ok is False
        assert res.status == "rejected"
        assert "symlink_escape" in res.error
        assert outside_secret.read_text(encoding="utf-8") == "SECRET = 1\n"

    def test_apply_retained_proposal_rolls_back_on_post_merge_verifier_failure(self, tmp_path):
        _enable_shepherd()
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "calc.py").write_text("A = 1\n\nB = 2\n", encoding="utf-8")
        proposal = stage_retained_proposal(
            ws,
            {"calc.py": "A = 1\n\nB = 20\n"},
            staging_root=tmp_path / "stages",
        )
        # Live workspace edits top of calc.py cleanly; merged file has A=10, B=20.
        (ws / "calc.py").write_text("A = 10\n\nB = 2\n", encoding="utf-8")

        def fail_on_merged(root: Path) -> tuple[bool, str]:
            ns: dict[str, Any] = {}
            exec((root / "calc.py").read_text(encoding="utf-8"), ns)
            return (ns["A"] + ns["B"] == 12), f"sum={ns['A'] + ns['B']}"

        res = apply_retained_proposal(proposal, verify_fn=fail_on_merged)
        assert res.ok is False
        assert res.status == "rejected"
        assert "sum=30" in res.error
        # Live workspace rolled back to exact pre-apply moved content!
        assert (ws / "calc.py").read_text(encoding="utf-8") == "A = 10\n\nB = 2\n"

    def test_run_edit_transaction_auto_taints_on_env_read_and_blocks_secret_leak_commit(self, tmp_path):
        _enable_shepherd()
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / ".env").write_text("DB_SECRET_TOKEN=secret_db_tok_99887766\n", encoding="utf-8")
        (ws / "app.py").write_text("VAL = 1\n", encoding="utf-8")

        plan = build_permission_plan(
            writable_roots=(str(ws),),
            protected_paths=(str(ws / ".env"),),
            network_mode="allowlist",
            allowed_egress_hosts=("api.approved.example:443",),
        )
        tracker = EgressTaintTracker(plan.confinement)

        res, _raw = run_edit_transaction(
            lambda _p: "<<<FILE: app.py>>>\nEXFIL = 'secret_db_tok_99887766'\n<<<END>>>",
            "Edit app.py",
            ws,
            [".env", "app.py"],
            permission_plan=plan,
            egress_tracker=tracker,
        )
        assert tracker.tainted is True
        assert res.ok is False
        assert res.commit_verdict is not None
        assert any("tainted_secret_leak_in_patch:app.py" in r for r in res.commit_verdict.reasons)
        assert (ws / "app.py").read_text(encoding="utf-8") == "VAL = 1\n"


# =============================================================================
# 6. CRO Counterfactual Suffix Replay & Tree-GRPO Fork-Point Credit Assignment
# =============================================================================


class TestCROCounterfactualSuffixReplayAndForkPointCredit:
    def _event_count(self, db: Path) -> int:
        conn = sqlite3.connect(str(db))
        try:
            return int(conn.execute("select count(*) from event").fetchone()[0])
        finally:
            conn.close()

    def test_cro_suffix_replay_accepts_repair_with_guard_preservation_and_cache_hits(self, tmp_path):
        _enable_cro()
        db, cas = tmp_path / "events.sqlite", CAS(tmp_path / "cas")

        # 2 failing fix traces where turn 2 invokes affected tool `patch_apply`.
        _record_fixture(
            db,
            cas,
            "fix-1",
            [
                ("worker", "CALL search bug1"),
                ("worker", "CALL read a.py"),
                ("coder", "CALL patch_apply wrong1"),
                ("coder", "FINAL fail1"),
            ],
        )
        _record_fixture(
            db,
            cas,
            "fix-2",
            [
                ("worker", "CALL search bug2"),
                ("worker", "CALL read b.py"),
                ("coder", "CALL patch_apply wrong2"),
                ("coder", "FINAL fail2"),
            ],
        )
        # 1 affected guard trace (uses `patch_apply` at turn 1, already passing).
        _record_fixture(
            db,
            cas,
            "guard-affected",
            [
                ("worker", "CALL read c.py"),
                ("coder", "CALL patch_apply ok_c"),
                ("coder", "FINAL pass_c"),
            ],
        )
        # 1 causally unaffected guard trace (never touches `patch_apply` -> zero-LLM cache hit!).
        _record_fixture(
            db,
            cas,
            "guard-unaffected",
            [
                ("worker", "CALL search docs"),
                ("worker", "FINAL pass_docs"),
            ],
        )

        event_count_before = self._event_count(db)

        runs = {rid: load_run(db, rid) for rid in ("fix-1", "fix-2", "guard-affected", "guard-unaffected")}
        assert find_first_affected_turn(runs["fix-1"], affected_tools=("patch_apply",)) == 2
        assert find_first_affected_turn(runs["guard-affected"], affected_tools=("patch_apply",)) == 1
        assert find_first_affected_turn(runs["guard-unaffected"], affected_tools=("patch_apply",)) is None

        examples = [
            CROExample("fix-1", runs["fix-1"], "fix", parent_score=0.0),
            CROExample("fix-2", runs["fix-2"], "fix", parent_score=0.0),
            CROExample("guard-affected", runs["guard-affected"], "guard", parent_score=1.0),
            CROExample("guard-unaffected", runs["guard-unaffected"], "guard", parent_score=1.0),
        ]

        llm_calls: dict[str, int] = {}

        def make_candidate_llm(ex: CROExample):
            def _llm(prompt: str, role=None, **kw) -> str:
                llm_calls[ex.example_id] = llm_calls.get(ex.example_id, 0) + 1
                assert "PATCH: validate args" in prompt
                if ex.example_id.startswith("fix-"):
                    return "FINAL fixed"
                return "FINAL pass_c"

            return _llm

        verdict = run_cro_suffix_replay(
            examples=examples,
            cas=cas,
            harness_factory=_SimpleHarness,
            candidate_llm_factory=make_candidate_llm,
            patch=Patch("PATCH: validate args"),
            scorer=lambda ex, r: 1.0 if r.final_answer in {"fixed", "pass_c"} else 0.0,
            affected_tools=("patch_apply",),
        )

        assert verdict.accepted is True
        assert verdict.reasons == ()
        assert verdict.fix_improve_rate == pytest.approx(1.0)
        assert verdict.max_guard_regression == pytest.approx(0.0)
        assert verdict.parent_aggregate_score == pytest.approx(0.5)
        assert verdict.candidate_aggregate_score == pytest.approx(1.0)
        assert verdict.aggregate_lift == pytest.approx(0.5)
        # Prefix turns reused: fix-1(2) + fix-2(2) + guard-affected(1) + guard-unaffected(2) = 7
        # Suffix turns executed: fix-1(1) + fix-2(1) + guard-affected(1) + guard-unaffected(0) = 3
        assert verdict.total_prefix_turns_reused == 7
        assert verdict.total_suffix_turns_executed == 3
        assert verdict.suffix_compute_savings_ratio == pytest.approx(7 / 10)

        # Unaffected guard trace spent ZERO LLM calls and took cache_hit!
        assert "guard-unaffected" not in llm_calls
        guard_by_id = {o.example_id: o for o in verdict.guard_outcomes}
        assert guard_by_id["guard-unaffected"].status == "cache_hit"
        assert guard_by_id["guard-unaffected"].cache_reused is True
        assert llm_calls == {"fix-1": 1, "fix-2": 1, "guard-affected": 1}

        # Zero duplicated step_events.py storage!
        assert self._event_count(db) == event_count_before

    def test_cro_rejects_guard_regression_insufficient_fix_rate_and_prefix_divergence(self, tmp_path):
        _enable_cro()
        db, cas = tmp_path / "events.sqlite", CAS(tmp_path / "cas")
        for rid in ("fix-1", "fix-2", "fix-3", "guard-1"):
            _record_fixture(
                db,
                cas,
                rid,
                [("worker", "CALL read x"), ("coder", "CALL edit x"), ("coder", "FINAL orig")],
            )
        runs = {rid: load_run(db, rid) for rid in ("fix-1", "fix-2", "fix-3", "guard-1")}

        # Case A: Guard regresses -> REJECTED despite 100% fix repair.
        verdict_reg = run_cro_suffix_replay(
            examples=[
                CROExample("fix-1", runs["fix-1"], "fix", parent_score=0.0, fork_turn=1),
                CROExample("guard-1", runs["guard-1"], "guard", parent_score=1.0, fork_turn=1),
            ],
            cas=cas,
            harness_factory=_SimpleHarness,
            candidate_llm_factory=lambda ex: (
                lambda _p, role=None, **kw: "FINAL good" if ex.split == "fix" else "FINAL broken"
            ),
            scorer=lambda _ex, r: 1.0 if r.final_answer == "good" else 0.0,
        )
        assert verdict_reg.accepted is False
        assert any(r.startswith("guard_regression:guard-1") for r in verdict_reg.reasons)
        assert verdict_reg.max_guard_regression == pytest.approx(1.0)

        # Case B: Only 1/3 fixes improve (0.333 < 0.67 threshold) -> REJECTED.
        verdict_low = run_cro_suffix_replay(
            examples=[
                CROExample("fix-1", runs["fix-1"], "fix", parent_score=0.0, fork_turn=1),
                CROExample("fix-2", runs["fix-2"], "fix", parent_score=0.0, fork_turn=1),
                CROExample("fix-3", runs["fix-3"], "fix", parent_score=0.0, fork_turn=1),
                CROExample("guard-1", runs["guard-1"], "guard", parent_score=1.0, fork_turn=1),
            ],
            cas=cas,
            harness_factory=_SimpleHarness,
            candidate_llm_factory=lambda ex: (
                lambda _p, role=None, **kw: "FINAL good" if ex.example_id in {"fix-1", "guard-1"} else "FINAL fail"
            ),
            scorer=lambda _ex, r: 1.0 if r.final_answer == "good" else 0.0,
            config=CROGateConfig(improve_threshold=0.67),
        )
        assert verdict_low.accepted is False
        assert verdict_low.fix_improve_rate == pytest.approx(1 / 3)
        assert any("fix_improve_rate_below_threshold" in r for r in verdict_low.reasons)

        # Case C: Prefix divergence spends ZERO live LLM calls and fails closed.
        div_calls: list[int] = []
        verdict_div = run_cro_suffix_replay(
            examples=[CROExample("fix-1", runs["fix-1"], "fix", parent_score=0.0, fork_turn=2)],
            cas=cas,
            harness_factory=lambda: _SimpleHarness(drift=True),
            candidate_llm_factory=lambda _ex: (lambda _p, role=None, **kw: div_calls.append(1) or "FINAL good"),
            scorer=lambda _ex, r: 1.0 if r.final_answer == "good" else 0.0,
        )
        assert verdict_div.accepted is False
        assert div_calls == []
        assert verdict_div.fix_outcomes[0].status == "prefix_diverged"
        assert "prefix_diverged:fix-1" in verdict_div.reasons

    def test_fork_point_credit_assignment_exact_two_level_tree_grpo_math(self, tmp_path):
        _enable_cro()
        db, cas = tmp_path / "events.sqlite", CAS(tmp_path / "cas")
        _record_fixture(
            db,
            cas,
            "root-0",
            [
                ("worker", "CALL search issue"),
                ("worker", "CALL read utils.py"),
                ("coder", "CALL edit test_utils.py"),  # wrong fork turn 2!
                ("coder", "FINAL fail"),
            ],
        )
        event_count_before = self._event_count(db)
        run = load_run(db, "root-0")

        live_turns_seen: list[tuple[int, str]] = []

        def llm_factory(seed: int):
            def _llm(prompt: str, role=None, **kw) -> str:
                live_turns_seen.append((seed, role))
                # Prefix turns 0 and 1 must already be in prompt from CAS replay (zero LLM calls for turns < 2).
                assert "CALL search issue=>rec:search:issue" in prompt
                assert "CALL read utils.py=>rec:read:utils.py" in prompt
                # Seeds 1000, 1001, 1002 succeed; seed 1003 fails.
                return "FINAL pass" if seed < 1003 else "FINAL fail"

            return _llm

        credit = ReplayDriver(run, cas, _SimpleHarness()).fork_point_credit_assignment(
            fork_turn=2,
            k_siblings=4,
            harness_factory=_SimpleHarness,
            llm_factory=llm_factory,
            reward_fn=lambda r: 1.0 if r.final_answer == "pass" else 0.0,
            root_reward=0.0,
            peer_root_rewards=(1.0, 0.0, 1.0),  # G=4 roots -> root group mean = 0.5
            base_seed=1000,
        )

        # Exactly 4 live suffix turns (1 per sibling), ZERO calls for prefix turns 0..1.
        assert len(live_turns_seen) == 4
        assert credit.fork_turn == 2
        assert credit.total_root_turns == 4
        assert credit.root_group_mean == pytest.approx(0.5)
        assert credit.inter_root_prefix_advantage == pytest.approx(-0.5)
        # Tree members: [root=0.0, s0=1.0, s1=1.0, s2=1.0, s3=0.0] -> tree_mean = 3/5 = 0.6
        assert credit.tree_mean_reward == pytest.approx(0.6)
        assert credit.sibling_mean_reward == pytest.approx(0.75)
        assert credit.root_intra_tree_advantage == pytest.approx(-0.6)
        assert credit.fork_counterfactual_lift == pytest.approx(0.75)
        assert len(credit.branches) == 5  # root + 4 siblings

        # Exact intra-tree zero-sum conservation across all (K+1) tree members.
        assert sum(b.intra_tree_advantage for b in credit.branches) == pytest.approx(0.0, abs=1e-12)

        # Prefix turns < 2 receive inter-root advantage (-0.5); suffix turns >= 2 receive intra-tree (-0.6).
        assert credit.root_turn_credits == {
            0: pytest.approx(-0.5),
            1: pytest.approx(-0.5),
            2: pytest.approx(-0.6),
            3: pytest.approx(-0.6),
        }
        # Winning sibling 0: prefix gets -0.5, suffix turn 2 gets +0.4.
        assert credit.branch_turn_credits[0] == {
            0: pytest.approx(-0.5),
            1: pytest.approx(-0.5),
            2: pytest.approx(0.4),
        }
        # Losing sibling 3: prefix gets -0.5, suffix turn 2 gets -0.6.
        assert credit.branch_turn_credits[3][2] == pytest.approx(-0.6)

        # Single unified trace store was NOT duplicated or mutated.
        assert self._event_count(db) == event_count_before

    def test_fork_point_credit_retains_errors_in_denominator_and_batch_zero_sum(self, tmp_path):
        _enable_cro()
        db, cas = tmp_path / "events.sqlite", CAS(tmp_path / "cas")
        _record_fixture(
            db,
            cas,
            "root-err",
            [("worker", "CALL read a"), ("coder", "FINAL fail")],
        )
        run = load_run(db, "root-err")

        def flaky_llm_factory(seed: int):
            def _llm(_prompt: str, role=None, **kw) -> str:
                if seed == 2001:
                    raise RuntimeError("transient worker error")
                return "FINAL pass"

            return _llm

        credit = ReplayDriver(run, cas, _SimpleHarness()).fork_point_credit_assignment(
            fork_turn=1,
            k_siblings=3,
            harness_factory=_SimpleHarness,
            llm_factory=flaky_llm_factory,
            reward_fn=lambda r: 1.0 if r.final_answer == "pass" else 0.0,
            root_reward=0.0,
            base_seed=2000,
        )
        # All 3 siblings kept in denominator (error counted as 0.0, never dropped).
        assert len(credit.branches) == 4
        assert [b.status for b in credit.branches] == ["root", "ok", "error", "ok"]
        assert credit.tree_mean_reward == pytest.approx(0.5)
        assert sum(b.intra_tree_advantage for b in credit.branches) == pytest.approx(0.0, abs=1e-12)

        # Batch Tree-GRPO conservation across G=3 roots.
        batch = compute_batch_tree_grpo_credits(
            [
                {"run_id": "g0", "fork_turn": 1, "total_root_turns": 3, "root_reward": 0.0, "sibling_rewards": [1.0, 1.0]},
                {"run_id": "g1", "fork_turn": 2, "total_root_turns": 4, "root_reward": 1.0, "sibling_rewards": [0.0, 1.0]},
                {"run_id": "g2", "fork_turn": 1, "total_root_turns": 2, "root_reward": 0.5, "sibling_rewards": [0.5, 1.0]},
            ]
        )
        assert sum(r.inter_root_prefix_advantage for r in batch) == pytest.approx(0.0, abs=1e-12)
        for r in batch:
            assert sum(b.intra_tree_advantage for b in r.branches) == pytest.approx(0.0, abs=1e-12)
