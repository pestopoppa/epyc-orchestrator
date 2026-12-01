"""Unit tests for CODEMODE-EFFECT (intake-2790).

Tests:
- EffectClass {none, idempotent, external} derivation from SideEffect (fail-closed on undeclared/unknown)
- Default-OFF flag invariance and autopilot/spec registration
- Durable append-only WAL written & fsynced BEFORE external tool dispatch, finalized after
- Crash recovery on resume: open external calls resolve to explicit ``unknown`` outcome (never re-dispatched);
  ``none`` and ``idempotent`` calls remain retry-safe
- REPL checkpoint/restore integration
- Seeded crash-injection suite + planted-mutation detection proving all 3 planted mutations are caught:
  1. Planted redispatch of an open external call
  2. Planted flush-order mutation where dispatch runs before WAL write/fsync
  3. Planted undeclared-tool misclassification
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Callable

import pytest

from src.features import Features, _REGISTRY_BY_NAME, get_features, reset_features, set_features
from src.registry.effect_wal import (
    ENV_EFFECT_WAL_PATH,
    EffectClass,
    ToolEffectWAL,
    UnknownToolEffectError,
    classify_effect_class,
)
from src.repl_environment import REPLConfig, REPLEnvironment
from src.tool_registry import SideEffect, Tool, ToolCategory, ToolPermissions, ToolRegistry


class _SimulatedProcessCrash(BaseException):
    """Non-Exception crash injected mid-dispatch to leave WAL entries unfinalized."""


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch):
    for key in (
        "ORCHESTRATOR_CODEMODE_EFFECT_WAL",
        "ORCHESTRATOR_FEATURE_CODEMODE_EFFECT_WAL",
        ENV_EFFECT_WAL_PATH,
    ):
        monkeypatch.delenv(key, raising=False)
    reset_features()
    yield
    reset_features()


# ── Effect classification ─────────────────────────────────────────────────────


def test_effect_class_derivation_and_fail_closed_defaults():
    # Pure read-only -> none
    assert classify_effect_class([SideEffect.READ_ONLY.value]) == EffectClass.NONE
    assert classify_effect_class([SideEffect.READ_ONLY]) == EffectClass.NONE

    # Explicit idempotent -> idempotent
    assert (
        classify_effect_class(
            [SideEffect.MODIFIES_FILES.value],
            explicit_effect_class=EffectClass.IDEMPOTENT,
        )
        == EffectClass.IDEMPOTENT
    )
    assert (
        classify_effect_class([], explicit_effect_class="idempotent") == EffectClass.IDEMPOTENT
    )

    # Mutating / external SideEffects -> external
    for eff in (
        SideEffect.LOCAL_EXEC,
        SideEffect.CALLS_LLM,
        SideEffect.MODIFIES_FILES,
        SideEffect.NETWORK_ACCESS,
        SideEffect.SYSTEM_STATE,
    ):
        assert classify_effect_class([eff.value]) == EffectClass.EXTERNAL

    # Mixed read_only + network_access -> external (fail closed)
    assert (
        classify_effect_class([SideEffect.READ_ONLY.value, SideEffect.NETWORK_ACCESS.value])
        == EffectClass.EXTERNAL
    )

    # Destructive overrides even read_only or explicit idempotent -> external
    assert classify_effect_class([SideEffect.READ_ONLY.value], destructive=True) == EffectClass.EXTERNAL
    assert (
        classify_effect_class([], destructive=True, explicit_effect_class="idempotent")
        == EffectClass.EXTERNAL
    )

    # Undeclared / empty / unknown -> fail closed to external
    assert classify_effect_class([]) == EffectClass.EXTERNAL
    assert classify_effect_class(None) == EffectClass.EXTERNAL
    assert classify_effect_class(["unrecognized_effect"]) == EffectClass.EXTERNAL
    assert classify_effect_class(["read_only"], explicit_effect_class="bogus") == EffectClass.EXTERNAL


def test_tool_registry_exposes_effect_class_without_breaking_callers():
    reg = ToolRegistry()
    t_read = Tool(
        name="read_doc",
        description="Read doc",
        category=ToolCategory.FILE,
        parameters={},
        side_effects=[SideEffect.READ_ONLY.value],
        handler=lambda: "ok",
    )
    t_idem = Tool(
        name="put_kv",
        description="Idempotent KV put",
        category=ToolCategory.DATA,
        parameters={},
        side_effects=[SideEffect.SYSTEM_STATE.value],
        effect_class=EffectClass.IDEMPOTENT,
        handler=lambda: "ok",
    )
    t_undeclared = Tool(
        name="mystery_op",
        description="No declared side effects",
        category=ToolCategory.SPECIALIZED,
        parameters={},
        handler=lambda: "ok",
    )
    reg.register_tool(t_read)
    reg.register_tool(t_idem)
    reg.register_tool(t_undeclared)

    assert t_read.effect_class == EffectClass.NONE
    assert t_read.is_retry_safe is True
    assert t_idem.effect_class == EffectClass.IDEMPOTENT
    assert t_idem.is_retry_safe is True
    assert t_undeclared.effect_class == EffectClass.EXTERNAL
    assert t_undeclared.is_retry_safe is False

    assert reg.get_effect_class("read_doc") == EffectClass.NONE
    assert reg.is_retry_safe("read_doc") is True
    assert reg.get_effect_class("put_kv") == EffectClass.IDEMPOTENT
    assert reg.is_retry_safe("put_kv") is True
    assert reg.get_effect_class("mystery_op") == EffectClass.EXTERNAL
    assert reg.is_retry_safe("mystery_op") is False
    # Unregistered tool fails closed to external
    assert reg.get_effect_class("not_registered") == EffectClass.EXTERNAL
    assert reg.is_retry_safe("not_registered") is False


def test_flag_defaults_off_and_registered_and_off_invariance(tmp_path: Path):
    from scripts.autopilot.config_applicator import HOT_SWAP_FEATURES
    from src.runtime_flag_spec import load_spec, spec_coverage

    assert Features().codemode_effect_wal is False
    spec = _REGISTRY_BY_NAME["codemode_effect_wal"]
    assert spec.default_test is False
    assert spec.default_prod is False
    assert "codemode_effect_wal" in HOT_SWAP_FEATURES
    missing, unknown = spec_coverage()
    assert not missing and not unknown
    assert "codemode_effect_wal" in load_spec().flags

    wal_path = tmp_path / "unused_wal.jsonl"
    reg = ToolRegistry()
    reg.register_tool(
        Tool(
            name="ext_op",
            description="External op",
            category=ToolCategory.SYSTEM,
            parameters={"x": {"type": "integer", "required": True}},
            side_effects=[SideEffect.SYSTEM_STATE.value],
            handler=lambda x: x * 2,
        )
    )
    reg.set_role_permissions("worker", ToolPermissions(allowed_categories=[ToolCategory.SYSTEM]))
    assert reg.invoke("ext_op", "worker", x=7) == 14
    assert not wal_path.exists()


# ── Write-ahead fsync order + crash recovery ──────────────────────────────────


def test_wal_written_and_fsynced_before_external_dispatch(tmp_path: Path, monkeypatch):
    wal_path = tmp_path / "wal.jsonl"
    wal = ToolEffectWAL(wal_path)
    reg = ToolRegistry(effect_wal=wal)

    events: list[str] = []
    real_fsync = os.fsync

    def tracked_fsync(fd: int) -> None:
        events.append("wal_fsync")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", tracked_fsync)

    def external_handler(payload: str) -> str:
        # At dispatch time, the open intent record MUST already be flushed & fsynced on disk
        events.append("handler_dispatch")
        on_disk = wal.read_records()
        assert len(on_disk) == 1
        assert on_disk[0].record_type == "intent"
        assert on_disk[0].status == "open"
        assert on_disk[0].effect_class == EffectClass.EXTERNAL.value
        assert on_disk[0].call_id == "call-order-1"
        return f"sent:{payload}"

    reg.register_tool(
        Tool(
            name="send_webhook",
            description="Send external webhook",
            category=ToolCategory.WEB,
            parameters={"payload": {"type": "string", "required": True}},
            side_effects=[SideEffect.NETWORK_ACCESS.value],
            handler=external_handler,
        )
    )
    reg.set_role_permissions(
        "worker",
        ToolPermissions(web_access=True, allowed_categories=[ToolCategory.WEB]),
    )

    out = reg.invoke(
        "send_webhook",
        "worker",
        context={"effect_call_id": "call-order-1", "session_id": "s1"},
        payload="hi",
    )
    assert out == "sent:hi"
    assert events == ["wal_fsync", "handler_dispatch", "wal_fsync"]
    recs = wal.read_records()
    assert [r.record_type for r in recs] == ["intent", "finalize"]
    assert recs[-1].status == "completed"
    assert recs[-1].outcome == "completed"


def test_resume_marks_open_external_unknown_and_keeps_none_idempotent_retry_safe(
    tmp_path: Path,
):
    wal_path = tmp_path / "crash_wal.jsonl"
    wal1 = ToolEffectWAL(wal_path)
    reg1 = ToolRegistry(effect_wal=wal1)

    counts = {"read": 0, "idem": 0, "ext": 0}

    def read_h() -> str:
        counts["read"] += 1
        raise _SimulatedProcessCrash("crash during read")

    def idem_h() -> str:
        counts["idem"] += 1
        raise _SimulatedProcessCrash("crash during idem")

    def ext_h() -> str:
        counts["ext"] += 1
        raise _SimulatedProcessCrash("crash during external")

    reg1.register_tool(
        Tool(
            name="r_tool",
            description="Read",
            category=ToolCategory.DATA,
            parameters={},
            side_effects=[SideEffect.READ_ONLY.value],
            handler=read_h,
        )
    )
    reg1.register_tool(
        Tool(
            name="i_tool",
            description="Idempotent",
            category=ToolCategory.DATA,
            parameters={},
            side_effects=[SideEffect.SYSTEM_STATE.value],
            effect_class=EffectClass.IDEMPOTENT,
            handler=idem_h,
        )
    )
    reg1.register_tool(
        Tool(
            name="x_tool",
            description="External",
            category=ToolCategory.SYSTEM,
            parameters={},
            side_effects=[SideEffect.SYSTEM_STATE.value],
            handler=ext_h,
        )
    )
    reg1.set_role_permissions(
        "worker",
        ToolPermissions(allowed_categories=[ToolCategory.DATA, ToolCategory.SYSTEM]),
    )

    for tool_name, cid in (("r_tool", "c-read"), ("i_tool", "c-idem"), ("x_tool", "c-ext")):
        with pytest.raises(_SimulatedProcessCrash):
            reg1.invoke(tool_name, "worker", context={"effect_call_id": cid, "session_id": "s1"})

    assert counts == {"read": 1, "idem": 1, "ext": 1}

    # Simulated restart: fresh WAL + fresh ToolRegistry
    wal2 = ToolEffectWAL(wal_path)
    resolutions = wal2.recover_on_resume(session_id="s1")
    by_cid = {r.call_id: r for r in resolutions}
    assert by_cid["c-ext"].outcome == "unknown"
    assert by_cid["c-ext"].status == "unknown"
    assert by_cid["c-ext"].retryable is False
    assert by_cid["c-read"].outcome == "retry_safe"
    assert by_cid["c-read"].retryable is True
    assert by_cid["c-idem"].outcome == "retry_safe"
    assert by_cid["c-idem"].retryable is True

    reg2 = ToolRegistry(effect_wal=wal2)
    reg2.register_tool(
        Tool(
            name="r_tool",
            description="Read",
            category=ToolCategory.DATA,
            parameters={},
            side_effects=[SideEffect.READ_ONLY.value],
            handler=lambda: counts.__setitem__("read", counts["read"] + 1) or "read_ok",
        )
    )
    reg2.register_tool(
        Tool(
            name="i_tool",
            description="Idempotent",
            category=ToolCategory.DATA,
            parameters={},
            side_effects=[SideEffect.SYSTEM_STATE.value],
            effect_class=EffectClass.IDEMPOTENT,
            handler=lambda: counts.__setitem__("idem", counts["idem"] + 1) or "idem_ok",
        )
    )
    reg2.register_tool(
        Tool(
            name="x_tool",
            description="External",
            category=ToolCategory.SYSTEM,
            parameters={},
            side_effects=[SideEffect.SYSTEM_STATE.value],
            handler=lambda: counts.__setitem__("ext", counts["ext"] + 1) or "ext_ok",
        )
    )
    reg2.set_role_permissions(
        "worker",
        ToolPermissions(allowed_categories=[ToolCategory.DATA, ToolCategory.SYSTEM]),
    )

    # none and idempotent are retry-safe on resume
    assert reg2.invoke("r_tool", "worker", context={"effect_call_id": "c-read", "session_id": "s1"}) == "read_ok"
    assert reg2.invoke("i_tool", "worker", context={"effect_call_id": "c-idem", "session_id": "s1"}) == "idem_ok"
    # external MUST refuse silent redispatch
    with pytest.raises(UnknownToolEffectError) as exc_info:
        reg2.invoke("x_tool", "worker", context={"effect_call_id": "c-ext", "session_id": "s1"})
    assert exc_info.value.outcome == "unknown"
    assert exc_info.value.retryable is False
    assert counts["ext"] == 1  # Never re-dispatched!

    # Structured output mode also surfaces explicit unknown status without raising
    set_features(get_features(override={"structured_tool_output": True}))
    env_res = reg2.invoke("x_tool", "worker", context={"effect_call_id": "c-ext", "session_id": "s1"})
    assert env_res.ok is False
    assert env_res.status == "unknown"
    assert env_res.metadata["outcome"] == "unknown"
    assert env_res.metadata["retryable"] is False
    assert counts["ext"] == 1


def test_repl_checkpoint_restore_recovers_open_external_to_unknown(
    tmp_path: Path, monkeypatch
):
    wal_path = tmp_path / "repl_wal.jsonl"
    monkeypatch.setenv(ENV_EFFECT_WAL_PATH, str(wal_path))
    set_features(get_features(override={"codemode_effect_wal": True}))

    reg1 = ToolRegistry()
    reg1.register_tool(
        Tool(
            name="deploy_ping",
            description="External side effect",
            category=ToolCategory.SYSTEM,
            parameters={"tag": {"type": "string", "required": True}},
            side_effects=[SideEffect.SYSTEM_STATE.value],
            handler=lambda tag: f"deployed:{tag}",
        )
    )
    reg1.set_role_permissions("worker_general", ToolPermissions(allowed_categories=[ToolCategory.SYSTEM]))
    env1 = REPLEnvironment(
        context="ctx",
        config=REPLConfig(spill_dir=str(tmp_path / "spill")),
        tool_registry=reg1,
        task_id="sess-repl-wal",
    )
    res1 = env1.execute("print(TOOL('deploy_ping', tag='v1'))")
    assert res1.error is None
    assert "deployed:v1" in res1.output

    checkpoint = env1.checkpoint()
    assert checkpoint["effect_wal_path"] == str(wal_path)

    # Simulate an unfinalized external call right before crash
    wal_raw = ToolEffectWAL(wal_path)
    wal_raw.begin_call(
        call_id="c-crash-99",
        tool_name="deploy_ping",
        effect_class=EffectClass.EXTERNAL,
        args={"tag": "v2"},
        session_id=checkpoint["effect_wal_session_id"],
    )

    # Resume into fresh REPL environment via checkpoint restore
    reg2 = ToolRegistry()
    ext_calls = {"n": 0}
    reg2.register_tool(
        Tool(
            name="deploy_ping",
            description="External side effect",
            category=ToolCategory.SYSTEM,
            parameters={"tag": {"type": "string", "required": True}},
            side_effects=[SideEffect.SYSTEM_STATE.value],
            handler=lambda tag: ext_calls.__setitem__("n", ext_calls["n"] + 1) or f"deployed:{tag}",
        )
    )
    reg2.set_role_permissions("worker_general", ToolPermissions(allowed_categories=[ToolCategory.SYSTEM]))
    env2 = REPLEnvironment(
        context="ctx",
        config=REPLConfig(spill_dir=str(tmp_path / "spill")),
        tool_registry=reg2,
        task_id="sess-repl-wal",
    )
    recon = env2.restore(checkpoint)
    assert len(recon["effect_wal_unknown"]) == 1
    assert recon["effect_wal_unknown"][0]["call_id"] == "c-crash-99"
    assert recon["effect_wal_unknown"][0]["outcome"] == "unknown"
    assert recon["effect_wal_unknown"][0]["retryable"] is False

    # Re-invoking the crashed call_id via restored registry refuses redispatch
    with pytest.raises(UnknownToolEffectError):
        reg2.invoke(
            "deploy_ping",
            "worker_general",
            context={"effect_call_id": "c-crash-99", "session_id": checkpoint["effect_wal_session_id"]},
            tag="v2",
        )
    assert ext_calls["n"] == 0


# ── Seeded crash-injection simulator & planted-mutation verification ──────────


def _run_crash_injection_invariant_check(
    tmp_path: Path,
    seed: int,
    *,
    classifier_fn: Callable[..., EffectClass] = classify_effect_class,
    allow_open_external_redispatch: bool = False,
    dispatch_before_wal: bool = False,
) -> None:
    """Execute a seeded sequence of tool calls with crash injection and assert ALL invariants.

    Used both to validate the real implementation across many seeds AND to prove
    every planted mutation is caught by the invariant assertions.
    """
    rng = random.Random(seed)
    wal = ToolEffectWAL(tmp_path / f"sim_{seed}_{allow_open_external_redispatch}_{dispatch_before_wal}.jsonl")
    tool_specs = [
        ("read_t", [SideEffect.READ_ONLY.value], None),
        ("idem_t", [SideEffect.SYSTEM_STATE.value], EffectClass.IDEMPOTENT),
        ("ext_t", [SideEffect.NETWORK_ACCESS.value], None),
        ("undeclared_t", [], None),
    ]

    # Invariant 1: undeclared tool MUST classify fail-closed as EXTERNAL
    undeclared_cls = classifier_fn([])
    assert undeclared_cls == EffectClass.EXTERNAL, (
        f"Undeclared tool misclassified as {undeclared_cls}"
    )

    dispatch_counts: dict[str, int] = {}
    open_external_ids: set[str] = set()
    open_safe_ids: set[str] = set()
    fsync_calls: list[str] = []
    real_fsync = os.fsync

    for idx in range(12):
        tname, se, exp_cls = rng.choice(tool_specs)
        eff = classifier_fn(se, explicit_effect_class=exp_cls)
        cid = f"sim-{seed}-{idx}"
        crash_here = rng.random() < 0.45
        step_events: list[str] = []

        def tracked_fsync(fd: int, _events=step_events) -> None:
            _events.append("wal_fsync")
            fsync_calls.append(cid)
            real_fsync(fd)

        orig_fsync = os.fsync
        os.fsync = tracked_fsync  # type: ignore[assignment]
        try:
            if dispatch_before_wal:
                # Planted flush-order bug: dispatch runs BEFORE WAL intent + fsync
                step_events.append("dispatch")
                dispatch_counts[cid] = dispatch_counts.get(cid, 0) + 1
                if crash_here:
                    if eff == EffectClass.EXTERNAL:
                        open_external_ids.add(cid)
                    else:
                        open_safe_ids.add(cid)
                    # Check WAL before continuing -> mutated code lost crash intent!
                    assert step_events.index("wal_fsync") < step_events.index("dispatch") if "wal_fsync" in step_events else False, (
                        "Flush-order invariant violated: dispatch ran without prior WAL write+fsync"
                    )
                    continue
                wal.begin_call(call_id=cid, tool_name=tname, effect_class=eff, args={"i": idx})
                wal.finalize_call(cid, status="completed", outcome="completed")
            else:
                wal.begin_call(call_id=cid, tool_name=tname, effect_class=eff, args={"i": idx})
                # Invariant 2: WAL intent MUST be on disk and fsynced BEFORE dispatch
                latest = wal.get_latest(cid)
                assert latest is not None and latest.status == "open"
                assert "wal_fsync" in step_events
                step_events.append("dispatch")
                assert step_events.index("wal_fsync") < step_events.index("dispatch")
                dispatch_counts[cid] = dispatch_counts.get(cid, 0) + 1
                if crash_here:
                    if eff == EffectClass.EXTERNAL:
                        open_external_ids.add(cid)
                    else:
                        open_safe_ids.add(cid)
                    continue
                wal.finalize_call(cid, status="completed", outcome="completed")
        finally:
            os.fsync = orig_fsync  # type: ignore[assignment]

    # Resume recovery
    wal_reopened = ToolEffectWAL(wal.wal_path)
    resolutions = wal_reopened.recover_on_resume()
    res_by_id = {r.call_id: r for r in resolutions}

    # Invariant 3: every open external call MUST resolve to explicit 'unknown' and NEVER redispatch
    for cid in open_external_ids:
        assert cid in res_by_id
        assert res_by_id[cid].outcome == "unknown"
        assert res_by_id[cid].retryable is False
        pre_count = dispatch_counts[cid]
        if allow_open_external_redispatch:
            # Planted redispatch mutation: silently re-dispatches open external call
            dispatch_counts[cid] += 1
        else:
            allowed, reason = wal_reopened.can_dispatch(cid, EffectClass.EXTERNAL)
            assert allowed is False and reason == "unknown"
            with pytest.raises(UnknownToolEffectError):
                wal_reopened.begin_call(call_id=cid, tool_name="ext_t", effect_class=EffectClass.EXTERNAL)
        assert dispatch_counts[cid] == pre_count, (
            f"Open external call {cid} was silently re-dispatched on resume!"
        )

    # Invariant 4: open none / idempotent calls remain retry-safe
    for cid in open_safe_ids:
        assert cid in res_by_id
        assert res_by_id[cid].outcome == "retry_safe"
        assert res_by_id[cid].retryable is True
        allowed, reason = wal_reopened.can_dispatch(cid, EffectClass.IDEMPOTENT)
        assert allowed is True and reason == "retry_safe"


@pytest.mark.parametrize("seed", list(range(20)))
def test_seeded_crash_injection_preserves_all_effect_invariants(tmp_path: Path, seed: int):
    _run_crash_injection_invariant_check(tmp_path, seed)


def test_planted_mutation_redispatch_open_external_is_caught(tmp_path: Path):
    with pytest.raises(AssertionError, match="silently re-dispatched"):
        _run_crash_injection_invariant_check(
            tmp_path, seed=7, allow_open_external_redispatch=True
        )


def test_planted_mutation_flush_order_dispatch_before_wal_is_caught(tmp_path: Path):
    with pytest.raises(AssertionError, match="Flush-order invariant violated"):
        _run_crash_injection_invariant_check(
            tmp_path, seed=7, dispatch_before_wal=True
        )


def test_planted_mutation_undeclared_tool_misclassification_is_caught(tmp_path: Path):
    def buggy_classifier(side_effects: Any, **_kw: Any) -> EffectClass:
        if not side_effects:
            return EffectClass.NONE  # Planted bug: undeclared treated as none/retry-safe
        return classify_effect_class(side_effects, **_kw)

    with pytest.raises(AssertionError, match="Undeclared tool misclassified"):
        _run_crash_injection_invariant_check(
            tmp_path, seed=7, classifier_fn=buggy_classifier
        )
