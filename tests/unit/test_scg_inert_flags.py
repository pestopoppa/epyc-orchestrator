"""Structural inert-flag sweep for scripts/server/orchestrator_stack.py (SCG-INERT-FLAGS).

The parsed-but-unread flag defect shipped twice (`--validate-only` 2026-08-12,
`--dry-run` 2026-10-03), each found by accident and fixed one flag at a time.

This module provides a runtime structural guard over the LIVE ArgumentParser
constructed by `orchestrator_stack.main()`:
1. Introspects every subcommand and every parsed option directly from the live
   `argparse.ArgumentParser` (no hand-maintained flag list).
2. Wraps `ArgumentParser.parse_args()` so `main()` receives a tracking
   `Namespace` that records every attribute read on the dispatched path.
3. Drives `main()` with every launch, process, subprocess, network, and host
   state primitive booby-trapped / isolated (following commit `99e3e5fe`).
4. Asserts that for EVERY subcommand and EVERY parsed option, the option is
   either genuinely read at runtime on the dispatched path OR rejected with a
   non-zero exit code before any launch/mutation.
5. Includes a mutation meta-test proving that injecting an unread option onto
   any subcommand causes the structural check to fail loudly.

Offline only: uses synthetic in-memory/tmp_path stubs; never spawns a server,
opens a socket, kills a PID, or reads an operator receipt.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
STACK_PATH = ROOT / "scripts" / "server" / "orchestrator_stack.py"


class _CapturedParser(Exception):
    """Sentinel exception used to capture the live ArgumentParser built by main()."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__("captured parser")
        self.parser = parser


class _TrackedNamespace(argparse.Namespace):
    """Namespace proxy recording every attribute read after parse_args() returns."""

    def __init__(self, wrapped: argparse.Namespace, read_log: set[str]) -> None:
        object.__setattr__(self, "_scg_read_log", read_log)
        for key, value in vars(wrapped).items():
            object.__setattr__(self, key, value)

    def __getattribute__(self, name: str) -> Any:
        if not name.startswith("_scg_") and not (name.startswith("__") and name.endswith("__")):
            object.__getattribute__(self, "_scg_read_log").add(name)
        return object.__getattribute__(self, name)


@pytest.fixture
def stack_mod(monkeypatch: pytest.MonkeyPatch):
    """Load an isolated copy of orchestrator_stack with live bench guard bypassed."""
    if str(ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(ROOT))
    spec = importlib.util.spec_from_file_location("_orchestrator_stack_scg_inert", STACK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture_live_parser(stack_mod: Any, monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    """Capture the exact ArgumentParser built inside orchestrator_stack.main()."""

    def _intercept_parse_args(self: argparse.ArgumentParser, *_a: Any, **_kw: Any) -> Any:
        raise _CapturedParser(self)

    with monkeypatch.context() as mp:
        mp.setattr(argparse.ArgumentParser, "parse_args", _intercept_parse_args)
        with pytest.raises(_CapturedParser) as exc_info:
            stack_mod.main()
    return exc_info.value.parser


def _extract_subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    subparsers: dict[str, argparse.ArgumentParser] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                subparsers[str(name)] = sub
    return subparsers


def _user_actions(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    return [
        action
        for action in parser._actions
        if not isinstance(action, (argparse._HelpAction, argparse._SubParsersAction))
    ]


def _sample_value_for_action(action: argparse.Action, tmp_path: Path) -> str:
    if action.choices:
        return str(next(iter(action.choices)))
    if action.type is float:
        return "600.0"
    if action.type is int:
        return "1"
    if action.type is Path:
        sample = tmp_path / "synthetic_research_registry.yaml"
        sample.write_text("roles: {}\n", encoding="utf-8")
        return str(sample)
    if action.dest == "embedder_env_override":
        return "OMP_WAIT_POLICY=passive"
    if action.dest == "diag_env_override":
        return "LLAMA_SERVER_SLOTS_DEBUG=1"
    if action.dest == "include_warm":
        return "worker_vision"
    if action.dest == "only":
        return "frontdoor"
    if action.dest in ("stack_profile", "migrate_to"):
        return "default"
    return "synthetic-value"


def _probe_spellings_for_action(
    action: argparse.Action, tmp_path: Path
) -> list[tuple[str, list[str]]]:
    """Return [(label, cli_tokens), ...] covering every spelling of an argparse Action."""
    if not action.option_strings:
        # Positional argument (e.g. `components`)
        return [(action.dest, ["frontdoor"])]

    if isinstance(action, argparse.BooleanOptionalAction):
        pos = action.option_strings[0]
        neg = next((s for s in action.option_strings if s.startswith("--no-")), None)
        probes = [(pos, [pos])]
        if neg is not None:
            probes.append((neg, [neg]))
        return probes

    flag = action.option_strings[0]
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._CountAction)):
        return [(flag, [flag])]

    value = _sample_value_for_action(action, tmp_path)
    return [(flag, [flag, value])]


def _probe_argvs_for_subcommand_action(
    subcommand: str,
    action: argparse.Action,
    tmp_path: Path,
) -> list[tuple[str, list[str]]]:
    """Build concrete CLI argvs that exercise `action` on `subcommand`.

    For subcommands whose dispatch branches on target component (`stop`,
    `reload`), probes BOTH a non-special component (`frontdoor`) and the
    special component (`--all` / `orchestrator`) so flags that are silently
    dropped on non-special targets cannot hide behind a happy-path component.
    """
    spellings = _probe_spellings_for_action(action, tmp_path)
    cases: list[tuple[str, list[str]]] = []

    if subcommand == "start":
        for label, tokens in spellings:
            cases.append((f"start {label}", ["start", *tokens]))
    elif subcommand == "stop":
        if not action.option_strings:
            cases.append(("stop components", ["stop", "frontdoor"]))
        elif action.dest == "all":
            cases.append(("stop --all", ["stop", "--all"]))
        else:
            for label, tokens in spellings:
                cases.append((f"stop frontdoor {label}", ["stop", "frontdoor", *tokens]))
                cases.append((f"stop --all {label}", ["stop", "--all", *tokens]))
    elif subcommand == "reload":
        if not action.option_strings:
            cases.append(("reload components", ["reload", "orchestrator"]))
        else:
            for label, tokens in spellings:
                cases.append((f"reload frontdoor {label}", ["reload", "frontdoor", *tokens]))
                cases.append((f"reload orchestrator {label}", ["reload", "orchestrator", *tokens]))
    else:
        for label, tokens in spellings:
            cases.append((f"{subcommand} {label}", [subcommand, *tokens]))
    return cases


def _install_isolated_runtime_stubs(
    stack_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    embeddings_healthy: bool = True,
) -> dict[str, list[Any]]:
    """Stub all external process/network/filesystem side effects and booby-trap subprocess.Popen."""
    import subprocess
    import time

    from scripts.server import (
        embedder_env_override,
        env_override,
        realized_fleet,
        stack_commands,
        stack_prewarm,
    )
    import src.config.stack_migration as stack_migration
    import src.config.stack_templates as stack_templates
    import src.registry.model_descriptors as model_descriptors
    import src.registry.registry_compiler as registry_compiler
    import src.registry.registry_validator as registry_validator
    import src.registry.research_origin as research_origin

    events: dict[str, list[Any]] = {
        "start_server": [],
        "start_orchestrator": [],
        "start_aux": [],
        "kill_process": [],
        "save_state": [],
        "stop_marker": [],
        "clear_marker": [],
        "repair_embeddings": [],
        "migrate": [],
        "validate_template": [],
    }

    def _boom_popen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"booby-trap: subprocess.Popen reached with {args!r} {kwargs!r}")

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef\n", stderr="")

    monkeypatch.setattr(subprocess, "Popen", _boom_popen)
    monkeypatch.setattr(stack_mod.subprocess, "Popen", _boom_popen)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(stack_mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(stack_commands.subprocess, "run", _fake_run)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr(stack_commands.time, "sleep", lambda _s: None)

    monkeypatch.setattr(stack_mod, "guard_against_running_bench", lambda *_a, **_k: True)
    monkeypatch.setattr(
        stack_mod,
        "write_operator_stop_marker",
        lambda roles, reason=None, **_k: events["stop_marker"].append((list(roles), reason))
        or (tmp_path / "stop_marker.json"),
    )
    monkeypatch.setattr(
        stack_mod,
        "clear_operator_stop_marker",
        lambda *_a, **_k: events["clear_marker"].append(True) or True,
    )

    # Stack template validation + migration
    monkeypatch.setattr(stack_templates, "get_active_profile", lambda: "default")
    monkeypatch.setattr(
        stack_templates,
        "load_template",
        lambda profile: SimpleNamespace(name=profile),
    )
    monkeypatch.setattr(
        stack_templates,
        "validate_template",
        lambda template, *_a, **_k: events["validate_template"].append(template)
        or SimpleNamespace(valid=True, errors=[], warnings=[], summary="PASS"),
    )
    monkeypatch.setattr(
        stack_migration,
        "migrate_to_template",
        lambda target, dry_run=False, registry_path=None: events["migrate"].append((target, dry_run))
        or SimpleNamespace(ok=True, summary=lambda: f"migrate {target} dry_run={dry_run}"),
    )

    # Registry prelude stubs (never touch real repo files or git)
    master_file = tmp_path / "synthetic_master_registry.yaml"
    master_file.write_text("roles: {}\n", encoding="utf-8")
    monkeypatch.delenv("ORCHESTRATOR_REGISTRY_NO_COMPILE", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_SKIP_STACK_CHANGE_GATE", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_SKIP_PAGE_CACHE_PREWARM", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_DEPLOY_ANCESTRY_GUARD", raising=False)
    monkeypatch.setattr(
        research_origin,
        "resolve_research_registry",
        lambda explicit=None, **_k: research_origin.ResolvedResearchRegistry(
            path=Path(explicit) if explicit is not None else master_file,
            source="synthetic",
        ),
    )
    monkeypatch.setattr(registry_compiler, "load_or_compile", lambda **_k: {"roles": {}})
    monkeypatch.setattr(registry_validator, "validate_or_raise", lambda *_a, **_k: None)
    monkeypatch.setattr(model_descriptors, "write_model_descriptors", lambda *_a, **_k: {})
    monkeypatch.setattr(stack_commands, "_descriptor_active_roles", lambda: {"frontdoor"})

    # Host / launch / state stubs
    monkeypatch.setattr(stack_commands, "_capacity_launch_gate", lambda: True)
    monkeypatch.setattr(stack_commands, "validate_model_paths", lambda: [])
    monkeypatch.setattr(stack_commands, "apply_host_prerequisites", lambda **_k: True)
    monkeypatch.setattr(stack_commands, "check_free_memory", lambda: 512)
    monkeypatch.setattr(stack_commands, "RegistryLoader", lambda: SimpleNamespace())
    monkeypatch.setattr(stack_commands, "validate_against_registry", lambda: [])
    monkeypatch.setattr(realized_fleet, "derive_realized_numa_mode", lambda **_k: None)
    monkeypatch.setattr(stack_commands, "_filter_by_numa_mode", lambda servers, _m: servers[:1])
    monkeypatch.setattr(stack_prewarm, "collect_targets", lambda *_a, **_k: {})
    monkeypatch.setattr(stack_commands, "is_port_in_use", lambda _port: False)
    monkeypatch.setattr(stack_commands, "_pids_on_port", lambda _port: [])
    monkeypatch.setattr(stack_commands, "wait_for_health", lambda *_a, **_k: True)
    monkeypatch.setattr(stack_commands, "_docker_available", lambda: False)
    monkeypatch.setattr(stack_commands, "init_memrl_and_tools", lambda: True)
    monkeypatch.setattr(stack_commands, "AUX_SERVICES", {})
    monkeypatch.setattr(stack_commands, "_refresh_runtime_facts_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(stack_commands, "_record_deployed_ref", lambda *_a, **_k: None)
    monkeypatch.setattr(stack_commands, "_scan_known_ports", lambda: {})
    monkeypatch.setattr(stack_commands, "_verify_state_pid", lambda _info: (True, "ok"))
    monkeypatch.setattr(embedder_env_override, "_log_dir", lambda: tmp_path)
    monkeypatch.setattr(env_override, "_log_dir", lambda: tmp_path)

    fake_state = {
        "frontdoor": stack_commands.ProcessInfo(
            role="frontdoor",
            pid=90001,
            port=8070,
            started_at="2026-12-01T00:00:00",
            model_path="synthetic.gguf",
            log_file="synthetic.log",
        ),
        "server_8083": stack_commands.ProcessInfo(
            role="architect_critic",
            pid=90002,
            port=8083,
            started_at="2026-12-01T00:00:00",
            model_path="synthetic.gguf",
            log_file="synthetic.log",
        ),
    }
    monkeypatch.setattr(stack_commands, "load_state", lambda: dict(fake_state))
    monkeypatch.setattr(
        stack_commands,
        "save_state",
        lambda state: events["save_state"].append(dict(state)),
    )
    monkeypatch.setattr(
        stack_commands,
        "kill_process",
        lambda pid: events["kill_process"].append(pid) or True,
    )
    monkeypatch.setattr(
        stack_commands,
        "start_server",
        lambda port, roles, *_a, **kw: events["start_server"].append((port, list(roles), kw))
        or stack_commands.ProcessInfo(
            role=roles[0],
            pid=91000 + int(port),
            port=int(port),
            started_at="2026-12-01T00:00:00",
            model_path="synthetic.gguf",
            log_file="synthetic.log",
        ),
    )
    monkeypatch.setattr(
        stack_commands,
        "start_orchestrator",
        lambda profile=None, **kw: events["start_orchestrator"].append((profile, kw))
        or stack_commands.ProcessInfo(
            role="orchestrator",
            pid=98000,
            port=8000,
            started_at="2026-12-01T00:00:00",
            model_path="uvicorn",
            log_file="orchestrator.log",
        ),
    )
    monkeypatch.setattr(
        stack_commands,
        "start_aux_service",
        lambda name, **kw: events["start_aux"].append((name, kw)) or None,
    )
    monkeypatch.setattr(stack_commands, "cmd_status", lambda _args: 0)

    # Stub episodic embedding diagnostic so [0.7] never touches host DBs/FAISS
    import scripts.maintenance.repair_episodic_embeddings as repair_emb

    monkeypatch.setattr(
        repair_emb,
        "diagnose",
        lambda *_a, **_k: SimpleNamespace(healthy=embeddings_healthy),
    )
    monkeypatch.setattr(repair_emb, "print_report", lambda *_a, **_k: None)
    monkeypatch.setattr(
        repair_emb,
        "run_repair",
        lambda **kw: events["repair_embeddings"].append(kw),
    )
    return events


def _run_main_tracked(
    stack_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> tuple[int, set[str]]:
    """Run stack_mod.main() with argv and return (exit_code, accessed_namespace_attrs)."""
    read_log: set[str] = set()
    orig_parse_args = argparse.ArgumentParser.parse_args

    def _tracked_parse_args(self: argparse.ArgumentParser, *a: Any, **kw: Any) -> argparse.Namespace:
        parsed = orig_parse_args(self, *a, **kw)
        return _TrackedNamespace(parsed, read_log)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _tracked_parse_args)
    monkeypatch.setattr(sys, "argv", ["orchestrator_stack.py", *argv])
    rc = stack_mod.main()
    return rc, read_log


def _assert_all_parser_options_consumed_or_rejected(
    stack_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> list[dict[str, Any]]:
    """Core structural invariant: every parsed option across every subcommand is
    either read on the runtime path main() dispatches to, or rejected non-zero
    before any launch/kill mutation."""
    parser = _capture_live_parser(stack_mod, monkeypatch)
    top_actions = _user_actions(parser)
    assert top_actions == [], f"untracked top-level options need dispatch coverage: {top_actions}"

    subparsers = _extract_subparsers(parser)
    assert set(subparsers) >= {"start", "stop", "reload", "status"}

    audit_rows: list[dict[str, Any]] = []
    inert_failures: list[str] = []

    for subcommand, subparser in subparsers.items():
        actions = _user_actions(subparser)
        if not actions:
            with monkeypatch.context() as mp:
                _install_isolated_runtime_stubs(stack_mod, mp, tmp_path)
                rc, reads = _run_main_tracked(stack_mod, mp, [subcommand])
            assert rc == 0, f"{subcommand} baseline exited {rc}"
            audit_rows.append(
                {"subcommand": subcommand, "option": None, "dest": None, "rc": rc, "reads": sorted(reads)}
            )
            continue

        for action in actions:
            for label, argv in _probe_argvs_for_subcommand_action(subcommand, action, tmp_path):
                with monkeypatch.context() as mp:
                    events = _install_isolated_runtime_stubs(stack_mod, mp, tmp_path)
                    rc, reads = _run_main_tracked(stack_mod, mp, argv)

                was_read = action.dest in reads
                mutated = bool(
                    events["start_server"]
                    or events["start_orchestrator"]
                    or events["start_aux"]
                    or events["kill_process"]
                    or events["save_state"]
                )
                audit_rows.append(
                    {
                        "subcommand": subcommand,
                        "label": label,
                        "argv": argv,
                        "dest": action.dest,
                        "rc": rc,
                        "read_on_path": was_read,
                        "mutated": mutated,
                    }
                )
                if rc == 0 and not was_read:
                    inert_failures.append(
                        f"INERT OPTION: {label!r} (argv={argv!r}, dest={action.dest!r}) "
                        f"exited 0 without reading args.{action.dest} (reads={sorted(reads)})"
                    )
                if rc != 0 and mutated:
                    inert_failures.append(
                        f"LATE REJECTION: {label!r} (argv={argv!r}) exited {rc} AFTER mutating "
                        f"stack state/processes"
                    )

    assert not inert_failures, "\n".join(inert_failures)
    return audit_rows


def test_every_subcommand_option_is_read_on_dispatch_path_or_rejected_nonzero(
    stack_mod: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """THE structural sweep: introspects the live ArgumentParser and drives main()."""
    rows = _assert_all_parser_options_consumed_or_rejected(stack_mod, monkeypatch, tmp_path)
    covered_subcommands = {row["subcommand"] for row in rows}
    assert covered_subcommands == {"start", "stop", "reload", "status"}


@pytest.mark.parametrize("target_subcommand", ["start", "stop", "reload", "status"])
def test_structural_sweep_fails_loudly_on_injected_inert_flag(
    stack_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    target_subcommand: str,
) -> None:
    """Non-vacuity proof: injecting a parsed-but-unread flag into ANY subcommand
    MUST fail the structural sweep naming the injected dest."""
    orig_add_parser = argparse._SubParsersAction.add_parser

    def _inject_inert(self: argparse._SubParsersAction, name: str, *a: Any, **kw: Any) -> Any:
        sub = orig_add_parser(self, name, *a, **kw)
        if name == target_subcommand:
            sub.add_argument("--synthetic-inert-canary", action="store_true")
        return sub

    monkeypatch.setattr(argparse._SubParsersAction, "add_parser", _inject_inert)
    with pytest.raises(AssertionError, match="INERT OPTION:.*synthetic_inert_canary"):
        _assert_all_parser_options_consumed_or_rejected(stack_mod, monkeypatch, tmp_path)


# ---------------------------------------------------------------------------
# Booby-trapped refusal regressions (commit 99e3e5fe pattern)
# ---------------------------------------------------------------------------


def _booby_trap_all_handlers(stack_mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.server.stack_commands as sc

    def _boom(name: str):
        def _handler(_args: Any) -> int:
            raise AssertionError(f"booby-trap: {name} was reached for a refused CLI invocation")

        return _handler

    for name in ("cmd_start", "cmd_stop", "cmd_reload", "cmd_status"):
        monkeypatch.setattr(sc, name, _boom(name), raising=True)
    monkeypatch.setattr(stack_mod, "guard_against_running_bench", lambda *_a, **_k: True)


@pytest.mark.parametrize(
    ("argv", "expected_fragment"),
    [
        # Existing 99e3e5fe refusal
        (["start", "--dry-run"], "--dry-run"),
        # Newly caught standalone / paired inert flags
        (["start", "--allow-incomplete-descriptors"], "--allow-incomplete-descriptors"),
        (
            ["start", "--no-compile-registry", "--research-registry", "synthetic.yaml"],
            "--research-registry",
        ),
        (["start", "--hot-only", "--only", "frontdoor"], "--hot-only"),
        (["start", "--hot-only", "--include-warm", "worker_vision"], "--hot-only"),
        (["start", "--only", "frontdoor", "--include-warm", "worker_vision"], "--include-warm"),
        (["start", "--dev", "--include-warm", "worker_vision"], "--include-warm"),
        (["start", "--dev", "--only", "frontdoor"], "--dev"),
        (["start", "--dev", "--repair-embeddings"], "--repair-embeddings"),
        (["start", "--only", "frontdoor", "--profile", "contention-debug"], "--profile"),
        (["start", "--stack-profile", "default", "--migrate-to", "default"], "--stack-profile"),
        (["start", "--validate-only", "--migrate-to", "default"], "--validate-only"),
        (["start", "--validate-only", "--dry-run"], "--validate-only"),
        (["stop", "--reason", "maint"], "--reason"),
        (["stop", "frontdoor", "--reason", "maint"], "--reason"),
        (["stop", "--all", "frontdoor"], "--all"),
        (["reload", "frontdoor", "--profile", "contention-debug"], "--profile"),
        (["reload", "orchestrator", "--override-owner", "agent1"], "--override-owner"),
        (
            [
                "reload",
                "embedders",
                "--embedder-env-override",
                "OMP_WAIT_POLICY=passive",
                "--experiment-id",
                "exp1",
                "--override-owner",
                "agent1",
            ],
            "--override-owner",
        ),
        (["reload", "orchestrator", "--override-ttl-s", "600"], "--override-ttl-s"),
        (["reload", "orchestrator", "--override-ttl-s", "5400"], "--override-ttl-s"),
        (["reload", "orchestrator", "--override-ttl-s", "-1"], "--override-ttl-s"),
        (["reload", "orchestrator", "--experiment-id", "exp1"], "--experiment-id"),
    ],
)
def test_refused_inert_or_conflicting_flags_exit_2_before_reaching_handlers(
    stack_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected_fragment: str,
) -> None:
    """Every inert standalone or conflicting flag refuses (rc=2) with all handlers booby-trapped."""
    _booby_trap_all_handlers(stack_mod, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["orchestrator_stack.py", *argv])

    rc = stack_mod.main()
    out = capsys.readouterr().out
    assert rc == 2, f"expected rc=2 for {argv!r}, got {rc}; out={out!r}"
    assert "[REFUSED]" in out
    assert expected_fragment in out


# ---------------------------------------------------------------------------
# Negative controls: valid paired / positive invocations still dispatch cleanly
# ---------------------------------------------------------------------------


def test_valid_paired_flags_still_dispatch_and_read_all_supplied_options(
    stack_mod: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Negative controls proving refusal guards do not block legitimate flag combinations."""
    # 1. --compile-descriptors + --allow-incomplete-descriptors + --no-compile-registry + --research-registry
    master = tmp_path / "explicit_master.yaml"
    master.write_text("roles: {}\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        _install_isolated_runtime_stubs(stack_mod, mp, tmp_path)
        rc, reads = _run_main_tracked(
            stack_mod,
            mp,
            [
                "start",
                "--no-compile-registry",
                "--compile-descriptors",
                "--allow-incomplete-descriptors",
                "--research-registry",
                str(master),
            ],
        )
    assert rc == 0
    assert {
        "compile_registry",
        "compile_descriptors",
        "allow_incomplete_descriptors",
        "research_registry",
    } <= reads

    # 2. stop --all --reason and stop server_8083 --reason record the operator-stop marker
    for argv, expected_roles in (
        (["stop", "--all", "--reason", "planned maintenance"], ["all"]),
        (["stop", "server_8083", "--reason", "gpu swap"], ["server_8083"]),
        (["stop", "coder_escalation", "--reason", "model update"], ["coder_escalation"]),
    ):
        with monkeypatch.context() as mp:
            events = _install_isolated_runtime_stubs(stack_mod, mp, tmp_path)
            rc, reads = _run_main_tracked(stack_mod, mp, argv)
        assert rc == 0
        assert "reason" in reads
        assert events["stop_marker"] == [(expected_roles, argv[-1])]

    # 3. reload orchestrator --profile forwards the profile
    with monkeypatch.context() as mp:
        events = _install_isolated_runtime_stubs(stack_mod, mp, tmp_path)
        rc, reads = _run_main_tracked(
            stack_mod, mp, ["reload", "orchestrator", "--profile", "contention-debug"]
        )
    assert rc == 0
    assert "profile" in reads
    assert events["start_orchestrator"] and events["start_orchestrator"][0][0] == "contention-debug"

    # 4. reload architect_critic with full --diag-env-override flags (with and without explicit TTL)
    for extra in ([], ["--override-ttl-s", "900"]):
        with monkeypatch.context() as mp:
            _install_isolated_runtime_stubs(stack_mod, mp, tmp_path)
            rc, reads = _run_main_tracked(
                stack_mod,
                mp,
                [
                    "reload",
                    "architect_critic",
                    "--diag-env-override",
                    "LLAMA_SERVER_SLOTS_DEBUG=1",
                    "--experiment-id",
                    "exp-diag",
                    "--override-owner",
                    "agent-owner",
                    *extra,
                ],
            )
        assert rc == 0
        assert {"diag_env_override", "experiment_id", "override_owner", "override_ttl_s"} <= reads

    # 5. reload embedders with --embedder-env-override (with and without explicit TTL)
    for extra in ([], ["--override-ttl-s", "900"]):
        with monkeypatch.context() as mp:
            _install_isolated_runtime_stubs(stack_mod, mp, tmp_path)
            rc, reads = _run_main_tracked(
                stack_mod,
                mp,
                [
                    "reload",
                    "embedders",
                    "--embedder-env-override",
                    "OMP_WAIT_POLICY=passive",
                    "--experiment-id",
                    "exp-emb",
                    *extra,
                ],
            )
        assert rc == 0
        assert {"embedder_env_override", "experiment_id", "override_ttl_s"} <= reads


def test_repair_embeddings_reads_flag_both_when_healthy_and_when_orphaned(
    stack_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with monkeypatch.context() as mp:
        events = _install_isolated_runtime_stubs(stack_mod, mp, tmp_path, embeddings_healthy=True)
        rc, reads = _run_main_tracked(stack_mod, mp, ["start", "--repair-embeddings"])
    out_healthy = capsys.readouterr().out
    assert rc == 0
    assert "repair_embeddings" in reads
    assert events["repair_embeddings"] == []
    assert "--repair-embeddings" in out_healthy

    with monkeypatch.context() as mp:
        events = _install_isolated_runtime_stubs(stack_mod, mp, tmp_path, embeddings_healthy=False)
        rc, reads = _run_main_tracked(stack_mod, mp, ["start", "--repair-embeddings"])
    assert rc == 0
    assert "repair_embeddings" in reads
    assert len(events["repair_embeddings"]) == 1


def test_reload_allow_rollback_is_read_even_when_ancestry_guard_is_off(
    stack_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src.features import reset_features

    with monkeypatch.context() as mp:
        mp.delenv("ORCHESTRATOR_DEPLOY_ANCESTRY_GUARD", raising=False)
        reset_features()
        _install_isolated_runtime_stubs(stack_mod, mp, tmp_path)
        rc, reads = _run_main_tracked(stack_mod, mp, ["reload", "orchestrator", "--allow-rollback"])
    reset_features()
    out = capsys.readouterr().out
    assert rc == 0
    assert "allow_rollback" in reads
    assert "--allow-rollback" in out
