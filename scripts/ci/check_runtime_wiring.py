#!/usr/bin/env python3
"""Check tracked runtime declarations and the working tree for missed wiring."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = "orchestration/model_registry.yaml"
MANIFEST = "orchestration/launch_manifest.yaml"
TOPOLOGY = "orchestration/stack_topology.yaml"
ALLOWLIST = "orchestration/offline_only_modules.yaml"
V14 = "scripts/server/v14_cutover_flags.py"
STACK = "scripts/server/orchestrator_stack.py"
DAEMON = "scripts/autopilot/start_authority_daemon.py"
WAVES = "src/feature_waves.py"
REASONS = {"cli_entrypoint", "offline_tool", "p2_inventory_pending"}
TEMP_PREFIXES = ("/tmp/", "/mnt/raid0/llm/tmp/")
TMP_TOKEN = re.compile(r"""(?<![\w/.-])(?:/mnt/raid0/llm)?/tmp/[^\s'"`;,)}\]]+""")
ARTIFACT_KEY = re.compile(r"model|draft|lora|template|artifact|\bpath\b|\bple\b|mmproj", re.I)


def read_yaml(source: str) -> dict:
    value = yaml.load(source, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(value, dict):
        raise ValueError("expected a YAML mapping")
    return value


def git_show(repo: Path, path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"origin/main:{path}"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=1,
    )


def yaml_artifacts(value, location: str = "", key: str = "") -> Iterator[tuple[str, str, str]]:
    if isinstance(value, dict):
        for name, child in value.items():
            name = str(name)
            if name in {"deprecated_models", "observations", "kernel_audits"} or name.startswith(
                ("previous_", "deprecated_")
            ):
                continue
            if isinstance(child, dict) and child.get("deprecated") is True:
                continue
            yield from yaml_artifacts(child, f"{location}.{name}", f"{key}.{name}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from yaml_artifacts(child, f"{location}[{index}]", key)
    elif isinstance(value, str) and any(prefix in value for prefix in TEMP_PREFIXES):
        yield location, key, value


def python_artifacts(tree: ast.Module) -> Iterator[tuple[str, str, str]]:
    docstrings = {
        node.body[0].value
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    contexts = {}
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            key = " ".join(ast.unparse(target) for target in targets)
            contexts.update((child, key) for child in ast.walk(node.value))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node not in docstrings
        ):
            candidates.append((node, node.value))
        elif isinstance(node, ast.JoinedStr):
            candidates.append((node, ast.unparse(node)))
    for node, value in candidates:
        yield str(node.lineno), contexts.get(node, ""), value


def check_tmp_paths(root: Path, registry: dict, allowlist: dict) -> list[str]:
    allowed = allowlist["allowed_tmp_paths"]
    errors = {
        f"{ALLOWLIST}: invalid legacy template exception {path!r}"
        for path, reason in allowed.items()
        if not isinstance(path, str)
        or not path.startswith(TEMP_PREFIXES)
        or not path.lower().endswith((".jinja", ".jinja2", ".j2"))
        or ".gguf" in path.lower()
        or not isinstance(reason, str)
        or not reason.strip()
    }
    sources = {
        REGISTRY: yaml_artifacts(registry),
        MANIFEST: yaml_artifacts(read_yaml((root / MANIFEST).read_text())),
        V14: python_artifacts(ast.parse((root / V14).read_bytes())),
    }
    for source, values in sources.items():
        for location, key, value in values:
            for match in TMP_TOKEN.finditer(value):
                path = match[0]
                template = path.lower().endswith((".jinja", ".jinja2", ".j2"))
                if not (
                    template
                    or ".gguf" in path.lower()
                    or "/colab_results/" in path
                    or ARTIFACT_KEY.search(key)
                    or ARTIFACT_KEY.search(value[: match.start()])
                    or source == V14
                ):
                    continue
                if (
                    template
                    and path in allowed
                    and "template" in key.lower()
                    and not re.search(r"lora|draft|\.model(?:_path)?$", key, re.I)
                ):
                    continue
                errors.add(f"{source}:{location}: temporary artifact {path}")
    return sorted(errors)


def default_eir_repo(root: Path) -> Path:
    return next(
        (
            parent / "epyc-inference-research"
            for parent in root.parents
            if (parent / "epyc-inference-research").is_dir()
        ),
        root.parent / "epyc-inference-research",
    )


def master_registry(root: Path, eir: Path | None) -> tuple[dict | None, str]:
    repo = eir or default_eir_repo(root)
    if repo.is_dir():
        if (repo / ".git").exists():
            try:
                return read_yaml(git_show(repo, REGISTRY)), f"{repo} origin/main"
            except subprocess.CalledProcessError:
                pass  # An exported or local-only EIR checkout can still supply the master.
        return read_yaml((repo / REGISTRY).read_text()), str(repo)
    try:
        source = git_show(root, REGISTRY)
    except subprocess.CalledProcessError:
        source = ""
    if source and not any("lean" in line.lower() for line in source.splitlines()[:10]):
        tracked = read_yaml(source)
        if any(row.get("drafters") for row in tracked.get("roles", {}).values()):
            if not any(
                (row.get("acceleration") or {}).get("drafter_selection")
                for row in tracked.get("server_mode", {}).values()
            ):
                return tracked, "origin/main"
    return None, f"EIR master unavailable at {repo}"


def draft_value(row: dict, name: str):
    return row.get(name, (row.get("acceleration") or {}).get(name))


def check_registry_parity(lean: dict, master: dict, selection: dict) -> list[str]:
    errors = []
    for port, section, role in (
        (8070, ("server_mode",), "frontdoor"),
        (8074, ("server_mode",), "architect_general"),
        (8102, ("worker_pool", "workers"), "fast"),
    ):
        rows = []
        for registry in (master, lean):
            row = registry
            for key in (*section, role):
                row = row.get(key) or {}
            rows.append(row)
        expected, actual = rows
        for field in ("port", "model", "slots"):
            if expected.get(field) != actual.get(field) or expected.get(field) is None:
                errors.append(
                    f":{port} {field}: master={expected.get(field)!r}, lean={actual.get(field)!r}"
                )
        for label, row in (("master", expected), ("lean", actual)):
            if row.get("port") != port:
                errors.append(f":{port} {label} {role} port is {row.get('port')!r}")
            if row.get("model_path") not in (None, row.get("model")):
                errors.append(f":{port} {label} model_path differs from model")
        if port == 8074:
            halves = [
                (row.get("serving_shape") or {})
                .get("slots_by_shape", row.get("slots_by_shape", {}))
                .get("half")
                for row in rows
            ]
            if halves[0] is None or halves[0] != halves[1]:
                errors.append(
                    f":8074 slots_by_shape.half: master={halves[0]!r}, lean={halves[1]!r}"
                )
        if port != 8070:
            continue
        model_role = expected.get("model_role", role)
        recipes = (master.get("roles", {}).get(model_role) or {}).get("drafters", {})
        recipe = {}
        if recipes:
            chosen = selection.get(role) or (next(iter(recipes)) if len(recipes) == 1 else None)
            if chosen != "none" and chosen not in recipes:
                errors.append(f":8070 unresolved master drafter {chosen!r} for {model_role}")
            recipe = recipes.get(chosen, {})
        for key in ("draft_model", "spec_type"):
            wanted = draft_value(expected, key) or recipe.get(key)
            observed = draft_value(actual, key)
            if wanted != observed or (key == "draft_model" and wanted is None):
                errors.append(f":8070 {key}: master={wanted!r}, lean={observed!r}")
            if key == "draft_model":
                for label, row in (("master", expected), ("lean", actual)):
                    for block in (row, row.get("acceleration") or {}):
                        for alias in ("draft_model", "draft_model_path"):
                            if alias in block and block[alias] != wanted:
                                errors.append(
                                    f":8070 {label} {alias}: {block[alias]!r} != {wanted!r}"
                                )
    return errors


def assignments(tree: ast.Module) -> dict[str, ast.expr]:
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            result.update(
                (target.id, node.value) for target in node.targets if isinstance(target, ast.Name)
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            result[node.target.id] = node.value
    return result


def literal(node: ast.expr, constants: dict):
    if isinstance(node, ast.Name):
        return constants[node.id]
    if isinstance(node, ast.Dict):
        return {
            literal(k, constants): literal(v, constants) for k, v in zip(node.keys, node.values)
        }
    return ast.literal_eval(node)


def feature_specs(tree: ast.Module) -> dict[str, SimpleNamespace]:
    specs = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "FeatureSpec" or len(node.args) < 4:
            continue
        name, _, default_prod, env_var = map(ast.literal_eval, node.args[:4])
        kwargs = {kw.arg: kw.value for kw in node.keywords}
        specs[name] = SimpleNamespace(
            name=name,
            default_prod=default_prod,
            env_var=env_var,
            env_name=ast.literal_eval(kwargs.get("env_name", ast.Constant(None))),
            env_on=ast.literal_eval(kwargs.get("env_on", ast.Constant(None))),
            env_off=ast.literal_eval(kwargs.get("env_off", ast.Constant(None))),
            env_parse=kwargs.get("env_parse"),
        )
    return specs


def function(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    )


def load_helpers(nodes: list[ast.FunctionDef], namespace: dict) -> dict:
    # Execute only pure environment helpers from this checkout, without launcher imports.
    code = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(code), "<environment helpers>", "exec"), namespace)
    return namespace


def applies_environment(node: ast.FunctionDef, helper: str) -> bool:
    calls = [item for item in ast.walk(node) if isinstance(item, ast.Call)]
    applies = False
    if helper == "_apply_production_feature_env":
        applies = any(
            isinstance(call.func, ast.Name)
            and call.func.id == helper
            and len(call.args) == 1
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "env"
            for call in calls
        )
    else:
        applies = any(
            isinstance(target, ast.Name)
            and target.id == "env"
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == helper
                for call in ast.walk(stmt.value)
            )
            for stmt in ast.walk(node)
            if isinstance(stmt, ast.Assign)
            for target in stmt.targets
        )
    spawns = any(
        isinstance(kw.value, ast.Name) and kw.value.id == "env"
        for call in calls
        for kw in call.keywords
        if kw.arg == "env"
    )
    return applies and spawns


def check_autopilot(root: Path) -> list[str]:
    trees = {
        path: ast.parse((root / path).read_bytes())
        for path in (WAVES, STACK, DAEMON, "src/features.py")
    }
    wave_values = assignments(trees[WAVES])
    overrides = ast.literal_eval(wave_values["PRODUCTION_FEATURE_WAVE_OVERRIDES"])
    specs = feature_specs(trees["src/features.py"])
    expected = {
        "AUTOPILOT_EXPLICIT_PARENT_ID": "1" if overrides["autopilot_explicit_parent_id"] else "0"
    }
    for name, enabled in overrides.items():
        spec = specs[name]
        if (spec.env_name or "").startswith("AUTOPILOT_"):
            expected[spec.env_name] = spec.env_on if enabled else spec.env_off
    policy = (
        ast.literal_eval(wave_values["PRODUCTION_AUTOPILOT_ENV"])
        if "PRODUCTION_AUTOPILOT_ENV" in wave_values
        else {}
    )
    expected.update(policy)
    body = function(trees[WAVES], "production_feature_env")
    imports = [
        node
        for node in body.body
        if isinstance(node, ast.ImportFrom) and node.module == "src.features"
    ]
    body.body = [node for node in body.body if node not in imports]
    namespace = load_helpers(
        [body],
        {
            "_REGISTRY_BY_NAME": specs,
            "_FEATURE_REGISTRY": list(specs.values()),
            "FEATURE_ENV_PREFIX": "ORCHESTRATOR_FEATURE_",
            "PRODUCTION_FEATURE_WAVE_OVERRIDES": overrides,
            "PRODUCTION_AUTOPILOT_ENV": policy,
        },
    )
    stack = trees[STACK]
    load_helpers(
        [
            function(stack, name)
            for name in ("_production_feature_env", "_apply_production_feature_env")
        ],
        namespace,
    )
    stack_env = {}
    namespace["_apply_production_feature_env"](stack_env)

    daemon = trees[DAEMON]
    constants = {}
    for name, value in assignments(daemon).items():
        if isinstance(value, ast.Constant) or name in {
            "AUTHORITY_ENV",
            "LOCAL_PLANNER_DEFAULT_ENV",
        }:
            constants[name] = literal(value, constants)
    daemon_helpers = load_helpers(
        [function(daemon, "authority_env")],
        {
            **constants,
            "DEFAULT_ROSTER": None,
            "PRODUCTION_AUTOPILOT_ENV": policy,
            "apply_roster": lambda env, _: env,
            "validate_active_environment": lambda _: None,
            "latest_repo_readiness_pickup": lambda _: None,
        },
    )
    daemon_env = daemon_helpers["authority_env"]({})
    # flag_env translates the API launcher's boolean feature alias into the
    # daemon spelling. The speed-bound reader defaults to off when unset.
    for spec in specs.values():
        key = spec.env_name
        alias = stack_env.get(f"ORCHESTRATOR_FEATURE_{spec.env_var}")
        if key in expected and alias in {"0", "1"}:
            stack_env.setdefault(key, spec.env_on if alias == "1" else spec.env_off)
    if "AUTOPILOT_SPEED_PHYSICAL_BOUND" not in policy:
        daemon_env.setdefault("AUTOPILOT_SPEED_PHYSICAL_BOUND", "0")

    errors = []
    for path, env, applied in (
        (
            STACK,
            stack_env,
            applies_environment(
                function(stack, "start_orchestrator"), "_apply_production_feature_env"
            ),
        ),
        (DAEMON, daemon_env, applies_environment(function(daemon, "main"), "authority_env")),
    ):
        if not applied:
            errors.append(f"{path}: production environment is not wired to launch")
        for key, value in sorted(expected.items()):
            if key.startswith("AUTOPILOT_") and env.get(key) != value:
                errors.append(f"{path}: {key} expected {value!r}, got {env.get(key)!r}")
    return errors


def python_modules(root: Path) -> dict[tuple[str, ...], Path]:
    modules = {}
    for directory in ("src", "scripts", "orchestration"):
        for path in (root / directory).rglob("*.py"):
            relative = path.relative_to(root)
            if any(part in {"test", "tests", "__pycache__"} for part in relative.parts[:-1]):
                continue
            if path.name.startswith("test_") or path.name in {"conftest.py", "test.py"}:
                continue
            name = relative.with_suffix("").parts
            modules[name[:-1] if path.name == "__init__.py" else name] = relative
    return modules


def imported_modules(
    module: tuple[str, ...], package: tuple[str, ...], tree: ast.Module, known: set
):
    def resolve(name: tuple[str, ...], level: int = 0):
        if level:
            return package[: len(package) - level + 1] + name if level <= len(package) else ()
        if name in known:
            return name
        # Direct script entrypoints can import siblings without a package prefix.
        if module[0] == "scripts":
            return next(
                (
                    package[:i] + name
                    for i in range(len(package), 0, -1)
                    if package[:i] + name in known
                ),
                name,
            )
        return name

    pending = list(tree.body)
    while pending:
        node = pending.pop()
        pending.extend(
            child
            for child in ast.iter_child_nodes(node)
            if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case))
        )
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield resolve(tuple(alias.name.split(".")))
        elif isinstance(node, ast.ImportFrom):
            name = tuple(node.module.split(".")) if node.module else ()
            base = resolve(name, node.level)
            yield base
            for alias in node.names:
                yield base + (alias.name,)
                if not node.level:
                    yield resolve(name + (alias.name,))


def unwired_modules(root: Path) -> list[str]:
    modules = python_modules(root)
    known = set(modules)
    imported = set()
    for module, path in modules.items():
        package = module if path.name == "__init__.py" else module[:-1]
        tree = ast.parse((root / path).read_bytes(), filename=str(path))
        imported.update(
            target for target in imported_modules(module, package, tree, known) if target != module
        )
    return sorted(
        path.as_posix()
        for module, path in modules.items()
        if module not in imported
        and path.name != "__init__.py"
        and (module[0] == "src" or module[:2] == ("scripts", "server"))
    )


def check_unwired(root: Path, allowlist: dict) -> list[str]:
    allowed = allowlist["allowed_unwired_modules"]
    errors = [
        f"{ALLOWLIST}: {path}: invalid unwired-module reason {reason!r}"
        for path, reason in sorted(allowed.items())
        if reason not in REASONS
    ]
    errors.extend(
        f"{path}: zero non-test static importers"
        for path in unwired_modules(root)
        if path not in allowed
    )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--eir-repo", type=Path)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    checks = {}

    def record(name, check):
        try:
            violations, note = check()
        except (
            OSError,
            ValueError,
            TypeError,
            NameError,
            AttributeError,
            KeyError,
            StopIteration,
            SyntaxError,
            yaml.YAMLError,
            subprocess.SubprocessError,
        ) as exc:
            violations, note = [f"{type(exc).__name__}: {exc}"], None
        status = "FAIL" if violations else "SKIP" if note else "PASS"
        checks[name] = {"status": status, "violations": violations, "note": note}

    def parity():
        master, source = master_registry(root, args.eir_repo)
        if master is None:
            return [], source
        topology = read_yaml((root / TOPOLOGY).read_text())
        lean = read_yaml((root / REGISTRY).read_text())
        return check_registry_parity(lean, master, topology.get("drafter_selection", {})), None

    record(
        "tmp_artifacts",
        lambda: (
            check_tmp_paths(
                root,
                read_yaml((root / REGISTRY).read_text()),
                read_yaml((root / ALLOWLIST).read_text()),
            ),
            None,
        ),
    )
    record("registry_parity", parity)
    record("autopilot_env", lambda: (check_autopilot(root), None))
    record(
        "static_importers",
        lambda: (check_unwired(root, read_yaml((root / ALLOWLIST).read_text())), None),
    )
    ok = all(check["status"] != "FAIL" for check in checks.values())
    if args.json:
        print(json.dumps({"ok": ok, "checks": checks}, indent=2, sort_keys=True))
    else:
        for name, check in checks.items():
            print(f"{check['status']} {name}")
            for detail in ([check["note"]] if check["note"] else []) + check["violations"]:
                print(f"  {detail}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
