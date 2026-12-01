#!/usr/bin/env python3
"""Unit, security, and reference-prompt tests for deterministic_compute (EVL-02)."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.features import Features, reset_features, set_features
from src.registry.production import build_tool_registry
from src.registry.tool_registry import (
    ToolCategory,
    ToolPermissions,
    ToolRegistry,
    load_from_yaml,
)
from src.tool_policy import TOOL_GROUPS
from src.tools import register_all_tools
from src.tools.compute import (
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_EXPONENT,
    MAX_EXPRESSION_LENGTH,
    MAX_FACTORIAL,
    MAX_PAREN_DEPTH,
    TOOL_NAME,
    WORKER_COMPUTE_ROLES,
    SandboxViolation,
    deterministic_compute,
    evaluate_numeric_expression,
    grant_compute_permissions,
    register_compute_tools,
)
from src.typed_decisions.effect_contracts import reuse_allowed

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_REGISTRY_YAML = REPO_ROOT / "orchestration" / "tool_registry.yaml"
MODEL_REGISTRY_YAML = REPO_ROOT / "orchestration" / "model_registry.yaml"

# Exact 5 reference prompts from benchmarks/results/scout/wg-lfm-1-20260812/correctness2_q0.sh.
# LFM2.5-1.2B scored 3/5 without a compute tool: passing Q1/Q3/Q4 (non-arithmetic)
# and failing both arithmetic items Q2 (17*23 -> 4931/4935, expected 391) and
# Q5 (3*4*6 marbles -> 360/456, expected 72).
WG_LFM_1_ARITHMETIC_PROMPTS = [
    {
        "id": "Q2",
        "prompt": "Compute 17 * 23. Reply with only the number.",
        "expression": "17 * 23",
        "expected_value": 391,
        "expected_exact": "391",
        "expected_decimal": "391",
        "prior_lfm12b_wrong_answers": ["4931", "4935"],
    },
    {
        "id": "Q5",
        "prompt": (
            "A shelf holds 3 boxes. Each box holds 4 jars. Each jar holds 6 marbles. "
            "How many marbles in total? Reply with only the number."
        ),
        "expression": "3 * 4 * 6",
        "expected_value": 72,
        "expected_exact": "72",
        "expected_decimal": "72",
        "prior_lfm12b_wrong_answers": ["360", "456"],
    },
]


class TestExactArithmeticAndPrecedence:
    """Core integer, rational, Decimal, and IEEE-754 float evaluation."""

    @pytest.mark.parametrize(
        ("expr", "expected_value", "expected_exact", "expected_decimal", "expected_type"),
        [
            ("17 * 23", 391, "391", "391", "int"),
            ("3 * 4 * 6", 72, "72", "72", "int"),
            ("2 + 3 * 4", 14, "14", "14", "int"),
            ("(2 + 3) * 4", 20, "20", "20", "int"),
            ("100 - 37 + 8", 71, "71", "71", "int"),
            ("-5 + +12", 7, "7", "7", "int"),
            ("-(3 + 4) * 2", -14, "-14", "-14", "int"),
            ("2 ** 3 ** 2", 512, "512", "512", "int"),
            ("-2 ** 2", -4, "-4", "-4", "int"),
            ("(-2) ** 2", 4, "4", "4", "int"),
            ("17 // 5", 3, "3", "3", "int"),
            ("17 % 5", 2, "2", "2", "int"),
            ("10 / 2", 5, "5", "5", "int"),
            ("1 / 4", 0.25, "1/4", "0.25", "fraction"),
            ("1 / 3 + 2 / 3", 1, "1", "1", "int"),
            ("2 ** -3", 0.125, "1/8", "0.125", "fraction"),
            ("(2 ** -3) * 8", 1, "1", "1", "int"),
            ("Fraction(1, 3) + Fraction(1, 6)", 0.5, "1/2", "0.5", "fraction"),
            ("Fraction('7/8') - Fraction('3/8')", 0.5, "1/2", "0.5", "fraction"),
            ("Fraction(-3, 4)", -0.75, "-3/4", "-0.75", "fraction"),
            ("Decimal('0.1') + Decimal('0.2')", 0.3, "0.3", "0.3", "decimal"),
            ("Decimal('100.00') / Decimal('4')", 25.0, "25", "25", "decimal"),
            ("Decimal('1.25') + Fraction(3, 4)", 2.0, "2", "2", "decimal"),
        ],
    )
    def test_exact_expressions(
        self, expr, expected_value, expected_exact, expected_decimal, expected_type
    ):
        res = deterministic_compute(expr)
        assert res["success"] is True, res
        assert res["error"] is None
        assert res["value"] == expected_value
        assert res["exact"] == expected_exact
        assert res["decimal"] == expected_decimal
        assert res["result_type"] == expected_type

    def test_ieee754_vs_exact_floats(self):
        # Default mode preserves standard IEEE-754 float literals
        ieee = deterministic_compute("0.1 + 0.2")
        assert ieee["success"] is True
        assert ieee["result_type"] == "float"
        assert ieee["value"] == pytest.approx(0.3)

        # exact_floats=True interprets float literals as exact base-10 Decimal
        exact = deterministic_compute("0.1 + 0.2", exact_floats=True)
        assert exact["success"] is True
        assert exact["result_type"] == "decimal"
        assert exact["exact"] == "0.3"
        assert exact["decimal"] == "0.3"
        assert exact["value"] == 0.3

    def test_decimal_places_formatting(self):
        res = deterministic_compute("1 / 3", decimal_places=4)
        assert res["success"] is True
        assert res["exact"] == "1/3"
        assert res["decimal"] == "0.3333"

        int_res = deterministic_compute("17 * 23", decimal_places=2)
        assert int_res["success"] is True
        assert int_res["exact"] == "391"
        assert int_res["decimal"] == "391.00"

    def test_repeat_determinism(self):
        expr = "Decimal('0.1') + Decimal('0.2') + Fraction(1, 4) * 2"
        outputs = [deterministic_compute(expr) for _ in range(5)]
        assert all(o == outputs[0] for o in outputs)


class TestWhitelistedMathFunctionsAndConstants:
    """Verify every whitelisted math function and constant works cleanly."""

    @pytest.mark.parametrize(
        ("expr", "expected"),
        [
            ("abs(-42)", 42),
            ("round(3.14159, 2)", 3.14),
            ("round(2.5)", 2),
            ("min(9, 2, 7, -3)", -3),
            ("min([9, 2, 7])", 2),
            ("max(9, 2, 7, -3)", 9),
            ("max((1, 5, 3))", 5),
            ("sum([1, 2, 3, 4])", 10),
            ("sum((10, 20), 5)", 35),
            ("sum(1, 2, 3, 4)", 10),
            ("pow(2, 10)", 1024),
            ("pow(2, 10, 1000)", 24),
            ("sqrt(144)", 12.0),
            ("sqrt(Decimal('2.25'))", 1.5),
            ("log(e)", 1.0),
            ("log(8, 2)", 3.0),
            ("log10(1000)", 3.0),
            ("log2(1024)", 10.0),
            ("exp(0)", 1.0),
            ("sin(pi / 2)", 1.0),
            ("cos(0)", 1.0),
            ("cos(tau)", 1.0),
            ("tan(0)", 0.0),
            ("floor(3.9)", 3),
            ("ceil(3.1)", 4),
            ("factorial(0)", 1),
            ("factorial(6)", 720),
            ("factorial(170)", math.factorial(170)),
            ("gcd(48, 18, 30)", 6),
            ("lcm(4, 6, 15)", 60),
            ("comb(10, 3)", 120),
            ("perm(10, 3)", 720),
            ("perm(5)", 120),
            ("pi", math.pi),
            ("e", math.e),
            ("tau", math.tau),
        ],
    )
    def test_whitelisted_call_or_constant(self, expr, expected):
        res = deterministic_compute(expr)
        assert res["success"] is True, res
        if isinstance(expected, float):
            assert res["value"] == pytest.approx(expected, rel=1e-12)
        else:
            assert res["value"] == expected


class TestCleanMathAndValidationErrors:
    """Clean structured errors for invalid math domains and inputs."""

    @pytest.mark.parametrize(
        ("expr", "expected_error_type"),
        [
            ("1 / 0", "math_error"),
            ("10 // 0", "math_error"),
            ("10 % 0", "math_error"),
            ("Decimal('1') / Decimal('0')", "math_error"),
            ("Fraction(1, 0)", "math_error"),
            ("0 ** -1", "math_error"),
            ("sqrt(-1)", "math_error"),
            ("log(0)", "math_error"),
            ("log(-5)", "math_error"),
            ("log(8, 1)", "math_error"),
            ("log10(0)", "math_error"),
            ("log2(-2)", "math_error"),
            ("exp(1000)", "math_error"),
            ("(-2) ** 0.5", "math_error"),
            ("factorial(-1)", "math_error"),
            ("factorial(3.5)", "math_error"),
            ("comb(-1, 2)", "math_error"),
            ("perm(-1, 2)", "math_error"),
            ("pow(2, 3, 0)", "math_error"),
            ("", "syntax_error"),
            ("   ", "syntax_error"),
            ("1 + * 2", "syntax_error"),
        ],
    )
    def test_clean_errors(self, expr, expected_error_type):
        res = deterministic_compute(expr)
        assert res["success"] is False
        assert res["value"] is None
        assert res["error"]
        assert res["error_type"] == expected_error_type

    def test_invalid_optional_params_refused(self):
        assert deterministic_compute("1 + 1", decimal_places=-1)["success"] is False
        assert deterministic_compute("1 + 1", decimal_places=51)["success"] is False
        assert deterministic_compute("1 + 1", decimal_places=True)["success"] is False  # type: ignore[arg-type]
        assert deterministic_compute("1 + 1", exact_floats="yes")["success"] is False  # type: ignore[arg-type]


class TestSandboxSecurityAndDosNegativeControls:
    """Adversarial sandbox-escape and resource-exhaustion payloads must ALL fail closed."""

    ADVERSARIAL_PAYLOADS = [
        # Code execution & import escapes
        "__import__('os').system('id')",
        "__import__('subprocess').check_output(['id'])",
        "eval('1 + 1')",
        "exec('import os')",
        "compile('1 + 1', '<x>', 'eval')",
        "open('/etc/passwd').read()",
        "getattr(abs, '__class__')",
        "globals()",
        "locals()",
        "vars()",
        "dir()",
        "__builtins__",
        # Attribute & MRO traversal escapes
        "(1).__class__.__mro__[1].__subclasses__()",
        "().__class__.__base__.__subclasses__()",
        "abs.__name__",
        "Decimal('1').__class__",
        "Fraction(1, 2).numerator",
        # Subscript, lambda, comprehension, walrus, f-string, multi-statement
        "[1, 2, 3][0]",
        "(lambda x: x + 1)(5)",
        "[x for x in (1, 2, 3)]",
        "(x for x in (1, 2, 3))",
        "{x: x for x in (1, 2)}",
        "{1, 2, 3}",
        "{'a': 1}",
        "(x := 5)",
        "import os",
        "1; 2",
        "f'{1 + 1}'",
        "round(1.5, ndigits=1)",
        "sum(*[1, 2])",
        # Non-numeric & boolean literals / forbidden operators
        "'a' * 1000000",
        "[1] * 1000000",
        "(1, 2) + (3, 4)",
        "1 << 1000000",
        "1 & 2",
        "1 | 2",
        "~1",
        "True + True",
        "None",
        "Decimal('__import__')",
        "Fraction('1 / 2; import os')",
        # DoS resource exhaustion (exponent, factorial, combinatorial, Decimal, bits)
        "9 ** 9 ** 9",
        f"2 ** {MAX_EXPONENT + 1}",
        f"2 ** -{MAX_EXPONENT + 1}",
        "(2 ** 1000) ** 1000",
        ("9" * 18) + " ** 1000",
        "pow(9, 99999999)",
        f"factorial({MAX_FACTORIAL + 1})",
        "factorial(100000)",
        "comb(1000000, 500000)",
        "perm(1000000, 1000)",
        "perm(200)",
        "Decimal('1e9999999')",
        "round(1.5, 100000)",
        # Nesting, node count, and length caps
        "(" * (MAX_PAREN_DEPTH + 5) + "1" + ")" * (MAX_PAREN_DEPTH + 5),
        "1 + (" * (MAX_AST_DEPTH + 2) + "1" + ")" * (MAX_AST_DEPTH + 2),
        " + ".join(["1"] * (MAX_AST_NODES + 10)),
        "1 + " * (MAX_EXPRESSION_LENGTH // 2) + "1",
        "1 + 2\x00",
    ]

    @pytest.mark.parametrize("payload", ADVERSARIAL_PAYLOADS)
    def test_adversarial_payload_refused(self, payload: str):
        res = deterministic_compute(payload)
        assert res["success"] is False, f"Payload was NOT refused: {payload!r} -> {res}"
        assert res["value"] is None
        assert res["error"]
        assert res["error_type"] in ("sandbox_violation", "syntax_error")

    def test_evaluate_raises_sandbox_violation_on_escape(self):
        with pytest.raises(SandboxViolation):
            evaluate_numeric_expression("(1).__class__.__mro__")
        with pytest.raises(SandboxViolation):
            evaluate_numeric_expression("9 ** 9 ** 9")
        with pytest.raises(SandboxViolation):
            evaluate_numeric_expression("factorial(100000)")

    def test_compute_module_contains_zero_eval_exec_compile_getattr_calls(self):
        """Static AST audit: compute.py must never call eval/exec/compile/getattr."""
        source = (REPO_ROOT / "src" / "tools" / "compute.py").read_text()
        tree = ast.parse(source)
        forbidden_names = {"eval", "exec", "compile", "getattr", "__import__"}
        forbidden_attrs = {"eval", "exec", "getattr", "__import__"}
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in forbidden_names:
                    found.append((node.lineno, node.func.id))
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in forbidden_attrs:
                        found.append((node.lineno, node.func.attr))
                    elif node.func.attr == "compile" and not (
                        isinstance(node.func.value, ast.Name) and node.func.value.id == "re"
                    ):
                        found.append((node.lineno, "compile"))
        assert found == [], f"Forbidden dynamic call(s) in compute.py: {found}"


class TestRegistryWiringAndWorkerPermissions:
    """Discovery, invocation, and least-privilege worker-role access via ToolRegistry."""

    @pytest.mark.parametrize(
        "role",
        [
            "worker_general",
            "worker_math",
            "worker_explore",
            "worker_summarize",
            "worker_vision",
            "toolrunner",
            "frontdoor",
            "coder_escalation",
            "architect_general",
            "architect_critic",
        ],
    )
    def test_production_registry_exposes_and_invokes_for_roles(self, role: str):
        reg = build_tool_registry(SimpleNamespace(tools=True, scripts=False))
        assert reg is not None
        assert reg.can_use_tool(role, TOOL_NAME) is True

        listed_names = {t["name"] for t in reg.list_tools(role=role)}
        assert TOOL_NAME in listed_names

        # Execute BOTH wg-lfm-1-20260812 reference arithmetic prompts via ToolRegistry
        for item in WG_LFM_1_ARITHMETIC_PROMPTS:
            out = reg.invoke(TOOL_NAME, role=role, expression=item["expression"])
            assert out["success"] is True, out
            assert out["value"] == item["expected_value"]
            assert out["exact"] == item["expected_exact"]
            assert out["decimal"] == item["expected_decimal"]
            assert str(out["value"]) not in item["prior_lfm12b_wrong_answers"]

        log_entries = reg.get_invocation_log()
        assert len(log_entries) >= len(WG_LFM_1_ARITHMETIC_PROMPTS)
        assert all(e.tool_name == TOOL_NAME and e.role == role and e.success for e in log_entries[-2:])

    def test_least_privilege_preserved_for_workers(self):
        reg = build_tool_registry(SimpleNamespace(tools=True, scripts=False))
        assert reg is not None

        # worker_general gains deterministic_compute but MUST stay denied write_file,
        # run_shell, web_search, python_eval, and unsafe eval()-based calculate.
        assert reg.can_use_tool("worker_general", TOOL_NAME) is True
        assert reg.can_use_tool("worker_general", "write_file") is False
        assert reg.can_use_tool("worker_general", "run_shell") is False
        assert reg.can_use_tool("worker_general", "web_search") is False
        assert reg.can_use_tool("worker_general", "python_eval") is False
        assert reg.can_use_tool("worker_general", "calculate") is False

        # worker_math / worker_explore / worker_summarize receive ONLY deterministic_compute.
        for role in ("worker_math", "worker_explore", "worker_summarize"):
            assert [t["name"] for t in reg.list_tools(role=role)] == [TOOL_NAME]
            assert reg.can_use_tool(role, "write_file") is False
            assert reg.can_use_tool(role, "run_shell") is False
            assert reg.can_use_tool(role, "web_search") is False

        # Unknown role remains denied under legacy permissions.
        assert reg.can_use_tool("untrusted_guest_role", TOOL_NAME) is False
        with pytest.raises(PermissionError):
            reg.invoke(TOOL_NAME, role="untrusted_guest_role", expression="1 + 1")

    def test_explicit_forbidden_tools_not_overridden(self):
        reg = ToolRegistry()
        reg.set_role_permissions(
            "worker_general",
            ToolPermissions(
                web_access=False,
                allowed_categories=[ToolCategory.FILE],
                forbidden_tools=[TOOL_NAME],
            ),
        )
        register_compute_tools(reg, grant_permissions=True)
        assert reg.can_use_tool("worker_general", TOOL_NAME) is False

    def test_register_all_tools_wires_compute_and_workers(self):
        reg = ToolRegistry()
        count = register_all_tools(reg)
        assert count > 0
        assert TOOL_NAME in reg._tools
        for role in WORKER_COMPUTE_ROLES:
            assert reg.can_use_tool(role, TOOL_NAME) is True
        res = reg.invoke(TOOL_NAME, role="worker_general", expression="17 * 23")
        assert res["success"] is True and res["value"] == 391

    def test_yaml_registry_and_effect_contract_and_metadata(self):
        reg = ToolRegistry()
        loaded = load_from_yaml(reg, TOOL_REGISTRY_YAML)
        assert loaded > 0
        reg.load_permissions_from_registry(MODEL_REGISTRY_YAML)

        assert TOOL_NAME in reg._tools
        assert TOOL_NAME in reg.get_read_only_tools()
        assert TOOL_NAME in reg.get_chainable_tools()
        assert TOOL_NAME in TOOL_GROUPS["group:math"]
        assert reuse_allowed(TOOL_NAME) is True

        res = reg.invoke(TOOL_NAME, role="worker_math", expression="3 * 4 * 6")
        assert res["success"] is True and res["value"] == 72

    def test_cascading_policy_allows_under_read_only_and_no_web(self):
        try:
            set_features(Features(cascading_tool_policy=True))
            reg = build_tool_registry(SimpleNamespace(tools=True, scripts=False))
            assert reg is not None
            ctx = {"read_only": True, "no_web": True}
            for role in ("worker_general", "worker_math", "worker_explore", "frontdoor"):
                assert reg.can_use_tool(role, TOOL_NAME, context=ctx) is True
                out = reg.invoke(TOOL_NAME, role=role, context=ctx, expression="17 * 23")
                assert out["success"] is True and out["value"] == 391
        finally:
            reset_features()

    def test_structured_tool_output_production_envelope(self):
        """Production mode (structured_tool_output=True) wraps compute output cleanly."""
        from src.registry.tool_registry import ToolOutput

        try:
            set_features(Features(structured_tool_output=True))
            reg = build_tool_registry(SimpleNamespace(tools=True, scripts=False))
            assert reg is not None
            env = reg.invoke(TOOL_NAME, role="worker_general", expression="17 * 23")
            assert isinstance(env, ToolOutput)
            assert env.ok is True
            assert env.status == "success"
            assert env.side_effects_declared == ["read_only"]
            assert env.output["success"] is True
            assert env.output["value"] == 391
            assert env.output["exact"] == "391"
        finally:
            reset_features()

    def test_grant_compute_permissions_custom_roles(self):
        reg = ToolRegistry()
        register_compute_tools(reg, grant_permissions=False)
        granted = grant_compute_permissions(reg, roles=["custom_worker"])
        assert granted == ["custom_worker"]
        assert reg.can_use_tool("custom_worker", TOOL_NAME) is True
        assert reg.can_use_tool("other_worker", TOOL_NAME) is False
