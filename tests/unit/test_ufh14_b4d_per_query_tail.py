"""UFH14-B4d: preserve prompt bytes before per-query CoT material."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.features import Features, _FEATURE_REGISTRY, get_features
from src.graph.helpers import _rebase_prompt_layout, apply_cot_prefix
from src.runtime_flag_spec import compute_drift, load_spec, spec_coverage

ROOT = Path(__file__).resolve().parents[2]
FLAG = "per_query_material_at_tail"
SITES = (
    ("src/graph/helpers.py", "_execute_turn", "prompt"),
    ("src/api/routes/chat_pipeline/stream_adapter.py", "_stream_repl", "escalation_prompt"),
)


def _inject_at_site(site, prompt, cot_prefix, at_tail):
    """Execute the actual injection block without model/REPL or HTTP setup.

    Extract the enclosing conditional, so tests cover the feature lookup, guard,
    helper arguments and assignment at each production site, not a reconstruction.
    """
    path, function, output = site
    tree = ast.parse((ROOT / path).read_text())
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == function
    )
    block = next(
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.If)
        and any(
            isinstance(c, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "cot_prefix" for t in c.targets)
            for c in n.body
        )
    )
    config = {"cot_prefix": cot_prefix, "n_tokens": 4096}
    flags = Features(per_query_material_at_tail=at_tail)
    namespace = {
        "prompt": prompt,
        "root_prompt": prompt,
        "escalation_prompt": None,
        "state": SimpleNamespace(think_harder_config=config.copy()),
        "decision": SimpleNamespace(
            should_think_harder=True, config_override=config, reason="retry"
        ),
        "llm_kwargs": {},
        "features": lambda: flags,
        "_get_features": lambda: flags,
        "apply_cot_prefix": apply_cot_prefix,
        "log": SimpleNamespace(info=lambda *args: None),
    }
    # Ignore the unrelated escalation branches of the streaming conditional.
    block.orelse = []
    exec(compile(ast.Module(body=[block], type_ignores=[]), path, "exec"), namespace)
    if output == "prompt":
        assert namespace["state"].think_harder_config is None
        assert namespace["llm_kwargs"] == {"n_tokens": 4096}
    return namespace[output] if namespace[output] is not None else prompt


@pytest.mark.parametrize("site", SITES, ids=["graph", "stream"])
@pytest.mark.parametrize("prompt", ["## System\nStable rules", "## System\nStable rules\n"])
@pytest.mark.parametrize("at_tail", [False, True])
def test_injection_sites_preserve_expected_bytes(site, prompt, at_tail):
    cot = "Think carefully.\n\n"
    plain = _inject_at_site(site, prompt, "", at_tail)
    injected = _inject_at_site(site, prompt, cot, at_tail)
    assert plain == prompt
    if at_tail:
        assert injected == prompt + ("" if prompt.endswith("\n") else "\n") + cot
        assert len(os.path.commonprefix([plain, injected])) == len(prompt)
    else:
        assert injected.encode() == (cot + prompt).encode()
        assert os.path.commonprefix([plain, injected]) == ""


@pytest.mark.parametrize("at_tail", [False, True])
@pytest.mark.parametrize("cot", ["", None])
def test_empty_cot_is_identity(at_tail, cot):
    prompt = "stable\n\nunchanged λ\n"
    assert apply_cot_prefix(prompt, cot, at_tail=at_tail) is prompt


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("", "CoT"),
        ("stable", "stable\nCoT"),
        ("stable\n", "stable\nCoT"),
        ("stable\n\n", "stable\n\nCoT"),
    ],
)
def test_tail_separator_never_changes_existing_bytes(prompt, expected):
    assert apply_cot_prefix(prompt, "CoT", at_tail=True) == expected


def test_registration_defaults_environment_and_zero_drift(monkeypatch, tmp_path):
    monkeypatch.delenv("ORCHESTRATOR_PER_QUERY_MATERIAL_AT_TAIL", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_PER_QUERY_MATERIAL_AT_TAIL", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "absent.json"))
    spec = next(s for s in _FEATURE_REGISTRY if s.name == FLAG)
    assert spec.env_var == "PER_QUERY_MATERIAL_AT_TAIL"
    assert spec.default_test is False and spec.default_prod is False
    assert Features().per_query_material_at_tail is False
    for production in (False, True):
        assert get_features(production=production).per_query_material_at_tail is False
    tracked = load_spec()
    assert FLAG in tracked.flags
    # Other experiments may already have spec gaps/pins; this flag adds no drift.
    missing, unknown = spec_coverage(tracked)
    assert FLAG not in missing + unknown
    assert not [
        d for d in compute_drift(tracked, live_path=tmp_path / "absent.json") if d.flag == FLAG
    ]
    for value, expected in (("1", True), ("0", False)):
        monkeypatch.setenv("ORCHESTRATOR_PER_QUERY_MATERIAL_AT_TAIL", value)
        for production in (False, True):
            assert get_features(production=production).per_query_material_at_tail is expected


@pytest.mark.parametrize("at_tail", [False, True])
def test_layout_rebase_accounts_for_cot_placement(monkeypatch, at_tail):
    from src.backends import prompt_layout

    monkeypatch.setenv(prompt_layout.LOG_ENV, "1")
    prompt = "## System\nstable\n## Task\nquery"
    final = apply_cot_prefix(prompt, "Think carefully.\n", at_tail=at_tail)
    try:
        prompt_layout.record_prompt(prompt, sections=[("system", 0, len(prompt))])
        before = prompt_layout.peek_layout()
        assert before is not None
        _rebase_prompt_layout(final, prompt)
        after = prompt_layout.peek_layout()
        offset = 0 if at_tail else len("Think carefully.\n")
        assert after["layout_chars"] == offset + len(prompt)
        assert after["tail_chars"] == len(final) - offset - len(prompt)
        assert after["head_sha256_12"] == prompt_layout.h12(final[: prompt_layout.HEAD_CHARS])
        assert [b["start"] for b in after["blocks"]] == [
            b["start"] + offset for b in before["blocks"]
        ]
    finally:
        prompt_layout.clear_layout()


def test_stream_imports_shared_helper():
    from src.api.routes.chat_pipeline import stream_adapter

    assert stream_adapter.apply_cot_prefix is apply_cot_prefix
