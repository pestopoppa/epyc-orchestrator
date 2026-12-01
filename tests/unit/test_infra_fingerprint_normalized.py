"""B5-03: the evaluator fingerprint is hashed over NORMALIZED sources.

Pins:
* comment / whitespace / formatting / docstring edits of an evaluator ``.py`` (and
  comment / layout / key-order edits of an evaluator ``.yaml``) do not move the
  evaluator digest, so they no longer split the AP-55 regime;
* any semantic change (a literal, a name, control flow) still does;
* the method is stamped (``evaluator_digest_method``) and the schema version bumped;
* ``compare_infra_fingerprints`` reports a raw-bytes (pre-B5-03) row against a
  normalized row as UNVERIFIED on the evaluator, naming both methods, never crashing;
* every module defining a scoring entry point is inside DEFAULT_EVALUATOR_PATHS,
  so moved scoring code cannot escape the fingerprint.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.autopilot_core import infra_fingerprint as inf  # noqa: E402
from src.autopilot_core.infra_fingerprint import (  # noqa: E402
    COMPARABLE,
    DEFAULT_EVALUATOR_PATHS,
    EVALUATOR_DIGEST_METHOD,
    EVALUATOR_DIGEST_METHOD_LEGACY,
    INFRA_FINGERPRINT_SCHEMA_VERSION,
    NON_COMPARABLE,
    UNVERIFIED,
    collect_infra_fingerprint,
    compare_infra_fingerprints,
    evaluator_digest_method,
    normalized_python_digest,
    normalized_yaml_digest,
    regime_digest,
)

# ── normalization: invariance and sensitivity ─────────────────────────────────

_BASE_PY = '''"""Module docstring."""

import math


def score(answer, expected):
    """Return 1.0 on an exact match."""
    if answer == expected:
        return 1.0
    return 0.0


class Rubric:
    """Rubric docstring."""

    WEIGHT = 0.5

    def apply(self, x):
        return x * self.WEIGHT
'''

_COSMETIC_VARIANTS = {
    "comments": _BASE_PY.replace(
        "import math\n", "import math  # trailing comment\n# a full-line comment\n"
    ),
    "docstrings": _BASE_PY.replace('"""Module docstring."""', '"""Totally rewritten."""')
    .replace('"""Return 1.0 on an exact match."""', '"""Different words, same code."""')
    .replace('    """Rubric docstring."""\n', ""),
    "formatting": (
        '"""Module docstring."""\nimport math\ndef score( answer,expected ):\n'
        '    """Return 1.0 on an exact match."""\n'
        "    if (answer==expected): return 1.0\n    return 0.0\n"
        "class Rubric:\n    WEIGHT=0.5\n    def apply(self,x): return x*self.WEIGHT\n"
    ),
    "blank_lines_and_line_numbers": "\n\n\n" + _BASE_PY.replace("\n\n\n", "\n\n\n\n\n"),
    "quote_style": _BASE_PY.replace('"""Module docstring."""', "'''Module docstring.'''"),
}

_SEMANTIC_VARIANTS = {
    "literal": _BASE_PY.replace("return 1.0", "return 0.9"),
    "operator": _BASE_PY.replace("answer == expected", "answer != expected"),
    "name": _BASE_PY.replace("def score(", "def score_v2("),
    "argument": _BASE_PY.replace("def score(answer, expected)", "def score(answer, expected, k=1)"),
    "class_constant": _BASE_PY.replace("WEIGHT = 0.5", "WEIGHT = 0.6"),
    "new_statement": _BASE_PY.replace("import math\n", "import math\nimport re\n"),
    "non_leading_string": _BASE_PY.replace(
        "        return 1.0\n", "        return 1.0\n    'not a docstring'\n"
    ),
}


@pytest.mark.parametrize("variant", sorted(_COSMETIC_VARIANTS))
def test_python_digest_ignores_cosmetic_edits(variant):
    assert normalized_python_digest(_COSMETIC_VARIANTS[variant]) == normalized_python_digest(
        _BASE_PY
    )


@pytest.mark.parametrize("variant", sorted(_SEMANTIC_VARIANTS))
def test_python_digest_tracks_semantic_edits(variant):
    assert normalized_python_digest(_SEMANTIC_VARIANTS[variant]) != normalized_python_digest(
        _BASE_PY
    )


def test_docstring_removal_still_distinguishes_code_after_it():
    a = 'def f():\n    """doc"""\n    return 1\n'
    b = 'def f():\n    """doc"""\n    return 2\n'
    assert normalized_python_digest(a) != normalized_python_digest(b)


_BASE_YAML = "suites:\n  math:\n    weight: 1.0\n    tiers: [1, 2]\n  code:\n    weight: 0.5\n"


def test_yaml_digest_ignores_comments_layout_and_key_order():
    variant = (
        "# registry header comment\n"
        "suites:\n"
        "  code: {weight: 0.5}   # inline comment\n"
        "  math:\n"
        "    tiers:\n      - 1\n      - 2\n"
        "    weight: 1.0\n"
    )
    assert normalized_yaml_digest(variant) == normalized_yaml_digest(_BASE_YAML)


@pytest.mark.parametrize(
    "variant",
    [
        _BASE_YAML.replace("weight: 0.5", "weight: 0.6"),
        _BASE_YAML.replace("[1, 2]", "[1, 2, 3]"),
        _BASE_YAML.replace("code:", "coding:"),
    ],
)
def test_yaml_digest_tracks_semantic_edits(variant):
    assert normalized_yaml_digest(variant) != normalized_yaml_digest(_BASE_YAML)


# ── the evaluator component of a collected fingerprint ────────────────────────


def _evaluator_root(tmp_path: Path, py: str = _BASE_PY, yml: str = _BASE_YAML) -> Path:
    root = tmp_path / "orch"
    (root / "scripts/autopilot").mkdir(parents=True, exist_ok=True)
    (root / "orchestration").mkdir(parents=True, exist_ok=True)
    (root / "scripts/autopilot/eval_tower.py").write_text(py)
    (root / "orchestration/eval_registry.yaml").write_text(yml)
    return root


def _collect(root: Path, tmp_path: Path) -> dict:
    return collect_infra_fingerprint(
        orchestrator_root=root,
        stack_state={},
        fallback_binary=None,
        proc_root=tmp_path / "noproc",
        sys_root=tmp_path / "nosys",
    )


def test_collected_fingerprint_stamps_method_and_schema(tmp_path):
    assert INFRA_FINGERPRINT_SCHEMA_VERSION >= 2
    fp = _collect(_evaluator_root(tmp_path), tmp_path)
    assert fp["schema_version"] == INFRA_FINGERPRINT_SCHEMA_VERSION
    assert fp["evaluator_digest_method"] == EVALUATOR_DIGEST_METHOD
    assert fp["components"]["evaluator"]["digest_method"] == EVALUATOR_DIGEST_METHOD
    assert "raw_fallback" not in fp["components"]["evaluator"]
    assert evaluator_digest_method(fp) == EVALUATOR_DIGEST_METHOD


def test_cosmetic_evaluator_edit_keeps_regime(tmp_path):
    a = _collect(_evaluator_root(tmp_path / "a"), tmp_path)
    b = _collect(
        _evaluator_root(
            tmp_path / "b",
            py=_COSMETIC_VARIANTS["formatting"],
            yml="# comment\n" + _BASE_YAML,
        ),
        tmp_path,
    )
    assert a["component_digests"]["evaluator"] == b["component_digests"]["evaluator"]
    assert regime_digest(a) == regime_digest(b)


def test_semantic_evaluator_edit_splits_regime(tmp_path):
    a = _collect(_evaluator_root(tmp_path / "a"), tmp_path)
    b = _collect(_evaluator_root(tmp_path / "b", py=_SEMANTIC_VARIANTS["literal"]), tmp_path)
    assert a["component_digests"]["evaluator"] != b["component_digests"]["evaluator"]
    assert regime_digest(a) != regime_digest(b)
    verdict = compare_infra_fingerprints(a, b)
    assert verdict["status"] == NON_COMPARABLE
    assert "evaluator" in verdict["differing_components"]


def test_unparsable_evaluator_falls_back_to_raw_and_is_flagged(tmp_path):
    root = _evaluator_root(tmp_path, py="def broken(:\n")
    fp = _collect(root, tmp_path)
    ev = fp["components"]["evaluator"]
    assert ev["raw_fallback"] == ["scripts/autopilot/eval_tower.py"]
    assert ev["files"]["scripts/autopilot/eval_tower.py"]


# ── comparing old-method (raw bytes) vs normalized fingerprints ───────────────


def _synthetic(evaluator: str, *, method: str | None) -> dict:
    digests = {name: f"{name}-d" for name in inf.COMPONENTS}
    digests["evaluator"] = evaluator
    fp = {
        "schema_version": 1 if method is None else INFRA_FINGERPRINT_SCHEMA_VERSION,
        "component_digests": digests,
        "digest": inf._digest(digests),
        "kernel_evidence": "live",
    }
    if method is not None:
        fp["evaluator_digest_method"] = method
    return fp


def test_legacy_fingerprint_reads_as_raw_method():
    assert evaluator_digest_method(_synthetic("x", method=None)) == EVALUATOR_DIGEST_METHOD_LEGACY
    assert evaluator_digest_method(None) == ""
    assert evaluator_digest_method({}) == ""


@pytest.mark.parametrize("same_digest", [True, False])
def test_old_vs_new_method_is_unverified_not_crash(same_digest):
    old = _synthetic("ev-old", method=None)
    new = _synthetic("ev-old" if same_digest else "ev-new", method=EVALUATOR_DIGEST_METHOD)
    for cand, ref in ((old, new), (new, old)):
        verdict = compare_infra_fingerprints(cand, ref)
        assert verdict["status"] == UNVERIFIED
        assert verdict["unverified_components"] == ["evaluator"]
        assert verdict["differing_components"] == []
        assert verdict["evaluator_method_mismatch"] is True
        assert set(verdict["evaluator_digest_methods"].values()) == {
            EVALUATOR_DIGEST_METHOD,
            EVALUATOR_DIGEST_METHOD_LEGACY,
        }
        assert "evaluator digest method" in verdict["reason"]


def test_old_vs_new_method_still_reports_other_differences():
    old = _synthetic("ev", method=None)
    new = _synthetic("ev", method=EVALUATOR_DIGEST_METHOD)
    new["component_digests"]["models"] = "models-other"
    new["digest"] = inf._digest(new["component_digests"])
    verdict = compare_infra_fingerprints(new, old)
    assert verdict["status"] == NON_COMPARABLE
    assert verdict["differing_components"] == ["models"]
    assert "evaluator" in verdict["unverified_components"]


def test_same_method_both_sides_compares_normally():
    a = _synthetic("ev", method=EVALUATOR_DIGEST_METHOD)
    b = _synthetic("ev", method=EVALUATOR_DIGEST_METHOD)
    verdict = compare_infra_fingerprints(a, b)
    assert verdict["status"] == COMPARABLE
    assert verdict["evaluator_method_mismatch"] is False
    legacy = compare_infra_fingerprints(_synthetic("ev", method=None), _synthetic("ev", method=None))
    assert legacy["status"] == COMPARABLE


def test_compare_tolerates_malformed_component_digests():
    a = _synthetic("ev", method=EVALUATOR_DIGEST_METHOD)
    b = {"digest": "x", "component_digests": "garbage", "components": "garbage"}
    verdict = compare_infra_fingerprints(a, b)
    assert verdict["status"] == UNVERIFIED


# ── scoring entry points must sit inside DEFAULT_EVALUATOR_PATHS ──────────────

#: Scoring entry points the AutoPilot evaluator uses, and the module that defines
#: each. If one moves, update this table AND DEFAULT_EVALUATOR_PATHS (an era event).
SCORING_ENTRY_POINTS: dict[str, str] = {
    "score_answer": "scripts/benchmark/debug_scorer.py",
    "score_answer_deterministic": "scripts/benchmark/seeding_scoring.py",
    "score_answer_or_error": "scripts/benchmark/seeding_scoring.py",
    "aggregate_rubric_score": "scripts/autopilot/rubric_scoring.py",
    "build_rubric_judge_prompt": "scripts/autopilot/rubric_scoring.py",
    "deterministic_rubric_fallback": "scripts/autopilot/rubric_scoring.py",
    "score_math_rebaseline_answers": "scripts/autopilot/eval_tower.py",
    "_parse_rubric_judge_scores": "scripts/autopilot/eval_tower.py",
    "_scores_from_rubric_payload": "scripts/autopilot/eval_tower.py",
    "quality_from": "src/autopilot_core/tier_specs.py",
    "task_rate_objectives_from": "src/autopilot_core/tier_specs.py",
}

#: Imported names that are scoring entry points by naming convention.
_SCORING_NAME = re.compile(
    r"(^_?score_|_scorer$|^aggregate_\w*score|rubric_judge_prompt|rubric_fallback|^judge_score)"
)
_IMPORT_SEARCH_DIRS = ("scripts/autopilot", "scripts/benchmark", "")


def _top_level_defs(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _resolve_module(root: Path, importer: Path, module: str | None, level: int) -> str | None:
    """Repo-relative path of the module an ``ImportFrom`` names, or None if not in-repo."""
    parts = (module or "").split(".") if module else []
    if level:
        base = importer.parent
        for _ in range(level - 1):
            base = base.parent
        candidates = [base.joinpath(*parts)]
    elif len(parts) > 1:
        candidates = [root.joinpath(*parts)]
    else:
        candidates = [root / d / parts[0] if d else root / parts[0] for d in _IMPORT_SEARCH_DIRS]
    for cand in candidates:
        for path in (cand.with_suffix(".py"), cand / "__init__.py"):
            if path.is_file():
                return path.relative_to(root).as_posix()
    return None


def scoring_entry_violations(
    root: Path,
    evaluator_paths: tuple[str, ...],
    entry_points: dict[str, str],
) -> list[str]:
    """Every way a scoring entry point escapes ``evaluator_paths``; ``[]`` when none."""
    listed = set(evaluator_paths)
    problems: list[str] = []
    for name, rel in sorted(entry_points.items()):
        path = root / rel
        if rel not in listed:
            problems.append(f"{name}: defining module {rel} not in DEFAULT_EVALUATOR_PATHS")
        if not path.is_file() or name not in _top_level_defs(path):
            problems.append(f"{name}: no longer defined in {rel} (moved? update both tables)")
    # Module-level scoring imports of every evaluator module must resolve inside the set.
    for rel in evaluator_paths:
        path = root / rel
        if path.suffix != ".py" or not path.is_file():
            continue
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ImportFrom):
                continue
            scoring = [a.name for a in node.names if _SCORING_NAME.search(a.name)]
            if not scoring:
                continue
            target = _resolve_module(root, path, node.module, node.level)
            if target is not None and target not in listed:
                problems.append(
                    f"{rel} imports {','.join(scoring)} from {target}, "
                    "which is not in DEFAULT_EVALUATOR_PATHS"
                )
    return problems


def test_scoring_entry_modules_are_fingerprinted():
    assert scoring_entry_violations(REPO_ROOT, DEFAULT_EVALUATOR_PATHS, SCORING_ENTRY_POINTS) == []


def test_scoring_entry_guard_fails_when_scorer_moves_outside(tmp_path):
    root = tmp_path / "repo"
    (root / "scripts/autopilot").mkdir(parents=True)
    (root / "scripts/autopilot/eval_tower.py").write_text(
        "from moved_scorer import score_answer_fast\n\ndef run():\n    return 1\n"
    )
    (root / "scripts/autopilot/moved_scorer.py").write_text("def score_answer_fast():\n    return 1\n")
    (root / "scripts/autopilot/rubric_scoring.py").write_text("X = 1\n")
    paths = ("scripts/autopilot/eval_tower.py", "scripts/autopilot/rubric_scoring.py")
    # 1. Import-graph guard: eval_tower pulls a scorer from an unlisted module.
    problems = scoring_entry_violations(root, paths, {})
    assert problems and "moved_scorer.py" in problems[0]
    # 2. Registry guard: an entry point defined in an unlisted module.
    problems = scoring_entry_violations(
        root, paths, {"score_answer_fast": "scripts/autopilot/moved_scorer.py"}
    )
    assert any("not in DEFAULT_EVALUATOR_PATHS" in p for p in problems)
    # 3. Registry guard: an entry point that moved away from its recorded module.
    problems = scoring_entry_violations(
        root, paths, {"score_answer_fast": "scripts/autopilot/rubric_scoring.py"}
    )
    assert any("no longer defined" in p for p in problems)
    # Listing the module clears every violation.
    assert (
        scoring_entry_violations(
            root,
            paths + ("scripts/autopilot/moved_scorer.py",),
            {"score_answer_fast": "scripts/autopilot/moved_scorer.py"},
        )
        == []
    )


def test_real_evaluator_sources_normalize_without_fallback():
    for rel in DEFAULT_EVALUATOR_PATHS:
        path = REPO_ROOT / rel
        assert path.is_file(), rel
        digest, normalized = inf._normalized_file_digest(path)
        assert digest and normalized, rel
