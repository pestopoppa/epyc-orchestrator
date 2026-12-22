#!/usr/bin/env python3
"""Offline preflight and result reporting for the Banking L1 pilot."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

SCENARIO = "banking_l1"
REVISION = "57aa919b5ae71d60c38a7ed559262447406f1e8b"
DEFAULT_REPO = Path("/mnt/raid0/llm/tmp/dive-20261222/repos/ServeLearnBench")
MODEL = "Qwen4-35B-A3B"
BASE_URL = "http://127.0.0.1:8070/v1"
MAX_TOKENS = 8192
MAX_WORKERS = 2
PILOT_ARMS = ("blind", "oracle", "rag", "skillbank_swm_lite")
SLICE_NAMES = {"adapt": "hidden", "general": "fully_specified"}
SLICE_COUNTS = {"adapt": 84, "general": 94}

# Banking L1 entry from servelearnbench/fingerprints.json at REVISION.
PINNED_FINGERPRINT = MappingProxyType(
    {
        "n_windows": 4,
        "n_serving": 336,
        "n_test": 178,
        "serving": "00b1bd3ba90ec94fcddec6b0f2f4c11d459fbd98f4aac67eca14c504cc8b1ce7",
        "test": "01c660aa91c6ccea63a3e7dfdecff84b4b17ea41c1b5bdbd429b128c5da7c7d6",
        "world": "4ebc585a587efe4f1fc97aa166c6fad039a047512f346b0f54ef22f86c5e5a2f",
        "documents": "6137ce401f99a442805d244aad7ba5234591d0ac7d3483bd9d080eb00ecca0ea",
        "system_prompt": "8f1d5258e00256d6569ad831347418f664ef6aaa2af2ff211c86d1c8e330853e",
        "tools": "16b236c35ad753e521ff4ab1749eb3068528975ae129ab06e1b09c3495160a74",
        "oracle_bulletins": "faa1ac4824f1bf8a8a46ad9a84213de2a74a0c45fe0c7ae640ceb47a4e8c4509",
    }
)


class PreflightError(ValueError):
    """The checkout or dataset is unsuitable for this pilot."""


@dataclass(frozen=True)
class AblationArm:
    name: str
    history: bool
    feedback: bool


@dataclass(frozen=True)
class AblationSpec:
    version: str
    protocol: str
    cohort: str
    arms: tuple[AblationArm, ...]


T4_ABLATION = AblationSpec(
    "T4-v1.1",
    "EESD windowed",
    "smart-novice",
    (
        AblationArm("memory-off", False, False),
        AblationArm("history-only", True, False),
        AblationArm("feedback-only", False, True),
        AblationArm("full", True, True),
    ),
)


def validate_t4_ablation(spec: AblationSpec) -> None:
    """Require the T4 windowed protocol and each exact history/feedback pairing."""
    if spec != T4_ABLATION:
        raise ValueError("T4 requires the EESD windowed smart-novice four-arm spec")


@dataclass(frozen=True)
class BankingPreflight:
    repo_path: Path
    test_slices: Mapping[tuple[int, str], str]


def resolve_repo_path(repo_path: str | Path | None = None) -> Path:
    selected = repo_path if repo_path is not None else os.environ.get("SERVELEARNBENCH_REPO")
    path = (Path(selected).expanduser() if selected is not None else DEFAULT_REPO).resolve()
    if not (path / "servelearnbench" / "fingerprint.py").is_file():
        raise PreflightError(
            f"ServeLearnBench checkout missing at {path}. "
            "Set --repo-path or SERVELEARNBENCH_REPO to the local pinned checkout."
        )
    return path


def _check_revision(path: Path) -> None:
    try:
        revision = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PreflightError(f"Cannot verify ServeLearnBench revision at {path}") from exc
    if revision != REVISION:
        raise PreflightError(
            f"ServeLearnBench revision mismatch at {path}: {revision} != {REVISION}"
        )


@contextmanager
def _checkout_imports(path: Path):
    # Python caches modules by name even after sys.path has been restored.
    package_path = path / "servelearnbench"
    for name, module in tuple(sys.modules.items()):
        if name == "servelearnbench" or name.startswith("servelearnbench."):
            origin = getattr(module, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(package_path):
                raise PreflightError(f"{name} is already loaded from outside {package_path}")
    entry = str(path)
    old_bytecode = sys.dont_write_bytecode
    sys.path.insert(0, entry)
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.path.remove(entry)


def preflight_banking_l1(repo_path: str | Path | None = None) -> BankingPreflight:
    """Regenerate the pinned dataset and validate the test manifest offline."""
    path = resolve_repo_path(repo_path)
    _check_revision(path)
    try:
        with _checkout_imports(path):
            from servelearnbench.fingerprint import fingerprint
            from servelearnbench.scenarios import get_bundle, n_windows

            actual = fingerprint(SCENARIO)
            if actual != PINNED_FINGERPRINT:
                changed = sorted(
                    key
                    for key in actual.keys() | PINNED_FINGERPRINT.keys()
                    if actual.get(key) != PINNED_FINGERPRINT.get(key)
                )
                raise PreflightError(f"{SCENARIO} fingerprint mismatch: {', '.join(changed)}")

            bundle = get_bundle(SCENARIO, fresh=True)
            if bundle["meta"]["domain"] != "banking" or bundle.get("verifier") is not None:
                raise PreflightError(
                    "Banking L1 requires the built-in DB-hash verifier (zero LLM judge)"
                )
            windows = n_windows(bundle)
            if windows != 4 or len(bundle["serving"]) != 336:
                raise PreflightError("Banking L1 requires 4 windows and 336 serving tasks")
            test_slices = {}
            for window in range(windows):
                for task in bundle["test_set"](window):
                    key = (window, task.task_id)
                    if key in test_slices:
                        raise PreflightError(f"Duplicate Banking L1 test task: {key}")
                    test_slices[key] = task.z["slice"]
            counts = dict(Counter(test_slices.values()))
            if counts != SLICE_COUNTS:
                raise PreflightError(f"Banking L1 test slice mismatch: {counts} != {SLICE_COUNTS}")
    except PreflightError:
        raise
    except Exception as exc:
        raise PreflightError(f"Cannot preflight {SCENARIO} at {path}: {exc}") from exc
    return BankingPreflight(path, MappingProxyType(test_slices))


def _validate_limits(max_tokens: int, workers: int, llm_judge: bool, training: bool) -> None:
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_TOKENS:
        raise ValueError(f"max_tokens must be in 1..{MAX_TOKENS}")
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be in 1..{MAX_WORKERS}")
    if llm_judge or training:
        raise ValueError("Banking L1 prohibits LLM judges and training-based self-improvement")


@dataclass(frozen=True)
class Pilot:
    preflight: BankingPreflight
    model_config: Any
    workers: int
    arms: Mapping[str, Any]


def build_pilot(
    repo_path: str | Path | None = None,
    *,
    max_tokens: int = MAX_TOKENS,
    workers: int = MAX_WORKERS,
    llm_judge: bool = False,
    training: bool = False,
) -> Pilot:
    """Build fresh runner-compatible arms only after mandatory preflight."""
    _validate_limits(max_tokens, workers, llm_judge, training)
    validate_t4_ablation(T4_ABLATION)
    preflight = preflight_banking_l1(repo_path)
    with _checkout_imports(preflight.repo_path):
        from servelearnbench.llm import ModelConfig
        from servelearnbench.methods import Blind, Method, Oracle, RAG

        from orchestration.repl_memory.serve_learn_adapter import BLOCK_SIZE, SkillBankMethod

        class SkillBankSwmLite(Method):
            name = "skillbank_swm_lite"
            learns = True
            block_size = BLOCK_SIZE

            def __init__(self):
                self._adapter = SkillBankMethod(block_size=self.block_size)

            def setup(self, bundle):
                # Reset between streams and keep the hidden bundle out of the adapter.
                self._adapter = SkillBankMethod(block_size=self.block_size)

            def context(self, task, phase, window):
                return self._adapter.context({"instruction": task.instruction}, phase, window)

            def update(self, results):
                self._adapter.update(
                    [
                        {"instruction": result.instruction, "reward": result.reward}
                        for result in results
                    ]
                )

        model_config = ModelConfig(
            model=MODEL,
            base_url=BASE_URL,
            api_key="EMPTY",
            reasoning_effort=None,
            max_tokens=max_tokens,
        )
        arms = {method.name: method for method in (Blind(), Oracle(), RAG(), SkillBankSwmLite())}
    return Pilot(preflight, model_config, workers, MappingProxyType(arms))


def report_slices(
    preflight: BankingPreflight, arm: str, rows: Iterable[Mapping[str, Any]]
) -> dict[str, dict[str, int | float]]:
    """Aggregate one complete arm's binary EvalVerifier rewards from runner JSONL rows.

    The upstream Banking verifier scores both terminal DB hash and structured answer.
    """
    if arm not in PILOT_ARMS:
        raise ValueError(f"Unsupported pilot arm: {arm}")
    seen = set()
    correct: Counter[str] = Counter()
    for row in rows:
        if row.get("phase") == "serving" or "config" in row:
            continue
        key = (row["window"], row["task_id"])
        slice_id = preflight.test_slices.get(key)
        if (
            row.get("phase") != "test"
            or row.get("scenario") != SCENARIO
            or row.get("method") != arm
            or row.get("model") != MODEL
            or slice_id is None
            or row.get("slice") != slice_id
            or key in seen
        ):
            raise ValueError(f"Unexpected or duplicate Banking L1 test row: {key}")
        judge_usage = row.get("judge_tokens")
        if (
            not isinstance(judge_usage, Mapping)
            or judge_usage.get("calls") != 0
            or any(judge_usage.values())
        ):
            raise ValueError(f"Banking L1 test row requires zero judge usage: {key}")
        reward = row.get("reward")
        if type(reward) not in (int, float) or reward not in (0, 1):
            raise ValueError(f"Expected a binary DB-hash verifier reward: {key}")
        seen.add(key)
        correct[slice_id] += int(reward)
    if len(seen) != len(preflight.test_slices):
        raise ValueError(
            f"Incomplete Banking L1 test results: {len(seen)}/{len(preflight.test_slices)}"
        )
    return {
        label: {
            "tasks": SLICE_COUNTS[slice_id],
            "correct": correct[slice_id],
            "accuracy": correct[slice_id] / SLICE_COUNTS[slice_id],
        }
        for slice_id, label in SLICE_NAMES.items()
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-path", type=Path)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument(
        "--preflight-only",
        "--dry-run",
        action="store_true",
        help="validate and print the offline pilot plan (default)",
    )
    args = parser.parse_args(argv)
    try:
        pilot = build_pilot(args.repo_path, max_tokens=args.max_tokens, workers=args.workers)
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "preflight": "passed",
                "repo_path": str(pilot.preflight.repo_path),
                "revision": REVISION,
                "scenario": SCENARIO,
                "fingerprint": dict(PINNED_FINGERPRINT),
                "slices": {label: SLICE_COUNTS[key] for key, label in SLICE_NAMES.items()},
                "grader": "db_hash_and_structured_answer",
                "llm_judge": False,
                "model": MODEL,
                "base_url": BASE_URL,
                "reasoning_effort": pilot.model_config.reasoning_effort,
                "max_tokens": pilot.model_config.max_tokens,
                "workers": pilot.workers,
                "arms": list(pilot.arms),
                "t4_ablation": asdict(T4_ABLATION),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
