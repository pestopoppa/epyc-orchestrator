#!/usr/bin/env python3
"""Offline turn-zero C3 catalog audit; counts exact Qwen BPE tokens, no inference.

The mock embedder supplies deterministic picker selections, not live model selections.
For sparse worktrees set PYTHONPATH to a complete orchestrator checkout. The registry
root can be supplied with --registry-root. Tokenizer JSON is required, avoiding estimates.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.benchmark.codemode_ab.arms import arm_env, compact_catalog, make_repl, pick_for_repl  # noqa: E402
from scripts.benchmark.codemode_ab.mock import MockEmbedder  # noqa: E402
from scripts.benchmark.codemode_ab.tasks import build_tasks  # noqa: E402
from scripts.benchmark.codemode_ab.world import World  # noqa: E402
from src.prompt_builders.builder import PromptBuilder  # noqa: E402
from src.prompt_builders.tool_selector import EmbeddingToolSelector, render_tools_block, set_selector_provider  # noqa: E402
from src.prompt_builders.types import PromptConfig, PromptStyle  # noqa: E402


def reduction(current: int, compact: int) -> float:
    if current <= 0:
        raise ValueError("current token count must be positive")
    return (current - compact) / current * 100


def classify(percent: float) -> str:
    return "target" if percent >= 25 else "futility" if percent < 10 else "intermediate"


def audit(tokenizer_path: Path, registry_root: Path, seeds: list[int]) -> dict:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = []
    with tempfile.TemporaryDirectory(prefix="cm_compact_", dir="/mnt/raid0/llm/tmp") as tmp:
        world = World(Path(tmp) / "world", registry_root)
        selector = {"C1": EmbeddingToolSelector(MockEmbedder(), world.tool_dicts())}
        with arm_env("C3"):
            cfg = PromptConfig(style=PromptStyle.MINIMAL, codemode=True)
            cfg.max_output_preview = 4000
            builder = PromptBuilder(cfg)
            try:
                for task in build_tasks(seeds):
                    selected, _ = pick_for_repl(task, world, selector)
                    tools = world.stub_tool_dicts()
                    env = make_repl(world, selected, compact_list_tools=True)
                    prompts = []
                    for block in (render_tools_block(tools, selected), compact_catalog(tools, selected)):
                        set_selector_provider(lambda _task, value=block: value)
                        prompts.append(builder.build_root_lm_prompt(state=env.get_state(), original_prompt=task.prompt,
                                                                    last_output="", last_error="", turn=0))
                    current, compact = prompts
                    rows.append({"task_id": task.task_id, "current_chars": len(current), "compact_chars": len(compact),
                                 "current_tokens": len(tokenizer.encode(current).ids),
                                 "compact_tokens": len(tokenizer.encode(compact).ids)})
            finally:
                set_selector_provider(None)
    totals = {key: sum(row[key] for row in rows) for key in
              ("current_chars", "compact_chars", "current_tokens", "compact_tokens")}
    pct = reduction(totals["current_tokens"], totals["compact_tokens"])
    return {"tokenizer": str(tokenizer_path), "selection": "deterministic MockEmbedder; no inference",
            "seeds": seeds, "tasks": rows, "totals": totals, "reduction_percent": pct,
            "step1_cut_gate": classify(pct), "note": "Token cut only; Step 2 also requires paired success evidence."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Exact Hugging Face tokenizer.json")
    parser.add_argument("--registry-root", type=Path, default=ROOT)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    print(json.dumps(audit(args.tokenizer, args.registry_root, [int(s) for s in args.seeds.split(",")]), indent=2))


if __name__ == "__main__":
    main()
