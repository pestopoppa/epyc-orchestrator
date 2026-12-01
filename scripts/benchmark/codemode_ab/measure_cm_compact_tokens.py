#!/usr/bin/env python3
"""CM-COMPACT Step 1: offline (no-inference) prompt-token measurement on CODEMODE-AB tasks.

Compares turn-0 prompts built by the production ``PromptBuilder`` + ``PromptConfig(codemode=True)``
for:
  1. Current C3 code-mode prompt (``ORCHESTRATOR_CODEMODE_PROMPT=v2`` + ``CODEMODE_STUBS=1`` + C1 picker)
  2. Compact code-mode prompt (above + ``ORCHESTRATOR_CODEMODE_PROMPT_COMPACT=1``)

Counts tokens with the local Qwen3 BPE tokenizer (``tokenizer.json`` via ``tokenizers``) as the
primary exact tokenizer, and cross-checks with ``tiktoken`` (``cl100k_base``) + char/word counts.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

ORCH_ROOT = Path(__file__).resolve().parents[3]
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

from scripts.benchmark.codemode_ab.arms import ARM_ENV, arm_env, make_repl, pick_for_repl  # noqa: E402
from scripts.benchmark.codemode_ab.mock import MockEmbedder  # noqa: E402
from scripts.benchmark.codemode_ab.tasks import build_tasks  # noqa: E402
from scripts.benchmark.codemode_ab.world import World  # noqa: E402
from src.prompt_builders.builder import PromptBuilder  # noqa: E402
from src.prompt_builders.codemode_prompt import ENV_COMPACT  # noqa: E402
from src.prompt_builders.tool_selector import (  # noqa: E402
    EmbeddingToolSelector,
    render_tools_block,
    set_selector_provider,
)
from src.prompt_builders.types import PromptConfig, PromptStyle  # noqa: E402

DEFAULT_QWEN3_TOKENIZER = Path("/mnt/raid0/llm/models/Qwen3-4B-Instruct-2507/tokenizer.json")
DEFAULT_SCRATCH_BASE = Path("/mnt/raid0/llm/tmp")
STOP_ON_ANSWER_PCT = 25.0
FUTILITY_PCT = 10.0


def load_token_counters(
    qwen_tokenizer_path: Path = DEFAULT_QWEN3_TOKENIZER,
) -> tuple[dict[str, Any], Callable[[str], int], Callable[[str], int]]:
    """Return (tokenizer_metadata, primary_counter, secondary_tiktoken_counter)."""
    import tiktoken

    enc_cl100k = tiktoken.get_encoding("cl100k_base")

    def count_tiktoken(text: str) -> int:
        return len(enc_cl100k.encode(text, disallowed_special=()))

    if qwen_tokenizer_path.is_file():
        from tokenizers import Tokenizer

        qwen_tok = Tokenizer.from_file(str(qwen_tokenizer_path))

        def count_qwen(text: str) -> int:
            return len(qwen_tok.encode(text).ids)

        meta = {
            "primary_method": "qwen3_local_tokenizer_json",
            "primary_source": str(qwen_tokenizer_path),
            "primary_vocab_size": qwen_tok.get_vocab_size(),
            "secondary_method": "tiktoken_cl100k_base",
            "calibration_note": "Exact local Qwen3 BPE tokenizer.json; tiktoken cl100k_base + chars/words as cross-check.",
        }
        return meta, count_qwen, count_tiktoken

    meta = {
        "primary_method": "tiktoken_cl100k_base",
        "primary_source": "tiktoken:cl100k_base",
        "primary_vocab_size": enc_cl100k.n_vocab,
        "secondary_method": "char_div_4_approx",
        "calibration_note": "Local Qwen3 tokenizer.json absent; calibrated with tiktoken cl100k_base.",
    }
    return meta, count_tiktoken, lambda text: max(1, (len(text) + 3) // 4) if text else 0


@contextmanager
def _compact_env(enabled: bool) -> Iterator[None]:
    prev = os.environ.get(ENV_COMPACT)
    try:
        if enabled:
            os.environ[ENV_COMPACT] = "1"
        else:
            os.environ.pop(ENV_COMPACT, None)
        yield
    finally:
        if prev is None:
            os.environ.pop(ENV_COMPACT, None)
        else:
            os.environ[ENV_COMPACT] = prev


def _section_tokens(structured: Any, counter: Callable[[str], int]) -> dict[str, int]:
    return {
        field: counter(getattr(structured, field, "") or "")
        for field in ("system", "tools", "rules", "state", "task", "instruction")
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cur = [r["current_tokens"] for r in rows]
    cmp_ = [r["compact_tokens"] for r in rows]
    cuts = [r["delta_tokens"] for r in rows]
    pcts = [r["pct_reduction"] for r in rows]
    cur_tik = [r["current_tiktoken"] for r in rows]
    cmp_tik = [r["compact_tiktoken"] for r in rows]
    tik_pcts = [
        round((a - b) / a * 100.0, 2) if a else 0.0
        for a, b in zip(cur_tik, cmp_tik)
    ]
    mean_pct = round(statistics.fmean(pcts), 2) if pcts else 0.0
    median_pct = round(statistics.median(pcts), 2) if pcts else 0.0
    if mean_pct >= STOP_ON_ANSWER_PCT and median_pct >= STOP_ON_ANSWER_PCT:
        verdict = "projected_stop_on_answer_ge_25pct"
    elif mean_pct < FUTILITY_PCT:
        verdict = "projected_futility_lt_10pct"
    else:
        verdict = "projected_intermediate_10_to_25pct"
    return {
        "n_tasks": len(rows),
        "current_mean_tokens": round(statistics.fmean(cur), 2),
        "current_median_tokens": round(statistics.median(cur), 2),
        "current_min_tokens": min(cur),
        "current_max_tokens": max(cur),
        "current_total_tokens": sum(cur),
        "compact_mean_tokens": round(statistics.fmean(cmp_), 2),
        "compact_median_tokens": round(statistics.median(cmp_), 2),
        "compact_min_tokens": min(cmp_),
        "compact_max_tokens": max(cmp_),
        "compact_total_tokens": sum(cmp_),
        "mean_token_cut": round(statistics.fmean(cuts), 2),
        "median_token_cut": round(statistics.median(cuts), 2),
        "total_token_cut": sum(cuts),
        "mean_pct_reduction": mean_pct,
        "median_pct_reduction": median_pct,
        "min_pct_reduction": min(pcts),
        "max_pct_reduction": max(pcts),
        "tiktoken_current_mean": round(statistics.fmean(cur_tik), 2),
        "tiktoken_compact_mean": round(statistics.fmean(cmp_tik), 2),
        "tiktoken_mean_pct_reduction": round(statistics.fmean(tik_pcts), 2),
        "stop_on_answer_threshold_pct": STOP_ON_ANSWER_PCT,
        "futility_threshold_pct": FUTILITY_PCT,
        "all_tasks_ge_25pct": all(p >= STOP_ON_ANSWER_PCT for p in pcts),
        "projected_verdict": verdict,
    }


def measure_cm_compact(
    seeds: list[int] | None = None,
    *,
    qwen_tokenizer_path: Path = DEFAULT_QWEN3_TOKENIZER,
    scratch_base: Path = DEFAULT_SCRATCH_BASE,
) -> dict[str, Any]:
    """Build turn-0 C3 vs C3+compact prompts across CODEMODE-AB tasks and measure tokens."""
    seeds = list(seeds if seeds is not None else [0, 1, 2])
    tasks = build_tasks(seeds)
    tok_meta, count_primary, count_secondary = load_token_counters(qwen_tokenizer_path)
    scratch_base.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="cm_compact_", dir=str(scratch_base)) as tmp_dir:
        world = World(Path(tmp_dir) / "world", ORCH_ROOT)
        selectors = {"C1": EmbeddingToolSelector(MockEmbedder(), world.tool_dicts())}
        builder = PromptBuilder(PromptConfig(style=PromptStyle.MINIMAL, codemode=True))

        with arm_env("C3"):
            for task in tasks:
                bind, _sel_info = pick_for_repl(task, world, selectors)
                with _compact_env(False):
                    block_cur = render_tools_block(world.stub_tool_dicts(), bind)
                    set_selector_provider(lambda _t, b=block_cur: b)
                    env_cur = make_repl(world, bind, compact_list_tools=True)
                    prompt_cur = builder.build_root_lm_prompt(
                        state=env_cur.get_state(), original_prompt=task.prompt, turn=0,
                    )
                    struct_cur = builder.build_root_lm_prompt(
                        state=env_cur.get_state(), original_prompt=task.prompt, turn=0, as_structured=True,
                    )
                with _compact_env(True):
                    block_cmp = render_tools_block(world.stub_tool_dicts(), bind)
                    set_selector_provider(lambda _t, b=block_cmp: b)
                    env_cmp = make_repl(world, bind, compact_list_tools=True)
                    prompt_cmp = builder.build_root_lm_prompt(
                        state=env_cmp.get_state(), original_prompt=task.prompt, turn=0,
                    )
                    struct_cmp = builder.build_root_lm_prompt(
                        state=env_cmp.get_state(), original_prompt=task.prompt, turn=0, as_structured=True,
                    )
                set_selector_provider(None)

                cur_tok = count_primary(prompt_cur)
                cmp_tok = count_primary(prompt_cmp)
                delta = cur_tok - cmp_tok
                pct = round((delta / cur_tok) * 100.0, 2) if cur_tok else 0.0
                rows.append({
                    "task_id": task.task_id,
                    "family": task.family,
                    "n": task.n,
                    "seed": task.seed,
                    "tier": task.tier,
                    "stage": task.stage,
                    "selected_tools": bind,
                    "current_tokens": cur_tok,
                    "compact_tokens": cmp_tok,
                    "delta_tokens": delta,
                    "pct_reduction": pct,
                    "current_tiktoken": count_secondary(prompt_cur),
                    "compact_tiktoken": count_secondary(prompt_cmp),
                    "current_chars": len(prompt_cur),
                    "compact_chars": len(prompt_cmp),
                    "current_words": len(prompt_cur.split()),
                    "compact_words": len(prompt_cmp.split()),
                    "current_sections": _section_tokens(struct_cur, count_primary),
                    "compact_sections": _section_tokens(struct_cmp, count_primary),
                })

    families: dict[str, dict[str, Any]] = {}
    for fam in sorted({r["family"] for r in rows}):
        families[fam] = _summarize([r for r in rows if r["family"] == fam])

    return {
        "experiment": "CM-COMPACT Step 1 (no-inference prompt-token measurement)",
        "arm_baseline": "C3",
        "arm_candidate": "C3+compact",
        "flags_baseline": dict(ARM_ENV["C3"]),
        "flags_candidate": {**ARM_ENV["C3"], ENV_COMPACT: "1"},
        "seeds": seeds,
        "tokenizer": tok_meta,
        "summary": _summarize(rows),
        "by_family": families,
        "tasks": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure C3 vs C3+compact prompt tokens offline.")
    ap.add_argument("--seeds", default="0,1,2", help="Comma-separated CODEMODE-AB seeds.")
    ap.add_argument("--out", help="Optional output JSON file path.")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    report = measure_cm_compact(seeds)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    s = report["summary"]
    print(
        f"CM-COMPACT Step 1 ({s['n_tasks']} tasks, {report['tokenizer']['primary_method']}): "
        f"current_mean={s['current_mean_tokens']} -> compact_mean={s['compact_mean_tokens']} "
        f"(cut={s['mean_token_cut']} tokens, {s['mean_pct_reduction']}% mean / "
        f"{s['median_pct_reduction']}% median; verdict={s['projected_verdict']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
