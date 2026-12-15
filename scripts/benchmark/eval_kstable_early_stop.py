#!/usr/bin/env python3
"""Replay persisted QA outputs and a deterministic synthetic checkpoint corpus."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.api.routes.chat_pipeline.kstable_early_stop import evaluate_traces, extract_answer  # noqa: E402

ROOT = Path('/mnt/raid0/llm/epyc-orchestrator')
RESEARCH = Path('/mnt/raid0/llm/epyc-inference-research/data/autopilot-e23')


def load_real():
    paths = [ROOT / 'logs/seeding_diagnostics.jsonl']
    paths += [Path(p) for p in glob.glob(str(ROOT / 'orchestration/autopilot_journal*.jsonl'))]
    if RESEARCH.exists():
        paths += sorted(RESEARCH.rglob('*.jsonl'))
    traces, stats = [], {'files_read': [], 'missing_research_directory': not RESEARCH.exists(),
                         'rows_seen': 0, 'eligible_outputs': 0}
    for path in paths:
        if not path.is_file():
            continue
        stats['files_read'].append(str(path))
        with path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(row, dict):
                    continue
                stats['rows_seen'] += 1
                text, expected, total = row.get('answer'), row.get('expected'), row.get('tokens_generated')
                suite = str(row.get('suite', '')).lower()
                if not (isinstance(text, str) and isinstance(expected, (str, int, float)) and
                        type(total) is int and total > 0 and
                        any(s in suite for s in ('math', 'qa', 'gsm', 'mmlu'))):
                    continue
                # Persisted text is not token-aligned; proportional character checkpoints are estimates.
                checkpoints = []
                for token in range(64, total, 64):
                    end = len(text) * token // total
                    checkpoints.append({'tokens': token, 'text': text[:end]})
                final = extract_answer(text)
                # Explicit final extraction only; unparseable outputs are excluded, never invented.
                if final is None or not checkpoints:
                    continue
                traces.append({'checkpoints': checkpoints, 'total_tokens': total,
                               'final_answer': final, 'expected': str(expected)})
                stats['eligible_outputs'] += 1
    return traces, stats


def frozen():
    regimes = [
        ('late_self_correction', ['1', '1', '1', '2', '2'], '2'),
        ('late_self_correction', ['A', 'A', 'A', 'B', 'B'], 'B'),
        ('oscillating', ['1', '2', '1', '2', '1'], '1'),
        ('early_convergent', ['3', '3', '3', '3', '3'], '3'),
        ('early_convergent', ['0.5', '1/2', '0.50', '1/2', '1/2'], '1/2'),
        ('multi_step_arithmetic', ['4', '6', '12', '12', '12'], '12'),
        ('multi_step_arithmetic', ['8', '8', '16', '16', '16'], '16'),
        ('mcq', ['C', 'C', 'C', 'C', 'C'], 'C'),
        ('mcq', ['A', 'A', 'B', 'A', 'A'], 'A'),
        ('mcq', ['D', 'E', 'E', 'E', 'E'], 'E'),
    ]
    return [{'regime': name, 'checkpoints': [{'tokens': (i + 1) * 64,
             'text': f'FINAL({answer})'} for i, answer in enumerate(answers)],
             'total_tokens': 384, 'final_answer': answers[-1], 'expected': expected}
            for name, answers, expected in regimes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    real, stats = load_real()
    result = {'method': {'real_token_positions': 'estimated proportionally from output characters; not tokenizer checkpoints',
                         'frozen_token_positions': 'synthetic predetermined checkpoints',
                         'accuracy': 'exact normalized match against recorded expected; baseline uses extracted final answer',
                         'verdict': 'GO: any savings with nonnegative accuracy delta; CONDITIONAL: savings with negative delta; DROP: no scored savings',
                         'flip_rate_denominator': 'early stops'},
              'real_log': {'discovery': stats, **evaluate_traces(real)},
              'frozen_corpus': evaluate_traces(frozen())}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
