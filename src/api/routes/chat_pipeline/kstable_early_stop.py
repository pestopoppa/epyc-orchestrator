"""Offline-only K-stability evaluation; no production hooks or flags are changed."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class KStableConfig:
    enabled: bool = False
    k: int = 3
    min_tokens_before_check: int = 64
    check_interval_tokens: int = 64
    respect_thinking_budget: bool = True
    headroom_ratio: float = 0.25
    reset_on_none: bool = False

    def __post_init__(self):
        if self.k < 1 or self.min_tokens_before_check < 0 or self.check_interval_tokens < 1:
            raise ValueError("Invalid stability or checkpoint settings")
        if not 0 <= self.headroom_ratio < 1:
            raise ValueError("headroom_ratio must be in [0, 1)")


def normalize_answer(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip().strip('$').strip().rstrip('.').strip()
    value = re.sub(r'^\\(?:text|mathrm)\{([^{}]+)\}$', r'\1', value).strip()
    if not value or value.endswith(('/', '=', '-', '+', '\\')):
        return None
    frac = re.fullmatch(r'\\(?:d?frac)\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}', value)
    if frac:
        value = f'{frac.group(1)}/{frac.group(2)}'
    value = value.replace(',', '')
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?', value):
        try:
            number = Fraction(value.replace(' ', ''))
            return str(number.numerator) if number.denominator == 1 else str(number)
        except (ValueError, ZeroDivisionError):
            return None
    if re.fullmatch(r'\(?[A-Ea-e]\)?', value):
        return value.strip('()').upper()
    if any(c in value for c in '{}') or len(value) > 160:
        return None
    return re.sub(r'\s+', ' ', value).casefold()


def extract_answer(text: str) -> str | None:
    """Extract the latest complete explicitly marked candidate from a checkpoint."""
    candidates = []
    for match in re.finditer(r'\\boxed\{', text):
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += (text[end] == '{') - (text[end] == '}')
            end += 1
        if depth == 0:
            candidates.append((match.start(), text[match.end():end - 1]))
    for match in re.finditer(r'\bFINAL\s*\(([^()\n]+)\)', text, re.I):
        candidates.append((match.start(), match.group(1)))
    for match in re.finditer(
        r'\b(?:therefore[, ]+)?(?:the\s+)?answer\s+is\s+([^\n.!?;]+)(?=[\n.!?;]|$)',
        text, re.I,
    ):
        candidates.append((match.start(), match.group(1)))
    if not candidates:
        return None
    # An incomplete latest marker must not silently reuse a stale answer.
    start, value = max(candidates)
    if re.search(r'\\boxed\{|\bFINAL\s*\(', text[start + 1:], re.I):
        return None
    return normalize_answer(value)


class KStableTracker:
    def __init__(self, config: KStableConfig, thinking_budget: int | None = None,
                 max_tokens: int | None = None, answer_floor_tokens: int = 256):
        self.config = config
        self.thinking_budget = thinking_budget if type(thinking_budget) is int and thinking_budget > 0 else None
        self.max_tokens = max_tokens if type(max_tokens) is int and max_tokens > 0 else None
        self.answer_floor_tokens = max(0, answer_floor_tokens)
        self.last_answer = None
        self.streak = 0
        self.last_check = None
        self.stopped = False
        self.answer = None

    def update(self, text: str, tokens: int) -> bool:
        """Accept a cumulative reasoning checkpoint and cumulative generated token count."""
        c = self.config
        if not c.enabled or self.stopped:
            return self.stopped
        if tokens < c.min_tokens_before_check or (self.last_check is not None and
                                                   tokens - self.last_check < c.check_interval_tokens):
            return False
        if c.respect_thinking_budget:
            if self.thinking_budget is not None and tokens > self.thinking_budget:
                return False
            if self.max_tokens is not None:
                room = self.max_tokens - max(self.answer_floor_tokens,
                                             math.ceil(self.max_tokens * c.headroom_ratio))
                if tokens > room:
                    return False
        self.last_check = tokens
        answer = extract_answer(text)
        if answer is None:
            if c.reset_on_none:
                self.last_answer, self.streak = None, 0
            return False
        self.streak = self.streak + 1 if answer == self.last_answer else 1
        self.last_answer = answer
        if self.streak >= c.k:
            self.stopped, self.answer = True, answer
        return self.stopped


def evaluate_traces(traces: list[dict]) -> dict:
    """Replay cumulative checkpoints. Accuracy uses supplied ground truth only."""
    total = sum(t['total_tokens'] for t in traces)
    scored = [t for t in traces if normalize_answer(t.get('expected')) is not None]
    baseline_correct = sum(normalize_answer(t.get('final_answer')) == normalize_answer(t['expected']) for t in scored)
    rows = []
    for k in (None, 2, 3, 4):
        saved = stops = flips = correct = 0
        for trace in traces:
            checkpoints = trace['checkpoints']
            tracker = KStableTracker(KStableConfig(enabled=k is not None, k=k or 3))
            stop_index = None
            for i, checkpoint in enumerate(checkpoints):
                if tracker.update(checkpoint['text'], checkpoint['tokens']):
                    stop_index = i
                    break
            answer = normalize_answer(trace.get('final_answer'))
            if stop_index is not None:
                stops += 1
                answer = tracker.answer
                saved += max(0, trace['total_tokens'] - checkpoints[stop_index]['tokens'])
                later = [extract_answer(cp['text']) for cp in checkpoints[stop_index + 1:]]
                flips += any(a is not None and a != answer for a in later) or (
                    normalize_answer(trace.get('final_answer')) not in (None, answer))
            expected = normalize_answer(trace.get('expected'))
            if expected is not None and answer == expected:
                correct += 1
        delta = 100 * (correct - baseline_correct) / len(scored) if scored else None
        rows.append({'k': k, 'total_tokens': total, 'tokens_saved': saved,
                     'tokens_saved_pct': 100 * saved / total if total else 0,
                     'accuracy_delta_pp': delta, 'scored_traces': len(scored), 'stops': stops,
                     'flip_after_k_rate_pct': 100 * flips / stops if stops else None})
    for row in rows:
        row['pareto'] = not any(
            other['tokens_saved'] >= row['tokens_saved'] and
            (other['accuracy_delta_pp'] or 0) >= (row['accuracy_delta_pp'] or 0) and
            (other['tokens_saved'] > row['tokens_saved'] or
             (other['accuracy_delta_pp'] or 0) > (row['accuracy_delta_pp'] or 0))
            for other in rows if other is not row)
    eligible = [r for r in rows[1:] if r['tokens_saved'] and r['accuracy_delta_pp'] is not None]
    verdict = ('GO' if any(r['accuracy_delta_pp'] >= 0 for r in eligible) else
               'CONDITIONAL' if eligible else 'DROP')
    return {'trace_count': len(traces), 'rows': rows, 'verdict': verdict}
