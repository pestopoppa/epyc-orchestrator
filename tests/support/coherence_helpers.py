"""Shared coherence-judge test helpers (extracted from test_coherence_judge.py)."""

from __future__ import annotations

from src.typed_decisions import coherence_judge as cj

# ── the real native runner (TD-29 single-token keys) ──────────────────────

_CUE = 990


class _Tokenizer:
    """Verdict labels are multi-token; A..Z/0..9 keys are single tokens; else one cue id."""

    def __init__(self):
        from src.typed_decisions.routing_replay import _CODE_ALPHABET

        self.vocab: dict[str, list[int]] = {}
        for i, label in enumerate(cj.VERDICTS):
            self.vocab[label] = [100 + i, 200 + i, 300 + i]
            self.vocab[" " + label] = [110 + i, 200 + i, 300 + i]
        for i, code in enumerate(_CODE_ALPHABET):
            self.vocab[code] = [3000 + 2 * i]
            self.vocab[" " + code] = [3001 + 2 * i]

    def __call__(self, text):
        return list(self.vocab.get(text, [_CUE]))


class _NativePrimitives:
    def __init__(self, meta):
        self._last_inference_meta = meta
        self.calls = []

    def llm_call(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return ""
