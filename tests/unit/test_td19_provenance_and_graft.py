"""Unit tests for TD19-PROVENANCE-AND-GRAFT-1.

Covers:
  1. ``decision_backend_pin.py``: ``<arch>.attention.causal`` pinning, non-causal
     v10 safety traps (``ubatch``, ``--ctx-checkpoints``), KnowLine folded-RMSNorm
     temperature double-scaling guard, and strict ``--override-kv`` ban.
  2. ``native.py``: MIT ``--header`` pre-state layout, ``--debias N`` cyclic
     choice rotation bias cancellation, and UTF-8 byte-ordered JSON key
     canonicalization (including UTF-8 vs UTF-16 ordering and Korean UTF-8).
  3. ``gguf_graft.py``: MIT lossless GGUF header grafting pinned strictly to
     ``enable_thinking=False``, ROCmFPX custom quant rejection, byte-exact tensor
     preservation, ``systemone.jinja`` rendering parity, and grafted-header
     probability parity ``<= 0.004``.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from typing import Any

import pytest

from src.typed_decisions import decision_backend_pin as pin
from src.typed_decisions.gguf_graft import (
    ENABLE_THINKING_FALSE_SYSTEMONE_TEMPLATE,
    GRAFTED_HEADER_PARITY_MAX_DELTA,
    WASEIGO_SYSTEMONE_TEMPLATE,
    GGUFValueType,
    UnsupportedQuantTypeError,
    graft_decision_gguf,
    pin_chat_template_enable_thinking_false,
    read_gguf_header,
    render_systemone_template,
    verify_grafted_header_parity,
    write_synthetic_gguf,
)
from src.typed_decisions.native import (
    HEADER_HEAD,
    build_header_block,
    build_native_prompt,
    canonicalize_json_utf8,
    canonicalize_state_text,
    combine_rotated_probabilities,
    cyclic_rotation_indices,
    debias_offsets,
    first_pass_offsets,
    gated_offsets,
    rotate_choice_question,
    run_typed_decisions_native,
    to_original_order,
)
from src.typed_decisions.types import Question, QuestionKind


# ── Helpers ───────────────────────────────────────────────────────────────


def _make_plain_qwen35_gguf(
    path: Path,
    *,
    name: str = "baselabs-elephant-1-Q8_0",
    causal: bool | None = None,
    temps: dict[str, float] | None = None,
    folded_temp: float | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] | None = None,
    chat_template: str | None = (
        "{%- if add_generation_prompt %}<|im_start|>assistant\n"
        "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n"
        "{%- else %}<think>\n{%- endif %}{%- endif %}"
    ),
) -> Path:
    meta: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUFValueType.STRING, "qwen35"),
        ("general.name", GGUFValueType.STRING, name),
        ("general.file_type", GGUFValueType.UINT32, 7),  # MOSTLY_Q8_0
        ("general.alignment", GGUFValueType.UINT32, 32),
    ]
    if chat_template is not None:
        meta.append(("tokenizer.chat_template", GGUFValueType.STRING, chat_template))
    if causal is not None:
        meta.append(("qwen35.attention.causal", GGUFValueType.BOOL, causal))
    if temps:
        for k, v in temps.items():
            meta.append((f"qwen35.decision.temperature.{k}", GGUFValueType.FLOAT32, float(v)))
    if folded_temp is not None:
        meta.append(("qwen35.decision.folded_temperature", GGUFValueType.FLOAT32, float(folded_temp)))
    if tensors is None:
        tensors = [
            ("blk.0.attn_q.weight", (64, 64), 8, b"\x11\x22\x33\x44" * 64),  # Q8_0
            ("output_norm.weight", (64,), 0, struct.pack("<64f", *[1.0] * 64)),  # F32
            ("blk.1.ffn_gate.weight", (64, 64), 12, b"\xaa\xbb\xcc\xdd" * 32),  # Q4_K
        ]
    return write_synthetic_gguf(path, meta, tensors=tensors)


def _softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    peak = max(logits)
    exps = [math.exp((x - peak) / temperature) for x in logits]
    total = math.fsum(exps)
    return [v / total for v in exps]


# ── 1. Causal Pinning, Folded-Norm Guard & --override-kv Ban ──────────────


class TestDecisionBackendPinExtensions:
    def test_pins_attention_causal_false_and_true(self, tmp_path):
        noncausal_model = _make_plain_qwen35_gguf(tmp_path / "elephant-grafted.gguf", causal=False)
        receipt = pin.capture_decision_backend_pin(
            noncausal_model,
            ["llama-server", "-np", "1", "-b", "16384", "-ub", "16384", "--ctx-checkpoints", "0", "--cache-ram", "0"],
            "ffc1bac82eeca6f9099e1ccd9ba49703c460a115",
            expected_attention_causal=False,
            max_block_tokens=8192,
        )
        assert receipt["attention_causal_key"] == "qwen35.attention.causal"
        assert receipt["attention_causal"] is False
        assert receipt["override_kv_banned"] is True
        assert receipt["server_argv_flags"] == {"np": 1, "batch": 16384, "ubatch": 16384}
        assert receipt["noncausal_argv_flags"] == {"ctx_checkpoints": 0, "cache_ram": 0}

        causal_model = _make_plain_qwen35_gguf(tmp_path / "causal.gguf", causal=True)
        receipt_c = pin.capture_decision_backend_pin(
            causal_model,
            ["llama-server", "-np", "1", "-b", "512", "-ub", "512"],
            "a" * 40,
            expected_attention_causal=True,
        )
        assert receipt_c["attention_causal"] is True

    def test_ungrafted_or_mismatched_causal_fails_closed(self, tmp_path):
        ungrafted = _make_plain_qwen35_gguf(tmp_path / "elephant-plain.gguf", causal=None)
        with pytest.raises(ValueError, match="attention.causal mismatch.*--override-kv"):
            pin.capture_decision_backend_pin(
                ungrafted,
                ["llama-server", "-np", "1", "-b", "16384", "-ub", "16384"],
                "a" * 40,
                expected_attention_causal=False,
            )

        causal_only = _make_plain_qwen35_gguf(tmp_path / "elephant-causal.gguf", causal=True)
        with pytest.raises(ValueError, match="attention.causal mismatch"):
            pin.capture_decision_backend_pin(
                causal_only,
                ["llama-server", "-np", "1", "-b", "16384", "-ub", "16384"],
                "a" * 40,
                expected_attention_causal=False,
            )

    def test_noncausal_v10_traps_fail_closed(self, tmp_path):
        noncausal = _make_plain_qwen35_gguf(tmp_path / "elephant-nc.gguf", causal=False)
        # Trap 1: ubatch < max_block_tokens (llama-context.cpp:2071 GGML_ASSERT)
        with pytest.raises(ValueError, match="ubatch >= max_block_tokens"):
            pin.capture_decision_backend_pin(
                noncausal,
                ["llama-server", "-np", "1", "-b", "16384", "-ub", "512", "--ctx-checkpoints", "0"],
                "a" * 40,
                expected_attention_causal=False,
                max_block_tokens=4096,
            )
        # Trap 2: --ctx-checkpoints > 0 (server-context.cpp:3655 4-token split trap)
        with pytest.raises(ValueError, match="--ctx-checkpoints 0"):
            pin.capture_decision_backend_pin(
                noncausal,
                ["llama-server", "-np", "1", "-b", "16384", "-ub", "16384", "--ctx-checkpoints", "8"],
                "a" * 40,
                expected_attention_causal=False,
            )

    @pytest.mark.parametrize(
        "bad_argv",
        [
            ["llama-server", "-np", "1", "-b", "512", "-ub", "512", "--override-kv", "qwen35.attention.causal=bool:false"],
            ["llama-server", "-np", "1", "-b", "512", "-ub", "512", "--override-kv=qwen35.attention.causal=bool:false"],
            ["llama-server", "-np", "1", "-b", "512", "-ub", "512", "--lora", "adapter.gguf"],
        ],
    )
    def test_override_kv_is_strictly_banned(self, tmp_path, bad_argv):
        model = _make_plain_qwen35_gguf(tmp_path / "m.gguf", causal=False)
        with pytest.raises(ValueError, match="unsupported model override"):
            pin.parse_process_flags(bad_argv)
        with pytest.raises(ValueError, match="unsupported model override"):
            pin.capture_decision_backend_pin(model, bad_argv, "a" * 40)

    def test_knowline_folded_rmsnorm_temperature_guard(self, tmp_path):
        # KnowLine-4B-Gen5.5 has T=1.50 folded into RMSNorm weights: external T=1.0 passes.
        kl_ok = _make_plain_qwen35_gguf(
            tmp_path / "KnowLine-4B-Gen5.5-Q8_0.gguf",
            name="PelaAI/KnowLine-4B-Gen5.5",
            causal=True,
            temps={"choice": 1.0, "score": 1.0, "noul": 1.0},
        )
        receipt = pin.capture_decision_backend_pin(
            kl_ok,
            ["llama-server", "-np", "1", "-b", "2048", "-ub", "2048"],
            "a" * 40,
            external_temperature=1.0,
        )
        assert receipt["weight_folded_temperature"] == pytest.approx(1.50)
        assert receipt["folded_norm_guard"] == "identity_only"

        # Double-scaling via external_temperature != 1.0 MUST fail closed.
        with pytest.raises(ValueError, match="double-scaling KnowLine folded-RMSNorm"):
            pin.capture_decision_backend_pin(
                kl_ok,
                ["llama-server", "-np", "1", "-b", "2048", "-ub", "2048"],
                "a" * 40,
                external_temperature=1.50,
            )

        # Double-scaling via per-kind external_temperatures != 1.0 MUST fail closed.
        with pytest.raises(ValueError, match="double-scaling KnowLine folded-RMSNorm"):
            pin.capture_decision_backend_pin(
                kl_ok,
                ["llama-server", "-np", "1", "-b", "2048", "-ub", "2048"],
                "a" * 40,
                external_temperatures={"choice": 1.0, "noul": 1.25},
            )

        # Double-scaling via GGUF <arch>.decision.temperature.* != 1.0 MUST fail closed.
        kl_bad_gguf = _make_plain_qwen35_gguf(
            tmp_path / "KnowLine-35B-A3B-Gen1.5-Q8_0.gguf",
            name="PelaAI/KnowLine-35B-A3B-Gen1.5",
            causal=True,
            temps={"choice": 1.20, "score": 1.0, "noul": 1.0},
        )
        with pytest.raises(ValueError, match="double-scaling KnowLine folded-RMSNorm"):
            pin.capture_decision_backend_pin(
                kl_bad_gguf,
                ["llama-server", "-np", "1", "-b", "2048", "-ub", "2048"],
                "a" * 40,
            )


# ── 2. MIT --header, --debias N & UTF-8 Ordered JSON in native.py ────────


class _PositionBiasedFakePrimitives:
    """Fake LLMPrimitives that exhibits configurable positional bias on choice questions."""

    def __init__(self, *, vocab: dict[str, int], position_probs: dict[str, list[float]], semantic_bonus: dict[str, float] | None = None):
        self.vocab = vocab
        self.position_probs = position_probs
        self.semantic_bonus = semantic_bonus or {}
        self.calls: list[dict[str, Any]] = []
        self._last_inference_meta: dict[str, Any] = {}

    def llm_call(
        self,
        prompt: str,
        *,
        role: str,
        n_tokens: int,
        grammar: str,
        temperature: float,
        seed: int,
        n_probs: int,
        post_sampling_probs: bool = False,
    ) -> str:
        self.calls.append({"prompt": prompt, "grammar": grammar, "n_tokens": n_tokens})
        # Parse grammar rules to reconstruct cue tokens and candidate order per position.
        rules: dict[str, str] = {}
        for line in grammar.strip().splitlines():
            name, rhs = line.split(" ::= ", 1)
            rules[name.strip()] = rhs.strip()
        inv_vocab = {tid: tok for tok, tid in self.vocab.items()}
        rows: list[dict[str, Any]] = []
        emitted_text: list[str] = []

        # Extract question ids in prompt order from QUESTION SEQUENCE.
        qids: list[str] = []
        for line in prompt.splitlines():
            if ". id=" in line and " kind=" in line:
                qids.append(line.split("id=", 1)[1].split(" ", 1)[0])

        for idx, qid in enumerate(qids):
            cue_tokens = [int(tok.strip("<[]>")) for tok in rules[f"cue-{idx}"].split()]
            for ct in cue_tokens:
                rows.append({"id": ct, "token": inv_vocab.get(ct, "?"), "top_probs": [{"id": ct, "token": inv_vocab.get(ct, "?"), "prob": 1.0}]})
            # Extract unique labels in shown order from answer rule.
            alt_ids = [int(tok.strip().strip("<[]>")) for tok in rules[f"answer-{idx}"].split("|")]
            shown_labels: list[tuple[str, int]] = []
            seen_labels: set[str] = set()
            for tid in alt_ids:
                lbl = inv_vocab[tid].strip()
                if lbl in ("yes", "no"):
                    continue
                if lbl not in seen_labels:
                    seen_labels.add(lbl)
                    shown_labels.append((lbl, tid))

            base = self.position_probs[qid]
            weights = [
                base[pos] + self.semantic_bonus.get(lbl, 0.0)
                for pos, (lbl, _) in enumerate(shown_labels)
            ]
            total = sum(weights)
            probs = [w / total for w in weights]
            best_pos = max(range(len(probs)), key=probs.__getitem__)
            best_lbl, best_tid = shown_labels[best_pos]
            emitted_text.append(best_lbl)
            rows.append(
                {
                    "id": best_tid,
                    "token": best_lbl,
                    "top_probs": [
                        {"id": tid, "token": lbl, "prob": prob}
                        for (lbl, tid), prob in zip(shown_labels, probs)
                    ],
                }
            )
        self._last_inference_meta = {"completion_probabilities": rows}
        return "".join(emitted_text)


class TestNativeHeaderDebiasAndUtf8Json:
    def test_header_block_and_prompt_opt_in_parity(self):
        qs = [
            Question(id="q1", kind=QuestionKind.CHOICE, text="Which team handles billing?", options=("billing", "shipping", "tech")),
            Question(id="q2", kind=QuestionKind.NOUL, text="Is the customer angry?"),
        ]
        legacy = build_native_prompt("Ticket state", qs)
        default = build_native_prompt("Ticket state", qs, header=False, canonicalize_json_state=False)
        assert legacy == default
        assert HEADER_HEAD not in legacy

        with_header = build_native_prompt("Ticket state", qs, header=True)
        expected_hdr = build_header_block(qs)
        assert expected_hdr == (
            HEADER_HEAD
            + "- Which team handles billing?\n"
            + "- Is the customer angry?\n\n"
        )
        assert with_header.index(HEADER_HEAD) < with_header.index("STATE:")
        assert "shipping" not in expected_hdr and "tech" not in expected_hdr  # stems only, no options

        # header_min_questions suppresses header below threshold.
        suppressed = build_native_prompt("Ticket state", qs, header=True, header_min_questions=3)
        assert suppressed == legacy

    def test_utf8_ordered_json_key_canonicalization(self):
        # UTF-8 byte order vs UTF-16 code-unit order:
        # U+E000 encodes to 0xEE 0x80 0x80; U+10000 encodes to 0xF0 0x90 0x80 0x80.
        # Under UTF-8 bytes, U+E000 < U+10000. (Under UTF-16 surrogate pair 0xD800, U+10000 < U+E000.)
        obj_a = {
            "배송": "지연",
            "\U00010000": "astral",
            "\uE000": "bmp_pua",
            "nested": {"z": 1, "a": 2, "결제": "중복"},
            "alpha": True,
        }
        obj_b = {
            "alpha": True,
            "nested": {"결제": "중복", "a": 2, "z": 1},
            "\uE000": "bmp_pua",
            "배송": "지연",
            "\U00010000": "astral",
        }
        c_a = canonicalize_json_utf8(obj_a)
        c_b = canonicalize_json_utf8(obj_b)
        assert c_a == c_b
        # Raw UTF-8 preserved (no \uXXXX escaping of Korean characters).
        assert "배송" in c_a and "결제" in c_a and "\\u" not in c_a
        # Strict UTF-8 byte key order verified.
        assert c_a.index('"alpha"') < c_a.index('"nested"') < c_a.index('"배송"') < c_a.index('"\uE000"') < c_a.index('"\U00010000"')
        assert c_a.index('"a"') < c_a.index('"z"') < c_a.index('"결제"')

        # Non-finite float and invalid UTF-8 surrogate fail closed.
        with pytest.raises(ValueError):
            canonicalize_json_utf8({"bad": float("nan")})
        with pytest.raises(ValueError):
            canonicalize_json_utf8({"\ud800": 1})

        # State canonicalization in build_native_prompt yields byte-identical prompts for reordered dicts/JSON.
        q = [Question(id="route", kind=QuestionKind.CHOICE, text="Route?", options=("billing", "shipping"))]
        p1 = build_native_prompt(obj_a, q, canonicalize_json_state=True)
        p2 = build_native_prompt(obj_b, q, canonicalize_json_state=True)
        p3 = build_native_prompt(canonicalize_state_text(obj_a), q, canonicalize_json_state=True)
        assert p1 == p2 == p3

    def test_debias_rotation_helpers(self):
        assert cyclic_rotation_indices(4, 0) == [0, 1, 2, 3]
        assert cyclic_rotation_indices(4, 1) == [1, 2, 3, 0]
        assert cyclic_rotation_indices(4, 2) == [2, 3, 0, 1]
        assert first_pass_offsets(4) == [0, 2]
        assert gated_offsets(4) == [1, 3]
        assert debias_offsets(4, 1) == (0,)
        assert debias_offsets(4, 2) == (0, 2)
        assert debias_offsets(4, 4) == (0, 1, 2, 3)
        assert debias_offsets(3, 8) == (0, 1, 2)  # capped at unique rotations
        assert to_original_order([0.7, 0.2, 0.1], 1) == pytest.approx([0.1, 0.7, 0.2])
        combined = combine_rotated_probabilities(
            {0: [0.7, 0.2, 0.1], 1: [0.7, 0.2, 0.1], 2: [0.7, 0.2, 0.1]}
        )
        assert combined == pytest.approx([1.0 / 3.0] * 3)

        q = Question(
            id="route",
            kind=QuestionKind.CHOICE,
            text="Route?",
            options=("a", "b", "c"),
            option_descriptions=("desc_a", "desc_b", "desc_c"),
        )
        rot = rotate_choice_question(q, 1)
        assert rot.options == ("b", "c", "a")
        assert rot.option_descriptions == ("desc_b", "desc_c", "desc_a")

    def test_debias_n_cancels_positional_bias_and_recovers_semantic_winner(self):
        vocab = {
            "red": 100,
            "blue": 101,
            "green": 102,
            "true": 103,
            "false": 104,
            "yes": 105,
            "no": 106,
            "\ncolor: ": 200,
            "\nflag: ": 201,
        }

        def tok(text: str) -> list[int]:
            if text in vocab:
                return [vocab[text]]
            return [900 + i for i, _ in enumerate(text)]

        qs = [
            Question(id="color", kind=QuestionKind.CHOICE, text="Pick color", options=("red", "blue", "green")),
            Question(id="flag", kind=QuestionKind.NOUL, text="Is active?"),
        ]

        # Purely position-biased model: always favors shown position 0 (0.7 / 0.2 / 0.1).
        biased_prim = _PositionBiasedFakePrimitives(
            vocab=vocab,
            position_probs={"color": [0.7, 0.2, 0.1], "flag": [0.8, 0.2]},
        )
        res_1 = run_typed_decisions_native(biased_prim, state="s", questions=qs, role="worker", tokenize_fn=tok, debias=1)
        assert len(biased_prim.calls) == 1
        assert res_1.decisions[0].probabilities["red"] == pytest.approx(0.7)

        biased_prim_3 = _PositionBiasedFakePrimitives(
            vocab=vocab,
            position_probs={"color": [0.7, 0.2, 0.1], "flag": [0.8, 0.2]},
        )
        res_3 = run_typed_decisions_native(
            biased_prim_3, state="s", questions=qs, role="worker", tokenize_fn=tok, debias=3, header=True
        )
        assert len(biased_prim_3.calls) == 3
        assert not res_3.failures
        assert [d.question_id for d in res_3.decisions] == ["color", "flag"]
        # Positional bias cancels completely to uniform 1/3 across all 3 rotations.
        for opt in ("red", "blue", "green"):
            assert res_3.decisions[0].probabilities[opt] == pytest.approx(1.0 / 3.0, abs=1e-6)
        assert res_3.decisions[1].value is True
        assert HEADER_HEAD in biased_prim_3.calls[0]["prompt"]

        # Semantic signal (+0.35 on "green") masked by position-0 bias (+0.50) at debias=1,
        # but cleanly recovered as the winner at debias=3!
        sem_prim_1 = _PositionBiasedFakePrimitives(
            vocab=vocab,
            position_probs={"color": [0.55, 0.25, 0.20], "flag": [0.9, 0.1]},
            semantic_bonus={"green": 0.30},
        )
        r1 = run_typed_decisions_native(sem_prim_1, state="s", questions=qs, role="worker", tokenize_fn=tok, debias=1)
        assert r1.decisions[0].value == "red"  # position-0 bias beats true semantic option "green"

        sem_prim_3 = _PositionBiasedFakePrimitives(
            vocab=vocab,
            position_probs={"color": [0.55, 0.25, 0.20], "flag": [0.9, 0.1]},
            semantic_bonus={"green": 0.30},
        )
        r3 = run_typed_decisions_native(sem_prim_3, state="s", questions=qs, role="worker", tokenize_fn=tok, debias=3)
        assert r3.decisions[0].value == "green"  # true semantic winner recovered!


# ── 3. MIT GGUF Header Grafting, enable_thinking=False & Parity <= 0.004 ─


class TestGgufHeaderGraftAndParity:
    def test_lossless_graft_preserves_tensors_and_pins_enable_thinking_false(self, tmp_path):
        src = _make_plain_qwen35_gguf(tmp_path / "elephant-1-Q8_0.gguf")
        out = tmp_path / "elephant-1-Q8_0-decision.gguf"

        receipt = graft_decision_gguf(
            src,
            out,
            attention_causal=False,
            decision_type="openjev",
            temperatures={"choice": 1.0, "score": 1.0, "noul": 1.0},
            template_profile="enable_thinking_false",
            enable_thinking=False,
        )
        assert receipt.architecture == "qwen35"
        assert receipt.attention_causal is False
        assert receipt.enable_thinking is False
        assert receipt.decision_type == "openjev"
        assert receipt.tensor_count == 3
        assert receipt.header_delta_bytes > 0

        # Verify raw tensor payload SHA-256 is byte-exact between source and grafted GGUF.
        src_hdr = read_gguf_header(src)
        out_hdr = read_gguf_header(out)
        assert [t.name for t in out_hdr.tensors] == [t.name for t in src_hdr.tensors]
        assert [t.dims for t in out_hdr.tensors] == [t.dims for t in src_hdr.tensors]
        assert [t.ggml_type for t in out_hdr.tensors] == [t.ggml_type for t in src_hdr.tensors]
        assert [t.offset for t in out_hdr.tensors] == [t.offset for t in src_hdr.tensors]

        src_tensor_bytes = src.read_bytes()[src_hdr.tensor_data_offset :]
        out_tensor_bytes = out.read_bytes()[out_hdr.tensor_data_offset :]
        assert src_tensor_bytes == out_tensor_bytes
        assert hashlib.sha256(out_tensor_bytes).hexdigest() == receipt.tensor_data_sha256

        # Verify decision_backend_pin reads the grafted GGUF cleanly.
        pin_receipt = pin.capture_decision_backend_pin(
            out,
            ["llama-server", "-np", "1", "-b", "16384", "-ub", "16384", "--ctx-checkpoints", "0"],
            "ffc1bac82eeca6f9099e1ccd9ba49703c460a115",
            expected_attention_causal=False,
            max_block_tokens=16384,
        )
        assert pin_receipt["attention_causal"] is False
        assert pin_receipt["decision_type"] == "openjev"
        assert pin_receipt["decision_enable_thinking"] is False
        assert pin_receipt["systemone_template_sha256"] == receipt.systemone_template_sha256

        # Base chat template was also pinned to enable_thinking = false.
        out_meta = out_hdr.metadata_map()
        assert "enable_thinking = false" in out_meta["tokenizer.chat_template"]
        assert "systemone" in out_meta["tokenizer.chat_templates"]

    def test_graft_refuses_enable_thinking_true_and_rocmfpx_quants(self, tmp_path):
        src = _make_plain_qwen35_gguf(tmp_path / "elephant-1-Q8_0.gguf")
        with pytest.raises(ValueError, match="enable_thinking=False"):
            graft_decision_gguf(src, tmp_path / "bad.gguf", enable_thinking=True)

        # Custom ROCmFPX tensor type id (e.g. 50) is refused.
        rocm_tensor_src = _make_plain_qwen35_gguf(
            tmp_path / "custom_quant.gguf",
            tensors=[("blk.0.attn_q.weight", (64, 64), 50, b"\x00" * 64)],
        )
        with pytest.raises(UnsupportedQuantTypeError, match="ROCmFPX"):
            graft_decision_gguf(rocm_tensor_src, tmp_path / "bad2.gguf")

        # ROCmFPX filename / metadata marker is refused.
        rocm_named_src = _make_plain_qwen35_gguf(
            tmp_path / "mammoth-1-Q4_0_ROCMFP4_STRIX.gguf",
            name="Harsha001/mammoth-1-ROCmFPX",
        )
        with pytest.raises(UnsupportedQuantTypeError, match="ROCmFPX"):
            graft_decision_gguf(rocm_named_src, tmp_path / "bad3.gguf")

        # Folded-RMSNorm KnowLine GGUF refuses non-identity grafted decision temperatures.
        kl_src = _make_plain_qwen35_gguf(
            tmp_path / "KnowLine-4B-Gen5.5-Q8_0.gguf",
            name="PelaAI/KnowLine-4B-Gen5.5",
        )
        with pytest.raises(ValueError, match="double-scaling"):
            graft_decision_gguf(
                kl_src,
                tmp_path / "kl_bad.gguf",
                attention_causal=True,
                temperatures={"choice": 1.50, "score": 1.0, "noul": 1.0},
            )

    def test_vendored_systemone_templates_and_enable_thinking_false_render(self):
        # Verify byte-identity with downloaded waseigo systemone.jinja if present on disk.
        disk_jinja = Path("/mnt/raid0/llm/models/waseigo/elephant-1-decision-GGUF/systemone.jinja")
        if disk_jinja.exists():
            assert WASEIGO_SYSTEMONE_TEMPLATE == disk_jinja.read_text(encoding="utf-8")

        options = [
            {"key": "billing", "description": "payments and refunds"},
            {"key": "shipping", "description": None},
            {"key": "technical", "description": None},
        ]
        rendered_waseigo = render_systemone_template(
            WASEIGO_SYSTEMONE_TEMPLATE,
            state={"ticket": "구독 요금이 두 번 결제됐어요", "amount": 49},
            question_type="choice",
            instructions="Which team should handle this?",
            options=options,
        )
        assert "A. billing: payments and refunds\n" in rendered_waseigo
        assert "B. shipping\n" in rendered_waseigo
        assert "C. technical\n" in rendered_waseigo
        assert "Answer with one letter: A, B, C." in rendered_waseigo
        assert "구독 요금이 두 번 결제됐어요" in rendered_waseigo
        # UTF-8 ordered JSON inside state block ("amount" before "ticket").
        assert rendered_waseigo.index('"amount"') < rendered_waseigo.index('"ticket"')

        rendered_no_think = render_systemone_template(
            ENABLE_THINKING_FALSE_SYSTEMONE_TEMPLATE,
            state="Double charge",
            question_type="choice",
            instructions="Which team?",
            options=options,
        )
        assert rendered_no_think.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert pin_chat_template_enable_thinking_false("body").startswith("{%- set enable_thinking = false -%}")

    def test_grafted_header_probability_parity_within_0_004(self, tmp_path):
        # 1) KnowLine folded-RMSNorm (w'=(1+w)/1.50 - 1, external T=1.0) vs external T=1.50 reference.
        raw_logits = [4.20, 0.35, -1.10]
        ref_probs_list = _softmax(raw_logits, temperature=1.50)
        folded_logits = [x / 1.50 for x in raw_logits]
        graft_probs_list = _softmax(folded_logits, temperature=1.0)

        keys = ("billing", "shipping", "technical")
        ref_map = dict(zip(keys, ref_probs_list))
        graft_map = dict(zip(keys, graft_probs_list))
        parity_folded = verify_grafted_header_parity(ref_map, graft_map)
        assert parity_folded.passed is True
        assert parity_folded.threshold == pytest.approx(GRAFTED_HEADER_PARITY_MAX_DELTA)
        assert parity_folded.max_abs_delta <= 0.004

        # 2) Grafted GGUF header vs PyTorch qev reference within <= 0.004 (realistic bf16 vs Q8_0 delta).
        qev_ref = {"billing": 0.9920, "shipping": 0.0050, "technical": 0.0030}
        grafted_gguf = {"billing": 0.9890, "shipping": 0.0070, "technical": 0.0040}
        parity_ok = verify_grafted_header_parity(qev_ref, grafted_gguf, max_delta=0.004)
        assert parity_ok.passed is True
        assert parity_ok.max_abs_delta == pytest.approx(0.0030, abs=1e-9)

        # 3) Double-scaled folded-norm (T_eff = 1.50 * 1.50 = 2.25) exceeds 0.004 and MUST FAIL parity!
        double_scaled_map = dict(zip(keys, _softmax(folded_logits, temperature=1.50)))
        parity_fail = verify_grafted_header_parity(ref_map, double_scaled_map, max_delta=0.004)
        assert parity_fail.passed is False
        assert parity_fail.max_abs_delta > 0.004
