# DS41F-1214 prompt rendering and Inkling grammar scope

## Golden prompt differential

Intake-4516 supplies the authority for the 1214 checkpoint. Download
`encoding/encoding.py` from the exact published revision below. The harness
verifies the file digest before loading it. Pass a server origin for a loaded
1214 deployment with its intended chat template. The harness calls
`/props` and `/apply-template` only.

```bash
python -m src.runtime.ds41f_render_diff --encoder /path/to/encoding.py \
  --server http://127.0.0.1:8074
```

The 20 multi-turn fixtures compare UTF-8 bytes with the encoder. Tool
definitions enter the encoder through its system-message field and the
server through the OpenAI request's top-level `tools` field. The suite covers
parallel calls, out-of-order results, thinking presets and history, numeric effort,
mid-turn system messages, literal stop spellings and image placement. The
harness preserves all bytes, including whitespace and Unicode normalization.
Token IDs, stop handling during generation, and image expansion are outside
this render check.

The JSON receipt identifies the encoder revision, server build and template
digest. For each gap it reports the fixture and feature, the gap type, and
either both complete prompts plus the first differing UTF-8 byte offset, the
exact structured client error plus the golden prompt, or the unsupported
modality explicitly reported by the server plus the golden prompt. Any gap
gives exit 1. `--receipt-only` emits the same report with exit 0 for qualified
gaps. Transport, malformed response, and server failures still fail.

Observed with b11518-b50185a54 and template digest
`155faec5ab13d0afdc1414d704571519555d399776e65d9eff0abd6e74f83ff3`:

| Fixture | Result |
| --- | --- |
| 17 text/tool fixtures | Byte-identical |
| `think-keep` | Byte 188. Template drops the prior assistant's reasoning even when preservation is requested. |
| `reverse-results` | Byte 2001. Template writes results in arrival order. The encoder sorts by call ID order in the preceding assistant message. |
| `interleaved-image` | Deployment advertises vision disabled. The golden prompt includes the image placeholder between the text blocks. |

[DeepSeek 1214 pinned reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py)

## Inkling port scope

Intake-4517 scopes upstream PR #32381 (merged as `4ddf2b9`), including the
sorted-key `tojson` dependency from #32366. The frozen fork parses Inkling
blocks but leaves tool and schema constraints unset. Evaluate the port in an
experimental checkout when Inkling serving is in scope.

1. Port Inkling 1 and 2 detection and per-tool grammar rules. Bind the tool name
   in both the block header and the JSON payload. Keep tool blocks terminal
   and support multiple blocks when parallel calls are enabled. Verify JSON
   strings containing `<|end_message|>` remain intact.
2. With optional tools, defer constraining the sampler to the first non-`<`
   byte following `<|message_model|>`. Replay from the capture start, including
   the portion of the triggering token overlapping it. For Inkling 1 with
   the initial header in the prompt, add the full-buffer `[^<]+` trigger
   except on continuations. Required tools or a response schema use eager
   grammar. Text/thinking-only turns stay unmasked in auto mode.
3. In `llama_grammar_trigger_pattern::find`, return `npos` immediately when
   full-buffer `regex_match` fails. Reserve `regex_search` for substring
   patterns. Preserve capture offsets and the successful full-match path.
   The native test specifies multiline regex flags explicitly so an unwanted
   substring fallback is observable on Linux too.
4. Address continuation and media splitting before serving Inkling. Import
   upstream's 12 parser cases and include the raw-grammar response issue
   (#32745) and thinking-off empty grammar stack (#32818) in port acceptance.
   Verify the exact grammar and triggers emitted by the real Inkling parser
   in that checkout.

## Test inputs

The unit file runs hermetically by default. Set `DS41F_ENCODER` to the pinned
file to assert all 20 golden digests. Also set `DS41F_RENDER_SERVER` to exercise
the real renderer. The separate CLI emits complete receipts for deployment gaps.

Set `DS41F_LLAMA_SRC` and `DS41F_LLAMA_LIB_DIR` to matching source and built
libraries to exercise the C++ sampler via pytest. The runner compiles in a
temporary directory, loads a GPT-2 vocabulary GGUF only, and compares the
entire vocabulary mask against the eager grammar after every generated
test token. It checks pre-trigger identity, header and continuation cases,
same-token activation, capture replay, and end-token eligibility with normal
and fast grammar apply. It reports timings without wall-clock pass thresholds.

The default native expectation requires the early-return fix. To characterize
the known frozen baseline, set `DS41F_INKLING_TRIGGER=baseline`, which asserts
the existing fall-through explicitly. The native regression drives a focused
synthetic tool grammar through the actual sampler. Both baseline modes passed
on b11518, and both fixed modes passed with the early return compiled as a
temporary symbol override. Parser integration is item 4 of the experimental
port scope.

```bash
nice -n 19 taskset -c 20-23 pytest -s -p no:cacheprovider -o addopts="" \
  --tb=short tests/unit/test_ds41f_render_and_pier_allowlist.py
```

[Upstream Inkling parser PR](https://github.com/ggml-org/llama.cpp/pull/32381)
