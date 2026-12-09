# Context bookmark replay — 2026-12-09

Verdict: **DROP**. Production defaults unchanged; default OFF.

Source: `synthetic_frozen_fixture`; fixture SHA-256: `d71a361f8074eaa7633a71ead9a11aa3827dde175c6f265b06de268b7558d2fd`.

| Arm | Exact bytes | Fact/span | Missing | Stale | Prefix hit | Hit delta | Reprefill | Prompt tokens | Estimated wall s | Wall delta s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| incumbent_lossy_spill | 0.000 | 0.000 | 0.000 | 0.000 | 0.6638 | +0.0000 | 244100 | 725948 | 292.413 | +0.000 |
| bookmark_inplace_mutation | 1.000 | 1.000 | 0.000 | 0.000 | 0.8313 | +0.1675 | 649008 | 3846494 | 968.885 | +676.472 |
| bookmark_append_only_or_boundary | 1.000 | 1.000 | 0.000 | 0.000 | 0.9470 | +0.2833 | 150968 | 2849754 | 420.975 | +128.562 |

In-place mid-context cache regression versus append-only: **True**; hit delta -0.1158. Regression versus incumbent: **False**.

- **episodes**: 4
- **observations_per_episode**: 32
- **gold_recall_queries**: 128
- **tokenizer**: surrogate: four-byte UTF-8 chunks per canonical JSON message, plus end marker
- **prefix_model**: exact longest shared token prefix of consecutive requests; cold start each episode; no eviction/block rounding
- **hit_denominator**: sum(shared prefix tokens) / sum(current prompt tokens), including cold starts and restore results
- **baseline**: Actual ContextCompressor defaults over REPL static spill fallback adapter; one default 2000-char peek per recall
- **baseline_limit**: CM-COMPACT prompt experiment/worker summaries are not executed. Incumbent grep+offset peek can recover full spills with more calls or known offsets; not measured here.
- **append_policy**: Externalize branch output before first main-context admission; append pointer once. No retroactive deletion of admitted raw tokens.
- **cost**: {'prefill_tokens_per_second': 1000, 'cached_tokens_per_second': 10000, 'restore_call_ms': 1, 'formula': 'reprefill/prefill_tps + shared/cached_tps + calls*restore_ms/1000'}
- **gate**: Exact recovery=1, missing/stale=0, prefix hit delta>=0 and estimated wall delta<=0; conditional append-only if in-place cache regression
- **limitations**: Synthetic historical-byte availability only; no model accuracy, hardware wall time, server cache telemetry, held-out evidence, durable store, or production promotion.

Fault probes (separate from normal recalls): {"attempts": 2, "missing_pointer_rate": 0.5, "stale_pointer_rate": 0.5, "missing": "MISSING_POINTER", "stale": "STALE_DIGEST"}

Discovery audit: {"roots": ["/mnt/raid0/llm/tmp/wt-s3-dec9-4-bookmark/orchestration", "/mnt/raid0/llm/tmp/wt-s3-dec9-4-bookmark/logs", "/mnt/raid0/llm/epyc-inference-research/data"], "candidate_count": 46, "inspected": [{"path": "/mnt/raid0/llm/epyc-inference-research/data/c26-campaign-20261130/ETV-T2-TRAJECTORY-OUTCOME-DIVERGENCE.json", "sha256": "237ab7fbf729aa31fafc718a5b366931f765dfc6654f432fb6bff0f0c59dde9c", "bytes": 13018, "reason": "No validated complete multi-turn tool-output plus annotated gold-recall spans; not used"}, {"path": "/mnt/raid0/llm/epyc-inference-research/data/frontdoor-amnesia-g1-checkpoints/20260827T074200Z-pre-corrected-resume/opencode-session-sanitized.json", "sha256": "a8a6adfbff7b7bd148bcbe24de009749196c4140dfd4aba7e5d6232086dd41d2", "bytes": 154391, "reason": "No validated complete multi-turn tool-output plus annotated gold-recall spans; not used"}], "selection": "synthetic_frozen_fixture", "limitation": "Bounded filename/size audit; saved sanitized session has redacted tool outputs. No qualifying gold trajectory validated. No live evidence claimed."}

Default OFF remains required; real held-out trajectories and measured server costs required before production GO.
