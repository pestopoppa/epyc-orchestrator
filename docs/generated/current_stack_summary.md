# Current Stack Summary

Generated from structured stack truth. Do not hand-edit this file; run:

```bash
uv run python scripts/registry/stack_change_pipeline.py update
```

Source: `orchestration/derived/stack_priors.yaml`

Source fingerprints:
- orchestration/derived/stack_priors.yaml: `0195e4f2dc139db9ce77f4a52c87c26c3b720b722d170496a0471b6045f2913e`
- orchestration/model_registry.yaml: `7bc73fa543a07a4d449ee3d254261fd321cf1a7f7de47538a8e489ebce8681ec`
- orchestration/model_descriptors.yaml: `b6c78f2dcbab30243b3818ee361821062ce3891e120f6d910b5759767a577a30`

| Role | Port | Model | Tier | Acceleration | Requirements | Throughput | Description |
|---|---:|---|---|---|---|---:|---|
| architect_critic | 8083 | Qwen3.8-27B-Q8_0 | hot | draft-dflash (lookup=false, draft_max=7) | draft=Qwen3.8-27B-DFlash2-Q8_0.gguf | 113.78 | live_stack; binding=server_mode.direct; status=compiled |
| architect_general | 8074 | DeepSeek-V4.1-Flash-1017-MXFP4 | hot | baseline | none | n/a | live_stack; binding=server_mode.direct; status=compiled_with_gaps |
| coder_escalation | 8083 | Qwen3.8-27B-Q8_0 | hot | draft-dflash (lookup=false, draft_max=7) | draft=Qwen3.8-27B-DFlash2-Q8_0.gguf | 113.78 | live_stack; binding=stack_manifest.alias->server_mode.direct; status=compiled |
| frontdoor | 8070 | Qwen4-35B-A3B-Q8_0 | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.direct; status=compiled_with_gaps |
| ingest_long_context | 8083 | Qwen3.8-27B-Q8_0 | hot | draft-dflash (lookup=false, draft_max=7) | draft=Qwen3.8-27B-DFlash2-Q8_0.gguf | 113.78 | live_stack; binding=stack_manifest.alias->server_mode.direct; status=compiled |
| toolrunner | 8070 | Qwen4-35B-A3B-Q8_0 | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| vision_escalation | 8086 | Qwen3-VL-30B-A3B-Instruct | warm | baseline | mmproj=mmproj-Qwen3-VL-30B-A3B-Instruct-F16.gguf | 112.2 | live_stack; binding=server_mode.shared_with; status=compiled |
| worker | 8070 | Qwen4-35B-A3B-Q8_0 | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=stack_manifest.alias->server_mode.direct; status=compiled_with_gaps |
| worker_explore | 8070 | Qwen4-35B-A3B-Q8_0 | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| worker_general | 8070 | Qwen4-35B-A3B-Q8_0 | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| worker_math | 8070 | Qwen4-35B-A3B-Q8_0 | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| worker_summarize | 8070 | Qwen4-35B-A3B-Q8_0 | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| worker_vision | 8086 | Qwen3-VL-30B-A3B-Instruct | warm | baseline | mmproj=mmproj-Qwen3-VL-30B-A3B-Instruct-F16.gguf | 112.2 | live_stack; binding=server_mode.direct; status=compiled |
