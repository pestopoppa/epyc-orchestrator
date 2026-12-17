# Current Stack Summary

Generated from structured stack truth. Do not hand-edit this file; run:

```bash
uv run python scripts/registry/stack_change_pipeline.py update
```

Source: `orchestration/derived/stack_priors.yaml`

Source fingerprints:
- orchestration/derived/stack_priors.yaml: `7b15942295a41d5284f33fff6beb0155186e5e4aebfe48f9c9bd554e5e96c0b5`
- orchestration/model_registry.yaml: `9841f654867a64b4344de8dae0d7e07415d818a8bf8cceab349f927f12ebabc4`
- orchestration/model_descriptors.yaml: `8b92f3df3c36299429e4c083ced1fefdbd0bf8e8c843bb64dcc26d630aec6c63`

| Role | Port | Model | Tier | Acceleration | Requirements | Throughput | Description |
|---|---:|---|---|---|---|---:|---|
| architect_critic | 8083 | Qwen3.8-Flash-Next-EXL3-3.05bpw | hot | draft-dflash (lookup=false, draft_max=7) | draft=Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf | n/a | live_stack; binding=server_mode.direct; status=compiled_with_gaps |
| architect_general | 8074 | DeepSeek-V4.1-Flash-1214-AD-MXFP4 | hot | baseline | none | n/a | live_stack; binding=server_mode.direct; status=compiled_with_gaps |
| coder_escalation | 8083 | Qwen3.8-Flash-Next-EXL3-3.05bpw | hot | draft-dflash (lookup=false, draft_max=7) | draft=Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf | n/a | live_stack; binding=stack_manifest.alias->server_mode.direct; status=compiled_with_gaps |
| frontdoor | 8070 | Qwen4-35B-A3B-Q4_K_M | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.direct; status=compiled_with_gaps |
| ingest_long_context | 8070 | Qwen4-35B-A3B-Q4_K_M | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=stack_manifest.alias->server_mode.direct; status=compiled_with_gaps |
| toolrunner | 8070 | Qwen4-35B-A3B-Q4_K_M | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| vision_escalation | 8086 | Qwen3-VL-30B-A3B-Instruct | warm | baseline | mmproj=mmproj-Qwen3-VL-30B-A3B-Instruct-F16.gguf | 112.2 | live_stack; binding=server_mode.shared_with; status=compiled |
| worker | 8070 | Qwen4-35B-A3B-Q4_K_M | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=stack_manifest.alias->server_mode.direct; status=compiled_with_gaps |
| worker_explore | 8070 | Qwen4-35B-A3B-Q4_K_M | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| worker_general | 8070 | Qwen4-35B-A3B-Q4_K_M | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| worker_math | 8070 | Qwen4-35B-A3B-Q4_K_M | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| worker_summarize | 8070 | Qwen4-35B-A3B-Q4_K_M | hot | draft-mtp (lookup=false, draft_max=4) | draft=mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf | n/a | live_stack; binding=server_mode.shared_with; status=compiled_with_gaps |
| worker_vision | 8086 | Qwen3-VL-30B-A3B-Instruct | warm | baseline | mmproj=mmproj-Qwen3-VL-30B-A3B-Instruct-F16.gguf | 112.2 | live_stack; binding=server_mode.direct; status=compiled |
