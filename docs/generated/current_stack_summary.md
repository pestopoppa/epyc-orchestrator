# Current Stack Summary

Generated from structured stack truth. Do not hand-edit this file; run:

```bash
uv run python scripts/registry/stack_change_pipeline.py update
```

Source: `orchestration/derived/stack_priors.yaml`

Source fingerprints:
- orchestration/derived/stack_priors.yaml: `e3d297e6ec5ce2057363d975781170e03871005d2984ef997399bd205e386b6d`
- orchestration/model_registry.yaml: `0ebb44baa0629f08e6021b4957ddafa66541fe30a66f9d78755b51c07e9f8b09`
- orchestration/model_descriptors.yaml: `d8770f42f3982fac31a056afba063c21d54517c791f4191d26a7a414649d3d15`

| Role | Port | Model | Tier | Acceleration | Requirements | Throughput | Description |
|---|---:|---|---|---|---|---:|---|
| architect_critic | 8083 | Qwen3.8-27B-Q8_0 | hot | draft-dflash (lookup=false, draft_max=7) | draft=Qwen3.8-27B-DFlash2-Q8_0.gguf | n/a | live_stack; binding=server_mode.direct; status=compiled_with_gaps |
| architect_general | 8074 | DeepSeek-V4.1-Flash-1214-AD-MXFP4 | hot | baseline | none | n/a | live_stack; binding=server_mode.direct; status=compiled_with_gaps |
| coder_escalation | 8083 | Qwen3.8-27B-Q8_0 | hot | draft-dflash (lookup=false, draft_max=7) | draft=Qwen3.8-27B-DFlash2-Q8_0.gguf | n/a | live_stack; binding=stack_manifest.alias->server_mode.direct; status=compiled_with_gaps |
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
