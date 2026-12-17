# Current Stack Summary

Generated from structured stack truth. Do not hand-edit this file; run:

```bash
uv run python scripts/registry/stack_change_pipeline.py update
```

Source: `orchestration/derived/stack_priors.yaml`

Source fingerprints:
- orchestration/derived/stack_priors.yaml: `627673f28fe64c2f118b84144e805988c66d2eaacc5d3917cfd619b59ff363d4`
- orchestration/model_registry.yaml: `165a9099e7f6050ccf26a8f9aa88e4433055973ce94d09de873682875927c7fd`
- orchestration/model_descriptors.yaml: `e430cd69f4cdb2a5d12c858e19301067d2f547da436582cd8e7cbc5bb1b0469d`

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
