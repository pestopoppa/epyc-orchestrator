# QWEN4-GEN-DEFAULTS-1: Qwen4 sampling alignment (offline audit, 2026-12-18)

Receipt: `docs/reports/qwen4-gen-defaults-audit-20261218.json`. No live :8000/:8070 change, no registry or src edits.

## Findings
- Canonical (d9aea9b6) `roles.frontdoor` (L8054) is Qwen4-35B-A3B-Q4_K_M. Its `generation_defaults` (L8105) are the **think** profile: T=1.0, top_p=0.95, top_k=20, min_p=0, presence=0.0. Its `chat_template_kwargs.enable_thinking` is **false**. The result is think sampling on a non-think lane.
- The stale checkout (ab2f9aa3) has no Qwen4 on :8070. Its frontdoor is Qwen3.6 with non-think sampling (0.7/0.8/20/0/1.5). The Qwen4 swap kept the think values.
- Flow: registry YAML -> `GenerationDefaults` (registry_loader.py:160,507) -> `resolve_sampler_params` (llama_server.py:176) -> `_apply_deterministic_sampling` (:1505) -> payload. Request overrides win for temperature, top_k and top_p. `n_tokens<=0` becomes `max_tokens=4096` on the chat lane (payloads.py:92).
- `ingest_long_context` is thinking-on, so its values already match the think target.
- The <=UD-IQ2_XXS loop guard (min_p 0.01, presence 1.5) does not apply, because live :8070 is Q4_K_M.

## Proposal (not applied)
`roles.frontdoor.generation_defaults`: temperature 1.0->0.7, top_p 0.95->0.80, presence_penalty 0.0->1.5. Other fields are unchanged.

## Gating
1. Run an AutoPilot paired trial with control = current and treatment = diff. Use identical suites and seeds.
2. Pass criteria: no drop below the general/hotpotqa/simpleqa floors, and no increase in loop or repetition rate.
3. Get operator sign-off, then apply the registry edit and restart. Do not hot-edit the live registry.
4. Separately decide whether to raise the 4096 chat fallback toward the 131072 non-think cap.
