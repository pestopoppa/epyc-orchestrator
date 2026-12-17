# T5 FactorioBench verifier pilot spec (EVAL-FACTORIO-T5-VERIFIER-PILOT-1)

Intake: intake-4202 (FactorioBench). Status: spec only, offline. No licenses, no rollouts.

## Scope
- Bounded, **separate** T5 pilot: 2 worlds, one `circuits` + one `repair`.
- The local 60-task T4 baseline (`44/60 = 73.3%`) stays intact. T5 does not replace T4.

## T4 provenance audit
- Found: the target figure `44/60 = 73.3%` in the eval-tower-program handoff (commit 1a8b1f5ac).
- Found, unrelated: `epyc-root/handoffs/completed/full-benchmark-rescore.md:373` has
  `minimax_m21_q6_moe6 -> 44/60 = 73%`. That is a different benchmark row. It is not shown to be the T4 manifest.
- **Not located on disk:** a 60-task T4 manifest file (no `*t4*manifest*` in epyc-orchestrator or epyc-root).
  T4 task list and hash are **unlocated/external**. Nothing is fabricated here. Locating it is a prerequisite for any T4 vs T5 comparison.

## tier_specs.py registration
- `TIER_SPECS` stays `{0,1,2,3}`. Tests and `gen_system_card.py` iterate it.
- T5 lives in `PILOT_TIER_SPECS[5]`. `spec_for(5)` resolves it.
- `DEFAULT_FRONTIER_TIER` and T0-T3 are unchanged.
- T5 is non-frontier: `validate_factorio_t5_export` always returns `frontier_eligible: False`.

## Adapter/verifier contract
- Frozen world manifest. Per world: `world_id`, `category`, `save_sha256` (64-hex, `<TBD-ON-PROVISION>` until provisioned), `frozen: true`.
- Deterministic controls per world: the no-change control MUST fail, and the known-failure control MUST fail.
  A verifier that passes either one is invalid.
- Isolated headless unseen-shift replay: `unseen_shift_replay` is recorded per run, and `headless_isolated` must be true.
- Strict missing-as-failure export: `total = len(declared_worlds)`.
  A world with no valid scored result counts as failed and is listed in `missing_worlds`.
  `pass_rate = passed / total`.

## Go/no-go gate (before provisioning licenses or 6h rollouts)
1. Real `save_sha256` values are recorded for both worlds.
2. Both controls fail on both worlds, offline.
3. The headless isolated replay is reproducible.
4. The T4 manifest is located, or its absence is explicitly accepted.
No-go on any miss. 6h rollouts are not run until the pilot passes.
