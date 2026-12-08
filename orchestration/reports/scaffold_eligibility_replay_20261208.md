# Scaffold eligibility: offline journal replay (T4.1)

**Total paired nothink-vs-ownthink support: 0.** 50 of 50 task classes have support=0. A class without enough paired traces is INSUFFICIENT_PAIRED_SUPPORT, which is neither evidence for nor against scaffolding.

## Journal shards

- `/mnt/raid0/llm/epyc-orchestrator/orchestration/autopilot_journal.jsonl`
  - sha256 `1c5a665922de5c81c53cc6dd4218a9597123c1a1d42347344104683758f70dbc`
  - lines 883 (unparseable 0), trial rows 879, ledger events 4
  - trials 0..999, 2026-05-26T22:42:53.969323+00:00 .. 2026-06-27T23:57:33.058929+00:00
  - eras: objective_policy=legacy_4d_v1: 172, objective_policy=unstamped: 707
- `/mnt/raid0/llm/epyc-orchestrator/orchestration/autopilot_journal_1.jsonl`
  - sha256 `9f9fd39b8ed1db90b073782b9fe4c57a368b6c6e9c9bef6d4819b4b98aec408a`
  - lines 507 (unparseable 0), trial rows 493, ledger events 14
  - trials 1000..1505, 2026-06-28T00:41:57.774773+00:00 .. 2026-08-09T19:29:35.178234+00:00
  - eras: objective_policy=legacy_4d_v1: 336, objective_policy=task_rate_4d_v1: 1, objective_policy=task_rate_4d_v7_physical_cohort_exclusion: 25, objective_policy=unstamped: 131

Eras are the objective-policy stamp on each trial row.

## Snapshot replay diagnostic

- input: raw JSONL rows, shards concatenated in argument order
- status: archive_prefix_drift
- bounded_replay_readiness: prefix_invalidated
- hash_status: match
- event_count: 7
- through_trial_id: 1458
- journal_max_trial_id: 1505
- warnings: ['latest snapshot archive payload differs from current policy prefix replay']

## Excluded trials (after supersession folding)

- 84e2d17e: 1
- autopilot_killed_mid_trial: 92
- b7518da0: 6
- backend_connectivity_pollution_20260708: 26
- ec9622d: 4
- env_restart_apply_failure: 4
- env_restart_interpreter_bug_d84b56d2: 12
- eval_abandoned_requests: 3
- external-gpu-loads-20260726: 1
- external-sha256sum-20260726: 1
- fe64fc37: 50
- planner_noop_revision_bug_1cd976bc: 1
- resource_contention_20260612: 11
- seq_candidate_noop_replay_bug_20260708: 4

## Eligibility table

| task_class | n_trials | n_question_results | n_question_errors | n_paired_nothink_vs_think | unpaired_accuracy | mean_suite_quality | accuracy_delta_ownthink_minus_nothink | median_latency_ms | n_token_observations | long_decode_rate_mode_unknown | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic | 1069 | 1450 | 54 | 0 | 0.797 | 2.084 | n/a | 23228.000 | 251 | 0.000 | INSUFFICIENT_PAIRED_SUPPORT |
| aime | 37 | 46 | 2 | 0 | 0.500 | 1.273 | n/a | 148314.500 | 46 | 0.848 | INSUFFICIENT_PAIRED_SUPPORT |
| aime25 | 36 | 41 | 3 | 0 | 0.098 | 0.281 | n/a | 190504 | 41 | 0.976 | INSUFFICIENT_PAIRED_SUPPORT |
| bigcodebench | 837 | 1419 | 76 | 0 | 0.409 | 0.648 | n/a | 45476 | 229 | 0.838 | INSUFFICIENT_PAIRED_SUPPORT |
| coder | 1069 | 1427 | 51 | 0 | 0.826 | 2.789 | n/a | 33208 | 236 | 0.411 | INSUFFICIENT_PAIRED_SUPPORT |
| consult_gate_targeted | 1 | 0 | 0 | 0 | n/a | 2.400 | n/a | n/a | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| cruxeval | 837 | 1666 | 42 | 0 | 0.588 | 2.358 | n/a | 19222.000 | 315 | 0.400 | INSUFFICIENT_PAIRED_SUPPORT |
| debugbench | 837 | 1776 | 225 | 0 | 0.524 | 2.200 | n/a | 38492.500 | 264 | 0.383 | INSUFFICIENT_PAIRED_SUPPORT |
| general | 1069 | 3075 | 65 | 0 | 0.636 | 2.347 | n/a | 5677 | 503 | 0.004 | INSUFFICIENT_PAIRED_SUPPORT |
| gpqa | 837 | 1464 | 30 | 0 | 0.445 | 1.546 | n/a | 29612.000 | 228 | 0.149 | INSUFFICIENT_PAIRED_SUPPORT |
| gpqa_diamond | 39 | 52 | 3 | 0 | 0.250 | 0.417 | n/a | 96706.000 | 52 | 0.577 | INSUFFICIENT_PAIRED_SUPPORT |
| gpqa_diamond_cot | 39 | 63 | 3 | 0 | 0.032 | 0.000 | n/a | 130796 | 63 | 0.730 | INSUFFICIENT_PAIRED_SUPPORT |
| hotpotqa | 1069 | 2407 | 102 | 0 | 0.719 | 2.311 | n/a | 9389 | 310 | 0.010 | INSUFFICIENT_PAIRED_SUPPORT |
| instruction_precision | 1069 | 1388 | 141 | 0 | 0.806 | 1.572 | n/a | 31298.500 | 216 | 0.139 | INSUFFICIENT_PAIRED_SUPPORT |
| leval | 37 | 33 | 16 | 0 | 0.212 | 0.500 | n/a | 227016 | 33 | 0.697 | INSUFFICIENT_PAIRED_SUPPORT |
| livecodebench | 837 | 1614 | 77 | 0 | 0.885 | 2.735 | n/a | 50370.500 | 264 | 0.659 | INSUFFICIENT_PAIRED_SUPPORT |
| long_context | 1069 | 1449 | 46 | 0 | 0.897 | 2.429 | n/a | 12620 | 244 | 0.000 | INSUFFICIENT_PAIRED_SUPPORT |
| longbench | 36 | 15 | 50 | 0 | 0.000 | 0.000 | n/a | 133293 | 15 | 1.000 | INSUFFICIENT_PAIRED_SUPPORT |
| longcot_mini | 36 | 38 | 2 | 0 | 0.000 | 0.000 | n/a | 195329.500 | 38 | 1.000 | INSUFFICIENT_PAIRED_SUPPORT |
| math | 1069 | 1856 | 53 | 0 | 0.885 | 2.791 | n/a | 32001.500 | 340 | 0.100 | INSUFFICIENT_PAIRED_SUPPORT |
| mmlu_pro | 36 | 132 | 1 | 0 | 0.409 | 1.200 | n/a | 95386.500 | 132 | 0.485 | INSUFFICIENT_PAIRED_SUPPORT |
| mode_advantage | 837 | 1448 | 38 | 0 | 0.502 | 1.331 | n/a | 43400.000 | 244 | 0.594 | INSUFFICIENT_PAIRED_SUPPORT |
| mode_advantage_hard | 1054 | 1402 | 58 | 0 | 0.325 | 0.920 | n/a | 61417.000 | 209 | 0.914 | INSUFFICIENT_PAIRED_SUPPORT |
| needle_parameterized | 39 | 41 | 11 | 0 | 1.000 | 3.000 | n/a | 47152 | 41 | 0.000 | INSUFFICIENT_PAIRED_SUPPORT |
| olympiadbench | 33 | 37 | 4 | 0 | 0.540 | 1.552 | n/a | 159845 | 37 | 0.919 | INSUFFICIENT_PAIRED_SUPPORT |
| omniscience | 39 | 77 | 0 | 0 | 0.403 | 1.590 | n/a | 21058 | 77 | 0.026 | INSUFFICIENT_PAIRED_SUPPORT |
| physics | 39 | 52 | 16 | 0 | 0.058 | 0.161 | n/a | 163312.500 | 52 | 1.000 | INSUFFICIENT_PAIRED_SUPPORT |
| physreason | 39 | 57 | 15 | 0 | 0.210 | 0.600 | n/a | 48682 | 57 | 0.175 | INSUFFICIENT_PAIRED_SUPPORT |
| real_suite_v1 | 296 | 813 | 35 | 0 | 0.875 | 2.852 | n/a | 31842 | 264 | 0.174 | INSUFFICIENT_PAIRED_SUPPORT |
| ruler | 35 | 44 | 0 | 0 | 0.000 | 0.000 | n/a | 72013.000 | 44 | 0.000 | INSUFFICIENT_PAIRED_SUPPORT |
| scoring_verifiers | 39 | 97 | 3 | 0 | 0.866 | 2.590 | n/a | 47074 | 97 | 0.000 | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_agentic | 1 | 0 | 1 | 0 | n/a | 0.000 | n/a | n/a | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_coder | 1 | 1 | 0 | 0 | 1.000 | 3.000 | n/a | 9067 | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_general | 1 | 0 | 1 | 0 | n/a | 0.000 | n/a | n/a | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_hotpotqa | 1 | 1 | 0 | 0 | 1.000 | 3.000 | n/a | 17437 | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_instruction_precision | 1 | 0 | 1 | 0 | n/a | 0.000 | n/a | n/a | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_long_context | 1 | 1 | 0 | 0 | 1.000 | 3.000 | n/a | 11560 | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_math | 1 | 0 | 1 | 0 | n/a | 0.000 | n/a | n/a | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_mode_advantage_hard | 1 | 0 | 1 | 0 | n/a | 0.000 | n/a | n/a | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_simpleqa | 1 | 0 | 1 | 0 | n/a | 0.000 | n/a | n/a | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| sentinel_thinking | 1 | 0 | 1 | 0 | n/a | 0.000 | n/a | n/a | 0 | n/a | INSUFFICIENT_PAIRED_SUPPORT |
| simpleqa | 1069 | 2068 | 46 | 0 | 0.047 | 1.107 | n/a | 5752.500 | 337 | 0.003 | INSUFFICIENT_PAIRED_SUPPORT |
| skill_transfer | 825 | 1444 | 27 | 0 | 0.391 | 1.278 | n/a | 21738.500 | 217 | 0.488 | INSUFFICIENT_PAIRED_SUPPORT |
| thinking | 1054 | 2364 | 105 | 0 | 0.889 | 2.633 | n/a | 7294.500 | 453 | 0.002 | INSUFFICIENT_PAIRED_SUPPORT |
| tool_use | 461 | 849 | 261 | 0 | 0.918 | 1.580 | n/a | 23696 | 477 | 0.002 | INSUFFICIENT_PAIRED_SUPPORT |
| tulving_episodic | 39 | 55 | 3 | 0 | 0.527 | 1.776 | n/a | 51172 | 55 | 0.000 | INSUFFICIENT_PAIRED_SUPPORT |
| usaco | 426 | 51 | 4 | 0 | 0.353 | 0.144 | n/a | 157571 | 51 | 0.922 | INSUFFICIENT_PAIRED_SUPPORT |
| vl | 837 | 1554 | 10 | 0 | 0.571 | 0.741 | n/a | 17011.000 | 286 | 0.000 | INSUFFICIENT_PAIRED_SUPPORT |
| web_research | 34 | 40 | 1 | 0 | 0.050 | 0.000 | n/a | 38024.500 | 40 | 0.000 | INSUFFICIENT_PAIRED_SUPPORT |
| zeroscrolls | 30 | 28 | 19 | 0 | 0.500 | 1.800 | n/a | 118244.500 | 28 | 0.429 | INSUFFICIENT_PAIRED_SUPPORT |

`unpaired_accuracy`, `mean_suite_quality`, latency and `long_decode_rate_mode_unknown` (share of decodes above the over-reasoning token threshold) are descriptive only. They pool different configs and eras, the thinking mode is not recorded, and they do not affect the verdict.

## Minimum paired trace schema (needed from T0.2/T1.1 runs)

```json
{
  "location": "eval_details.question_results[] (or eval_details.scaffold_traces[])",
  "required": {
    "task_class": "str (falls back to the item's suite)",
    "nothink_correct": "bool, same question, enable_thinking=false",
    "ownthink_tokens": "int, decode tokens of the same question with thinking on"
  },
  "needed_for_accuracy_delta": {
    "ownthink_correct": "bool"
  },
  "needed_for_cost_gate": {
    "nothink_wall_ms": "number",
    "ownthink_wall_ms": "number",
    "composite_correct": "bool (T1.1)",
    "composite_wall_ms": "number (T1.1)",
    "gpu_generation_ms": "number (T1.1)"
  },
  "also": "qid, and status='infra_error' for infrastructure failures"
}
```

A verdict needs at least 5 paired rows per class.

## Learner output (`learn_gating_policy`)

Skipped rows: 0

| task_class | support | nothink_fail_rate | overreason_rate | eligible_rate | decision |
|---|---|---|---|---|---|
