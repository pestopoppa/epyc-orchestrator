# W-26 zero-importer audit (2026-12-24)

Reproduce (read-only, AST):

```
python scripts/analysis/zero_importer_modules.py --root . --format json --out /tmp/zim.json
```

Production importers = other files under `src/`, `scripts/`, `orchestration/` (AST-resolved
absolute/relative imports + dotted `src.*` string constants); `tests/` counted separately.

## Counts
- modules scanned: 790; prod files parsed: 1695; test files parsed: 1947
- candidates, union of both methods: 95; floor (dotted AND stem both zero): 91
- excluded entry points: 1 (`src.cli_orch`, pyproject console script)
- candidates with no test importer either: 5; with `__main__` guard (likely launched via `python -m`/shell): 23

## `src/mutation_ledger.py`
Verified NOT WIRED: zero production importers (dotted and stem). Test importers: 2
(`test_mutation_ledger.py`, `test_zero_importer_modules.py`/tripwire references). Its docstring
previously claimed the autopilot accept-path consults it; that was false and is corrected to
`NOT WIRED`. `tests/unit/test_mutation_ledger_tripwire.py` now pins the corrected state
(claim absent, no production refs). `rejected_mutation_ledger` is a different, wired module.
Decision (wire or retire BSV-3) remains open.

## Inventory (95 candidates; disposition = per-module read, wire or retire)

| module | test importers (dotted) | main guard |
|---|---|---|
| `src.aggregation.llm_backend` | 1 |  |
| `src.aggregation.passage_rank` | 1 |  |
| `src.aggregation.pipeline` | 5 |  |
| `src.aggregation.planner` | 3 |  |
| `src.aggregation.registry` | 5 |  |
| `src.aggregation.sql_grammar` | 3 |  |
| `src.analysis.autofa_residual_tagger` | 1 | yes |
| `src.analysis.memrl_geometry_diag` | 1 | yes |
| `src.analysis.ttc_adoption_receipt` | 1 |  |
| `src.api.routes.chat_pipeline.scaffold_composite` | 2 |  |
| `src.api.routes.v1_parallel_tools_preflight` | 2 |  |
| `src.autopilot_core.adaptive_admission` | 1 |  |
| `src.autopilot_core.arbor_receipt` | 1 |  |
| `src.autopilot_core.conflict_aware_accept` | 1 |  |
| `src.autopilot_core.differential_accept_gate` | 1 |  |
| `src.autopilot_core.greedy_noise_receipt_guard` | 1 |  |
| `src.autopilot_core.known_null_corpus` | 2 |  |
| `src.autopilot_core.mutation_apply_gate` | 1 |  |
| `src.autopilot_core.pair_content_logger` | 1 |  |
| `src.autopilot_core.rlvr_onesided_audit` | 1 | yes |
| `src.autopilot_core.rotation_generalisation_observer` | 1 |  |
| `src.autopilot_core.sandbox_patch_apply` | 1 |  |
| `src.autopilot_core.selector_replay_freeze` | 1 |  |
| `src.autopilot_core.verifier_blindness_guard` | 1 |  |
| `src.calibration.aisim_matrix` | 1 |  |
| `src.classifiers.research_like` | 2 |  |
| `src.context_edit_api` | 1 |  |
| `src.context_plan_boundary_compaction` | 1 |  |
| `src.dspy_signatures.config` | 1 |  |
| `src.embedding_pool.fake` | 7 |  |
| `src.eval.judge_elision_guard` | 1 |  |
| `src.generation_monitor` | 3 |  |
| `src.gradio_ui` | 0 | yes |
| `src.graph._compat` | 0 |  |
| `src.graph.langgraph.bridge` | 1 |  |
| `src.graph.repeat_notice` | 1 |  |
| `src.harness_loop.hermetic_eval_guard` | 1 |  |
| `src.harness_loop.opencode_trace_adapter` | 1 |  |
| `src.harness_loop.pilot_run` | 2 | yes |
| `src.harness_loop.scoped_composer` | 1 |  |
| `src.mutation_ledger` | 2 |  |
| `src.parsing_config` | 1 |  |
| `src.pipeline_monitor.model_grader` | 2 |  |
| `src.proactive_delegation.bias_probes` | 1 |  |
| `src.proactive_delegation.candidate_sanitizer` | 2 |  |
| `src.proactive_delegation.gold_labels` | 2 |  |
| `src.proactive_delegation.verifier_adapter` | 2 |  |
| `src.proactive_delegation.worker_msg_evidence_audit` | 1 | yes |
| `src.prompt_builders.json_diet` | 1 |  |
| `src.prompt_builders.peer_note_guard` | 1 |  |
| `src.prompt_builders.shared_notes` | 1 |  |
| `src.registry.template_store` | 1 | yes |
| `src.repl_environment._fence_audit_hook` | 0 |  |
| `src.repl_environment.result_handle_store` | 1 |  |
| `src.retrieval.federation` | 1 | yes |
| `src.routing.delegation_handoff_fidelity` | 1 |  |
| `src.routing.embedding_text_normalizer` | 1 |  |
| `src.routing.lrc1_routing_policy` | 1 | yes |
| `src.routing.np_budget_surface` | 1 |  |
| `src.routing.vram_bandwidth_admission` | 1 |  |
| `src.runtime.bwrap_isolation` | 2 |  |
| `src.runtime.cgroup_pids_guard` | 1 |  |
| `src.runtime.control_vector_hook_guard` | 1 |  |
| `src.runtime.ds41f_render_diff` | 1 | yes |
| `src.runtime.harness_cost_ledger` | 1 |  |
| `src.runtime.pier_allowlist` | 1 |  |
| `src.runtime.region_lock_cli` | 7 | yes |
| `src.runtime.t3code_opencode_spike` | 1 | yes |
| `src.runtime.tool_dependency_logger` | 1 |  |
| `src.runtime.trailing_work_witness` | 2 | yes |
| `src.scout_search` | 1 |  |
| `src.security.datafilter_prep` | 1 |  |
| `src.security.fixedpoint_int8_guard` | 1 |  |
| `src.services.lightonocr_llama_server` | 3 | yes |
| `src.services.lightonocr_server` | 0 | yes |
| `src.services.qwen_image_server` | 1 | yes |
| `src.skill_hub_interop` | 1 |  |
| `src.test_time.deepconf` | 1 |  |
| `src.tool_output_compressor_mcp` | 2 | yes |
| `src.tools.diversity.verbalized_sampling` | 0 |  |
| `src.tools.vision.analyze` | 2 |  |
| `src.trace.replay.graph_harness` | 3 |  |
| `src.typed_decisions.bench` | 3 | yes |
| `src.typed_decisions.coherence_judge_calibration` | 2 | yes |
| `src.typed_decisions.confidence_expectation` | 1 |  |
| `src.typed_decisions.conversation_shadow` | 1 |  |
| `src.typed_decisions.effect_contracts` | 2 |  |
| `src.typed_decisions.fanout_policy` | 1 |  |
| `src.typed_decisions.gguf_graft` | 1 |  |
| `src.typed_decisions.jev_ood_calibration` | 1 | yes |
| `src.typed_decisions.joint_tool_args` | 1 |  |
| `src.typed_decisions.memory_write_record` | 1 |  |
| `src.typed_decisions.paired_distributional_readout` | 1 | yes |
| `src.typed_decisions.routing_counterfactual` | 2 | yes |
| `src.user_modeling.write_audit` | 1 | yes |
