# ROUTE-QWEN4-VS-Q38FN-REPAIR-INCLUSIVE-PROBE-1

Status: OFFLINE_HARNESS_READY_AWAITING_INFERENCE_WINDOW. This is offline preparation; the harness does not implement live inference.

Arm A (`qwen4_fail_escalate`) is Qwen4-35B-A3B on :8070 with escalation triggered by failure. Arm B (`q38fn_early_specialist`) routes earlier to Qwen3.8-Flash-Next on :8083. Each arm receives every frozen manifest task, paired by task ID. The manifest's canonical sorted, compact JSON SHA-256 binds the replay to the registered cohort definitions. Collection must preserve initial and automated test/security repair-round wall times and final test and security outcomes separately for each arm.

The `coding_security` cohort contains twelve multi-file backend/API/security tasks with automated test and security check specifications. Success requires both checks to pass. Repair-inclusive wall time is initial solve time plus every automated test/security repair iteration. Report pass rate and mean and median repair-inclusive wall time per arm. The separate `dataset_prep_throughput` cohort contains six throughput-bound preparation tasks; report completed manifest tasks per hour as task count divided by total wall time. It does not contribute to coding accuracy.

Use a two-sided exact McNemar test for paired pass/fail and a two-sided exact paired sign-flip permutation test for the mean of task-wise A minus B wall times. GO requires a directionally higher B pass rate or lower B mean wall time with the corresponding p < 0.05, and B throughput at least 95% of A throughput (default tolerance 5%). Otherwise STOP. These are two separate unadjusted exploratory endpoints; no multiplicity correction is applied. Require complete paired traces for all manifest tasks; missing, duplicate, or mismatched tasks invalidate the replay. The threshold is a throughput ratio, not a bound on elapsed-time increase.

Quarantine: the routing premise is a hypothesis only; quarantined intake material supplies no external benchmark results to this pre-registration. Dry-run makes no HTTP calls. Live mode requires explicit inference-window confirmation, and remains unimplemented even with confirmation.
