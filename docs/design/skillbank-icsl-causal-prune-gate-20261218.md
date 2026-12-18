# SkillBank ICSL causal prune gate (2026-12-18)

## Status
Advisory only. No automatic live skill eviction exists or may be enabled by
`identify_icsl_prune_*` or `replay_icsl_prune_ab`.

## Problems with counter/replay evidence
1. **All-in injection**: skills offered without a pick event have
   `picked_count == 0` by construction. Low pick rate there is not a value
   signal. `identify_icsl_prune_advisory` returns
   `low_pick_status="refused_no_pick_opportunity"` when no pick opportunity is
   measured (explicit `pick_opportunity_measured=False`, or zero bank-wide picks).
2. **Selection bias**: `replay_icsl_prune_ab` filters records by skill exposure
   and compares means; it is descriptive (`analysis_type=descriptive_cohort_filter`,
   `causal_evidence=False`).

## Required gate before any live eviction
All must hold; evaluated offline, then approved by an operator:
1. **Measured pick opportunity**: the cohort ran with a pick step (skills
   offered as choices); picks logged per record.
2. **Matched full-denominator design**: candidate skill S is withheld for a
   randomized (or deterministically hashed) arm; the control arm keeps S.
   Arms are matched on task type/suite, model/role, and time window. The
   denominator is ALL tasks eligible for S in both arms, not only tasks where S
   was picked or offered.
3. **Later window**: the effect is measured on a window strictly after the
   one that nominated S (no nomination/evaluation overlap) to avoid
   regression-to-the-mean.
4. **Decision rule**: paired delta in mean reward (withheld minus control) with
   CI lower bound >= -epsilon, minimum n per arm, and no regression on any
   guarded suite; thresholds pre-registered.
5. **Reversible action**: eviction = `deprecated` flag via an operator-run tool
   with provenance snapshot (`snapshot_revision`) enabling rollback.

## Non-goals
Automatic eviction from counters, replay deltas, or any single-window result.
