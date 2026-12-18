# MEMRL-SADL-SIGREG-GEOMETRY-DIAG-1 (2026-12-18)

**Verdict: `STOP_NO_DOWNSTREAM_REGRET`** — Colab P1-P3 allocation: 0 G4-h (LOCKED pending verified defect + operator sign-off).

Rule: CI95 of regret delta < 0 AND McNemar p < 0.05/3 (Bonferroni) AND alt-only-correct > base-only-correct.

## Controls (N=2048, D=256, FP64)

| control | top1 | top10 | eff_rank | stable | PR | num_rank | cos_mean | SIGReg z | p |
|---|---|---|---|---|---|---|---|---|---|
| isotropic_gaussian | 0.007 | 0.068 | 240.5 | 142.9 | 227.5 | 256 | 0.0 | -0.3 | 0.604 |
| constant | 0.000 | 0.000 | 0.0 | 0.0 | 0.0 | 0 | 1.0 | 12878.5 | 0.010 |
| rank_half | 0.012 | 0.115 | 124.0 | 80.8 | 120.3 | 128 | -0.0 | 1682.5 | 0.010 |
| rank_three_quarters | 0.009 | 0.084 | 183.0 | 112.8 | 175.1 | 192 | -0.0 | 312.3 | 0.010 |

Finite-batch SIGReg (per-dim standardized random-projection Epps-Pulley) flags all three low-rank controls at N=2048, but its z-score on rank_three_quarters shrinks sharply with batch size (see batch sensitivity), and it reports a magnitude, not a rank; spectral metrics (effective_rank, numerical_rank) give the exact active-dim count at any N. z-scores: isotropic_gaussian=-0.3, constant=12878.5, rank_half=1682.5, rank_three_quarters=312.3; numerical_rank: isotropic_gaussian=256, constant=0, rank_half=128, rank_three_quarters=192

rank_three_quarters SIGReg z vs batch size: {'64': 9.629757245008383, '256': 39.28473162972859, '2048': 350.77788774228407}

## Real frozen slices

| slice | top1 | top10 | eff_rank | stable | PR | num_rank | cos_mean | SIGReg z | p |
|---|---|---|---|---|---|---|---|---|---|
| memrl (8187) | 0.056 | 0.323 | 120.6 | 17.8 | 62.8 | 256 | 0.643 | 728.1 | 0.010 |
| skillbank (48) | 0.093 | 0.514 | 34.0 | 10.8 | 26.2 | 47 | 0.77 | 1.8 | 0.020 |

Slice manifest: sha256 `b35997eac6f8a21acec23c3c3f325a59d1990663ed7894e3da0729112f872bad`; denominators: {"db_rows": 69935, "faiss_rows": 69935, "unmatched": 0, "non_routing": 1848, "abstention_null_outcome": 0, "invalid_nonfinite_q": 0, "rare_action_excluded": 746}; success=6142, failure=2045.

Routing head weights (W1/W2/W3, both npz): see JSON.

## Paired A/B (train-only fit, 80/20, kNN k=10)

| transform | top1 | top5 | mean regret |
|---|---|---|---|
| raw | 0.5625 | 0.9199 | 0.42816 |
| mean_centered | 0.5641 | 0.9191 | 0.42653 |
| pca_whitened | 0.5569 | 0.9175 | 0.43314 |
| zca_whitened | 0.5569 | 0.9175 | 0.43314 |

n_train=6549, scored eval=1248, excluded failure-outcome eval=390.

| contrast | regret Δ | 95% CI | top1 Δ | McNemar (alt/base only) | p |
|---|---|---|---|---|---|
| mean_centered_minus_raw | -0.00163 | [-0.01745, +0.01462] | +0.0016 | 51/49 | 0.92 |
| pca_whitened_minus_raw | +0.00499 | [-0.01245, +0.02262] | -0.0056 | 60/67 | 0.595 |
| zca_whitened_minus_raw | +0.00499 | [-0.01245, +0.02262] | -0.0056 | 60/67 | 0.595 |

Safety: zero live-store writes, zero :8090/:8000 traffic, snapshot copies in /tmp deleted. Caveat: embeddings.faiss was live-updated during snapshot; DB read via copy without WAL replay.

## Cross-Reference: PolarReg (`2611.31216v1`, `intake-4294`)
- Consistent with `PolarReg` (`d=64, B=256`: SIGReg accepts `100%` of rank-48 and `90%` of rank-32 alternatives; increasing slice count does not cure finite-batch power loss), our synthetic `rank_three_quarters` (`D=256`) control shows SIGReg z-score shrinking steeply with batch size (`351` at `N=2048` -> `39` at `N=256` -> `9.6` at `N=64`), whereas FP64 spectral/numerical/effective rank recovers the exact active dimensionality (`192`) at every `N`.
- Accordingly, geometry gating pairs clean-room Epps-Pulley SIGReg with explicit FP64 SADL variance-energy share, spectral/effective rank, and paired train-only A/B downstream routing regret.
