import random

import pytest

from src.routing.dfly21_shared_kv_spec import (
    SharedKVInvariantError,
    SharedSparseKVSpecStateMachine as SM,
    audit_fma_mul_add_source,
    check_fma_contraction_parity,
    fma_f32,
    separate_mul_add_f32,
)
from src.routing.role_model_composition import (
    SharedKVAccounting,
    compute_dfly21_shared_kv_vram,
)


def test_random_sequences_invariants():
    rng = random.Random(7)
    sm = SM()
    for _ in range(300):
        before = sm.snapshot()
        sm.begin_draft()
        n = rng.randint(1, 8)
        for i in range(n):
            sm.draft_step(rng.randint(0, 99), (i, i + 1))
        k = rng.choice([0, rng.randint(0, n), n])
        sm.commit(k) if rng.random() < 0.7 else sm.rollback()
        sm.assert_no_leak()
        after = sm.snapshot()
        assert after[0][: len(before[0])] == before[0]
        assert after[1][: len(before[1])] == before[1]


def test_reject_zero_mutation():
    sm = SM()
    sm.begin_draft()
    sm.draft_step(1, (1,))
    sm.commit(1)
    snap = sm.snapshot()
    sm.begin_draft()
    sm.draft_step(2, (2,))
    sm.rollback()
    assert sm.snapshot() == snap and sm.scratch_len == 0


def test_violations():
    sm = SM(window=2)
    with pytest.raises(SharedKVInvariantError):
        sm.drafter_write_committed()
    with pytest.raises(SharedKVInvariantError):
        sm.commit(0)
    sm.begin_draft()
    with pytest.raises(SharedKVInvariantError):
        sm.begin_draft()
    sm.draft_step(1, ())
    sm.draft_step(2, ())
    with pytest.raises(SharedKVInvariantError):
        sm.draft_step(3, ())
    with pytest.raises(SharedKVInvariantError):
        sm.commit(3)
    with pytest.raises(SharedKVInvariantError):
        sm.assert_no_leak()


def test_vram_no_double_count():
    a = compute_dfly21_shared_kv_vram(100, 1000, 8)
    assert a.shared_target_kv_bytes == 100_000
    assert a.incremental_drafter_scratch_bytes == 8 * 2048
    b = compute_dfly21_shared_kv_vram(100, 1_000_000, 8)
    assert b.incremental_drafter_scratch_bytes == a.incremental_drafter_scratch_bytes
    assert a.total_bytes == 100_000 + 8 * 2048
    assert SharedKVAccounting().total_bytes == 0


def test_fma_divergence():
    a = 1.0 + 2.0**-12
    c = -(1.0 + 2.0**-11)
    assert fma_f32(a, a, c) != separate_mul_add_f32(a, a, c)
    with pytest.raises(SharedKVInvariantError):
        check_fma_contraction_parity([(a, a, c)])
    assert check_fma_contraction_parity([(1.0, 2.0, 3.0)]) == 0


def test_source_lint():
    assert not audit_fma_mul_add_source("x=1;", "-O3 -ffp-contract=fast").ok
    assert not audit_fma_mul_add_source("y = fmaf(a,b,c); z = a * b + c;").ok
    assert audit_fma_mul_add_source("y = fmaf(a,b,c);", "-ffp-contract=off").ok
