from src.api.routes.chat_pipeline.kstable_early_stop import (
    KStableConfig,
    KStableTracker,
    evaluate_traces,
    extract_answer,
    normalize_answer,
)


def test_normalization():
    assert extract_answer(r'work \boxed{\frac{1}{2}}') == normalize_answer('0.5') == '1/2'
    assert extract_answer('FINAL(2.00)') == '2'
    assert extract_answer('Therefore, the answer is (C).') == 'C'
    assert extract_answer(r'\boxed{') is None
    assert extract_answer('FINAL()') is None


def test_streak_and_default_off():
    tracker = KStableTracker(KStableConfig(enabled=True, k=3, min_tokens_before_check=0,
                                            check_interval_tokens=1))
    assert [tracker.update(f'FINAL({x})', i) for i, x in enumerate('AABA', 1)] == [False] * 4
    assert not tracker.update('FINAL(A)', 5)
    assert tracker.update('FINAL(A)', 6)
    off = KStableTracker(KStableConfig())
    assert not any(off.update('FINAL(A)', i * 64) for i in range(1, 6))


def test_none_and_budget_headroom():
    c = KStableConfig(enabled=True, k=2, min_tokens_before_check=0, check_interval_tokens=1)
    tracker = KStableTracker(c, thinking_budget=200, max_tokens=400, answer_floor_tokens=100)
    assert not tracker.update('FINAL(A)', 100)
    assert not tracker.update('no answer', 150)
    assert not tracker.update('FINAL(A)', 201)
    assert tracker.update('FINAL(A)', 200)
    limited = KStableTracker(c, max_tokens=400, answer_floor_tokens=256)
    assert not limited.update('FINAL(A)', 144)
    assert not limited.update('FINAL(A)', 145)
    reset = KStableTracker(KStableConfig(enabled=True, k=2, min_tokens_before_check=0,
                                          check_interval_tokens=1, reset_on_none=True))
    assert not any(reset.update(x, i) for i, x in enumerate(['FINAL(A)', '', 'FINAL(A)'], 1))


def test_evaluation_metrics():
    trace = {'checkpoints': [{'tokens': 64, 'text': 'FINAL(A)'},
                             {'tokens': 128, 'text': 'FINAL(A)'},
                             {'tokens': 192, 'text': 'FINAL(B)'}],
             'total_tokens': 256, 'final_answer': 'B', 'expected': 'B'}
    result = evaluate_traces([trace])
    baseline, k2, k3, _ = result['rows']
    assert baseline['tokens_saved'] == 0 and baseline['pareto']
    assert k2['tokens_saved'] == 128 and k2['tokens_saved_pct'] == 50
    assert k2['accuracy_delta_pp'] == -100 and k2['flip_after_k_rate_pct'] == 100
    assert k2['pareto'] and k3['tokens_saved'] == 0
    assert result['verdict'] == 'CONDITIONAL'
