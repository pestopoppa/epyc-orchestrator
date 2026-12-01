"""Offline unit tests for TOC-CMP-ARM-PROSE-FROZEN (prose_only_frozen_append arm).

Covers docs/design/toc-cmp-4-preregistration-20261109.md section 11.1 control 3
(self-built IRC 10% character retention calibration) and section 11.2
(prose_only_frozen_append: 4,096-char closed prose segments summarized once,
appended after an unchanged prefix, never re-summarized; non-prose kept verbatim;
segment index round-trip to exact verbatim spans). Zero live LLM inference.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.features import Features, reset_features, set_features
from src.graph import context_arm_ab as ab
from src.graph import trajectory_artifact as ta
from src.graph.state import TaskState
from src.repl_environment import REPLEnvironment


@pytest.fixture
def prose_case(tmp_path, monkeypatch):
    monkeypatch.setenv('ORCHESTRATOR_CONTEXT_ARM', 'prose_only_frozen_append')
    monkeypatch.setenv('ORCHESTRATOR_TRAJECTORY_ARTIFACT_DIR', str(tmp_path / 'trajectory'))
    monkeypatch.setenv('ORCHESTRATOR_CONTEXT_BUDGET_TOKENS', '400')
    monkeypatch.setenv('ORCHESTRATOR_CONTEXT_TRIGGER_FRACTION', '.5')
    monkeypatch.setattr('src.repl_environment.session_artifacts.session_artifact_root', lambda: tmp_path / 'tmp')
    ta._reset_for_tests()
    set_features(Features(
        session_log=True,
        session_log_verbatim=True,
        context_arm_ab=True,
        output_spill_to_file=True,
        trajectory_artifact=True,
    ))
    repl = REPLEnvironment(context='test', task_id='pf1')
    repl._session_artifact_dir.mkdir(parents=True)
    state = TaskState(task_id='pf1', session_log_path=str(repl._session_artifact_dir / 'session.md'))

    class CalibratedWorker:
        def __init__(self, ratio: float = 0.10):
            self.calls: list[tuple[list[dict[str, str]], dict]] = []
            self.ratio = ratio

        def chat_completion_call(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            user_text = messages[1]['content']
            m = re.search(r'<segment>\n(.*?)\n</segment>', user_text, re.S)
            seg_len = len(m.group(1)) if m else ab.PROSE_SEGMENT_CHARS
            target = max(1, round(seg_len * self.ratio))
            tag = f'FROZEN_SUM_{len(self.calls)}:'
            body = tag + ('s' * max(0, target - len(tag)))
            return {'content': body[:target]}

    worker = CalibratedWorker()
    ctx = SimpleNamespace(state=state, deps=SimpleNamespace(repl=repl, primitives=worker))
    yield state, repl, ctx, worker
    reset_features()
    ta._reset_for_tests()


def _add_turn(state: TaskState, *, code: str, output: str, error: str | None = None, tool_calls=None) -> None:
    state.turns += 1
    ab.record_turn(state, role='worker', code=code, output=output, error=error, tool_calls=tool_calls)


# ---------------------------------------------------------------------------
# 1. Registration, scheduler acceptance, and default-off discipline
# ---------------------------------------------------------------------------


def test_arm_registered_in_arms_and_removed_from_unimplemented(prose_case):
    assert 'prose_only_frozen_append' in ab.ARMS
    assert 'prose_only_frozen_append' not in ab.UNIMPLEMENTED_ARMS
    arm, budget, fraction, turns = ab.settings()
    assert arm == 'prose_only_frozen_append'
    assert budget == 400 and fraction == 0.5 and turns == set()


def test_scheduler_accepts_prose_only_frozen_append():
    from scripts.benchmark import toc_cmp4_runner as runner

    pts = [{'point_id': 't1@3', 'task_id': 't1', 'stratum': 'early', 'boundary_turn': 3}]
    rows = runner.build_schedule(
        pts,
        arms=('summary_only', 'persistence_floor', 'prose_only_frozen_append'),
        repeats=2,
    )
    pf_rows = [r for r in rows if r['arm'] == 'prose_only_frozen_append']
    assert len(pf_rows) == 2
    assert all(r['env']['ORCHESTRATOR_CONTEXT_ARM'] == 'prose_only_frozen_append' for r in pf_rows)


def test_default_off_produces_no_effect():
    reset_features()
    set_features(Features())
    assert ab.settings() == ('', 16384, 0.5, set())
    assert ab.render(TaskState(task_id='off')) == ''


# ---------------------------------------------------------------------------
# 2. Exact TOC-CMP-NONPROSE-TALLY classification rule
# ---------------------------------------------------------------------------


def test_nonprose_tally_classifier_rules():
    # Retrieval-only -> prose
    r_peek = ab.classify_turn_prose_nonprose({'code': 'peek(500)', 'tool_calls': ['peek']})
    assert r_peek['kind'] == 'prose' and r_peek['prose_share'] == 1.0 and r_peek['untallied'] is False

    r_web = ab.classify_turn_prose_nonprose({'code': 'web_fetch("https://x")', 'tool_calls': ['web_fetch']})
    assert r_web['kind'] == 'prose' and r_web['retrieval_calls'] == 1 and r_web['execution_calls'] == 0

    # Execution-only -> non_prose
    r_shell = ab.classify_turn_prose_nonprose({'code': 'run_shell("pytest tests/")', 'tool_calls': ['run_shell']})
    assert r_shell['kind'] == 'non_prose' and r_shell['nonprose_share'] == 1.0

    r_sql = ab.classify_turn_prose_nonprose({'code': 'sql_query("SELECT 1")', 'tool_calls': ['sql_query']})
    assert r_sql['kind'] == 'non_prose' and r_sql['execution_calls'] == 1

    # Zero recorded calls (REPL print) -> non_prose (untallied)
    r_untallied = ab.classify_turn_prose_nonprose({'code': 'print("42")', 'tool_calls': []})
    assert r_untallied['kind'] == 'non_prose' and r_untallied['untallied'] is True

    # Mixed apportioned by call count; 50/50 tie preserves verbatim safety (non_prose)
    r_tie = ab.classify_turn_prose_nonprose({'code': 'x', 'tool_calls': ['peek', 'run_shell']})
    assert r_tie['kind'] == 'non_prose' and r_tie['prose_share'] == 0.5 and r_tie['nonprose_share'] == 0.5

    r_majority_prose = ab.classify_turn_prose_nonprose(
        {'code': 'x', 'tool_calls': ['peek', 'grep', 'web_fetch', 'run_shell']}
    )
    assert r_majority_prose['kind'] == 'prose' and r_majority_prose['prose_share'] == 0.75

    # Dict tally form (matching trajectory_artifact tool_calls)
    r_dict = ab.classify_turn_prose_nonprose({'tool_calls': {'retrieval': 2, 'execution': 0}})
    assert r_dict['kind'] == 'prose' and r_dict['retrieval_calls'] == 2

    # Fallback code extraction when tool_calls omitted
    r_code_exec = ab.classify_turn_prose_nonprose({'code': 'CALL("run_shell", cmd="make -j4")'})
    assert r_code_exec['kind'] == 'non_prose' and r_code_exec['execution_calls'] == 1

    r_code_prose = ab.classify_turn_prose_nonprose({'code': 'res = peek(4096, file_path="notes.md")\nprint(len(res))'})
    assert r_code_prose['kind'] == 'prose' and r_code_prose['retrieval_calls'] == 1

    r_code_print = ab.classify_turn_prose_nonprose({'code': 'x = 1 + 2\nprint(x)'})
    assert r_code_print['kind'] == 'non_prose' and r_code_print['untallied'] is True


# ---------------------------------------------------------------------------
# 3. Prefix stability across multiple boundaries & zero re-summarization
# ---------------------------------------------------------------------------


def test_prefix_stability_and_no_resummarization_across_three_boundaries(prose_case):
    state, repl, ctx, worker = prose_case

    # Wave 1: 5,000 chars of prose + short tail turn -> Boundary 1 closes S0 (4,096 chars).
    _add_turn(state, code='web_fetch("doc1")', output='PROSE_W1 ' + ('a' * 4900), tool_calls=['web_fetch'])
    _add_turn(state, code='print("tail1")', output='tail-1', tool_calls=[])
    asyncio.run(ab.boundary(ctx, force=True))

    prefix_b1 = ab.frozen_prefix(state)
    render_b1 = ab.render(state, repl)
    calls_after_b1 = len(worker.calls)
    segs_b1 = ab.segment_index(state)

    assert state.history_boundaries == [2]
    assert calls_after_b1 == 1
    assert len(segs_b1) == 1
    assert segs_b1[0]['kind'] == 'prose' and segs_b1[0]['summarized'] is True
    assert segs_b1[0]['verbatim_chars'] == ab.PROSE_SEGMENT_CHARS
    assert render_b1.encode('utf-8').startswith(prefix_b1.encode('utf-8'))
    assert 'FROZEN_SUM_1:' in prefix_b1

    # Appending a new turn before Boundary 2 keeps the entire rendered B1 text as a byte-identical prefix.
    _add_turn(state, code='web_fetch("doc2")', output='PROSE_W2 ' + ('b' * 4600), tool_calls=['web_fetch'])
    render_between = ab.render(state, repl)
    assert render_between.encode('utf-8').startswith(render_b1.encode('utf-8'))
    assert render_between.encode('utf-8').startswith(prefix_b1.encode('utf-8'))

    # Wave 2: add tail turn and run Boundary 2 -> closes new prose segment strictly AFTER prefix_b1.
    _add_turn(state, code='print("tail2")', output='tail-2', tool_calls=[])
    asyncio.run(ab.boundary(ctx, force=True))

    prefix_b2 = ab.frozen_prefix(state)
    render_b2 = ab.render(state, repl)
    calls_after_b2 = len(worker.calls)

    assert state.history_boundaries == [2, 4]
    assert calls_after_b2 == 2  # Exactly one new prose segment summarized!
    assert prefix_b2.encode('utf-8').startswith(prefix_b1.encode('utf-8'))
    assert render_b2.encode('utf-8').startswith(prefix_b1.encode('utf-8'))
    assert render_b2.encode('utf-8').startswith(prefix_b2.encode('utf-8'))
    assert len(prefix_b2) > len(prefix_b1)

    # Confirm standing summary FROZEN_SUM_1 was NEVER passed back into the compactor!
    for _, (msgs, _) in enumerate(worker.calls):
        user_msg = msgs[1]['content']
        assert 'FROZEN_SUM_1:' not in user_msg
        assert '<previous-summary>' not in user_msg

    # Wave 3: add ONLY non-prose shell/test output (> 5,000 chars) + tail -> Boundary 3!
    # Compactor must NOT be called at all; prefix_b2 must remain byte-identical!
    shell_blob = 'PYTEST_START\n' + ('tests/test_core.py::test_ok PASSED\n' * 160) + 'PYTEST_END\n'
    _add_turn(state, code='run_shell("pytest -v")', output=shell_blob, tool_calls=['run_shell'])
    _add_turn(state, code='print("tail3")', output='tail-3', tool_calls=[])
    asyncio.run(ab.boundary(ctx, force=True))

    prefix_b3 = ab.frozen_prefix(state)
    render_b3 = ab.render(state, repl)

    assert len(worker.calls) == calls_after_b2  # ZERO new summarizer calls for non-prose!
    assert prefix_b3.encode('utf-8').startswith(prefix_b2.encode('utf-8'))
    assert prefix_b3.encode('utf-8').startswith(prefix_b1.encode('utf-8'))
    assert render_b3.encode('utf-8').startswith(prefix_b3.encode('utf-8'))
    # Non-prose shell blob survived 100% verbatim without mid-line splits!
    assert shell_blob in render_b3


# ---------------------------------------------------------------------------
# 4. Non-prose kept verbatim (shell, SQL, test, untallied) across 4,096 cuts
# ---------------------------------------------------------------------------


def test_nonprose_kept_verbatim_and_prose_summarized_in_mixed_history(prose_case):
    state, repl, ctx, worker = prose_case

    prose_doc = 'DOC_START ' + ('narrative prose sentence. ' * 200) + ' DOC_END'
    # Non-prose spans > 5,000 chars so it crosses a 4,096-char boundary; must stay unbroken verbatim!
    sql_and_test = (
        'SQL_HEADER|id|val\n'
        + ''.join(f'ROW_{i:04d}|SELECT_VALUE_{i:04d}|OK\n' for i in range(180))
        + 'FAILED tests/unit/test_x.py::test_edge - AssertionError: exact-token-9981\n'
    )
    assert len(sql_and_test) > ab.PROSE_SEGMENT_CHARS

    _add_turn(state, code='web_fetch("https://spec.example")', output=prose_doc, tool_calls=['web_fetch'])
    _add_turn(state, code='run_shell("sqlite3 a.db && pytest")', output=sql_and_test, tool_calls=['run_shell'])
    _add_turn(state, code='print("untallied-marker-77")', output='untallied-marker-77\n', tool_calls=[])

    asyncio.run(ab.boundary(ctx, force=True))
    rendered = ab.render(state, repl)

    # Prose segment was summarized; raw prose tail beyond 4,096 is only the small remainder, not the first 4,096 chars.
    assert len(worker.calls) == 1
    assert 'DOC_START' not in rendered
    assert 'FROZEN_SUM_1:' in rendered

    # Every single character of sql_and_test is preserved verbatim (zero mid-line splits at 4,096!).
    assert sql_and_test in rendered
    assert 'exact-token-9981' in rendered
    assert 'untallied-marker-77' in rendered

    # Confirm non-prose text was never sent to the summarizer.
    assert 'SQL_HEADER' not in worker.calls[0][0][1]['content']
    assert 'exact-token-9981' not in worker.calls[0][0][1]['content']


# ---------------------------------------------------------------------------
# 5. Segment index round-trip (ASCII + multi-byte Unicode)
# ---------------------------------------------------------------------------


def test_segment_index_round_trip_exact_verbatim_span_with_unicode(prose_case):
    state, repl, ctx, _ = prose_case

    # Multi-byte Unicode prose (> 4,096 chars) + Unicode non-prose (> 4,096 chars)
    unicode_prose = 'αβγ💡 prose-doc ' * 320  # 4,800 chars, multi-byte UTF-8
    unicode_nonprose = 'λ=42 ✓ test-pass ' * 300  # 5,100 chars, multi-byte UTF-8
    _add_turn(state, code='peek(5000, file_path="doc.txt")', output=unicode_prose, tool_calls=['peek'])
    _add_turn(state, code='run_shell("pytest -q")', output=unicode_nonprose, tool_calls=['run_shell'])
    _add_turn(state, code='print("end")', output='end', tool_calls=[])

    asyncio.run(ab.boundary(ctx, force=True))
    ab.render(state, repl)

    idx = ab.segment_index(state)
    assert len(idx) >= 3
    summarized_entries = [s for s in idx if s['summarized']]
    assert len(summarized_entries) == 1
    assert summarized_entries[0]['kind'] == 'prose'
    assert summarized_entries[0]['verbatim_chars'] == ab.PROSE_SEGMENT_CHARS

    raw_bytes = Path(state.history_log_path).read_bytes()
    full_text = raw_bytes.decode('utf-8')

    # Verify every single indexed segment round-trips identically by char offset, byte offset, peek(), and SHA-256!
    prev_end = 0
    for entry in idx:
        assert entry['start'] == prev_end
        prev_end = entry['end']
        assert entry['verbatim_chars'] == entry['end'] - entry['start']
        assert entry['verbatim_bytes'] == entry['byte_end'] - entry['byte_start']

        # 1) Direct byte slice matches char slice
        by_bytes = raw_bytes[entry['byte_start']:entry['byte_end']].decode('utf-8')
        by_chars = full_text[entry['start']:entry['end']]
        assert by_bytes == by_chars
        assert hashlib.sha256(by_bytes.encode('utf-8')).hexdigest() == entry['sha256']

        # 2) Public helper round-trip via REPL peek + SHA-256 check
        via_lookup = ab.lookup_segment_verbatim(state, entry['segment_id'], repl=repl)
        assert via_lookup == by_chars

        # 3) Pointer string embedded in entry / rendered summary executes identically in repl._peek
        m = re.fullmatch(r'peek\((\d+), file_path="(.+)", offset=(\d+)\)', entry['pointer'])
        assert m is not None
        assert repl._peek(int(m[1]), file_path=m[2], offset=int(m[3])) == by_chars

    # Error handling on unknown ID and corrupted digest
    with pytest.raises(KeyError):
        ab.lookup_segment_verbatim(state, 'S999', repl=repl)
    state.history_frozen_segments[0]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='digest mismatch'):
        ab.lookup_segment_verbatim(state, 'S0', repl=repl)


# ---------------------------------------------------------------------------
# 6. IRC 10% character-target calibration hook (§11.1 control 3)
# ---------------------------------------------------------------------------


def test_irc_calibration_converges_in_multiple_rounds(prose_case):
    state, repl, ctx, _ = prose_case
    seen_prompts: list[tuple[str, float]] = []
    # Lengths for a 4,096-char segment: target is 410 chars, [397, 422] chars = [0.097, 0.103]
    # Round 1: 900 chars (too long -> 0.2197)
    # Round 2: 200 chars (too short -> 0.0488)
    # Round 3: 410 chars (in tolerance -> 0.1001) -> stops!
    scripted_lengths = [900, 200, 410, 410]

    def hook(messages, *, role, n_tokens, temperature):
        seen_prompts.append((messages[1]['content'], temperature))
        length = scripted_lengths[len(seen_prompts) - 1]
        return {'content': 'Z' * length}

    ctx.deps.irc_summarizer = hook
    _add_turn(state, code='web_fetch("doc")', output='P' * 4500, tool_calls=['web_fetch'])
    _add_turn(state, code='print("t")', output='t', tool_calls=[])

    asyncio.run(ab.boundary(ctx, force=True))

    assert len(seen_prompts) == 3
    assert all(temp == pytest.approx(ab.IRC_TEMPERATURE) for _, temp in seen_prompts)
    # Round 2 prompt names round 1's measured ratio and direction ("too long")
    assert 'too long' in seen_prompts[1][0]
    assert '0.2197' in seen_prompts[1][0]
    assert '<previous-attempt>' in seen_prompts[1][0]
    # Round 3 prompt names round 2's measured ratio and direction ("too short")
    assert 'too short' in seen_prompts[2][0]
    assert '0.0488' in seen_prompts[2][0]

    assert len(state.history_prose_frozen_irc) == 1
    irc = state.history_prose_frozen_irc[0]
    assert irc['segment_id'] == 'S0'
    assert irc['rounds'] == 3
    assert irc['in_tolerance'] is True
    assert ab.IRC_TOLERANCE_LOW <= irc['achieved_ratio'] <= ab.IRC_TOLERANCE_HIGH
    assert irc['achieved_chars'] == 410
    assert irc['temperature'] == pytest.approx(0.3)
    assert len(irc['attempts']) == 3


def test_irc_calibration_caps_at_4_rounds_and_records_best_covariate(prose_case):
    state, repl, ctx, _ = prose_case
    # Never lands in [0.097, 0.103]: attempts are 800, 520, 350, 600 -> closest to 410 is 350 (round 3)!
    scripted = [800, 520, 350, 600, 410]  # 5th entry must NEVER be called
    calls = 0

    def hook(messages, *, role, n_tokens, temperature):
        nonlocal calls
        length = scripted[calls]
        calls += 1
        return {'content': f'R{calls}:' + ('q' * (length - 3))}

    ctx.deps.irc_summarizer = hook
    _add_turn(state, code='web_fetch("doc")', output='W' * 4500, tool_calls=['web_fetch'])
    _add_turn(state, code='print("t")', output='t', tool_calls=[])

    asyncio.run(ab.boundary(ctx, force=True))

    assert calls == ab.IRC_MAX_ROUNDS == 4
    irc = state.history_prose_frozen_irc[0]
    assert irc['rounds'] == 4
    assert irc['in_tolerance'] is False
    # Closest to 0.10 (409.6 chars) among {800, 520, 350, 600} is 350!
    assert irc['achieved_chars'] == 350
    assert irc['achieved_ratio'] == pytest.approx(350 / ab.PROSE_SEGMENT_CHARS, abs=1e-6)
    assert 'R3:' in ab.frozen_prefix(state)  # Kept (not dropped), reported as covariate!


def test_irc_env_target_ratio_override_and_boundary_telemetry(prose_case, monkeypatch):
    state, repl, ctx, worker = prose_case
    monkeypatch.setenv(ab.IRC_TARGET_RATIO_ENV, '0.15')
    worker.ratio = 0.15

    _add_turn(state, code='recall("arch")', output='R' * 4500, tool_calls=['recall'])
    _add_turn(state, code='print("t")', output='t', tool_calls=[])

    asyncio.run(ab.boundary(ctx, force=True))

    irc = state.history_prose_frozen_irc[0]
    assert irc['target_ratio'] == pytest.approx(0.15)
    assert irc['in_tolerance'] is True
    assert irc['rounds'] == 1

    events = ta.read_events(Path(os.environ['ORCHESTRATOR_TRAJECTORY_ARTIFACT_DIR']) / 'pf1.trajectory.jsonl')
    boundary_events = [e for e in events if e['event'] == 'boundary']
    assert len(boundary_events) == 1
    assert boundary_events[0]['summary_tokens'] > 0
