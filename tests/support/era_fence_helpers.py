"""Shared helpers for the autopilot sequential era-fence tests."""
from datetime import datetime, timezone
from types import SimpleNamespace

import autopilot
from experiment_journal import ExperimentJournal  # noqa: F401
from safety_gate import SafetyGate  # noqa: F401

ACTION = {"type": "seed_batch"}
CANDIDATE = autopilot._config_fingerprint(ACTION)
BOUNDARY = datetime(2026, 8, 10, tzinfo=timezone.utc).timestamp()


def entry(tid, timestamp, wall=1800, witness=True):
    row = SimpleNamespace(
        trial_id=tid, timestamp=timestamp, tier=1, bug_corrupted_by="",
        outcome_status="ok", pareto_status="frontier", keep_revert_decision="",
        quality=3.0, eval_details={"eval_wall_s": wall,
            "question_results": [{"qid": "q1", "correct": True}]},
        seq={"candidate": CANDIDATE, "core_id": "core_v1", "z": 0.2,
             "z_rate": 0.1, "state": "accumulating"},
    )
    if witness:
        row.seq["rate_era_witness"] = {"version": 1, "speed_exclude_before_ts": BOUNDARY,
                                       "quality_exclude_before_ts": None}
    return row


def inputs(rows, **kwargs):
    # The reference helper also reads the journal; leave that unrelated state empty.
    class Journal:
        def entries_with_supersessions(self):
            return rows
        def entries(self):
            return rows
    return autopilot._seq_inputs_for_trial(journal=Journal(), action=ACTION, tier=1, **kwargs)
