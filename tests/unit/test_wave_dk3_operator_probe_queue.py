from __future__ import annotations

import json

from scripts.autopilot.actions import _ACTION_SCHEMAS
from src.autopilot_core.operator_probe_queue import pop_operator_probe_action


def test_description_stripped_and_schema_valid(tmp_path):
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{
        "type": "deep_eval", "tier": 2, "split": "dev", "n": 5,
        "routing_effort": "fast", "description": "note", "junk": 1,
    }]))
    action, _meta = pop_operator_probe_action({}, queue_path=q)
    assert "description" not in action and "junk" not in action
    assert set(action) - {"type"} <= _ACTION_SCHEMAS["deep_eval"]["allowed"]
