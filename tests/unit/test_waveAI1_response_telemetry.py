"""Wave AI lever telemetry reaches evaluation through ChatResponse."""

import sys
from pathlib import Path
from types import SimpleNamespace

from src.api.models.responses import ChatResponse, wave_ai_telemetry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
import eval_tower  # noqa: E402


def test_response_defaults_and_evaluation_details():
    base = dict(answer="4", turns=1, elapsed_seconds=0.1, mock_mode=False)
    response = ChatResponse(**base)
    assert response.pandora_voi_decision is None
    assert response.verify_monitor_interventions is None
    assert response.corvus_tokens_saved_est is None
    assert wave_ai_telemetry(SimpleNamespace(), SimpleNamespace()) == {}

    routing = SimpleNamespace(routing_metadata={"pandora_voi_decision": {"inspected": True}})
    state = SimpleNamespace(verify_monitor_interventions=0, corvus_tokens_saved_est=25)
    response = ChatResponse(**base, skills_retrieved=2, **wave_ai_telemetry(routing, state))
    dumped = response.model_dump()
    assert dumped["pandora_voi_decision"] == {"inspected": True}
    assert dumped["verify_monitor_interventions"] == 0
    assert dumped["corvus_tokens_saved_est"] == 25
    assert eval_tower._routing_strategy_details(dumped) == {
        "skills_retrieved": 2,
        "pandora_voi_decision": {"inspected": True},
        "verify_monitor_interventions": 0,
        "corvus_tokens_saved_est": 25,
    }
    assert wave_ai_telemetry(SimpleNamespace(routing_metadata=[]), state) == {
        "verify_monitor_interventions": 0,
        "corvus_tokens_saved_est": 25,
    }
