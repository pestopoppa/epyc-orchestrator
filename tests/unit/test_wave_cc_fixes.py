"""Wave CC: rescue telemetry (REL-1 guard) and Phase-A CPU floor."""

from unittest.mock import patch

from src.api.routes import chat_delegation as cd
from src.api.routes import chat_delegation_config as dcfg
from tests.support import thinking_lane_helpers as helpers

role_config = helpers.role_config


def test_rescue_result_carries_server_telemetry(role_config):
    backend = helpers._backend(True)
    try:
        with patch.object(backend.client, "post", return_value=helpers._chat_response("answer", None)):
            r = backend._attempt_thinking_exhausted_rescue(
                role_config, {}, "thought", 10, 2, 4, 100, 7.0, 50.0
            )
        assert r.tokens_generated == 22
        assert r.output_tokens_reported == 22
        assert r.output_tokens_source == "llama_server:/v1/chat/completions.usage.completion_tokens"
        assert r.prompt_tokens == 140
        assert r.prompt_eval_ms == 12.0
        assert r.generation_ms == 55.0
        assert abs(r.predicted_per_second - 22 / 0.055) < 1e-6
    finally:
        backend.client.close()


def test_rescue_defaults_stay_compatible(role_config):
    backend = helpers._backend(True)
    try:
        with patch.object(backend.client, "post", return_value=helpers._chat_response("answer", None)):
            r = backend._attempt_thinking_exhausted_rescue(role_config, {}, "thought", 10, 2, 4)
        assert r.output_tokens_reported == 22 and r.prompt_tokens == 40
    finally:
        backend.client.close()


def test_phase_a_floor_and_outer_budget():
    assert dcfg.PHASE_A_CPU_MIN_SECONDS == 480.0
    assert cd.PHASE_A_CPU_MIN_SECONDS + cd._min_synthesis_remaining_s("architect_general") == 600
