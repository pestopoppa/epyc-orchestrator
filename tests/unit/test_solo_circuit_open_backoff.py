"""Circuit breaker recovery through the production question dispatch and receipt paths."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

import eval_tower  # noqa: E402
import run_solo_model_battery as battery  # noqa: E402
from eval_tower import (  # noqa: E402
    DISPOSITION_INFRA_FAILED,
    CircuitOpenRecovery,
    EvalTower,
    _compact_question_result,
)

QUESTION = {
    "id": "q1",
    "prompt": "Solve the heavy question",
    "expected": "42",
    "suite": "math",
    "force_role": "frontdoor",
    "allow_delegation": False,
}
BANNER = "[ERROR: Backend unavailable (circuit open): http://backend]"


def _evaluate(handler, recovery=None):
    tower = EvalTower(url="http://test.invalid", timeout=60)
    if recovery is not None:
        tower.circuit_open_recovery = recovery
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return tower._eval_question(QUESTION, client)


@pytest.mark.parametrize(
    ("response", "wait_s"),
    [
        (lambda: httpx.Response(200, json={"answer": BANNER}), 35.0),
        (lambda: httpx.Response(200, json={"error": "Backend circuit open"}), 35.0),
        (lambda: httpx.Response(503, headers={"Retry-After": "75"}), 75.0),
        (
            lambda: httpx.Response(503, headers={"Retry-After": "Thu, 01 Jan 1970 00:01:30 GMT"}),
            60.0,
        ),
    ],
)
def test_cooldown_probe_then_retry(response, wait_s):
    sleeps = []
    calls = []
    circuit_open = True

    def handle(request):
        nonlocal circuit_open
        assert request.url.path == "/chat"
        payload = json.loads(request.content)
        calls.append(payload)
        assert payload["force_role"] == QUESTION["force_role"]
        assert payload["allow_delegation"] is False
        if payload["prompt"] == "Reply OK":
            assert sleeps == [wait_s]
            assert circuit_open
            assert payload["force_mode"] == "direct"
            assert payload["max_tokens"] == 16
            circuit_open = False
            answer = "OK"
        elif circuit_open:
            return response()
        else:
            assert payload["prompt"] == QUESTION["prompt"]
            assert "max_tokens" not in payload
            assert request.headers["X-Eval-Question-Id"] == QUESTION["id"]
            answer = "42"
        return httpx.Response(
            200, json={"answer": answer, "tokens_generated": 1, "routed_to": payload["force_role"]}
        )

    result = _evaluate(handle, CircuitOpenRecovery(sleep=sleeps.append, clock=lambda: 30.0))

    assert [call["prompt"] for call in calls] == [
        QUESTION["prompt"],
        "Reply OK",
        QUESTION["prompt"],
    ]
    assert calls[-1]["client_deadline_unix_s"] > calls[0]["client_deadline_unix_s"]
    assert result.correct
    assert result.error is None
    assert _compact_question_result(result)["circuit_recovered"] is True


@pytest.mark.parametrize("probe_prompt", ["Reply OK", ""])
def test_dead_backend_exhausts_capped_retries(probe_prompt):
    sleeps = []
    prompts = []

    def handle(request):
        prompts.append(json.loads(request.content)["prompt"])
        return httpx.Response(503, headers={"Retry-After": "1"})

    result = _evaluate(
        handle,
        CircuitOpenRecovery(
            max_retries=3, base_wait_s=100, probe_prompt=probe_prompt, sleep=sleeps.append
        ),
    )

    assert sleeps == [100, 200, 300]
    assert prompts == [QUESTION["prompt"]] + [probe_prompt or QUESTION["prompt"]] * 3
    assert result.disposition == DISPOSITION_INFRA_FAILED
    assert result.infra_reason == "circuit_open"
    assert not result.circuit_recovered


@pytest.mark.parametrize("circuit_open_first", [False, True])
def test_read_timeout_is_terminal(circuit_open_first):
    sleeps = []
    prompts = []

    def handle(request):
        prompts.append(json.loads(request.content)["prompt"])
        if circuit_open_first and len(prompts) == 1:
            return httpx.Response(200, json={"answer": BANNER})
        raise httpx.ReadTimeout("slow model", request=request)

    result = _evaluate(handle, CircuitOpenRecovery(probe_prompt="", sleep=sleeps.append))

    assert sleeps == ([35] if circuit_open_first else [])
    assert prompts == [QUESTION["prompt"]] * (2 if circuit_open_first else 1)
    assert result.infra_reason == "read_timeout"
    assert not result.circuit_recovered


def test_t3_batch_recovers_before_dispatching_remaining_questions(monkeypatch, tmp_path):
    remaining_cooldown = 30.0
    circuit_open = True
    calls = []

    def sleep(seconds):
        nonlocal remaining_cooldown
        remaining_cooldown -= seconds

    def handle(request):
        nonlocal circuit_open
        payload = json.loads(request.content)
        prompt = payload["prompt"]
        calls.append(prompt)
        if prompt == "Reply OK":
            assert remaining_cooldown <= 0
            circuit_open = False
            answer = "OK"
        elif circuit_open:
            return httpx.Response(200, json={"answer": BANNER})
        else:
            answer = "42"
        return httpx.Response(
            200, json={"answer": answer, "tokens_generated": 1, "routed_to": payload["force_role"]}
        )

    tower = EvalTower(url="http://test.invalid", timeout=60)
    tower.circuit_open_recovery = CircuitOpenRecovery(sleep=sleep)
    tower.set_question_artifact_dir(tmp_path)
    lane = eval_tower._EvalResourceLane("solo", QUESTION["force_role"], 1, 1, device="cpu")
    monkeypatch.setattr(
        eval_tower, "_eval_resource_lanes", lambda questions: ([lane] * len(questions), {"solo": 1})
    )
    questions = [
        {**QUESTION, "id": f"q{idx}", "prompt": f"Heavy question {idx}"} for idx in range(54)
    ]
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        results = tower._eval_batch(questions, client, label="T3")

    assert calls == [questions[0]["prompt"], "Reply OK", *(q["prompt"] for q in questions)]
    assert len(results) == 54
    assert all(result.correct for result in results)
    assert sum(result.circuit_recovered for result in results) == 1


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503, headers={"Retry-After": "75"}),
        httpx.Response(200, json={"answer": BANNER}),
    ],
)
def test_default_tower_keeps_legacy_failure(response):
    calls = []

    def handle(request):
        calls.append(request)
        return response

    result = _evaluate(handle)

    assert len(calls) == 1
    assert result.disposition == DISPOSITION_INFRA_FAILED
    assert result.infra_reason != "circuit_open"
    assert "circuit_recovered" not in _compact_question_result(result)


def test_normal_answer_can_discuss_circuit_open():
    def handle(request):
        return httpx.Response(
            200,
            json={"answer": "The circuit open state is normal", "tokens_generated": 6},
        )

    result = _evaluate(
        handle, CircuitOpenRecovery(sleep=lambda _: pytest.fail("unexpected circuit cooldown"))
    )
    assert result.error is None


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], (3, 35.0, "Reply OK")),
        (
            [
                "--circuit-open-retries",
                "0",
                "--circuit-open-wait-s",
                "42.5",
                "--circuit-probe-prompt",
                "",
            ],
            (0, 42.5, ""),
        ),
        (["--circuit-probe-prompt", "Say ready"], (3, 35.0, "Say ready")),
    ],
)
def test_solo_cli_configures_recovery_and_warns_in_receipt(
    flags, expected, monkeypatch, tmp_path, capsys
):
    def evaluate(self, tier, **kwargs):
        config = self.circuit_open_recovery
        assert (config.max_retries, config.base_wait_s, config.probe_prompt) == expected
        rows = [
            {"route": "frontdoor", "infra_reason": "circuit_open"},
            {"route": "frontdoor", "circuit_recovered": True},
        ]
        return SimpleNamespace(
            question_results=rows,
            details={"question_sidecar_persistence": {"archive_complete": True}},
            quality=3.0,
            quality_measured=True,
            quality_unmeasured_reason=None,
            n_questions=len(rows),
            reliability=0.5,
            auroc=None,
            eval_wall_s=60.0,
            core_id=None,
        )

    monkeypatch.setattr(EvalTower, "evaluate", evaluate)
    monkeypatch.setattr(battery, "_git", lambda *_: "")
    output = tmp_path / "receipt.json"
    assert (
        battery.main(
            ["--tiers", "3", "--output", str(output), "--sidecar-dir", str(tmp_path), *flags]
        )
        == 0
    )
    tier = json.loads(output.read_text())["tiers"]["3"]
    assert tier["circuit_open_count"] == 1
    assert tier["circuit_recoveries"] == 1
    assert "WARNING: T3 circuit-open failures affected 1/2 questions" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags", [["--circuit-open-retries", "-1"], ["--circuit-open-wait-s", "nan"]]
)
def test_solo_cli_rejects_invalid_backoff(flags):
    with pytest.raises(SystemExit) as exc:
        battery.main(flags)
    assert exc.value.code == 2
