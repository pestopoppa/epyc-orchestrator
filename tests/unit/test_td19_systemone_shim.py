from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import dep_app_state
from src.api.routes import systemone as shim


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(shim.router, prefix="/v1")
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(llm_primitives=object())
    return TestClient(app)


def decision(qid, probabilities, confidence=0.5):
    return SimpleNamespace(question_id=qid, probabilities=probabilities, confidence=confidence)


def test_order_and_json_probabilities(client, monkeypatch):
    def run(primitives, **kwargs):
        assert kwargs["mode"] == "json"
        assert kwargs["questions"][0].options == ("zebra", "alpha")
        return SimpleNamespace(
            decisions=[
                decision("pick", {"alpha": 0.3, "zebra": 0.7}),
                decision("rate", {0: 0.2, 1: 0.8}),
                decision("yes", {"false": 0.4, "true": 0.6}),
            ]
        )

    monkeypatch.setattr(shim, "run_typed_decisions", run)
    response = client.post(
        "/v1/systemone",
        json={
            "state": {"x": 1},
            "questions": {
                "pick": {"type": "choice", "criteria": {"zebra": "first", "alpha": "second"}},
                "rate": {"type": "score", "criteria": ["bad", "good"]},
                "yes": {"type": "noul"},
            },
        },
    )
    assert response.status_code == 200
    answers = response.json()["answers"]
    assert list(answers["pick"]["probabilities"]) == ["zebra", "alpha"]
    assert answers["pick"]["probabilities"] == {"zebra": 0.7, "alpha": 0.3}
    assert answers["rate"]["score"] == 0.8
    assert answers["rate"]["probabilities"] == {"0": 0.2, "1": 0.8}
    assert answers["yes"]["noul"] == 0.6


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"state": "x", "questions": {}},
        {"state": "x", "questions": {"q": {"type": "choice", "criteria": []}}},
        {"state": "x", "questions": {"q": {"type": "score", "criteria": []}}},
        {"state": "x", "questions": {"q": {"type": "other"}}},
    ],
)
def test_invalid_requests(client, body):
    assert client.post("/v1/systemone", json=body).status_code == 422


@pytest.mark.parametrize(
    "result", [[], [decision("q", {"a": 0.3})], [decision("q", {"a": 0.3, "b": 0.3})]]
)
def test_invalid_results_fail_closed(client, monkeypatch, result):
    monkeypatch.setattr(
        shim, "run_typed_decisions", lambda *a, **k: SimpleNamespace(decisions=result)
    )
    response = client.post(
        "/v1/systemone",
        json={
            "state": "x",
            "questions": {"q": {"type": "choice", "criteria": {"a": "A", "b": "B"}}},
        },
    )
    assert response.status_code == 502
    assert "answers" not in response.json()


def test_runner_exception_fails_closed(client, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("secret")

    monkeypatch.setattr(shim, "run_typed_decisions", fail)
    response = client.post(
        "/v1/systemone", json={"state": "x", "questions": {"q": {"type": "noul"}}}
    )
    assert response.status_code == 502
    assert "secret" not in response.text


def test_missing_primitives(client):
    client.app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(llm_primitives=None)
    assert (
        client.post(
            "/v1/systemone", json={"state": "x", "questions": {"q": {"type": "noul"}}}
        ).status_code
        == 503
    )
