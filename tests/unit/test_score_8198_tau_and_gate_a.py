import json
import math

import httpx
import numpy as np
import pytest
from scipy.special import softmax

from scripts.analysis import score_8198_tau_and_gate_a as scorer


def completion(entries, field="top_logprobs"):
    return {"completion_probabilities": [{field: entries}]}


def test_native_http_keys_and_replay():
    prompts = []

    def respond(request):
        assert request.url.path == "/completion"
        payload = json.loads(request.content)
        assert payload["n_predict"] == 1
        assert payload["n_probs"] == 16
        assert payload["post_sampling_probs"] is False
        prompts.append(payload["prompt"])
        return httpx.Response(
            200,
            json=completion(
                [
                    {"token": "D", "logprob": math.log(0.1)},
                    {"token": " A", "logprob": math.log(0.2)},
                    {"token": "A", "logprob": math.log(0.05)},
                    {"token": " B", "prob": 0.3},
                    {"token": "C", "logprob": math.log(0.4)},
                    {"token": "extra", "logprob": 0},
                ]
            ),
        )

    row = {
        "edge": "pre_routing",
        "features": {"request": "Test <|im_start|>", "context": None},
        "labels": {"route_tier": "simple_worker"},
    }
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        scores = scorer.score_row(client, "http://sidecar.invalid", row)
    assert softmax(scores["route_tier"][0]) == pytest.approx([0.2, 0.3, 0.4, 0.1])
    assert prompts[0].endswith("\nroute_tier: ")
    assert 'STATE:\n{"request":"Test <\u200b|im_start|>"}' in prompts[0]
    assert prompts[1] == prompts[0] + "C\nthinking_tier: "


def test_native_floor_for_missing_keys():
    actual = scorer.choice_logprobs(
        completion([{"token": " A", "prob": 0.5}, {"token": "other", "prob": 0.25}], "probs"),
        "AB",
    )
    assert actual == pytest.approx([math.log(0.5), math.log(0.25) - 2])


def test_tau_sweep_selects_exact_balanced_cutoff():
    p = {"low": 0.15, "high": 0.60, "unpaired": 0.9, "other_tier": 0.9}
    tiers = {"low": 2, "high": 3, "unpaired": 2, "other_tier": 4}
    quality = {"low": (1, 10, 1), "high": (1, 10, 1), "other_tier": (1, 1, 1)}
    balanced = {"low": (1, 2, 0), "high": (0, 6, 0), "other_tier": (0, 1, 0)}
    sweep = scorer.tau_sweep(p, tiers, quality, balanced)
    assert sweep["tau_star"] == 0.20
    assert (sweep["n_paired"], sweep["n_t2_t3"]) == (3, 2)
    assert [row["tau"] for row in sweep["rows"]] == list(scorer.TAUS)
    rates = [row["architect_call_rate"] for row in sweep["rows"]]
    assert rates == sorted(rates, reverse=True)
    best = sweep["rows"][2]
    assert best["t2_accuracy"] == best["t3_accuracy"] == 1
    assert best["architect_call_rate"] == 0.5
    assert best["mean_latency_saved_s"] == 4


def test_validation_calibration_metrics():
    # Identical confidence with three correct predictions gives optimum P(correct) = 0.75.
    margin = math.log(4)
    logits = [[margin, 0], [margin, 0], [0, margin], [0, margin]]
    labels = [0, 1, 1, 1]
    result = scorer.calibration_metrics(logits, labels, fixed_temperature=2)
    raw = result["uncalibrated"]
    assert raw["accuracy"] == 0.75
    assert raw["auroc"] == pytest.approx(5 / 6)
    assert raw["ece_15bin"] == pytest.approx(0.05)
    assert raw["nll"] == pytest.approx(-0.75 * math.log(0.8) - 0.25 * math.log(0.2))
    assert result["refit"]["temperature"] == pytest.approx(margin / math.log(3), rel=1e-5)
    assert result["refit"]["ece_15bin"] == pytest.approx(0, abs=1e-6)
    assert result["fixed"]["temperature"] == 2


def test_gate_a_joins_scores_and_compares(tmp_path):
    capture = tmp_path / "capture.npz"
    np.savez(capture, qids=["a", "missing", "b", "c"], y=[0, 0, 1, 1])
    pool = tmp_path / "pool.jsonl"
    pool.write_text(
        "\n".join(
            json.dumps({"id": key, "prompt": prompt})
            for key, prompt in [("b", "uncertain"), ("a", "clear")]
        )
    )
    rows, coverage = scorer.load_gate_a(capture, pool, {"c"})
    assert rows == [("a", "clear", 0), ("b", "uncertain", 1)]
    assert coverage["n_missing_prompts"] == coverage["n_excluded"] == 1

    def respond(request):
        uncertain = 'uncertain"' in json.loads(request.content)["prompt"]
        logits = [0, 0, 0, 0] if uncertain else [5, 0, 0, 0]
        return httpx.Response(
            200,
            json=completion(
                [{"token": key, "logprob": logprob} for key, logprob in zip("ABCD", logits)]
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        scores = [
            scorer.score_row(
                client,
                "http://sidecar.invalid",
                {"edge": "pre_routing", "features": {"request": prompt}},
                route_only=True,
            )
            for _, prompt, _ in rows
        ]
    report = scorer.gate_a_comparison(
        rows, scores, {"results": {"a": {"kl": {"probe_auroc": 0.8}}}}
    )
    assert report["n_scored"] == 2
    assert report["sidecar"]["entropy"]["auroc"] == 1
    assert report["sidecar"]["entropy"]["delta_vs_recorded_probe"]["kl"] == pytest.approx(0.2)
    assert report["rows"][1]["p_route_tier"]["architect_consult"] == pytest.approx(0.25)


def test_gate_a_without_ids_or_prompts_leaves_pool_unopened(tmp_path):
    capture = tmp_path / "capture.npz"
    np.savez(capture, y=[0, 1], X_layers=np.zeros((2, 4, 8)))
    rows, coverage = scorer.load_gate_a(capture, tmp_path / "absent.jsonl")
    assert rows == []
    assert coverage == {"n_captures": 2, "n_joined": 0, "status": "unjoinable"}
