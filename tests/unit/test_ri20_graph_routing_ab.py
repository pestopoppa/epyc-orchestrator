"""Offline checks for the RI-20 paired benchmark and its artifact contract."""

import json
import re
from unittest.mock import Mock

import httpx
import pytest

from scripts.benchmark import ri20_graph_routing_ab as ab


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _rows(arm, block=0, mode="stub"):
    return list(ab.capture(arm, block, mode, lambda case: ab.stub_request(case, arm)))


def test_cohort_scores_exact_typed_answers():
    assert len(ab.COHORT) == len(ab.CASE_IDS) == 6
    for case in ab.COHORT:
        answer = json.dumps(case.expected)
        assert ab.score(case, answer)
        assert ab.score(case, f"```json\n{answer}\n```")
        assert not ab.score(case, f"{answer}\n1234567890123456")
        assert not ab.score(case, json.dumps(case.expected | {"extra": True}))
    case = next(case for case in ab.COHORT if case.id == "math")
    assert not ab.score(case, '{"numerator":10.0,"denominator":21}')


def test_stub_compare_cli_is_paired_and_private(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(httpx, "Client", Mock(side_effect=AssertionError("network client")))
    paths = []
    for arm in ("off", "on"):
        assert ab.main(["--stub", "--arm", arm, "--block", "2"]) == 0
        output = capsys.readouterr().out
        rows = [json.loads(line) for line in output.splitlines()]
        assert rows == _rows(arm, block=2)
        assert [row["case"] for row in rows] != [case.id for case in ab.COHORT]
        assert not re.search(r"\d{12,19}", output)
        rows[0]["unused"] = "1234" * 4
        paths.append(str(_write(tmp_path / f"{arm}.jsonl", rows)))
    assert ab.main(["--compare", *paths]) == 0
    summary = capsys.readouterr().out
    assert not re.search(r"\d{12,19}", summary)
    assert json.loads(summary) == {
        "mode": "stub",
        "blocks": 1,
        "pairs": 6,
        "on_only_correct": 1,
        "off_only_correct": 0,
        "error_pairs": 0,
        "median_paired_latency_delta_ms": 0,
        "verdict": "WIRE_GRAPH_PATH",
    }


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [("loss", "REMOVE_FROM_STREAMING"), ("tie", "KEEP_OFF"), ("error", "KEEP_OFF")],
)
def test_verdicts(tmp_path, scenario, expected):
    baseline, treatment = _rows("on"), _rows("on")
    for row in baseline:
        row["arm"] = "off"
    if scenario == "loss":
        treatment[0]["passed"] = False
    if scenario == "error":
        baseline[0].update(status="error", passed=False)
        baseline[1]["passed"] = False
    off = _write(tmp_path / "off.jsonl", baseline + _rows("off", block=1))
    on_rows = treatment + _rows("off", block=1)
    for row in on_rows:
        row["arm"] = "on"
    on = _write(tmp_path / "on.jsonl", reversed(on_rows))
    summary = ab.compare(off, on)
    assert summary["pairs"] == 12
    assert summary["verdict"] == expected
    assert summary["error_pairs"] == (scenario == "error")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda rows: rows[:-1], "complete cohort"),
        (lambda rows: rows + rows, "duplicate"),
        (lambda rows: [dict(row, block=2) for row in rows], "identical blocks"),
        (lambda rows: [dict(row, mode="real") for row in rows], "capture modes"),
        (lambda rows: [dict(row, passed=1) for row in rows], "invalid capture row"),
    ],
)
def test_invalid_pairs(tmp_path, change, error):
    off = _write(tmp_path / "off", _rows("off"))
    on = _write(tmp_path / "on", change(_rows("on")))
    with pytest.raises(ValueError, match=error):
        ab.compare(off, on)


@pytest.mark.parametrize(
    "extra",
    [
        ["--arm", "off"],
        ["--host-quiet-confirmed"],
        ["--host-quiet-confirmed", "--arm", "on", "--api-url", "http://example.test:8000"],
    ],
)
def test_real_requires_confirmation_arm_and_loopback(extra, monkeypatch):
    client = Mock(side_effect=AssertionError("network client"))
    monkeypatch.setattr(httpx, "Client", client)
    with pytest.raises(SystemExit, match="2"):
        ab.main(["--real", *extra])
    client.assert_not_called()


@pytest.mark.parametrize("scenario", ["ok", "mock", "bypass", "server_error", "http_error"])
def test_real_cli_through_mock_transport(scenario, monkeypatch, capsys):
    requests_seen = []

    def respond(request):
        payload = json.loads(request.content)
        assert request.method == "POST"
        assert str(request.url) == "http://127.0.0.1:8000/chat"
        assert payload["force_mode"] == "repl"
        assert payload["real_mode"] and not payload["mock_mode"]
        assert payload["eval_anti_memorization"]
        case = next(case for case in ab.COHORT if payload["eval_question_id"] == f"ri20-{case.id}")
        requests_seen.append(case.id)
        return httpx.Response(
            503 if scenario == "http_error" else 200,
            json={
                "answer": json.dumps(case.expected),
                "real_mode": True,
                "mock_mode": scenario == "mock",
                "mode": "direct" if scenario == "bypass" else "repl",
                "turns": 1,
                "error_code": 504 if scenario == "server_error" else None,
                "error_detail": "1234" * 4,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "Client", Mock(return_value=client))
    assert ab.main(["--real", "--host-quiet-confirmed", "--arm", "on", "--block", "3"]) == 0
    output = capsys.readouterr().out
    rows = [json.loads(line) for line in output.splitlines()]
    assert requests_seen == [row["case"] for row in rows]
    assert len(rows) == 6
    assert all(row["passed"] == (scenario == "ok") for row in rows)
    assert all(row["status"] == ("ok" if scenario == "ok" else "error") for row in rows)
    assert not re.search(r"\d{12,19}", output)
