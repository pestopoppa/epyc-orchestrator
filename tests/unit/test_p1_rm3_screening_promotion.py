"""The screening CLI persists a deterministic shortlist for confirmation."""

import json

from scripts.autopilot import screening_tier_runner as runner


def test_screening_cli_writes_wilson_confirmation_shortlist(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(runner.SCREENING_TIER_INFERENCE_ENV, "1")
    pool = tmp_path / "pool.json"
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "plan.json"
    output = tmp_path / "results.jsonl"
    shortlist_path = output.with_suffix(".confirmation-shortlist.json")
    pairing_ids = ("weak", "strong", "incomplete")
    pairings = [
        {"pairing_id": pid, "architect": "arch", "reviewer": pid, "grader": "grader", "n": 200}
        for pid in pairing_ids
    ]
    pool.write_text(json.dumps({"pairings": pairings}))
    manifest.write_text("{}")
    plan.write_text(json.dumps({"queue": pairings, "corpus_slice": {"domain": "all"}}))

    def execute(resolved, **_kwargs):
        assert {job.pairing_id for job in resolved.jobs} == set(pairing_ids)
        return [
            {
                "pairing_id": pid,
                "n_gate_pass": 100,
                "n_gate_fail": 0 if pid == "incomplete" else 100,
                "reviewer_fa_rate": float(pid == "weak"),
                "reviewer_fr_rate": float(pid == "weak"),
                "consistency_rate": float(pid != "weak"),
                "review_decision_latency_ms": 1.0,
            }
            for pid in pairing_ids
        ]

    monkeypatch.setattr(runner, "execute_screening_queue", execute)
    args = [
        "--pool-gen",
        str(pool),
        "--corpus-manifest",
        str(manifest),
        "--plan",
        str(plan),
        "--output",
        str(output),
        "--promotion-min-n",
        "10",
    ]
    assert runner.main(args) == 0
    assert not shortlist_path.exists()
    capsys.readouterr()
    assert runner.main([*args, "--run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    first = shortlist_path.read_bytes()
    shortlist = json.loads(first)
    assert payload["confirmation_shortlist"] == shortlist
    assert shortlist["observation_only"] and shortlist["pairing_ids"] == ["strong"]
    assert [(row["pairing_id"], row["decision"]) for row in shortlist["decisions"]] == [
        ("incomplete", "HOLD"),
        ("strong", "PROMOTE"),
        ("weak", "DROP"),
    ]

    pairing_ids = tuple(reversed(pairing_ids))
    override = tmp_path / "custom.json"
    assert runner.main([*args, "--run", "--shortlist-output", str(override)]) == 0
    assert override.read_bytes() == first
