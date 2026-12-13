"""Vision availability filtering at the evaluation boundary."""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
import eval_tower as et


def test_cold_vision_is_removed_before_t0_accounting(monkeypatch, tmp_path, caplog):
    image = tmp_path / "image.png"
    image.touch()
    tower = et.EvalTower(url="http://127.0.0.1:1", timeout=1)
    questions = [
        dict(id="text", suite="math", prompt="p", expected="a"),
        dict(id="vision", suite="vl", prompt="p", expected="a", image_path=str(image)),
    ]
    monkeypatch.setattr(tower, "_load_sentinels", lambda: questions)
    monkeypatch.setattr(et.httpx, "get", lambda *a, **k: SimpleNamespace(status_code=503))

    def evaluate(batch, client, label):
        return [
            et.QuestionResult(
                question_id=q["id"], suite=q["suite"], prompt="p", expected="a", correct=True
            )
            for q in batch
        ]

    monkeypatch.setattr(tower, "_eval_batch", evaluate)
    with caplog.at_level(logging.INFO):
        result = tower.eval_t0()
    assert result.n_questions_requested == result.n_questions_completed == 1
    assert result.reliability == 1.0
    assert "excluding 1 vl questions" in caplog.text


def test_live_vision_kept(monkeypatch, tmp_path):
    image = tmp_path / "image.png"
    image.touch()
    q = {"suite": "vl", "image_path": str(image)}
    calls = []
    monkeypatch.setattr(
        et.httpx,
        "get",
        lambda url, timeout: calls.append((url, timeout)) or SimpleNamespace(status_code=200),
    )
    assert et._filter_unavailable_vision_questions([q]) == [q]
    assert calls[0][0].endswith(":8086/health") and calls[0][1] == 1.0


def test_missing_image_excluded_even_with_override(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("AUTOPILOT_EVAL_INCLUDE_COLD_VL", "1")
    assert not et._filter_unavailable_vision_questions([{"image_path": str(tmp_path / "missing")}])
    assert "missing image_path" in caplog.text


def test_override_includes_cold_vision(monkeypatch, tmp_path):
    image = tmp_path / "image.png"
    image.touch()
    monkeypatch.setenv("AUTOPILOT_EVAL_INCLUDE_COLD_VL", "1")
    monkeypatch.setattr(
        et.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("probed"))
    )
    q = {"suite": "vl", "image_path": str(image)}
    assert et._filter_unavailable_vision_questions([q]) == [q]
