from pathlib import Path

import yaml

from scripts.server import v14_cutover_flags as m

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "orchestration" / "model_registry.yaml"
TEXT = REG.read_text()
PERM = "/mnt/raid0/llm/models/"


def _find(node, key, port):
    if isinstance(node, dict):
        if node.get("port") == port and key in node:
            yield node
        for v in node.values():
            yield from _find(v, key, port)
    elif isinstance(node, list):
        for v in node:
            yield from _find(v, key, port)


def test_no_tmp_colab_paths():
    assert "/tmp/colab_results/" not in TEXT
    assert "/tmp/colab_results/" not in Path(m.__file__).read_text()


def test_8070_permanent_paths():
    assert f"draft: {m.FRONTDOOR_DF2_FT1_W4_DRAFT}" in TEXT
    assert f"cdopd_lora: {m.FRONTDOOR_CDOPD_LORA}" in TEXT
    assert m.FRONTDOOR_DF2_FT1_W4_DRAFT.startswith(PERM)
    assert m.FRONTDOOR_CDOPD_LORA.startswith(PERM)
    assert m.apply_v14([], 8070, enabled=True, verify_paths=True)


def test_8102_lfm():
    reg = yaml.safe_load(TEXT)
    rows = [r for r in _find(reg, "model", 8102) if r.get("slots") == 16]
    assert rows
    r = rows[0]
    assert "LFM2.5" in r["model"] and "Qwen2.5-Coder-1.5B" not in r["model"]
    assert r["context_length"] == 131072
    assert not [x for x in _find(reg, "model", 8102) if "Qwen2.5-Coder-1.5B" in x["model"]]


def test_8074_slots_unchanged():
    reg = yaml.safe_load(TEXT)
    rows = list(_find(reg, "slots", 8074))
    assert rows and all(r["slots"] == 2 for r in rows)
