"""Package 2C: UFH voice entries in launch_manifest.yaml."""
from collections import Counter
from pathlib import Path

import yaml

M = Path(__file__).resolve().parents[2] / "orchestration" / "launch_manifest.yaml"
DOC = yaml.safe_load(M.read_text())


def _svc(name):
    return next(s for s in DOC["aux_services"] if s["name"] == name)


def test_no_duplicate_ports():
    ports = [s["port"] for s in DOC["aux_services"] if "port" in s]
    assert [p for p, n in Counter(ports).items() if n > 1] == []


def test_tts_threads():
    s = _svc("tts")
    assert s["port"] == 9002 and s["env"]["QT_CPU_THREADS"] == "4"
    assert s["tts_thread_flag"] == {"threads": 8, "binary_sha256": "86ae12cbc5aeb9eb3044b077bb662cff4876cf7bb4d18af703fe80cbbfac0925"}
    assert "SHIM_NPROCS" not in s["env"] and "LD_PRELOAD" not in s["env"]


def test_pokka():
    s = _svc("pokka_mini_t4")
    assert s["optional"] is True
    assert s["env"]["RAYON_NUM_THREADS"] == "4"
    assert s["env"]["HIP_VISIBLE_DEVICES"] == "-1"


def test_transcribe():
    s = _svc("transcribe_cpp_stt")
    assert s["optional"] is True and s["env"]["HIP_VISIBLE_DEVICES"] == "-1"
    assert "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf" in " ".join(s["argv"])


def test_dm_lora_pin_intact():
    assert _svc("routing_decider_priority")["port"] == 8198


def test_stack_manifest_loads_option_a_aux_services():
    from scripts.server.stack_manifest import AUX_SERVICES

    assert "pokka_mini_t4" in AUX_SERVICES
    assert "transcribe_cpp_stt" in AUX_SERVICES
    assert AUX_SERVICES["pokka_mini_t4"].backend is None
    assert AUX_SERVICES["transcribe_cpp_stt"].verify_ggml_linkage is True
    assert AUX_SERVICES["pokka_mini_t4"].port != AUX_SERVICES["tts"].port
