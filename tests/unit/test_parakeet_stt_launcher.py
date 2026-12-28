"""The manifest-backed STT launch and its existing port-9000 HTTP client."""

import io
import os
import subprocess
import sys
import wave
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import yaml

from scripts.server import orchestrator_stack as stack
from scripts.server.stack_manifest import _load_embedding_placement
from scripts.voice import check_speech_layout
from src.registry import kernel_paths
from src.voice.http_clients import WhisperHttpTranscriber


@pytest.mark.parametrize("override", [None, "WhIsPeR"])
def test_start_whisper_launch_contract(monkeypatch, tmp_path, override):
    root = stack._PATHS["llm_root"]
    tree = tmp_path / "stt"
    tree.mkdir()
    monkeypatch.setattr(kernel_paths, "PRODUCTION_ROOT", tmp_path)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/foreign/ggml")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")

    if override is None:
        monkeypatch.delenv("ORCHESTRATOR_STT_BACKEND", raising=False)
        cwd = root / "kernels" / "scripts"
        argv = [
            sys.executable,
            "-u",
            str(cwd / "parakeet_server.py"),
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "--model",
            str(root / "models" / "ggml-parakeet-tdt-0.6b-v3-f16.bin"),
            "--lib-dir",
            str(tree),
            "--n-threads",
            "8",
        ]
        cpuset, device, target = "16-23", "1", tree / "libparakeet.so"
        label = "parakeet-tdt-0.6b-v3-f16 (HIP GPU[1], ggml 0.18.0)"
    else:
        monkeypatch.setenv("ORCHESTRATOR_STT_BACKEND", override)
        cwd = root / "whisper.cpp"
        target = tree / "whisper-server"
        argv = [
            str(target),
            "-m",
            str(root / "models" / "whisper-ggml" / "ggml-large-v3-turbo.bin"),
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "--inference-path",
            "/v1/audio/transcriptions",
            "-t",
            "24",
            "-ng",
        ]
        cpuset, device = "0-23", "-1"
        label = "whisper.cpp large-v3-turbo (CPU -ng, ggml 0.18.0)"
    target.touch()

    is_dir = stack.Path.is_dir
    monkeypatch.setattr(stack.Path, "is_dir", lambda path: path == cwd or is_dir(path))
    monkeypatch.setattr(stack, "LOG_DIR", tmp_path)
    monkeypatch.setattr(stack, "validate_serving_shape_capacity", Mock())
    monkeypatch.setattr(stack, "enforce_placement", Mock(return_value=cpuset))
    monkeypatch.setattr(stack, "_post_health_affinity_gate", Mock(return_value=True))
    verify = Mock(return_value=True)
    popen = Mock(return_value=SimpleNamespace(pid=1234))
    health = Mock(return_value=True)
    monkeypatch.setattr(stack, "_verify_aux_ggml_linkage", verify)
    monkeypatch.setattr(stack.subprocess, "Popen", popen)
    monkeypatch.setattr(stack, "wait_for_health", health)

    info = stack.start_whisper()

    assert info is not None
    assert (info.role, info.port, info.model_path) == ("whisper", 9000, label)
    assert info.log_file == str(tmp_path / "whisper.log")
    assert stack.PORT_MAP["whisper"] == 9000
    assert popen.call_args.args == (["taskset", "-c", cpuset, *argv],)
    assert popen.call_args.kwargs["cwd"] == str(cwd)
    env = popen.call_args.kwargs["env"]
    assert env["HIP_VISIBLE_DEVICES"] == device
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str(tree),
        *map(str, kernel_paths.BACKEND_VENDOR_LIB_DIRS["stt"]),
    ]
    verify.assert_called_once_with(str(target), tree, env)
    health.assert_called_once_with(9000, timeout=90, path="/health")
    assert stack.AUX_SERVICES["whisper"].env == {"HIP_VISIBLE_DEVICES": "1"}


def test_speech_layout_cli_accepts_parakeet_and_rollback():
    result = subprocess.run(
        [sys.executable, check_speech_layout.__file__],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert result.stdout.strip() == "speech layout OK"


def test_parakeet_can_only_overlap_an_explicitly_shared_embedder_lane():
    service = stack.AUX_SERVICES["whisper"]
    kwargs = {
        "recipes": {8090: {"threads": 8}},
        "pool_ports": [8090],
        "aux_services": {"whisper": service},
    }
    placement = _load_embedding_placement({8090: {"cpuset": "16-23", "shared_lane": True}}, **kwargs)
    assert placement[8090].cpuset == "16-23"
    with pytest.raises(ValueError, match="SMT-folds onto the aux whisper"):
        _load_embedding_placement({8090: {"cpuset": "16-23"}}, **kwargs)


def test_gpu_stt_still_checks_cpu_rollback_and_tts(tmp_path):
    manifest = yaml.safe_load(check_speech_layout.MANIFEST.read_text())
    services = {entry["name"]: entry for entry in manifest["aux_services"]}
    services["whisper"]["rollback_spec"]["cpuset"] = "0-31"
    services["tts"]["cpuset"] = "40-55"
    path = tmp_path / "launch_manifest.yaml"
    path.write_text(yaml.safe_dump(manifest))

    problems = check_speech_layout.check(manifest=path)
    assert any("whisper rollback" in problem and "KNOWN-BAD" in problem for problem in problems)
    assert any("tts" in problem and "no measured layout" in problem for problem in problems)
    assert len(problems) == 2


def test_whisper_http_client_keeps_the_port_9000_contract():
    wav = io.BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\x00\x00")

    requests = []

    def respond(request):
        requests.append((request.method, str(request.url)))
        if request.method == "GET":
            return httpx.Response(200, json={"status": "ok"})
        body = request.read()
        assert b'name="file"; filename="turn.wav"' in body
        assert b'name="response_format"' in body and b"json" in body
        return httpx.Response(200, json={"text": "synthetic transcription"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        transcriber = WhisperHttpTranscriber(http)
        assert transcriber.health()
        assert transcriber.transcribe(wav.getvalue()) == "synthetic transcription"

    assert requests == [
        ("GET", "http://127.0.0.1:9000/health"),
        ("POST", "http://127.0.0.1:9000/inference"),
    ]
