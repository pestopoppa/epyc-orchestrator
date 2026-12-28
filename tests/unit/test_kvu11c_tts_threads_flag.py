"""KVU-11c: opt-in ORCHESTRATOR_TTS_NATIVE_THREADS launch mode. Starts nothing."""

import pytest

from scripts.server import orchestrator_stack as stack
from scripts.server.stack_manifest import AUX_SERVICES
from scripts.voice.check_speech_layout import _threads, declared_layouts

FLAG = "ORCHESTRATOR_TTS_NATIVE_THREADS"
SHIM = "/mnt/raid0/llm/cache/shims/nprocs_shim.so"


@pytest.fixture(autouse=True)
def legacy_shim_recipe(monkeypatch):
    """The live manifest is promoted (tts_thread_flag); these tests cover the legacy opt-in."""
    from scripts.server.stack_manifest import _MANIFEST

    entries = []
    for entry in _MANIFEST["aux_services"]:
        entry = dict(entry)
        if entry["name"] == "tts":
            entry.pop("tts_thread_flag", None)
        entries.append(entry)
    monkeypatch.setitem(_MANIFEST, "aux_services", entries)
    legacy_env = {**AUX_SERVICES["tts"].env, "SHIM_NPROCS": "32", "LD_PRELOAD": SHIM}
    monkeypatch.setitem(AUX_SERVICES, "tts", AUX_SERVICES["tts"]._replace(env=legacy_env))


@pytest.fixture
def binary(tmp_path, monkeypatch):
    from src.registry import kernel_paths

    path = tmp_path / "tts-server"
    path.write_bytes(b"fake --threads <n>")
    monkeypatch.setattr(kernel_paths, "server_binary", lambda backend: path)
    monkeypatch.setattr(kernel_paths, "backend_dir", lambda backend: tmp_path)
    monkeypatch.setattr(
        kernel_paths, "aux_service_ld_library_path", lambda backend: [str(tmp_path)]
    )
    return path


def _launch():
    service = AUX_SERVICES["tts"]
    argv, libs, _ = stack._resolve_aux_launch(service)
    return argv, stack._build_aux_env(service, libs)


@pytest.mark.parametrize("value", [None, "", "0", "true"])
def test_default_off_keeps_legacy_shim(value, binary, monkeypatch):
    if value is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, value)
    binary.write_bytes(b"old binary")  # legacy mode never inspects the binary
    argv, env = _launch()
    assert argv == [str(binary), *AUX_SERVICES["tts"].argv[1:]]
    assert env["LD_PRELOAD"] == SHIM
    assert env["SHIM_NPROCS"] == "32"


def test_opt_in_uses_native_threads_and_drops_shim(binary, monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    legacy_argv, legacy_env = _launch()
    monkeypatch.setenv(FLAG, "1")
    argv, env = _launch()
    assert argv == [*legacy_argv, "--threads", "16"]
    del legacy_env["LD_PRELOAD"], legacy_env["SHIM_NPROCS"]
    assert env.pop(FLAG) == "1"  # inherited from the launcher's own environment
    assert env == legacy_env


def test_opt_in_launch_does_not_require_built_shim(binary, monkeypatch, tmp_path):
    monkeypatch.setenv(FLAG, "1")
    real_is_file = stack.Path.is_file
    monkeypatch.setattr(
        stack.Path, "is_file", lambda self: str(self) != SHIM and real_is_file(self)
    )
    monkeypatch.setattr(stack, "validate_serving_shape_capacity", lambda: None)
    monkeypatch.setattr(stack, "_aux_spawn_prefix", lambda *a, **k: [])
    monkeypatch.setattr(stack, "apply_pinned_launch_env", lambda *a: None)
    monkeypatch.setattr(stack, "_verify_aux_ggml_linkage", lambda *a: True)
    monkeypatch.setattr(stack, "LOG_DIR", tmp_path)
    monkeypatch.setitem(
        stack.AUX_SERVICES, "tts", AUX_SERVICES["tts"]._replace(cwd=str(tmp_path))
    )
    spawned = []

    class Stop(Exception):
        pass

    def popen(argv, **kwargs):
        spawned.append((argv, kwargs["env"]))
        raise Stop

    monkeypatch.setattr(stack.subprocess, "Popen", popen)
    with pytest.raises(Stop):
        stack.start_aux_service("tts")
    argv, env = spawned[0]
    assert argv[-2:] == ["--threads", "16"]
    assert "LD_PRELOAD" not in env and "SHIM_NPROCS" not in env


def test_opt_in_refuses_binary_without_option(binary, monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    binary.write_bytes(b"old binary")
    with pytest.raises(ValueError, match="does not support"):
        stack._resolve_aux_launch(AUX_SERVICES["tts"])


def test_opt_in_ignores_other_services(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    assert stack._tts_env_native_threads(AUX_SERVICES["whisper"]) is None


@pytest.mark.parametrize("env", [{}, {"SHIM_NPROCS": "1"}, {"SHIM_NPROCS": "x"}])
def test_opt_in_refuses_unusable_thread_count(env, monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    with pytest.raises(ValueError, match="SHIM_NPROCS"):
        stack._tts_env_native_threads(AUX_SERVICES["tts"]._replace(env=env))


def test_live_manifest_declares_native_8_threads_measured_pair(monkeypatch):
    from scripts.voice.check_speech_layout import check

    monkeypatch.undo()  # drop the legacy fixture: inspect the real manifest
    assert declared_layouts()["tts"] == {"threads": 8, "cpuset": "24-39"}
    assert check() == []


def test_layout_checker_parses_both_modes_and_prefers_argv():
    assert _threads({"env": {"SHIM_NPROCS": "32"}}, "tts") == 16
    assert _threads({"argv": ["tts-server", "--threads", "12"]}, "tts") == 12
    both = {"argv": ["tts-server", "--threads", "12"], "env": {"SHIM_NPROCS": "32"}}
    assert _threads(both, "tts") == 12
    assert _threads({"argv": ["tts-server"]}, "tts") is None


@pytest.mark.parametrize(
    "body", ['env: {SHIM_NPROCS: "32"}', 'argv: [tts-server, --threads, "16"]']
)
def test_declared_layouts_from_manifest_in_both_modes(body, tmp_path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(f'aux_services:\n- name: tts\n  cpuset: "24-39"\n  {body}\n')
    assert declared_layouts(manifest) == {"tts": {"threads": 16, "cpuset": "24-39"}}
