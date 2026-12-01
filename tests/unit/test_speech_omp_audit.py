"""SCG-SPEECH-OMP-PASSIVE: OpenMP linkage inspection and aux-service env audit."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.server.stack_env import (
    audit_aux_omp_env,
    build_service_env,
    detect_openmp_runtime,
    passive_omp_env_for_runtime,
)
from scripts.server.stack_manifest import AUX_SERVICES
from src.registry.kernel_paths import aux_service_ld_library_path, server_binary


def _fake_runner(stdout: str, returncode: int = 0, stderr: str = ""):
    def _run(*_args, **_kwargs):
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    return _run


def test_detect_openmp_runtime_distinguishes_libgomp_libomp_and_none() -> None:
    gomp_out = "\tlibgomp.so.1 => /lib/x86_64-linux-gnu/libgomp.so.1 (0x0)\n"
    llvm_out = "\tlibomp.so.5 => /usr/lib/llvm-20/lib/libomp.so.5 (0x0)\n"
    intel_out = "\tlibiomp5.so => /opt/intel/lib/libiomp5.so (0x0)\n"
    none_out = "\tlibggml-cpu.so.0 => /mnt/raid0/llm/whisper.cpp/build/bin/libggml-cpu.so.0 (0x0)\n"

    assert detect_openmp_runtime("/bin/a", runner=_fake_runner(gomp_out)) == "libgomp"
    assert detect_openmp_runtime("/bin/b", runner=_fake_runner(llvm_out)) == "libomp"
    assert detect_openmp_runtime("/bin/c", runner=_fake_runner(intel_out)) == "libomp"
    assert detect_openmp_runtime("/bin/d", runner=_fake_runner(none_out)) is None

    with pytest.raises(RuntimeError, match="ldd failed"):
        detect_openmp_runtime("/bin/bad", runner=_fake_runner("", returncode=1, stderr="not a dynamic executable"))


def test_passive_omp_env_for_runtime_maps_known_runtimes() -> None:
    assert passive_omp_env_for_runtime(None) == {}
    assert passive_omp_env_for_runtime("libgomp") == {"OMP_WAIT_POLICY": "passive"}
    assert passive_omp_env_for_runtime("libomp") == {
        "OMP_WAIT_POLICY": "passive",
        "KMP_BLOCKTIME": "0",
    }
    with pytest.raises(ValueError, match="unknown OpenMP runtime"):
        passive_omp_env_for_runtime("aocc")


def test_speech_manifest_currently_omits_omp_knobs_and_inherits_ambient() -> None:
    for name in ("whisper", "tts"):
        spec = AUX_SERVICES[name]
        assert "OMP_WAIT_POLICY" not in spec.env
        assert "KMP_BLOCKTIME" not in spec.env

        clean_audit = audit_aux_omp_env(spec, base_env={"PATH": "/usr/bin"})
        assert clean_audit["declared_omp_env"] == {}
        assert clean_audit["ambient_inherited_omp_keys"] == []
        assert clean_audit["effective_omp_env"] == {}

        ambient = {"OMP_WAIT_POLICY": "active", "KMP_BLOCKTIME": "10"}
        inherited_audit = audit_aux_omp_env(spec, base_env=ambient)
        assert inherited_audit["ambient_inherited_omp_keys"] == [
            "OMP_WAIT_POLICY",
            "KMP_BLOCKTIME",
        ]
        assert inherited_audit["effective_omp_env"] == ambient


def test_declared_passive_omp_env_overrides_ambient_inheritance() -> None:
    spec = AUX_SERVICES["tts"]._replace(
        env={**AUX_SERVICES["tts"].env, "OMP_WAIT_POLICY": "passive", "KMP_BLOCKTIME": "0"}
    )
    ambient = {"OMP_WAIT_POLICY": "active", "KMP_BLOCKTIME": "10"}
    composed = build_service_env(spec, ambient)
    assert composed["OMP_WAIT_POLICY"] == "passive"
    assert composed["KMP_BLOCKTIME"] == "0"

    audit = audit_aux_omp_env(spec, base_env=ambient, openmp_runtime="libomp")
    assert audit["ambient_inherited_omp_keys"] == []
    assert audit["declared_omp_env"] == {"OMP_WAIT_POLICY": "passive", "KMP_BLOCKTIME": "0"}
    assert audit["recommended_manifest_env"] == {"OMP_WAIT_POLICY": "passive", "KMP_BLOCKTIME": "0"}


@pytest.mark.parametrize("name", ["whisper", "tts"])
def test_frozen_speech_binaries_link_no_openmp_runtime(name: str) -> None:
    svc = AUX_SERVICES[name]
    binary = server_binary(svc.backend)
    ld_env = {"LD_LIBRARY_PATH": ":".join(aux_service_ld_library_path(svc.backend))}
    assert detect_openmp_runtime(binary, env=ld_env) is None
