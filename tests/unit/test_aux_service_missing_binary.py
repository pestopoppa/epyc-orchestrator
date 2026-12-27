import errno

import pytest

from scripts.server import orchestrator_stack as stack


@pytest.fixture
def aux_service(tmp_path, monkeypatch):
    service = stack.AUX_SERVICES["tts"]._replace(
        name="optional_aux",
        cwd=str(tmp_path),
        log="optional_aux.log",
        verify_ggml_linkage=False,
    )
    monkeypatch.setitem(stack.AUX_SERVICES, service.name, service)
    monkeypatch.setattr(stack, "LOG_DIR", tmp_path)
    monkeypatch.setattr(stack, "validate_serving_shape_capacity", lambda: None)
    monkeypatch.setattr(stack, "_aux_spawn_prefix", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        stack, "_resolve_aux_launch", lambda service: (["missing-aux-binary"], [], None)
    )
    monkeypatch.setattr(stack, "_build_aux_env", lambda service, ld_paths: {"PATH": str(tmp_path)})
    return service


@pytest.mark.parametrize("error_number", [errno.ENOENT, errno.EACCES])
def test_spawn_error_closes_log(aux_service, monkeypatch, capsys, error_number):
    logs = []
    error = OSError(error_number, "spawn error", "missing-aux-binary")

    def fail_to_spawn(argv, *, stdout, **kwargs):
        assert not stdout.closed
        logs.append(stdout)
        raise error

    monkeypatch.setattr(stack.subprocess, "Popen", fail_to_spawn)

    assert stack.start_aux_service(aux_service.name) is None
    (log,) = logs
    assert log.closed
    assert f"[FAIL] {aux_service.name} failed to launch: {error}" in capsys.readouterr().out


def test_actual_binary_missing_from_path(aux_service, capsys):
    assert stack.start_aux_service(aux_service.name) is None

    output = capsys.readouterr().out
    assert f"[FAIL] {aux_service.name} failed to launch:" in output
    assert "missing-aux-binary" in output
