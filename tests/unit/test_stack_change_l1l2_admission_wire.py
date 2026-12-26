"""Integration tests for the offline epyc-root model admission gate."""

import hashlib
import json
import os
import struct
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.registry import stack_change_pipeline as pipeline

CLEAN_TEMPLATE = "{{ messages[0].content }}"
PLANTED_TEMPLATE = """{% if fixture_trigger %}
<tool_call>{"name":"inert_fixture"}
{% endif %}
{{ messages[0].content }}"""
LINEAGE = ("fixture-publisher", "fixture-repo", "fixture-revision")


@pytest.fixture(scope="module")
def epyc_root(tmp_path_factory):
    checkout = Path(os.environ.get("EPYC_ROOT") or "/workspace").resolve()
    module = Path("scripts/utils/model_admission_l1l2.py")
    if (checkout / module).is_file():
        return checkout

    # Exercise the real landed code even when the shared checkout is behind.
    root = tmp_path_factory.mktemp("epyc-root")
    (root / module.parent).mkdir(parents=True)
    for path in (module, module.with_name("gguf_security_gate.py")):
        (root / path).write_bytes(
            subprocess.check_output(
                ["git", "-C", str(checkout), "show", f"origin/main:{path.as_posix()}"]
            )
        )
    return root


@pytest.fixture
def gate(epyc_root, monkeypatch):
    monkeypatch.setenv("EPYC_ROOT", str(epyc_root))
    return pipeline._load_model_l1l2_gate()


def _gguf_string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_gguf(path, template):
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
    metadata = (
        _gguf_string("tokenizer.chat_template") + struct.pack("<I", 8) + _gguf_string(template)
    )
    tensor_info = _gguf_string("fixture.weight") + struct.pack("<IQIQ", 1, 1, 0, 0)
    prefix = header + metadata + tensor_info
    path.write_bytes(prefix + bytes(-len(prefix) % 32) + struct.pack("<f", 1.0))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _request(repo, template=CLEAN_TEMPLATE):
    artifact = repo / "fixture.gguf"
    pin = _write_gguf(artifact, template)
    override = repo / "chat.jinja"
    override.write_text(CLEAN_TEMPLATE, encoding="utf-8")
    return pipeline.ModelL1L2Admission(
        artifact=artifact,
        argv=("llama-server", "--model", str(artifact), "--chat-template-file", override.name),
        lineage=LINEAGE,
        trusted_artifacts={LINEAGE: {artifact.name: pin}},
        template_pins={override.name: hashlib.sha256(override.read_bytes()).hexdigest()},
        launch_cwd=repo,
    )


def _admit(request, repo):
    return pipeline.run_model_l1l2_admission_gate(
        request.artifact,
        argv=request.argv,
        lineage=request.lineage,
        trusted_artifacts=request.trusted_artifacts,
        repo_root=repo,
        template_pins=request.template_pins,
        launch_cwd=request.launch_cwd,
    )


def test_loads_real_gate_and_passes_pinned_launch(gate, epyc_root, tmp_path):
    assert Path(gate.__file__) == epyc_root / "scripts/utils/model_admission_l1l2.py"
    request = _request(tmp_path)
    assert _admit(request, tmp_path) == request.trusted_artifacts[LINEAGE][request.artifact.name]


def test_finds_gate_in_parent_checkout(gate, epyc_root, monkeypatch):
    monkeypatch.delenv("EPYC_ROOT")
    monkeypatch.setattr(pipeline, "REPO_ROOT", epyc_root / "orchestrator")
    assert pipeline._load_model_l1l2_gate() is gate


def test_rejects_planted_gguf_template(gate, tmp_path):
    with pytest.raises(gate.AdmissionError, match="unsafe chat template"):
        _admit(_request(tmp_path, PLANTED_TEMPLATE), tmp_path)


@pytest.mark.parametrize(
    ("pin", "error"),
    [
        (None, "unpinned"),
        ("not-a-digest", "requires a 64-hex SHA-256 pin"),
        ("a" * 64, "GGUF artifact SHA-256 mismatch"),
    ],
)
def test_rejects_gguf_without_matching_pin(gate, tmp_path, pin, error):
    request = _request(tmp_path)
    request = replace(
        request,
        trusted_artifacts={LINEAGE: {} if pin is None else {request.artifact.name: pin}},
    )
    with pytest.raises(gate.AdmissionError, match=error):
        _admit(request, tmp_path)


def test_rejects_untrusted_lineage(gate, tmp_path):
    request = replace(_request(tmp_path), lineage=(*LINEAGE[:2], "other-revision"))
    with pytest.raises(gate.AdmissionError, match="untrusted model lineage"):
        _admit(request, tmp_path)


def test_rejects_missing_launch_override(gate, tmp_path):
    request = _request(tmp_path)
    with pytest.raises(gate.AdmissionError, match="requires exactly one --chat-template-file"):
        _admit(replace(request, argv=request.argv[:-2]), tmp_path)


def test_rejects_changed_override(gate, tmp_path):
    request = _request(tmp_path)
    (tmp_path / "chat.jinja").write_text("different template", encoding="utf-8")
    with pytest.raises(gate.AdmissionError, match="chat template SHA-256 mismatch"):
        _admit(request, tmp_path)


@pytest.mark.parametrize("gate_available", [True, False])
def test_preflight_failure_stops_update(gate, tmp_path, monkeypatch, gate_available):
    request = _request(tmp_path, PLANTED_TEMPLATE)
    if not gate_available:
        monkeypatch.setenv("EPYC_ROOT", str(tmp_path / "absent"))
    config = pipeline.StackChangePipelineConfig(
        mode="update", repo_root=tmp_path, model_l1l2_admission=request
    )
    report = pipeline.run_stack_change_pipeline(config)
    assert not report.ok
    assert [step.name for step in report.steps] == ["numa_mode", "model_l1l2_admission"]
    expected = "unsafe chat template" if gate_available else "set EPYC_ROOT"
    assert expected in report.steps[-1].errors[0]


def test_cli_admission_manifest_blocks_update(gate, tmp_path, capsys):
    request = _request(tmp_path)
    manifest = tmp_path / "admission.json"
    manifest.write_text(
        json.dumps(
            {
                "artifact": request.artifact.name,
                "argv": request.argv[:-2],
                "lineage": LINEAGE,
                "trusted_lineage": LINEAGE,
                "artifact_pins": request.trusted_artifacts[LINEAGE],
                "template_pins": request.template_pins,
                "launch_cwd": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    assert (
        pipeline.main(
            [
                "update",
                "--repo-root",
                str(tmp_path),
                "--research-registry",
                str(tmp_path / "registry.yaml"),
                "--model-l1l2-admission",
                str(manifest),
            ]
        )
        == 1
    )
    output = capsys.readouterr().out
    assert "model_l1l2_admission: failed" in output
    assert "requires exactly one --chat-template-file" in output
