import pytest

from src.cua import linux_sandbox_harness as h
from src.cua.stateful_fork_sandbox import (
    ImageLayer, ManifestDigestError, ReadOnlyMountError, StatefulSandbox,
    WorkspaceManifest, capture_branch,
)
from src.repl_environment.exec_sandbox import new_stateful_sandbox

D1, D2, D3 = ("sha256:" + c * 64 for c in "abc")


def _manifest(**kw):
    return WorkspaceManifest((ImageLayer("env", D1),), (ImageLayer("harn", D2),), **kw)


def test_fork_isolation_and_rollback():
    sb = StatefulSandbox()
    sb.write("/a", b"1")
    sb.set_proc("p", {"x": 1})
    snap = sb.checkpoint()
    f1, f2 = sb.fork(snap), sb.fork(snap)
    f1.write("/a", b"2")
    f1.procs["p"]["x"] = 9
    assert f2.files["/a"] == b"1" and f2.procs["p"] == {"x": 1}
    assert snap.files["/a"] == b"1" and snap.procs["p"] == {"x": 1}
    sb.write("/b", b"z")
    sb.restore(snap)
    assert sb.checkpoint().fs_digest == snap.fs_digest and sb.generation == snap.generation
    assert f2.checkpoint().fs_digest == snap.fs_digest


def test_branch_capture_and_exports():
    sb = new_stateful_sandbox()
    sb.write("/a", b"1")
    rec = capture_branch(sb.checkpoint(), episode_id="e", branch_id="b", fork_step=0,
                         message_prefix_hash="m", endpoint_id="ep", model_id="mo", model_config_digest="c")
    assert rec.container_state_digest == sb.checkpoint().fs_digest
    assert h.StatefulSandbox is StatefulSandbox


def test_manifest_digests_and_ro_mounts():
    m = _manifest(dataset_mounts=("/data",), tools=("click", "shell"))
    assert m.tools == ("click",)
    m.verify(m.task_env_digest, m.harness_digest)
    other = WorkspaceManifest((ImageLayer("env", D1),), (ImageLayer("harn", D3),))
    assert other.task_env_digest == m.task_env_digest and other.harness_digest != m.harness_digest
    with pytest.raises(ManifestDigestError):
        other.verify(m.task_env_digest, m.harness_digest)
    with pytest.raises(ManifestDigestError):
        ImageLayer("x", "sha256:bad")
    sb = StatefulSandbox(manifest=m)
    sb.write("/data2", b"ok")
    with pytest.raises(ReadOnlyMountError):
        sb.write("/data/x", b"no")
    with pytest.raises(ReadOnlyMountError):
        sb.fork(sb.checkpoint()).write("/data", b"no")


@pytest.mark.parametrize(
    "path",
    [
        "/datasets/eval/../eval/foo",
        "../datasets/eval/foo",
        "datasets/eval/foo",
        "//datasets//eval/./foo",
        "/datasets/eval/../../outside",
    ],
)
def test_read_only_mount_rejects_traversal_and_aliases(path):
    sb = StatefulSandbox(manifest=_manifest(dataset_mounts=("/datasets/./eval/",)))
    with pytest.raises(ReadOnlyMountError):
        sb.write(path, b"no")
    with pytest.raises(ReadOnlyMountError):
        sb.delete(path)
    assert sb.generation == 0
    assert not sb.files


def test_directory_fork_isolation_and_rollback(tmp_path):
    sb = StatefulSandbox()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "nested").mkdir()
    (workspace / "nested" / "data").write_bytes(b"original")
    (workspace / "empty").mkdir()
    snapshot = sb.checkpoint_workspace_dir(workspace)
    first, second = tmp_path / "first", tmp_path / "second"
    sb.fork_workspace_dir(snapshot, first)
    sb.fork_workspace_dir(snapshot, second)

    (first / "nested" / "data").write_bytes(b"fork edit")
    (first / "extra").write_bytes(b"extra")
    assert (workspace / "nested" / "data").read_bytes() == b"original"
    assert (second / "nested" / "data").read_bytes() == b"original"
    assert sb.checkpoint_workspace_dir(first).fs_digest != snapshot.fs_digest
    assert sb.checkpoint_workspace_dir(second).fs_digest == snapshot.fs_digest

    (first / "empty").rmdir()
    sb.restore_workspace_dir(snapshot, first)
    assert (first / "empty").is_dir()
    assert not (first / "extra").exists()
    assert sb.checkpoint_workspace_dir(first).fs_digest == snapshot.fs_digest


def test_cua_action_requires_matching_generation_and_frame():
    sb = StatefulSandbox()
    frame = h.frame_digest(b"screen")
    approval = h.ScreenGenerationApproval("token", 4, frame)
    sb.verify_cua_action(approval, 4, frame)
    for generation in (3, 5):
        with pytest.raises(h.StaleScreenGenerationError):
            sb.verify_cua_action(approval, generation, frame)
    with pytest.raises(h.StaleScreenGenerationError):
        sb.verify_cua_action(approval, 4, h.frame_digest(b"changed screen"))
