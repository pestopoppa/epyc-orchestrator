"""CORVUS boundary, consistency, bounds and inactive-builder regressions."""

import json
import os
from dataclasses import FrozenInstanceError

import pytest

from src.prompt_builders.builder import PromptBuilder
from src.prompt_builders.corvus_file_registry import (
    BoundaryViolation,
    CorvusFileRegistry,
    PrefixCacheTracker,
    RegistryCapacityError,
    is_corvus_file_registry_enabled,
)


@pytest.fixture
def registry(tmp_path):
    instance = CorvusFileRegistry([tmp_path], max_files=2, max_total_bytes=100)
    yield instance
    instance.close()


def test_refresh_and_immutable_audit(registry, tmp_path):
    p = tmp_path / "code.py"
    p.write_text("v1")
    first = registry.observe_read(p)
    audit = registry.action_audit
    assert registry.observe_read(p) == first
    assert "v1" not in first
    p.write_text("v2")
    assert registry.refresh()[0].content == "v2"
    assert registry.action_audit[:1] == audit
    assert json.loads(audit[0])["observed"] == "v1"
    with pytest.raises(FrozenInstanceError):
        registry.refresh()[0].content = "bad"
    p.unlink()
    assert "[DELETED TOMBSTONE]" in registry.render()
    assert "v2" not in registry.render()


def test_equal_metadata_external_edit(registry, tmp_path):
    p = tmp_path / "code.py"
    p.write_text("one")
    old = registry.register(p)
    p.write_text("two")
    os.utime(p, ns=(old.mtime_ns, old.mtime_ns))
    new = registry.refresh()[0]
    assert new.mtime_ns == old.mtime_ns and new.size == old.size
    assert new.sha256 != old.sha256 and new.content == "two"


def test_boundaries(registry, tmp_path):
    with pytest.raises(BoundaryViolation):
        registry.register("../escape")
    with pytest.raises(BoundaryViolation):
        registry.register(tmp_path.parent / "escape")
    link = tmp_path / "link"
    link.symlink_to(tmp_path.parent)
    with pytest.raises(BoundaryViolation):
        registry.register(link / "escape")
    p = tmp_path / "code.py"
    p.write_text("ok")
    registry.register(p)
    p.unlink()
    p.symlink_to("/etc/passwd")
    with pytest.raises(BoundaryViolation):
        registry.refresh()


def test_caps_atomic_refresh_and_deregister(registry, tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / name).write_text(name)
    registry.register("a")
    registry.register("b")
    with pytest.raises(RegistryCapacityError):
        registry.register("c")
    assert len(registry.refresh()) == 2
    (tmp_path / "a").write_text("x" * 101)
    with pytest.raises(RegistryCapacityError):
        registry.refresh()
    registry.deregister("a")
    registry.register("c")
    assert len(registry.refresh()) == 2


def test_prefix_cache(registry, tmp_path):
    tracker = PrefixCacheTracker()
    assert tracker.observe([1, 2, 3])["shared_tokens"] == 0
    assert tracker.observe([1, 2, 4, 5]) == {"shared_tokens": 2, "input_tokens": 4, "hit_rate": 0.5}
    assert tracker.hit_rate == 2 / 7
    p = tmp_path / "a"
    p.write_text("old")
    registry.register(p)
    head = "stable system task "
    before = registry.compose(head, tokenizer=list)
    p.write_text("new")
    after = registry.compose(head, tokenizer=list)
    assert before[: len(head)] == after[: len(head)] == head
    assert registry.cache.shared >= len(head)
    assert registry.compose(head, placement="prefix").index(head) > 0


def test_default_off_builder_parity(registry, tmp_path, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_CORVUS_FILE_REGISTRY", raising=False)
    assert not is_corvus_file_registry_enabled()
    builder = PromptBuilder()
    kwargs = dict(state="x=1", original_prompt="fix code", turn=1)
    expected = builder.build_root_lm_prompt(**kwargs)
    # A missing/escaped file would fail if an inactive hook touched the registry.
    monkeypatch.setattr(registry, "render", lambda: pytest.fail("inactive registry accessed"))
    assert builder.build_root_lm_prompt(**kwargs, corvus_registry=registry) == expected
    assert builder.build_root_lm_prompt(
        **kwargs, as_structured=True, corvus_registry=registry
    ) == builder.build_root_lm_prompt(**kwargs, as_structured=True)


def test_enabled_builder_refresh(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_CORVUS_FILE_REGISTRY", "1")
    p = tmp_path / "a"
    p.write_text("original sentinel")
    registry.register(p)
    builder = PromptBuilder()
    text = builder.build_root_lm_prompt("", "stable task", corvus_registry=registry)
    assert text.index("stable task") < text.index("original sentinel")
    p.unlink()
    assert "[DELETED TOMBSTONE]" in builder.build_root_lm_prompt(
        "", "stable task", corvus_registry=registry
    )


def test_history_projection_and_builder(registry, tmp_path, monkeypatch):
    p = tmp_path / "a"
    p.write_text("unique observed file body")
    registry.observe_read(p)
    audit = registry.action_audit
    history = [{"turn": 0, "code": "read(a)", "output": "unique observed file body"}]
    monkeypatch.setenv("ORCHESTRATOR_CORVUS_FILE_REGISTRY", "1")
    monkeypatch.setenv("ORCHESTRATOR_REPL_TURN_MEMORY", "2")
    p.write_text("new synchronized body")
    prompt = PromptBuilder().build_root_lm_prompt(
        "", "task", turn_history=history, corvus_registry=registry
    )
    assert "unique observed file body" not in prompt
    assert "new synchronized body" in prompt and "[file-ref" in prompt
    assert history[0]["output"] == "unique observed file body"
    assert registry.action_audit == audit


def test_repeated_short_observation_stays_compact(registry, tmp_path):
    p = tmp_path / "a"
    p.write_text("a")
    pointer = registry.observe_read(p)
    registry.observe_read(p)
    assert registry.compact_history("a") == pointer
    assert registry.compact_history(pointer) == pointer
