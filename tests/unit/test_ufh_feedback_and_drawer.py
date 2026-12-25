"""Sprint 1 Slice 4 offline gates and standalone router coverage."""

import asyncio
import base64
import json
from dataclasses import replace
from io import BytesIO

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from orchestration.repl_memory.delta_skill_contrastive import DeltaSkillPayload
from orchestration.repl_memory.skill_bank import Skill, SkillBank
from scripts.benchmark.servelearnbench_drift_gate import run_servelearnbench_drift_gate
from src.api.a2ui_preference_capture import A2UIValidationError, validate_a2ui_frame
from src.api.multimodal_drawer import DrawerDrainError, MultimodalDrawer, image_a2ui_frame
from src.api.routes.ufh_feedback_drawer import router
from src.api.ufh_feedback_bridge import UfhFeedbackBridge

FLAG = "ORCHESTRATOR_SKILLBANK_FAILURE_CONTRASTIVE"
FEEDBACK = "/v1/ufh/feedback"
DRAWER = "/v1/ufh/drawer"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_SKILLBANK_FAILURE_CONTRASTIVE", raising=False)
    from src import features

    monkeypatch.setattr(features, "runtime_flags_path", lambda: tmp_path / "flags.json")


def make_client(bridge=None, drawer=None):
    app = FastAPI()
    app.include_router(router)
    app.state.ufh_feedback_bridge = bridge
    app.state.ufh_multimodal_drawer = drawer
    return TestClient(app)


def capture(bridge, signal, **overrides):
    args = {"turn_id": "turn-1", "role_path": "frontdoor/worker", **overrides}
    return bridge.capture(signal=signal, **args)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_g51_chain_locates_tampered_event(index):
    bridge = UfhFeedbackBridge()
    capture(bridge, "accept")
    capture(bridge, "reject", actor="system")
    capture(bridge, "revise", revised_text="Preferred")
    capture(bridge, "effort_change", effort_from="low", effort_to="high")
    assert bridge.verify_chain() == (True, None)
    carrier = bridge._log._events[index]
    bridge._log._events[index] = replace(
        carrier, revision_ref=carrier.revision_ref.replace("frontdoor", "tampered")
    )
    assert bridge.verify_chain() == (False, index)
    with make_client(bridge=bridge) as client:
        report = client.get(f"{FEEDBACK}/verify").json()
    assert report["valid"] is False
    assert report["failing_index"] == index
    assert sum(report["counts"].values()) == index
    with pytest.raises(ValueError, match=f"event {index}"):
        bridge.stage_episodic_records()


def test_g52_actor_partition_and_episodic_staging():
    bridge = UfhFeedbackBridge()
    human = capture(bridge, "revise", revised_text="Preferred", session_id="s1")
    system = capture(bridge, "revise", revised_text="System text", actor="system", session_id="s1")
    capture(bridge, "accept", session_id="s2")
    filters = dict(turn_id="turn-1", role_path="frontdoor/worker", signal="revise", session_id="s1")
    assert bridge.query_human_preferences(**filters) == [human]
    assert bridge.query_system_outcomes(**filters) == [system]
    assert bridge.query_system_outcomes(signal="accept") == []
    with pytest.raises(ValueError, match="actor"):
        capture(bridge, "accept", actor="bot")
    records = bridge.stage_episodic_records()
    assert [record.action for record in records] == ["revise", "accept"]
    assert records[0].id == human.chain_hash
    assert records[0].context["preferred_continuation"] == "Preferred"
    assert records[0].context["turn_id"] == human.turn_id
    assert records[0].context["role_path"] == human.role_path


def test_g53_one_tap_and_verify_routes():
    with make_client() as client:
        for index, signal in enumerate(
            ("accept", "reject", "revise", "regenerate", "effort_change")
        ):
            reply = client.post(
                FEEDBACK,
                json={
                    "signal": signal,
                    "turn_id": "turn-1",
                    "role_path": "worker",
                    "revised_text": "new" if signal == "revise" else None,
                    "effort_from": "low" if signal == "effort_change" else None,
                    "effort_to": "high" if signal == "effort_change" else None,
                },
            )
            assert reply.status_code == 200
            assert reply.json()["event_index"] == index
            assert len(reply.json()["chain_hash"]) == 64
        body = {"signal": "accept", "turn_id": "turn-1", "role_path": "worker"}
        assert client.post(FEEDBACK, json={**body, "actor": "bot"}).status_code == 422
        assert client.post(FEEDBACK, json={**body, "actor": "system"}).status_code == 200
        assert client.get(f"{FEEDBACK}/verify").json() == {
            "valid": True,
            "failing_index": None,
            "counts": {"human": 5, "system": 1},
        }


def test_g54_default_off_baseline_and_t4_promotion(tmp_path, monkeypatch):
    bank_path = tmp_path / "skills"
    bank_path.mkdir()
    bank = SkillBank(db_path=bank_path / "skills.db", faiss_path=bank_path, embedding_dim=8)
    bank.store(
        Skill(
            id="baseline",
            title="Baseline",
            skill_type="general",
            principle="Use short answers",
            when_to_apply="When asked",
            task_types=["*"],
            source_trajectory_ids=[],
            source_outcome="success",
        )
    )
    bank.close()
    baseline = {path.name: path.read_bytes() for path in bank_path.iterdir()}

    bridge = UfhFeedbackBridge()
    capture(bridge, "reject")
    capture(bridge, "revise", revised_text="Wrong role", role_path="architect")
    capture(bridge, "revise", revised_text="Wrong turn", turn_id="turn-2")
    capture(bridge, "revise", revised_text="Wrong session", session_id="other")
    capture(bridge, "revise", revised_text="System correction", actor="system")
    capture(bridge, "revise", revised_text="Use the shorter answer")
    capture(bridge, "revise", revised_text="No second pair")
    capture(bridge, "reject", turn_id="turn-3", actor="system")
    capture(bridge, "revise", turn_id="turn-3", revised_text="Human correction")
    with make_client(bridge=bridge) as client:
        assert bridge.stage_skillbank_contrastive().candidates == ()
        assert client.post(f"{FEEDBACK}/stage-skillbank").json()["candidates"] == []
        assert {path.name: path.read_bytes() for path in bank_path.iterdir()} == baseline

        monkeypatch.setenv(FLAG, "1")
        result = client.post(f"{FEEDBACK}/stage-skillbank")
        assert result.status_code == 200
        assert result.json()["requires_t4_drift_gate"] is True
        payload = DeltaSkillPayload.from_dict(result.json()["candidates"][0]["payload"])
        assert payload.corrected_rule == "Use the shorter answer"

    batch = bridge.stage_skillbank_contrastive()
    assert batch.requires_t4_drift_gate
    (candidate,) = batch.candidates
    assert candidate.payload == payload
    assert bridge.stage_skillbank_contrastive(flag_enabled=False).candidates == ()
    assert not bridge.evaluate_t4_promotion(batch, None).promoted
    assert not bridge.evaluate_t4_promotion(
        batch, {"verdict": "PASS", "checks": {"t4_drift_recovery": False}}
    ).promoted
    assert bridge.evaluate_t4_promotion(batch, run_servelearnbench_drift_gate()).promoted
    failed_gate = run_servelearnbench_drift_gate(enable_delta_distillation=False)
    assert failed_gate["verdict"] == "FAIL"
    assert not bridge.evaluate_t4_promotion(batch, failed_gate).promoted
    assert {path.name: path.read_bytes() for path in bank_path.iterdir()} == baseline


def test_g55_local_jsonl_export(tmp_path):
    bridge = UfhFeedbackBridge()
    human = capture(bridge, "accept")
    system = capture(bridge, "regenerate", actor="system")
    path = tmp_path / "feedback.jsonl"
    assert bridge.export_local_jsonl(path) == 2
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["actor"] for row in rows] == ["human", "system"]
    assert [row["chain_hash"] for row in rows] == [human.chain_hash, system.chain_hash]
    assert rows[1]["prev_hash"] == human.chain_hash
    for remote in (
        "https://example.test/feedback",
        "HTTP://example.test/feedback",
        "s3://bucket/feedback",
        "file://host/feedback",
        "//host/share/feedback",
        r"\\host\share\feedback",
    ):
        with pytest.raises(ValueError, match="local filesystem"):
            bridge.export_local_jsonl(remote)


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.active = None

    async def load(self, tenant, placement):
        assert self.active is None
        self.calls.append(("load", tenant))
        assert placement.env == {"HIP_VISIBLE_DEVICES": "1"}
        assert placement.port == 8083
        self.active = tenant

    async def invoke(self, tenant, payload):
        assert self.active == tenant
        self.calls.append(("invoke", tenant))
        if tenant == "ernie_image_turbo":
            assert (payload["width"], payload["height"], payload["steps"]) == (1024, 1024, 8)
            return png_bytes((1024, 1024))
        return {"description": "A test image"}

    async def unload(self, tenant):
        assert self.active == tenant
        self.calls.append(("unload", tenant))
        self.active = None


def make_drawer(backend, **kwargs):
    async def drain():
        backend.calls.append(("drain", backend.active))
        return True

    return MultimodalDrawer(
        backend=backend,
        **{
            "query_free_vram_gib": lambda: 10.0,
            "model_need_gib": {"worker_vision": 8.0, "ernie_image_turbo": 8.0},
            "headroom_gib": 2.0,
            "drain_callback": drain,
            **kwargs,
        },
    )


def test_g31_layout_vram_guard_via_routes():
    backend = FakeBackend()
    with make_client(drawer=make_drawer(backend)) as client:
        status = client.get(f"{DRAWER}/status").json()
        assert status["state"] == "cold"
        assert status["active_tenant"] is None
        assert status["voice_layout"] == "option_a_pure_cpu"
        assert status["tts_reservation_gib"] == 0.0
        assert client.post(f"{DRAWER}/invoke", json={"tenant": "worker_vision"}).status_code == 200
        assert client.get(f"{DRAWER}/status").json()["active_tenant"] == "worker_vision"
        assert client.post(f"{DRAWER}/evict").json() == {"evicted": True, "force_kill_used": False}
        assert client.get(f"{DRAWER}/status").json()["state"] == "cold"

    backend = FakeBackend()
    with make_client(drawer=make_drawer(backend, voice_layout="option_b_gpu_qwentts")) as client:
        assert client.get(f"{DRAWER}/status").json()["tts_reservation_gib"] == 2.4
        failure = client.post(f"{DRAWER}/invoke", json={"tenant": "worker_vision"})
        assert failure.status_code == 503
        assert failure.json()["detail"] == {
            "reason": "insufficient_vram",
            "free_vram_gib": 10.0,
            "model_need_gib": 8.0,
            "headroom_gib": 2.0,
            "tts_reservation_gib": 2.4,
            "required_vram_gib": 12.4,
        }
        assert backend.calls == []


@pytest.mark.asyncio
async def test_g32_eviction_waits_for_drain_and_never_force_kills():
    backend = FakeBackend()
    drawer = make_drawer(backend, drain_timeout_s=0.1)
    drain_entered, voice_finished = asyncio.Event(), asyncio.Event()

    async def drain():
        drain_entered.set()
        await voice_finished.wait()
        return True

    await drawer.invoke("worker_vision", {})
    eviction = asyncio.create_task(drawer.evict_active_tenant(drain_callback=drain))
    await drain_entered.wait()
    assert drawer.status()["state"] == "evicting"
    assert not eviction.done()
    assert backend.active == "worker_vision"
    voice_finished.set()
    result = await eviction
    assert result.evicted and result.force_kill_used is False
    assert backend.calls[-1] == ("unload", "worker_vision")

    await drawer.invoke("worker_vision", {})
    voice_finished.clear()
    with pytest.raises(DrawerDrainError, match="drain_timeout") as failure:
        await drawer.evict_active_tenant(drain_callback=drain)
    assert failure.value.force_kill_used is False
    assert drawer.status()["state"] == "warm"
    assert backend.active == "worker_vision"
    assert backend.calls.count(("unload", "worker_vision")) == 1


def test_g32_tenant_switch_drains_before_unloading():
    backend = FakeBackend()
    with make_client(drawer=make_drawer(backend)) as client:
        assert client.post(f"{DRAWER}/invoke", json={"tenant": "worker_vision"}).is_success
        assert client.post(f"{DRAWER}/invoke", json={"tenant": "ernie_image_turbo"}).is_success
    assert backend.calls == [
        ("load", "worker_vision"),
        ("invoke", "worker_vision"),
        ("drain", "worker_vision"),
        ("unload", "worker_vision"),
        ("load", "ernie_image_turbo"),
        ("invoke", "ernie_image_turbo"),
    ]


@pytest.mark.asyncio
async def test_g32_eviction_times_out_while_drawer_request_is_running():
    entered, finish = asyncio.Event(), asyncio.Event()

    class BusyBackend(FakeBackend):
        async def invoke(self, tenant, payload):
            entered.set()
            await finish.wait()
            return await super().invoke(tenant, payload)

    backend = BusyBackend()
    drawer = make_drawer(backend, drain_timeout_s=0.01)
    invocation = asyncio.create_task(drawer.invoke("worker_vision", {}))
    await entered.wait()
    try:
        with pytest.raises(DrawerDrainError, match="drain_timeout"):
            await drawer.evict_active_tenant()
        assert not invocation.done()
        assert backend.calls == [("load", "worker_vision")]
    finally:
        finish.set()
        await invocation
    assert (await drawer.evict_active_tenant()).evicted


@pytest.mark.parametrize(
    "placement", [{"device_index": 0}, {"port": 8070}, {"hip_visible_devices": "0,1"}]
)
def test_g33_rejects_unsafe_placement(placement):
    with pytest.raises(ValueError, match="ROCm1"):
        MultimodalDrawer(**placement)


def test_g34_latency_by_shape_and_phase():
    ticks = iter([0.0, 0.125, 1.0, 1.03125, 2.0, 2.0625])
    backend = FakeBackend()
    with make_client(drawer=make_drawer(backend, clock=lambda: next(ticks))) as client:
        for _ in range(3):
            assert client.post(
                f"{DRAWER}/invoke", json={"tenant": "worker_vision", "shape": "640x480"}
            ).is_success
        stats = client.get(f"{DRAWER}/status").json()["latency_stats"]
    series = {"tenant": "worker_vision", "shape": "640x480"}
    assert stats == {
        "cold_start": [{**series, "n": 1, "median_ms": 125.0, "p95_ms": 125.0}],
        "warm": [{**series, "n": 2, "median_ms": 46.875, "p95_ms": 62.5}],
    }
    assert backend.calls.count(("load", "worker_vision")) == 1


def png_bytes(size):
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return buffer.getvalue()


def test_g35_allowlisted_image_frame_and_route():
    data = png_bytes((8, 8))
    assert image_a2ui_frame(data) == image_a2ui_frame(base64.b64encode(data).decode())
    with make_client(drawer=make_drawer(FakeBackend())) as client:
        reply = client.post(f"{DRAWER}/invoke", json={"tenant": "ernie_image_turbo"})
        assert reply.status_code == 200
        frame = validate_a2ui_frame(reply.json()["frame"])
    assert frame.component == "card"
    assert frame.props["image"]["media_type"] == "image/png"
    assert base64.b64decode(frame.props["image"]["base64"]) == png_bytes((1024, 1024))
    assert "<" not in reply.text


def test_g35_invalid_backend_image_returns_structured_error():
    class InvalidImageBackend(FakeBackend):
        async def invoke(self, tenant, payload):
            return "🐍"

    with make_client(drawer=make_drawer(InvalidImageBackend())) as client:
        reply = client.post(f"{DRAWER}/invoke", json={"tenant": "ernie_image_turbo"})
    assert reply.status_code == 502
    assert reply.json() == {"detail": {"reason": "invalid_image_output"}}


@pytest.mark.parametrize(
    "image",
    [
        b"<svg onload='alert(1)'/>",
        "not base64",
        base64.b64encode(b"<script>alert(1)</script>").decode(),
        "data:image/png;base64,abc",
    ],
)
def test_g35_rejects_markup_or_invalid_image_reference(image):
    with pytest.raises(A2UIValidationError):
        image_a2ui_frame(image)


# -- Package 2A: managed ROCm1 backend + SkillBank drain ------------------------------------


def test_managed_rocm1_backend_isolation_and_option_a():
    import json as _json

    from src.api.multimodal_drawer import ManagedRocm1DrawerBackend, default_drawer

    calls = []

    def http(method, url, body):
        calls.append((method, url))
        return {"drained": True}

    smi = lambda: _json.dumps(  # noqa: E731
        {"card1": {"VRAM Total Memory (B)": str(48 * 2**30), "VRAM Total Used Memory (B)": str(8 * 2**30)}}
    )
    backend = ManagedRocm1DrawerBackend(http=http, smi=smi)
    assert calls == [] and backend.base_url.endswith(":8083")
    assert backend.placement.env == {"HIP_VISIBLE_DEVICES": "1"}
    assert backend.query_free_vram_gib() == 40.0
    assert asyncio.run(backend.drain()) is True
    drawer = default_drawer()
    assert drawer.status()["tts_reservation_gib"] == 0.0
    assert drawer.status()["voice_layout"] == "option_a_pure_cpu"
    with pytest.raises(OSError):
        ManagedRocm1DrawerBackend(smi=lambda: "garbage").query_free_vram_gib()


def test_skillbank_drain_flag_off_zero_write_and_t4_gated(tmp_path, monkeypatch):
    from src.api.ufh_feedback_bridge import drain_staged_to_skillbank

    bank = SkillBank(db_path=tmp_path / "skills.db", faiss_path=tmp_path, embedding_dim=8)
    bridge = UfhFeedbackBridge()
    capture(bridge, "reject")
    capture(bridge, "revise", revised_text="Use the shorter answer")
    gate = run_servelearnbench_drift_gate()
    assert drain_staged_to_skillbank(bridge, bank, gate)["written"] == 0
    assert bank.count() == 0
    monkeypatch.setenv(FLAG, "1")
    assert drain_staged_to_skillbank(bridge, bank, None)["reason"] == "t4_drift_gate_not_passed"
    assert bank.count() == 0
    out = drain_staged_to_skillbank(bridge, bank, gate)
    assert out["written"] == 1 and bank.count() == 1
    app_client = make_client(bridge=bridge)
    app_client.app.state.ufh_skillbank = bank
    r = app_client.post(f"{FEEDBACK}/drain-skillbank", json={"drift_result": None})
    assert r.json()["written"] == 0
