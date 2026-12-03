"""Unit tests for TB-6 VRAM + bandwidth concurrency-aware admission control."""

from __future__ import annotations

import threading

import pytest

from src.routing.vram_bandwidth_admission import (
    AdmissionAction,
    BindingConstraint,
    DeviceSpec,
    RoleProfile,
    VramBandwidthAdmissionController,
    predict_step,
)

GIB = 1024**3
KV_27B = 34816  # Qwen3.8-27B q8_0 registry constant


def _dev(**kw) -> DeviceSpec:
    base = dict(
        device_id="mi210",
        kv_capacity_bytes=10 * GIB,
        mem_bw_bytes_per_s=1.0e12,
        bw_efficiency=1.0,
        vram_headroom_fraction=0.0,
        bw_saturation_fraction=1.0,
    )
    base.update(kw)
    return DeviceSpec(**base)


def _role(**kw) -> RoleProfile:
    base = dict(
        role="architect",
        device_id="mi210",
        kv_bytes_per_token=KV_27B,
        active_weight_bytes=28 * GIB,
        max_np=8,
    )
    base.update(kw)
    return RoleProfile(**base)


def _ctl(dev=None, roles=None, **kw) -> VramBandwidthAdmissionController:
    return VramBandwidthAdmissionController([dev or _dev()], roles or [_role()], **kw)


# --------------------------------------------------------------- validation
class TestValidation:
    @pytest.mark.parametrize(
        "kw",
        [
            {"device_id": ""},
            {"kv_capacity_bytes": 0},
            {"mem_bw_bytes_per_s": 0},
            {"bw_efficiency": 0},
            {"bw_efficiency": 1.5},
            {"vram_headroom_fraction": 1.0},
            {"bw_saturation_fraction": 0},
            {"min_per_request_tps": -1},
            {"min_marginal_gain": -0.1},
        ],
    )
    def test_device_rejects_bad(self, kw):
        with pytest.raises(ValueError):
            _dev(**kw)

    @pytest.mark.parametrize(
        "kw",
        [
            {"role": ""},
            {"kv_bytes_per_token": -1},
            {"active_weight_bytes": -1},
            {"max_np": 0},
            {"forbidden_nps": (0,)},
            {"forbidden_nps": (1,)},
            {"prompt_overhead_tokens": -1},
        ],
    )
    def test_role_rejects_bad(self, kw):
        with pytest.raises(ValueError):
            _role(**kw)

    def test_duplicate_device_and_role_and_unknown_device(self):
        with pytest.raises(ValueError):
            VramBandwidthAdmissionController([_dev(), _dev()], [])
        with pytest.raises(ValueError):
            VramBandwidthAdmissionController([_dev()], [_role(), _role()])
        with pytest.raises(ValueError):
            VramBandwidthAdmissionController([_dev()], [_role(device_id="nope")])
        with pytest.raises(ValueError):
            _ctl(max_queue_per_device=-1)

    def test_usable_kv_and_effective_bw(self):
        d = _dev(vram_headroom_fraction=0.1, bw_efficiency=0.5)
        assert d.usable_kv_bytes == int(10 * GIB * 0.9)
        assert d.effective_bw == pytest.approx(0.5e12)


# --------------------------------------------------------------- roofline
class TestPredictStep:
    def test_empty(self):
        p = predict_step(_dev(), _role(), [])
        assert p.aggregate_tps == 0.0 and p.kv_read_fraction == 0.0

    def test_roofline_math(self):
        role = _role(active_weight_bytes=10**9, kv_bytes_per_token=1000)
        p = predict_step(_dev(), role, [10**6, 10**6])
        assert p.kv_read_bytes == pytest.approx(2e9)
        assert p.step_s == pytest.approx(3e9 / 1e12)
        assert p.per_request_tps == pytest.approx(1e12 / 3e9)
        assert p.aggregate_tps == pytest.approx(2 * 1e12 / 3e9)
        assert p.kv_read_fraction == pytest.approx(2 / 3)

    def test_per_request_tps_falls_with_context_and_concurrency(self):
        d, r = _dev(), _role()
        short = predict_step(d, r, [2048] * 4).per_request_tps
        long = predict_step(d, r, [36864] * 4).per_request_tps
        more = predict_step(d, r, [36864] * 8).per_request_tps
        assert short > long > more

    def test_zero_kv_role_is_weight_bound(self):
        r = _role(kv_bytes_per_token=0, active_weight_bytes=10**9)
        p = predict_step(_dev(), r, [10**6] * 3)
        assert p.kv_read_fraction == 0.0
        assert p.aggregate_tps == pytest.approx(3 * 1000.0)

    def test_zero_everything_is_unbounded(self):
        r = _role(kv_bytes_per_token=0, active_weight_bytes=0)
        assert predict_step(_dev(), r, [10]).per_request_tps == float("inf")


# --------------------------------------------------------------- VRAM guard
class TestVramGuard:
    def test_admit_and_account(self):
        c = _ctl()
        d = c.request("a", "architect", 32768)
        assert d.action is AdmissionAction.ADMIT and d.admitted
        assert d.binding_constraint is BindingConstraint.NONE
        assert c.device_kv_bytes("mi210") == 32768 * KV_27B
        assert d.projected_kv_gib == pytest.approx(32768 * KV_27B / GIB, abs=1e-5)

    def test_prompt_overhead_counted(self):
        c = _ctl(roles=[_role(prompt_overhead_tokens=4096)])
        c.request("a", "architect", 32768)
        assert c.active()[0].ctx_tokens == 36864
        assert c.device_kv_bytes("mi210") == 36864 * KV_27B

    def test_queue_when_vram_full_then_drain_on_release(self):
        per = 32768 * KV_27B  # ~1.06 GiB
        c = _ctl(dev=_dev(kv_capacity_bytes=2 * per + 1))
        assert c.request("a", "architect", 32768).admitted
        assert c.request("b", "architect", 32768).admitted
        q = c.request("c", "architect", 32768)
        assert q.action is AdmissionAction.QUEUE
        assert q.binding_constraint is BindingConstraint.VRAM
        assert q.queue_position == 0
        assert c.queued("mi210") == ("c",)
        drained = c.release("a")
        assert [x.request_id for x in drained] == ["c"]
        assert drained[0].admitted
        assert c.queued("mi210") == ()
        assert {r.request_id for r in c.active()} == {"b", "c"}

    def test_headroom_respected(self):
        per = 1000 * KV_27B
        c = _ctl(dev=_dev(kv_capacity_bytes=per, vram_headroom_fraction=0.1))
        d = c.request("a", "architect", 1000)
        assert d.action is AdmissionAction.REJECT
        assert d.binding_constraint is BindingConstraint.VRAM

    def test_reject_never_fits(self):
        c = _ctl(dev=_dev(kv_capacity_bytes=GIB))
        d = c.request("a", "architect", 10**6)
        assert d.action is AdmissionAction.REJECT
        assert c.queued("mi210") == () and c.active() == ()

    def test_vram_shared_across_roles_on_device(self):
        per = 32768 * KV_27B
        roles = [_role(), _role(role="drafter", kv_bytes_per_token=KV_27B, active_weight_bytes=GIB)]
        c = _ctl(dev=_dev(kv_capacity_bytes=per + 10), roles=roles)
        assert c.request("a", "architect", 32768).admitted
        d = c.request("b", "drafter", 32768)
        assert d.action is AdmissionAction.QUEUE and d.binding_constraint is BindingConstraint.VRAM

    def test_kv_free_role_never_vram_bound(self):
        c = _ctl(dev=_dev(kv_capacity_bytes=1), roles=[_role(kv_bytes_per_token=0, max_np=64)])
        for i in range(10):
            assert c.request(f"r{i}", "architect", 10**6).admitted


# --------------------------------------------------------------- concurrency guard
class TestConcurrencyGuard:
    def test_max_np_queues(self):
        c = _ctl(roles=[_role(max_np=2)])
        assert c.request("a", "architect", 1024).admitted
        assert c.request("b", "architect", 1024).admitted
        d = c.request("c", "architect", 1024)
        assert d.action is AdmissionAction.QUEUE
        assert d.binding_constraint is BindingConstraint.CONCURRENCY
        assert d.projected_np == 3

    def test_forbidden_moe_np2(self):
        c = _ctl(roles=[_role(forbidden_nps=(2,))])
        assert c.request("a", "architect", 1024).admitted
        d = c.request("b", "architect", 1024)
        assert d.action is AdmissionAction.QUEUE
        assert d.binding_constraint is BindingConstraint.FORBIDDEN_NP


# --------------------------------------------------------------- bandwidth guard
class TestBandwidthGuard:
    def test_fits_vram_but_deferred_on_per_request_floor(self):
        # Mirrors the 2026-07-22 measurement: plenty of VRAM, decode collapses.
        dev = _dev(kv_capacity_bytes=64 * GIB, mem_bw_bytes_per_s=1.6e12, min_per_request_tps=40.0)
        c = _ctl(dev=dev, roles=[_role(max_np=16)])
        admitted = 0
        last = None
        for i in range(16):
            last = c.request(f"r{i}", "architect", 32768)
            if not last.admitted:
                break
            admitted += 1
        assert 1 <= admitted < 16
        assert last.action is AdmissionAction.DEFER
        assert last.binding_constraint is BindingConstraint.BANDWIDTH_PER_REQUEST
        assert last.projected_kv_bytes < dev.usable_kv_bytes  # VRAM was NOT binding
        assert last.predicted_per_request_tps < 40.0
        # DEFER is not queued.
        assert c.queued("mi210") == ()

    def test_defer_suggests_smaller_budget_that_admits(self):
        dev = _dev(kv_capacity_bytes=64 * GIB, mem_bw_bytes_per_s=1.6e12, min_per_request_tps=40.0)
        c = _ctl(dev=dev, roles=[_role(max_np=16)])
        i = 0
        while c.request(f"r{i}", "architect", 32768).admitted:
            i += 1
        d = c.evaluate("architect", 32768)
        assert d.action is AdmissionAction.DEFER
        s = d.suggested_budget_tokens
        assert s is not None and 0 < s < 32768
        assert c.evaluate("architect", s).admitted
        assert not c.evaluate("architect", s + 1).admitted

    def test_saturation_fraction_defers(self):
        role = _role(active_weight_bytes=10**9, kv_bytes_per_token=1000, max_np=8)
        c = _ctl(dev=_dev(bw_saturation_fraction=0.5, kv_capacity_bytes=100 * GIB), roles=[role])
        assert c.request("a", "architect", 400_000).admitted  # kv share 0.4 alone (solo exempt)
        d = c.request("b", "architect", 400_000)  # 0.8e9/(1.8e9)=0.44 -> ok
        assert d.admitted
        d = c.request("c", "architect", 400_000)  # 1.2/2.2=0.545 > 0.5
        assert d.action is AdmissionAction.DEFER
        assert d.binding_constraint is BindingConstraint.BANDWIDTH_SATURATION
        assert d.predicted_kv_read_fraction == pytest.approx(1.2 / 2.2)

    def test_marginal_gain_knee(self):
        # Large context: adding a slot adds little aggregate throughput.
        role = _role(active_weight_bytes=10**9, kv_bytes_per_token=1000, max_np=8)
        c = _ctl(dev=_dev(min_marginal_gain=0.2, kv_capacity_bytes=100 * GIB), roles=[role])
        assert c.request("a", "architect", 10_000_000).admitted
        d = c.request("b", "architect", 10_000_000)
        # before: 1/(11e9) ; after: 2/(21e9) -> gain ~ 0.048
        assert d.action is AdmissionAction.DEFER
        assert d.binding_constraint is BindingConstraint.BANDWIDTH_MARGINAL_GAIN
        # Small context batches well -> admitted.
        c2 = _ctl(dev=_dev(min_marginal_gain=0.2, kv_capacity_bytes=100 * GIB), roles=[role])
        assert c2.request("a", "architect", 1000).admitted
        assert c2.request("b", "architect", 1000).admitted

    def test_optimal_np_collapses_with_budget(self):
        dev = _dev(kv_capacity_bytes=640 * GIB, mem_bw_bytes_per_s=1.6e12, min_per_request_tps=40.0)

        def max_np(budget):
            c = _ctl(dev=dev, roles=[_role(max_np=64)])
            n = 0
            while c.request(f"r{n}", "architect", budget).admitted:
                n += 1
            return n

        assert max_np(2048) > max_np(32768) >= 1

    def test_solo_below_floor_rejected(self):
        c = _ctl(dev=_dev(min_per_request_tps=10_000.0))
        d = c.request("a", "architect", 1024)
        assert d.action is AdmissionAction.REJECT
        assert d.binding_constraint is BindingConstraint.BANDWIDTH_PER_REQUEST

    def test_bandwidth_is_per_role_not_cross_role(self):
        dev = _dev(kv_capacity_bytes=64 * GIB, mem_bw_bytes_per_s=1.6e12, min_per_request_tps=40.0)
        roles = [_role(max_np=16), _role(role="critic", max_np=16)]
        c = _ctl(dev=dev, roles=roles)
        i = 0
        while c.request(f"a{i}", "architect", 32768).admitted:
            i += 1
        assert c.request("c0", "critic", 32768).admitted


# --------------------------------------------------------------- queue semantics
class TestQueue:
    def test_fifo_no_jump_ahead(self):
        per = 32768 * KV_27B
        c = _ctl(dev=_dev(kv_capacity_bytes=per + 10))
        assert c.request("a", "architect", 32768).admitted
        assert c.request("big", "architect", 32768).action is AdmissionAction.QUEUE
        # A small request would fit VRAM, but must not jump ahead of queued "big".
        small = c.request("small", "architect", 1)
        assert small.action is AdmissionAction.QUEUE
        assert small.queue_position == 1
        drained = c.release("a")
        assert [x.request_id for x in drained] == ["big"]
        assert c.queued("mi210") == ("small",)

    def test_head_of_line_blocks_drain(self):
        per = 32768 * KV_27B
        c = _ctl(dev=_dev(kv_capacity_bytes=2 * per + 10))
        c.request("a", "architect", 32768)
        c.request("b", "architect", 32768)
        c.request("q1", "architect", 32768)
        c.request("q2", "architect", 32768)
        drained = c.release("a")
        assert [x.request_id for x in drained] == ["q1"]
        assert c.queued("mi210") == ("q2",)

    def test_queue_full_rejects(self):
        c = _ctl(roles=[_role(max_np=1)], max_queue_per_device=1)
        c.request("a", "architect", 10)
        assert c.request("b", "architect", 10).action is AdmissionAction.QUEUE
        d = c.request("c", "architect", 10)
        assert d.action is AdmissionAction.REJECT
        assert "queue full" in d.reason

    def test_enqueue_false_does_not_park(self):
        c = _ctl(roles=[_role(max_np=1)])
        c.request("a", "architect", 10)
        d = c.request("b", "architect", 10, enqueue=False)
        assert d.action is AdmissionAction.QUEUE and d.queue_position is None
        assert c.queued("mi210") == ()

    def test_requeue_same_id_keeps_position(self):
        c = _ctl(roles=[_role(max_np=1)])
        c.request("a", "architect", 10)
        c.request("b", "architect", 10)
        c.request("c", "architect", 10)
        assert c.request("b", "architect", 10).queue_position == 0
        assert c.queued("mi210") == ("b", "c")

    def test_cancel(self):
        c = _ctl(roles=[_role(max_np=1)])
        c.request("a", "architect", 10)
        c.request("b", "architect", 10)
        assert c.cancel("b") is True
        assert c.cancel("b") is False
        assert c.release("a") == ()

    def test_release_unknown_and_clear(self):
        c = _ctl()
        assert c.release("nope") == ()
        c.request("a", "architect", 10)
        c.clear()
        assert c.active() == ()


# --------------------------------------------------------------- misc API
class TestApi:
    def test_unknown_role_and_invalid_budget(self):
        c = _ctl()
        assert c.request("a", "ghost", 10).binding_constraint is BindingConstraint.UNKNOWN_ROLE
        for bad in (0, -5, 1.5, True):
            d = c.request("a", "architect", bad)
            assert d.action is AdmissionAction.REJECT
            assert d.binding_constraint is BindingConstraint.INVALID_REQUEST

    def test_duplicate_active_id_raises(self):
        c = _ctl()
        c.request("a", "architect", 10)
        with pytest.raises(ValueError):
            c.request("a", "architect", 10)

    def test_evaluate_is_dry_run(self):
        c = _ctl(roles=[_role(max_np=1)])
        assert c.evaluate("architect", 10).admitted
        assert c.active() == ()
        c.request("a", "architect", 10)
        assert c.evaluate("architect", 10).action is AdmissionAction.QUEUE
        assert c.queued("mi210") == ()

    def test_snapshot(self):
        c = _ctl()
        c.request("a", "architect", 1000)
        s = c.snapshot()["mi210"]
        assert s["kv_used_bytes"] == 1000 * KV_27B
        assert s["queued"] == 0
        assert s["roles"]["architect"]["np"] == 1
        assert s["roles"]["architect"]["aggregate_tps"] > 0
        assert 0 < s["kv_utilization"] < 1

    def test_active_filters_and_views(self):
        c = _ctl(roles=[_role(), _role(role="critic")])
        c.request("a", "architect", 10)
        c.request("b", "critic", 10)
        assert len(c.active(device_id="mi210")) == 2
        assert [r.request_id for r in c.active(role="critic")] == ["b"]
        assert set(c.roles) == {"architect", "critic"} and set(c.devices) == {"mi210"}

    def test_multi_device_isolation(self):
        per = 32768 * KV_27B
        devs = [_dev(kv_capacity_bytes=per + 10), _dev(device_id="cpu", kv_capacity_bytes=per + 10)]
        roles = [_role(), _role(role="cpu_arch", device_id="cpu")]
        c = VramBandwidthAdmissionController(devs, roles)
        assert c.request("a", "architect", 32768).admitted
        assert c.request("b", "cpu_arch", 32768).admitted
        assert c.request("c", "architect", 32768).action is AdmissionAction.QUEUE
        assert c.queued("cpu") == ()


# --------------------------------------------------------------- thread safety
def test_concurrent_requests_never_exceed_vram():
    per = 1000 * KV_27B
    cap = 10 * per + 5
    c = _ctl(dev=_dev(kv_capacity_bytes=cap), roles=[_role(max_np=1000)], max_queue_per_device=0)
    results: list[bool] = []
    lock = threading.Lock()

    def worker(k: int) -> None:
        for j in range(20):
            d = c.request(f"t{k}-{j}", "architect", 1000)
            with lock:
                results.append(d.admitted)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(results) == 10
    assert c.device_kv_bytes("mi210") <= cap
