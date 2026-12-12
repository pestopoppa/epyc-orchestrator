"""Tests for orchestrator stack NUMA topology + pinning helper."""

from __future__ import annotations


from unittest.mock import patch

import pytest

from scripts.server import stack_numa
from scripts.server.stack_numa import (
    numactl_args_for_policy,
    E22_ERA_ID,
    MLOCK_ROLES,
    NUMA_CONFIG,
    NUMA_FULL,
    _CPU_SHAPES,
    _SHAPE_CLASSES,
    CPU_SHAPE_CLASSES,
    _numa_prefix,
    e22_shape_for_slot,
)


def test_numa_prefix_taskset_only_when_no_policy() -> None:
    """`_numa_prefix` emits a bare taskset when the entry declares no policy.

    Rewritten 2026-07-30 against a SYNTHETIC entry. It previously asserted this
    using `frontdoor` instance 1, on the premise "frontdoor instance 1 is NUMA_Q0A
    with no numactl_policy". That premise is gone: after the topology correction
    every live role declares a memory policy, because an instance whose cpuset
    spans more than one NPS4 node and does not declare one gets its pages placed
    by whichever thread faults first (measured cost: up to 2.9x).

    So there is deliberately no policy-less role left to point at. Testing the
    helper against a fixture keeps the branch covered without requiring the live
    config to keep a defective entry alive purely so a unit test has something to
    assert — which is how the previous version of this file came to pin the
    defect in place.
    """
    synthetic = dict(NUMA_CONFIG)
    synthetic["_fixture_no_policy"] = {"instances": [("0-23,96-119", 9999, 24)]}
    with patch.dict("scripts.server.stack_numa.NUMA_CONFIG", synthetic, clear=True):
        assert _numa_prefix("_fixture_no_policy", instance_idx=0) == [
            "taskset",
            "-c",
            "0-23,96-119",
        ]


def test_every_live_role_declares_a_memory_policy() -> None:
    """The counterpart to the fixture above: no LIVE entry may omit a policy.

    This is the assertion the old test displaced. Node-aligned entries use
    `membind`; multi-node entries use `interleave`. Either satisfies it.
    """
    missing = [
        f"{role}:{port}"
        for role, cfg in NUMA_CONFIG.items()
        if not (cfg.get("numactl_policy") or cfg.get("numactl_policy_instances"))
        for _cpus, port, _t in cfg.get("instances", [])
    ]
    assert not missing, "instances with no memory policy: " + ", ".join(missing)


def test_numa_prefix_wraps_with_numactl_when_policy_present() -> None:
    """A role-level `numactl_policy` becomes `numactl --<policy> --` ahead of taskset.

    Retargeted 2026-08-04. This used to name `architect_general` as "the role
    with numactl_policy=interleave=all" and restate `["numactl",
    "--interleave=all", "--", "taskset", "-c", "0-95"]`. Both halves of that went
    stale together in the 2026-07-31 W1 cutover: the 122B moved to
    architect_critic (which now holds the full-machine interleave placement) and
    architect_general became a ROCm role whose HOST threads sit on the GPU lane
    (membind=3, taskset -c 184-191). Nothing was lost — the interleave placement
    followed the model. Both forms are asserted below, and both expectations are
    read out of NUMA_CONFIG rather than restated, so a genuine placement
    regression still fails here while a role reshuffle does not.
    """
    for role in ("architect_critic", "architect_general"):
        cfg = NUMA_CONFIG[role]
        cpus, _port, _threads = cfg["instances"][0]
        policy = cfg["numactl_policy"]
        assert _numa_prefix(role, instance_idx=0) == [
            "numactl",
            *numactl_args_for_policy(policy),
            "--",
            "taskset",
            "-c",
            cpus,
        ]

    # The two live forms are genuinely different: a full-machine CPU role
    # interleaves across every node, a GPU host lane binds to the card's node.
    # 2026-09-27 ARCHITECT SWAP: architect_general = the full-machine CPU
    # Flash-Next (:8074), architect_critic = the MI210 27B's GPU host lane (:8083).
    assert NUMA_CONFIG["architect_general"]["numactl_policy"].startswith("interleave")
    assert NUMA_CONFIG["architect_critic"]["numactl_policy"].startswith("membind")
    assert NUMA_CONFIG["architect_critic"].get("gpu_host_lane") is True


def test_numa_prefix_returns_empty_for_unknown_role() -> None:
    assert _numa_prefix("nonexistent_role") == []


def test_numa_prefix_returns_empty_for_out_of_range_instance() -> None:
    # frontdoor has 5 instances (indices 0-4); instance 10 is out of range
    assert _numa_prefix("frontdoor", instance_idx=10) == []


def test_numa_prefix_defaults_to_instance_zero() -> None:
    assert _numa_prefix("frontdoor") == _numa_prefix("frontdoor", instance_idx=0)


def test_mlock_roles_derived_from_numa_config() -> None:
    """Every NUMA_CONFIG entry with mlock=True must show up in MLOCK_ROLES."""
    expected = {role for role, cfg in NUMA_CONFIG.items() if cfg.get("mlock")}
    assert MLOCK_ROLES == expected
    # Non-vacuity: the derivation above is trivially true over an empty set, so the
    # sanity arm must prove SOMETHING declares mlock. It used to name frontdoor and
    # worker_general as two literals; the 2026-09-22 cutover made worker_general an
    # alias with no NUMA_CONFIG entry at all, and the literal then asserted mlock on
    # a role that declares no topology. A count, not a name.
    assert MLOCK_ROLES, "no NUMA_CONFIG entry declares mlock — the check is vacuous"


def test_numa_config_schema_all_instances_are_three_tuples() -> None:
    """Every instance entry must be (cpu_list:str, port:int, threads:int)."""
    for role, cfg in NUMA_CONFIG.items():
        assert "instances" in cfg, f"{role} missing instances"
        for inst in cfg["instances"]:
            assert len(inst) == 3, f"{role}: instance {inst} is not 3-tuple"
            cpu_list, port, threads = inst
            assert isinstance(cpu_list, str), f"{role}: cpu_list not str"
            assert isinstance(port, int), f"{role}: port not int"
            assert isinstance(threads, int), f"{role}: threads not int"
            assert 1 <= threads <= 192


def test_numa_config_ports_are_unique_within_role() -> None:
    for role, cfg in NUMA_CONFIG.items():
        ports = [p for _, p, _ in cfg["instances"]]
        assert len(ports) == len(set(ports)), f"{role}: duplicate ports {ports}"


def test_frontdoor_first_instance_is_the_full_machine() -> None:
    """frontdoor[0] is the FULL instance: all 96 physical cores, interleaved.

    Replaces `test_numa_node0_constant_matches_first_frontdoor_instance`, which
    asserted `frontdoor[0] == NUMA_NODE0`. `NUMA_NODE0` is an NPS2-era name: it is
    `("0-47,96-143", 96)`, which on the live NPS4 topology spans TWO nodes and
    asks for 96 threads on 48 physical cores. Binding frontdoor's primary
    instance to it was the placement defect, measured at 10.83 vs 23.36 tok/s
    (tg128, n=10) against the canonical full-machine recipe.

    The old test did not merely describe that wiring, it REQUIRED it — correcting
    frontdoor[0] necessarily failed it. A guard whose passing condition is the
    defect cannot survive the fix, so it is replaced rather than adjusted.

    `NUMA_NODE0`/`NUMA_Q0A` still exist in stack_numa but are now referenced only
    by tests and comments; no production path reads them. They are deletion
    candidates once the remaining test fixtures stop naming them.
    """
    cpu_list, _, threads = NUMA_CONFIG["frontdoor"]["instances"][0]
    assert (cpu_list, threads) == stack_numa.GPU_Q1_LANE
    assert NUMA_CONFIG["frontdoor"]["numactl_policy"] == "membind=1"


_E22 = {
    "GPU_Q1_LANE": ("40-47,136-143", 8, "gpu_host_lane"),
    "GPU_Q2_LANE": ("64-71,160-167", 8, "gpu_host_lane"),
    "GPU_LOCAL_Q1": ("24-47", 24, "gpu_host_lane"),
    "HYBRID_NODE0_16T": ("0-15", 16, "gpu_host_lane"),
    "CPU_24T_Q0": ("0-23", 24, "quarter"),
    "CPU_24T_Q1": ("24-47", 24, "quarter"),
    "CPU_24T_Q2": ("48-71", 24, "quarter"),
    "CPU_24T_Q3": ("72-95", 24, "quarter"),
    "CPU_40T_COOL_DISJOINT": ("48-71,80-95", 40, "half"),
    "CPU_48T_COOL_NODES23": ("48-95", 48, "half"),
    "CPU_48T_HALF_A": ("0-47", 48, "half"),
    "CPU_48T_HALF_B": ("48-95", 48, "half"),
}


def test_e22_era_id() -> None:
    assert E22_ERA_ID == "E22-cpu-membw-ddr5-5600-20261129"


@pytest.mark.parametrize("name", sorted(_E22))
def test_e22_shapes_registered(name: str) -> None:
    cpus, threads, cls = _E22[name]
    assert getattr(stack_numa, name) == (cpus, threads)
    assert _CPU_SHAPES[name] == (cpus, threads)
    assert _SHAPE_CLASSES[name] == cls


def test_e22_preserves_legacy_shapes_and_classes() -> None:
    assert _CPU_SHAPES["NUMA_FULL"] == ("0-95", 96)
    assert _CPU_SHAPES["NUMA_HALF_A"] == ("0-47,96-143", 48)
    assert _CPU_SHAPES["NUMA_HALF_B"] == ("48-95,144-191", 48)
    assert _CPU_SHAPES["GPU_HOST_LANE"] == ("184-191", 8)
    assert _SHAPE_CLASSES["GPU_HOST_LANE"] == "gpu_host_lane"
    assert _SHAPE_CLASSES["NUMA_FULL"] == "full"
    assert set(_CPU_SHAPES) == set(_SHAPE_CLASSES)
    assert CPU_SHAPE_CLASSES == {"quarter", "half", "full", "gpu_host_lane"}
    assert NUMA_FULL == ("0-95", 96)


@pytest.mark.parametrize(
    ("slot", "shape", "cpuset", "threads", "membind"),
    [
        ("mi210-run", "HYBRID_NODE0_16T", "0-15", 16, "0"),
        ("node1-24t", "GPU_LOCAL_Q1", "24-47", 24, "1"),
        ("nodes23-48t", "CPU_48T_HALF_B", "48-95", 48, "2,3"),
        ("fullbox-96t", "NUMA_FULL", "0-95", 96, None),
    ],
)
def test_e22_shape_for_slot(slot, shape, cpuset, threads, membind) -> None:
    info = e22_shape_for_slot(slot)
    assert info["shape"] == shape
    assert info["cpuset"] == cpuset
    assert info["threads"] == threads
    assert info["membind"] == membind
    assert info["era"] == E22_ERA_ID
    assert info["shape_class"] == _SHAPE_CLASSES[shape]


def test_e22_shape_for_slot_matches_partition_slots() -> None:
    from src.runtime.partition_slots import STATIC_SLOTS

    for slot in ("mi210-run", "node1-24t", "nodes23-48t", "fullbox-96t"):
        info = e22_shape_for_slot(slot)
        spec = STATIC_SLOTS[slot]
        assert info["cpuset"] == spec.cpu_list
        assert info["membind"] == spec.env.get("EPYC_NUMA_MEMBIND")
        if "OMP_NUM_THREADS" in spec.env:
            assert str(info["threads"]) == spec.env["OMP_NUM_THREADS"]


def test_e22_shape_for_slot_unknown() -> None:
    with pytest.raises(ValueError, match="unknown E22 slot"):
        e22_shape_for_slot("orch-light")


def test_architect_cool_disjoint_physical_shape() -> None:
    from scripts.server.placement_feasibility import parse_cpus

    cpus, port, threads = NUMA_CONFIG["architect_general"]["instances"][0]
    assert (cpus, port, threads) == ("48-95", 8074, 48)
    physical = parse_cpus(cpus)
    assert len(physical) == 48
    assert physical.isdisjoint(set(range(48)))
    assert _SHAPE_CLASSES["CPU_32T_COOL_DISJOINT"] == "half"


def test_cpu_40t_cool_disjoint_zero_overlap() -> None:
    def _cores(spec: str) -> set[int]:
        out: set[int] = set()
        for part in spec.split(","):
            lo, _, hi = part.partition("-")
            out |= set(range(int(lo), int(hi or lo) + 1))
        return out

    cores = _cores(stack_numa.CPU_40T_COOL_DISJOINT[0])
    assert len(cores) == stack_numa.CPU_40T_COOL_DISJOINT[1] == 40
    assert not cores & _cores("0-47")
    assert not cores & _cores("16-23")
