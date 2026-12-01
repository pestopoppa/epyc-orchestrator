"""Unit tests for DCP-10b (Loc-Bench V1 ranking cross-check) and TD-34 (ReasoningAction)."""

from __future__ import annotations

import pytest
import yaml

from scripts.benchmark.dcp10b_locbench_scorer import (
    DEFAULT_DATASET,
    POST_OCT_2024_CUTOFF,
    assign_repo_split,
    compute_frozen_split_hash,
    evaluate_results,
    is_bug_only_post_cutoff,
    normalize_rel_path,
    rank_instance_with_discover_candidates,
    run_offline_smoke,
    strip_init_suffix,
    validate_max_files,
    validate_split_name,
)
from src.features import Features, get_features, reset_features, set_features
from src.routing.reasoning_action import (
    FAIL_CLOSED_DEFAULT_EFFORTS,
    ReasoningAction,
    action_to_serving_kwargs,
    apply_reasoning_action_if_enabled,
    build_reasoning_action,
    enumerate_certified_actions,
    load_certified_effort_map,
    load_physical_models,
    reasoning_level_routing_action_enabled,
    select_reasoning_action,
)


@pytest.fixture(autouse=True)
def _reset_feature_singleton():
    reset_features()
    yield
    reset_features()


# ── DCP-10b: Loc-Bench V1 Secondary Python Ranking Cross-Check ──────────────────


class TestDcp10bControls:
    def test_max_files_enforced_fail_closed(self):
        for bad in (0, 1, 8, 9, -1, True, "10"):
            with pytest.raises(ValueError):
                validate_max_files(bad)  # type: ignore[arg-type]

        assert validate_max_files(10) == 10
        assert validate_max_files(15) == 15

        with pytest.raises(ValueError):
            rank_instance_with_discover_candidates(
                "query",
                code_search_fn=lambda _q, _limit: [],
                max_files=8,
            )

        with pytest.raises(ValueError):
            evaluate_results([], {}, max_files=9)

    def test_strip_init_suffix_and_dot_path_preservation(self):
        assert strip_init_suffix("src/alpha/service.py:AuthService.__init__") == (
            "src/alpha/service.py:AuthService"
        )
        assert strip_init_suffix("Outer.Inner.__init__") == "Outer.Inner"
        # __init__.py filenames and methods inside __init__.py must NOT be mangled.
        assert strip_init_suffix("src/alpha/__init__.py") == "src/alpha/__init__.py"
        assert strip_init_suffix("src/alpha/__init__.py:helper") == (
            "src/alpha/__init__.py:helper"
        )
        assert strip_init_suffix("./src/alpha/__init__.py:Boot.__init__") == (
            "src/alpha/__init__.py:Boot"
        )
        # Dot-directories like .github must keep their leading dot.
        assert normalize_rel_path("./.github/workflows/test.py") == ".github/workflows/test.py"

    def test_ripwire_salted_slices_explicitly_refused(self):
        for bad_name in (
            "ripwire-a7-v2",
            "ctxpack-a7-v2",
            "r1",
            "r2",
            "r3",
            "r4",
            "heldout_baseline_release",
            "custom_ripwire_slice",
            "my-ctxpack-split",
        ):
            with pytest.raises(ValueError):
                validate_split_name(bad_name)

        with pytest.raises(ValueError):
            evaluate_results([], {}, split_name="ripwire-a7-v2")

        with pytest.raises(ValueError):
            assign_repo_split("org/alpha", salt="ctxpack-a7-v2")

    def test_frozen_split_hash_deterministic_and_repo_clustered(self):
        instances = [
            {"instance_id": "i1", "repo": "org/alpha"},
            {"instance_id": "i2", "repo": "org/alpha"},
            {"instance_id": "i3", "repo": "org/delta"},
        ]
        s1 = compute_frozen_split_hash(instances)
        s2 = compute_frozen_split_hash(list(reversed(instances)))
        assert s1["frozen_split_hash"] == s2["frozen_split_hash"]
        assert len(s1["frozen_split_hash"]) == 64
        # Same repo always lands in the same split bucket.
        assert s1["assignments"]["i1"] == s1["assignments"]["i2"]
        assert s1["counts"]["train"] >= 1
        assert s1["counts"]["held_out"] >= 1

    def test_bug_only_cutoff_boundary(self):
        assert POST_OCT_2024_CUTOFF == "2024-10-31"
        assert is_bug_only_post_cutoff({"category": "bug", "created_at": "2024-11-01T00:00:00Z"})
        assert is_bug_only_post_cutoff({"category": "Bug Report", "created_at": "2024-11-15"})
        assert not is_bug_only_post_cutoff({"category": "bug", "created_at": "2024-10-31T23:59:59Z"})
        assert not is_bug_only_post_cutoff({"category": "feature", "created_at": "2024-11-20"})
        assert not is_bug_only_post_cutoff({"category": "bug", "created_at": ""})

    def test_mulocbench_and_issue24_exclusions_and_acc_math(self):
        instances = [
            {
                "instance_id": "b1",
                "repo": "org/alpha",
                "category": "bug",
                "created_at": "2024-11-05",
                "gt_files": ["a.py", "b.py"],
                "edit_functions": ["a.py:Foo.__init__"],
            },
            {
                "instance_id": "f1",
                "repo": "org/delta",
                "category": "feature",
                "created_at": "2024-06-01",
                "gt_files": ["c.py"],
                "edit_functions": ["c.py:bar"],
            },
            {
                "instance_id": "muloc-1",
                "repo": "org/alpha",
                "category": "bug",
                "created_at": "2024-11-10",
                "gt_files": ["a.py"],
                "edit_functions": ["a.py:x"],
            },
            {
                "instance_id": "i24-1",
                "repo": "org/delta",
                "category": "bug",
                "created_at": "2024-11-11",
                "gt_files": [],
                "edit_functions": [],
            },
        ]
        preds = {
            # b1 misses b.py inside @5 (rank 6) -> File Acc@5=0, File Acc@10=1, Func Acc@10=1
            "b1": {
                "found_files": ["x1.py", "x2.py", "x3.py", "x4.py", "a.py", "b.py"],
                "found_entities": ["a.py:Foo"],
                "max_files": 10,
            },
            # f1 misses c.py completely
            "f1": {
                "found_files": ["other.py"],
                "found_entities": ["other.py:baz"],
                "max_files": 10,
            },
        }
        report = evaluate_results(
            instances,
            preds,
            mulocbench_excluded_ids=["muloc-1"],
            issue24_excluded_ids=["i24-1"],
        )
        assert report["dataset"] == DEFAULT_DATASET
        assert report["splits"]["all"]["instance_count"] == 2
        assert report["splits"]["all"]["file_acc_at_5"] == 0.0
        assert report["splits"]["all"]["file_acc_at_10"] == 0.5
        assert report["splits"]["all"]["function_acc_at_10"] == 0.5

        assert report["splits"]["bug_only"]["instance_count"] == 1
        assert report["splits"]["bug_only"]["file_acc_at_5"] == 0.0
        assert report["splits"]["bug_only"]["file_acc_at_10"] == 1.0
        assert report["splits"]["bug_only"]["function_acc_at_10"] == 1.0

        excl = report["metadata"]["exclusions"]
        assert excl["total_excluded"] == 2
        assert excl["excluded_ids"] == ["i24-1", "muloc-1"]
        assert excl["mulocbench_invalid"] == {"count": 1, "ids": ["muloc-1"]}
        assert excl["issue_24"] == {"count": 1, "ids": ["i24-1"]}

    def test_offline_smoke_runner_proves_all_controls(self):
        smoke_a = run_offline_smoke(max_files=10)
        smoke_b = run_offline_smoke(max_files=10)
        assert smoke_a == smoke_b  # strictly deterministic

        assert smoke_a["splits"]["all"]["instance_count"] == 4
        assert smoke_a["splits"]["all"]["file_acc_at_5"] == 0.5
        assert smoke_a["splits"]["all"]["file_acc_at_10"] == 0.75
        assert smoke_a["splits"]["all"]["function_acc_at_10"] == 0.75

        assert smoke_a["splits"]["bug_only"]["instance_count"] == 2
        assert smoke_a["splits"]["bug_only"]["file_acc_at_5"] == 0.5
        assert smoke_a["splits"]["bug_only"]["file_acc_at_10"] == 1.0
        assert smoke_a["splits"]["bug_only"]["function_acc_at_10"] == 1.0

        assert smoke_a["splits"]["all"]["frozen_split_counts"]["train"] == 2
        assert smoke_a["splits"]["all"]["frozen_split_counts"]["held_out"] == 2
        assert smoke_a["metadata"]["exclusions"]["total_excluded"] == 2
        assert smoke_a["smoke_controls"]["max_files_lt_10_rejected"] is True
        assert smoke_a["smoke_controls"]["ripwire_slice_rejected"] is True
        assert smoke_a["smoke_controls"]["init_strip_example"] == "src/alpha/service.py:AuthService"
        assert smoke_a["smoke_controls"]["init_py_preserved"] == "src/alpha/__init__.py"


# ── TD-34: Reasoning-Level-as-First-Class-Action ──────────────────────────────


class TestTd34ReasoningActionSpace:
    def test_feature_flag_default_off_and_env_toggle(self, monkeypatch):
        assert Features().reasoning_level_routing_action is False
        assert get_features().reasoning_level_routing_action is False
        assert get_features(production=True).reasoning_level_routing_action is False
        assert reasoning_level_routing_action_enabled() is False

        monkeypatch.setenv("ORCHESTRATOR_REASONING_LEVEL_ROUTING_ACTION", "1")
        reset_features()
        assert get_features().reasoning_level_routing_action is True
        assert reasoning_level_routing_action_enabled() is True

    def test_four_physical_models_and_fail_closed_defaults(self, tmp_path):
        models = load_physical_models()
        model_ids = [m.model_id for m in models]
        assert model_ids == [
            "qwen3-vl-30b-a3b-q4_k_m",
            "qwen3.6-35b-a3b-mtp-q8_0",
            "qwen3.8-27b-q8_0",
            "qwen3.8-flash-next-ud-iq4_xs",
        ]

        # Repo certifications file currently has empty role_certifications -> fail-closed ("off",)
        cert_map = load_certified_effort_map()
        for mid in model_ids:
            assert cert_map[mid] == FAIL_CLOSED_DEFAULT_EFFORTS

        actions = enumerate_certified_actions()
        assert len(actions) == 4
        assert all(isinstance(a, ReasoningAction) for a in actions)
        assert all(a.effort == "off" and a.enable_thinking is False for a in actions)
        assert all(a.chat_template_kwargs == {"enable_thinking": False} for a in actions)

        # Missing certifications file also fails closed cleanly
        missing_cert = tmp_path / "missing_certs.yaml"
        actions_missing = enumerate_certified_actions(certifications_path=missing_cert)
        assert actions_missing == actions

    def test_certified_actions_from_yaml_certifications(self, tmp_path):
        cert_file = tmp_path / "certs.yaml"
        cert_file.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "active_kernel_era": "production-consolidated-v10",
                    "model_certifications": {
                        "qwen3.6-35b-a3b-mtp-q8_0": {"efforts": ["off", "low"]},
                    },
                    "role_certifications": {
                        "architect_critic": {"efforts": ["off", "medium", "high"]},
                    },
                }
            ),
            encoding="utf-8",
        )
        cert_map = load_certified_effort_map(certifications_path=cert_file)
        assert cert_map["qwen3.6-35b-a3b-mtp-q8_0"] == ("off", "low")
        assert cert_map["qwen3.8-27b-q8_0"] == ("off", "medium", "high")
        assert cert_map["qwen3-vl-30b-a3b-q4_k_m"] == ("off",)
        assert cert_map["qwen3.8-flash-next-ud-iq4_xs"] == ("off",)

        actions = enumerate_certified_actions(certifications_path=cert_file)
        pairs = [(a.model_id, a.effort) for a in actions]
        assert pairs == [
            ("qwen3-vl-30b-a3b-q4_k_m", "off"),
            ("qwen3.6-35b-a3b-mtp-q8_0", "off"),
            ("qwen3.6-35b-a3b-mtp-q8_0", "low"),
            ("qwen3.8-27b-q8_0", "off"),
            ("qwen3.8-27b-q8_0", "medium"),
            ("qwen3.8-27b-q8_0", "high"),
            ("qwen3.8-flash-next-ud-iq4_xs", "off"),
        ]

    def test_qwen36_off_none_chat_template_kwargs_invariant(self):
        for off_effort in ("off", "none"):
            action = build_reasoning_action("qwen3.6-35b-a3b-mtp-q8_0", off_effort)
            assert action.enable_thinking is False
            assert action.chat_template_kwargs == {"enable_thinking": False}

            serving = action_to_serving_kwargs(action)
            assert serving == {"chat_template_kwargs": {"enable_thinking": False}}
            assert "thinking_budget_tokens" not in serving
            assert "thinking_budget_tokens" not in serving["chat_template_kwargs"]

            # Reject enable_thinking=True or thinking_budget_tokens=0
            with pytest.raises(ValueError):
                ReasoningAction(
                    model_id="qwen3.6-35b-a3b-mtp-q8_0",
                    effort=off_effort,
                    enable_thinking=True,
                    chat_template_kwargs={"enable_thinking": True},
                )
            with pytest.raises(ValueError):
                ReasoningAction(
                    model_id="qwen3.6-35b-a3b-mtp-q8_0",
                    effort=off_effort,
                    enable_thinking=False,
                    chat_template_kwargs={"enable_thinking": True},
                )
            with pytest.raises(ValueError):
                ReasoningAction(
                    model_id="qwen3.6-35b-a3b-mtp-q8_0",
                    effort=off_effort,
                    enable_thinking=False,
                    chat_template_kwargs={
                        "enable_thinking": False,
                        "thinking_budget_tokens": 0,
                    },
                )

        # Elevated effort enables thinking + carries reasoning_effort
        med = build_reasoning_action("qwen3.8-27b-q8_0", "medium")
        assert med.enable_thinking is True
        assert med.chat_template_kwargs == {
            "enable_thinking": True,
            "reasoning_effort": "medium",
        }
        assert action_to_serving_kwargs(med) == {
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}
        }

    def test_select_reasoning_action_and_zero_mutation_when_flag_off(self):
        certified = {
            "qwen3.6-35b-a3b-mtp-q8_0": ("off", "low"),
            "qwen3.8-27b-q8_0": ("off", "medium", "high"),
        }
        # Reject role names / unknown model IDs
        with pytest.raises(ValueError):
            select_reasoning_action("frontdoor", "medium", certified)

        a_trivial = select_reasoning_action("qwen3.8-27b-q8_0", "trivial", certified)
        assert (a_trivial.effort, a_trivial.enable_thinking) == ("off", False)

        # Complexity band "high" on 35B caps at highest certified <= high -> "low"
        a_cap = select_reasoning_action("qwen3.6-35b-a3b-mtp-q8_0", "high", certified)
        assert (a_cap.effort, a_cap.enable_thinking) == ("low", True)

        # Uncertified model in map fails closed to "off"
        a_uncert = select_reasoning_action("qwen3.8-flash-next-ud-iq4_xs", "high", certified)
        assert (a_uncert.effort, a_uncert.enable_thinking) == ("off", False)

        # Flag OFF => zero live routing mutation
        base_payload = {"temperature": 0.2, "max_tokens": 512, "chat_template_kwargs": {"custom": 1}}
        unchanged = apply_reasoning_action_if_enabled(
            base_payload,
            model_id="qwen3.8-27b-q8_0",
            complexity_band="high",
            certified_map=certified,
        )
        assert unchanged == base_payload
        assert unchanged is not base_payload

        # Flag ON => applies selected action's chat_template_kwargs cleanly
        set_features(Features(reasoning_level_routing_action=True))
        mutated_high = apply_reasoning_action_if_enabled(
            base_payload,
            model_id="qwen3.8-27b-q8_0",
            complexity_band="high",
            certified_map=certified,
        )
        assert mutated_high["chat_template_kwargs"] == {
            "custom": 1,
            "enable_thinking": True,
            "reasoning_effort": "high",
        }
        assert "thinking_budget_tokens" not in mutated_high

        mutated_off = apply_reasoning_action_if_enabled(
            {"thinking_budget_tokens": 0, "chat_template_kwargs": {"reasoning_effort": "high"}},
            model_id="qwen3.6-35b-a3b-mtp-q8_0",
            complexity_band="trivial",
            certified_map=certified,
        )
        assert mutated_off["chat_template_kwargs"] == {"enable_thinking": False}
        assert "thinking_budget_tokens" not in mutated_off
