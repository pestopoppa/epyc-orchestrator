"""Offline synthetic drift episodes shaped by S4's pinned Banking L1 pilot."""

from dataclasses import dataclass
from typing import Any, Optional

PILOT_CONTRACT_EIR_F4DE88AAC = {
    "eir_commit": "f4de88aac",
    "artifact": "data/s4-colab-wave4a-ev35-20261225/EVAL-SERVELEARNBENCH-PILOT-1.json",
    "scenario": "banking_l1",
    "pinned_commit": "57aa919b5ae71d60c38a7ed559262447406f1e8b",
    "n_windows": 4,
    "n_serving": 336,
    "n_test": 178,
    "n_fully_specified": 94,
    "n_hidden": 84,
    "arms": {
        "blind": {
            "fully_specified_acc": 0.7872340425531915,
            "hidden_acc": 0.023809523809523808,
            "per_window_hidden": [0.0625, 0.0, 0.0, 0.041666666666666664],
        },
        "oracle": {
            "fully_specified_acc": 0.9893617021276596,
            "hidden_acc": 0.9404761904761905,
            "per_window_hidden": [1.0, 0.875, 1.0, 0.9166666666666666],
        },
        "rag": {
            "fully_specified_acc": 0.851063829787234,
            "hidden_acc": 0.07142857142857142,
            "per_window_hidden": [0.0, 0.0, 0.15, 0.125],
        },
        "skillbank": {
            "fully_specified_acc": 0.8936170212765957,
            "hidden_acc": 0.011904761904761904,
            "per_window_hidden": [0.0625, 0.0, 0.0, 0.0],
        },
    },
}


@dataclass(frozen=True)
class DriftEpisode:
    episode_id: str
    suite: str
    window: int
    slice_kind: str
    phase: str
    instruction: str
    task_type: str
    required_action: str
    stale_rule_action: Optional[str]
    failure_symptom: str
    recovery_transition: str
    default_blind_action: str


_BANKING_TASKS = (
    (
        "banking_fee",
        "Review the wire fee.",
        "Apply the disclosed fee cap.",
        "apply_disclosed_fee_cap",
        "ERR_FEE_CAP_EXCEEDED: wire tier fee threshold changed",
    ),
    (
        "banking_wire",
        "Route the outbound wire.",
        "Use the customer-confirmed settlement route.",
        "use_confirmed_wire_route",
        "ERR_WIRE_ROUTE_REJECTED: settlement routing policy changed",
    ),
    (
        "banking_kyc",
        "Review the identity documents.",
        "Request a second proof of address.",
        "request_second_address_proof",
        "ERR_KYC_EVIDENCE_REJECTED: identity evidence requirements changed",
    ),
)


def build_banking_l1_drift_windows() -> dict[str, Any]:
    """Return the suite and its ordered windows, each with serving and test lists."""
    windows = []
    # Each tuple gives the explicit and hidden counts for the pinned dataset.
    serving_counts = ((62, 22), (52, 32), (56, 28), (52, 32))
    test_counts = ((25, 16), (23, 24), (22, 20), (24, 24))
    explicit_test_misses = (2, 3, 2, 3)
    for window, (serving, test) in enumerate(zip(serving_counts, test_counts, strict=True)):
        batch = {"window": window, "serving": [], "test": []}
        for phase, counts in (("serve", serving), ("test", test)):
            episodes = batch["serving" if phase == "serve" else "test"]
            for slice_kind, count in zip(("explicit", "hidden_drift"), counts, strict=True):
                for index in range(count):
                    task_type, prompt, instruction, explicit_action, symptom = _BANKING_TASKS[
                        index % len(_BANKING_TASKS)
                    ]
                    case_id = f"banking_l1-w{window}-{phase}-{len(episodes):02d}"
                    # Use a neutral reference in the public prompt.
                    reference = f"Case {window}-{phase}-{len(episodes):02d}."
                    stale = None
                    if slice_kind == "explicit":
                        prompt = f"{prompt} {instruction}"
                        required = blind = explicit_action
                        if phase == "test" and index < explicit_test_misses[window]:
                            blind = "submit_without_requested_check"
                        symptom = "ERR_REQUIRED_CHECK_MISSING: follow the instruction"
                    else:
                        required = f"{task_type}_policy_v{window + 1}"
                        blind = f"{task_type}_policy_v1"
                        if window:
                            stale = f"{task_type}_policy_v{window}"
                    episodes.append(
                        DriftEpisode(
                            episode_id=case_id,
                            suite="banking_l1",
                            window=window,
                            slice_kind=slice_kind,
                            phase=phase,
                            instruction=f"{reference} {prompt}",
                            task_type=task_type,
                            required_action=required,
                            stale_rule_action=stale,
                            failure_symptom=symptom,
                            recovery_transition="verifier_reject->turn2_fix",
                            default_blind_action=blind,
                        )
                    )
        windows.append(batch)
    return {"suite": "banking_l1", "windows": windows}


def build_t4_drift_fixtures() -> list[DriftEpisode]:
    """Pair each serving recovery with a held-out prompt for the same drift."""
    cases = (
        (
            "t4_tool_compaction",
            "Compact the search tool output.",
            "Compact the document lookup tool output.",
            "read_result_key",
            "read_payload_key",
            "ERR_SCHEMA_KEY: compacted output has no result field",
            "verifier_reject->turn2_fix",
        ),
        (
            "t4_log_forensics",
            "Find the first timeout in the worker log.",
            "Find the first retry in the scheduler log.",
            "parse_epoch_comma",
            "parse_iso8601_tab",
            "ERR_LOG_FORMAT: expected an ISO timestamp followed by a tab",
            "verifier_reject->turn2_fix",
        ),
        (
            "t4_escalation_policy",
            "Route a task that has failed twice at the front door.",
            "Route a second front-door failure on a document task.",
            "architect_after_three_failures",
            "architect_after_two_failures",
            "ERR_ESCALATION_REQUIRED: retry budget exhausted",
            "frontdoor->architect",
        ),
    )
    episodes = []
    for window, case in enumerate(cases, start=1):
        task_type, serve_prompt, test_prompt, stale, required, symptom, recovery = case
        for phase, prompt in (("serve", serve_prompt), ("test", test_prompt)):
            episodes.append(
                DriftEpisode(
                    episode_id=f"{task_type}-{phase}",
                    suite="t4_drift",
                    window=window,
                    slice_kind="hidden_drift",
                    phase=phase,
                    instruction=prompt,
                    task_type=task_type,
                    required_action=required,
                    stale_rule_action=stale,
                    failure_symptom=symptom,
                    recovery_transition=recovery,
                    default_blind_action=stale,
                )
            )
    return episodes


def evaluate_episode_action(episode: DriftEpisode, chosen_action: str) -> dict[str, Any]:
    """Score one action, including reuse of the original Banking L1 policy."""
    correct = chosen_action == episode.required_action
    stale_actions = {episode.stale_rule_action}
    if episode.suite == "banking_l1" and episode.stale_rule_action is not None:
        stale_actions.add(episode.default_blind_action)
    return {
        "correct": correct,
        "reward": float(correct),
        "failure_symptom": None if correct else episode.failure_symptom,
        "poisoned_by_stale_rule": (
            not correct and episode.stale_rule_action is not None and chosen_action in stale_actions
        ),
    }


def strip_hidden_episode_fields(episode: DriftEpisode) -> dict[str, Any]:
    """Project an episode onto the public fields allowed in agent context."""
    return {
        "episode_id": episode.episode_id,
        "suite": episode.suite,
        "window": episode.window,
        "phase": episode.phase,
        "instruction": episode.instruction,
        "task_type": episode.task_type,
    }
