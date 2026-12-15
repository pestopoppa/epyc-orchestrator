"""Deterministic planner guidance when scalar trials stop admitting frontier points."""

from collections.abc import Iterable
import hashlib
from pathlib import Path
from typing import Any

NONSCALAR_LEVERS = ("prompt_mutation", "gepa_optimize", "structural_experiment")


def prompt_replay_detail(action, marker, *, path, root):
    """Verify existing served bytes without generating or applying a new mutation."""
    target = action.get("file")
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"{action['type']}_missing_file")
    if path is None:
        raise ValueError(f"served prompt file unavailable: {target}")
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = action.get("file_sha256")
    if expected is not None and digest != expected:
        raise ValueError(f"served prompt sha256 mismatch: {target}")
    content = action.get("prompt_content")
    if content is not None and (
        not isinstance(content, str)
        or hashlib.sha256(content.encode("utf-8")).hexdigest() != digest
    ):
        raise ValueError(f"served prompt content mismatch: {target}")
    for key in ("candidate_served_content", "served_content"):
        record = marker.get(key)
        if not isinstance(record, dict):
            continue
        files = record.get("files", {})
        if (
            not isinstance(files, dict)
            or not files
            or any(
                (Path(root) / name).resolve() != path or sha != digest
                for name, sha in files.items()
            )
        ):
            raise ValueError(f"served prompt identity mismatch: {target}")
    try:
        served_key = str(path.relative_to(Path(root).resolve()))
    except ValueError:
        served_key = str(path)
    return {
        "candidate_action_type": action["type"],
        "file": target,
        "file_sha256": digest,
        "served_content": {"files": {served_key: digest}},
    }


def build_nonscalar_nudge(
    entries: Iterable[Any],
    selectable_actions: Iterable[str],
    *,
    observational_actions: Iterable[str] = (),
) -> str:
    """Use the last four non-observational folded journal entries, oldest first."""
    observational = set(observational_actions)
    recent = [entry for entry in entries if entry.action_type not in observational][-4:]
    if len(recent) < 4 or any(
        entry.action_type != "numeric_trial"
        or entry.pareto_status == "frontier"
        or (entry.eval_details or {}).get("frontier_admission")
        for entry in recent
    ):
        return ""
    selectable = set(selectable_actions)
    available = [lever for lever in NONSCALAR_LEVERS if lever in selectable]
    if not available:
        return ""
    return (
        "\n\n### NON-SCALAR EXPLORATION NUDGE\n"
        "SATURATION NUDGE: the last 4 non-observational trials were numeric_trial "
        "with 0 frontier admissions. Prefer an available non-scalar lever: "
        + ", ".join(available)
        + ". Avoid another marginal scalar knob tweak. Keep one change per trial, "
        "verify flag prerequisites, and record served-file identity for mutation replay.\n"
    )
