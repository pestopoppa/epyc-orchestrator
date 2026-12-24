"""Passive character accounting for a restored REPL request."""

from __future__ import annotations

from dataclasses import dataclass, replace
from sys import maxsize
from typing import TYPE_CHECKING, NamedTuple

from src.session.dc1_resume_telemetry import (
    attribute_post_resume_rederivation,
    build_prose_preamble_for_checkpoint,
    compute_paired_preamble_sizing,
    emit_dc1_telemetry_record,
    extract_step_actions,
    split_post_resume_code_log,
)

if TYPE_CHECKING:
    from src.repl_environment import REPLEnvironment
    from src.session.models import Checkpoint
    from src.session.protocol import BaseSessionStore


class ResumeTelemetry(NamedTuple):
    prose_preamble_chars: int
    code_log_preamble_chars: int
    rederivation_calls: int
    rederivation_chars: int
    net_code_log_advantage: int


@dataclass(frozen=True)
class ResumeTelemetryTracker:
    """Capture the preamble and exploration boundary before resumed work starts."""

    checkpoint: Checkpoint
    prose_preamble: str
    exploration_offset: int

    @classmethod
    def start(
        cls, checkpoint: Checkpoint, repl: REPLEnvironment, session_store: BaseSessionStore
    ) -> ResumeTelemetryTracker:
        return cls(
            checkpoint,
            build_prose_preamble_for_checkpoint(session_store, checkpoint.session_id, checkpoint),
            len(repl.get_exploration_log().events),
        )

    def record(self, repl: REPLEnvironment, task_id: str) -> ResumeTelemetry:
        """Measure retained inspection calls and emit the existing attribution event.

        Charge each contributing cell's source once. Exploration result sizes
        can be item counts, so the character total uses source alone.
        """
        checkpoint = self.checkpoint
        post_code_log = split_post_resume_code_log(checkpoint.code_log, repl.get_code_log())
        sizing = compute_paired_preamble_sizing(
            self.prose_preamble, checkpoint.code_log, code_log_metrics=checkpoint.code_log_metrics
        )
        attribution = attribute_post_resume_rederivation(
            self.prose_preamble,
            checkpoint.code_log,
            post_code_log,
            post_exploration_events=repl.get_exploration_log().events[self.exploration_offset :],
            max_items=maxsize,
        )
        pre_searches = {
            (action.paths, action.patterns)
            for cell in checkpoint.code_log
            if cell.get("ok", True)
            for action in extract_step_actions(cell)
            if action.patterns
        }
        rows = iter(attribution.attributions)
        calls = chars = 0
        for cell in post_code_log:
            repeats = 0
            for action in extract_step_actions(cell):
                row = next(rows)
                # Shared search terms or a shared path alone cannot establish
                # that the same search was repeated.
                if row["dropped_by_prose"] and (
                    not action.patterns or (action.paths, action.patterns) in pre_searches
                ):
                    repeats += 1
            if repeats and cell.get("ok", True):
                calls += repeats
                chars += int(cell.get("chars", len(cell.get("code") or "")))

        metrics = ResumeTelemetry(
            sizing.prose_chars,
            sizing.code_log_chars,
            calls,
            chars,
            sizing.prose_chars + chars - sizing.code_log_chars,
        )
        emit_dc1_telemetry_record(
            {
                "event_type": "post_resume_attribution",
                "session_id": checkpoint.session_id,
                "checkpoint_id": checkpoint.id,
                "task_id": task_id,
                **sizing.to_dict(),
                **replace(attribution, attributions=attribution.attributions[:50]).to_dict(),
                **metrics._asdict(),
            }
        )
        return metrics
