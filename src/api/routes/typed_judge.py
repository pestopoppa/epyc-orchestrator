"""POST /v1/typed/coherence_judge — the tier-2 coherence judge (2026-10-04).

Thin HTTP shell over ``src/typed_decisions/coherence_judge.py`` (design, backends,
calibration and safety are documented there). Localhost only, the same rule as
``POST /config`` and the passthrough. Kill switch ``ORCHESTRATOR_COHERENCE_JUDGE=0``.

Request::

    {"prompt": str, "base_output": str, "candidate_output": str,
     "rubric": str | null,
     "backend": "auto" (default) | "local" | "local:champion_sidecar" | "cloud:<name>",
     "model": str | null,
     "scoring": "auto" | "native" | "json", "allow_uncalibrated": bool,
     "caller": str | null,
     "divergence_offset": int | null,   # tier 0's UTF-8 byte offset of the first divergence
     "max_judged_tokens": int | null}   # per-output cap; above it the output is excerpted

200 -> the verdict object (``JudgeVerdict.to_dict``). Refusals carry
``{"error": {"type", "message", "retry_after_s", "detail"?}}``:

* 503 ``measurement_window_held`` / ``role_parked`` / ``not_ready`` /
  ``sidecar_unavailable`` (the message carries the sidecar launch command; this route
  never starts it) / ``sidecar_not_champion`` (+ Retry-After)
* 409 ``judge_uncalibrated``
* 400 ``invalid_request`` / ``unknown_cloud_judge``; 403 non-local caller or
  ``cloud_disabled``
* 502 ``transport_error`` / ``cloud_transport_error`` / ``judge_unresolved``
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.api.dependencies import dep_app_state
from src.api.state import AppState
from src.features import features
from src.typed_decisions.commit_first_judge import evaluate_commit_first
from src.typed_decisions.coherence_judge import (
    CoherenceJudge,
    JudgeFailed,
    JudgeRefused,
    JudgeRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter()

ENABLE_ENV = "ORCHESTRATOR_COHERENCE_JUDGE"
LOCAL_HOSTS = ("127.0.0.1", "::1", "localhost")
_MAX_TEXT = 400_000


class CoherenceJudgeBody(BaseModel):
    prompt: str = Field(..., max_length=_MAX_TEXT)
    base_output: str = Field(..., max_length=_MAX_TEXT)
    candidate_output: str = Field(..., max_length=_MAX_TEXT)
    rubric: str | None = Field(None, max_length=8000)
    backend: str = "auto"
    model: str | None = Field(None, max_length=200)
    scoring: str = "auto"
    allow_uncalibrated: bool = False
    caller: str | None = Field(None, max_length=200)
    divergence_offset: int | None = Field(None, ge=0)
    max_judged_tokens: int | None = Field(None, ge=64, le=32768)
    question_family: str | None = Field(None, max_length=64)


def _enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
        "disabled",
    }


def _require_local(http_request: Request) -> None:
    client_ip = http_request.client.host if http_request.client else "unknown"
    if client_ip not in LOCAL_HOSTS:
        logger.warning("Rejected coherence_judge request from non-localhost: %s", client_ip)
        raise HTTPException(status_code=403, detail="coherence_judge is only allowed from localhost")


def _judge_factory(state: AppState) -> CoherenceJudge:
    """Seam for tests; production binds the app's shared primitives."""
    return CoherenceJudge(primitives_fn=lambda: getattr(state, "llm_primitives", None))


def _commit_first_llm(state: AppState):
    """Seam for tests; text-in/text-out stateless judge call on the shared primitives."""

    def call(prompt: str) -> str:
        primitives = getattr(state, "llm_primitives", None)
        if primitives is None:
            raise RuntimeError("llm_primitives unavailable for commit-first judge")
        return primitives.llm_call(prompt, role="worker", skip_suffix=True, temperature=0.0)

    return call


def _run_commit_first(body: CoherenceJudgeBody, state: AppState) -> dict[str, Any]:
    llm = _commit_first_llm(state)
    receipt = evaluate_commit_first(
        body.prompt,
        body.candidate_output,
        judge=llm,
        show_candidate_and_ask=lambda: "",  # unused: flag is on
    )
    return {
        "commit_first": True,
        "verdict": receipt.verdict,
        "passed": receipt.agreement,
        "committed_answer": receipt.committed_answer,
        "stage1_hash": receipt.stage1_hash,
        "rubric_mode": receipt.rubric_mode,
        "schema_version": receipt.schema_version,
    }


def _error(status: int, body: dict[str, Any], retry_after_s: int | None = None) -> JSONResponse:
    headers = {"Retry-After": str(int(retry_after_s))} if retry_after_s else None
    return JSONResponse(status_code=status, content={"error": body}, headers=headers)


@router.post("/typed/coherence_judge", response_model=None)
async def coherence_judge(
    body: CoherenceJudgeBody,
    http_request: Request,
    state: AppState = Depends(dep_app_state),
):
    _require_local(http_request)
    if not _enabled():
        raise HTTPException(status_code=404, detail=f"coherence_judge disabled ({ENABLE_ENV}=0)")
    if features().judge_commit_first:
        try:
            return await asyncio.to_thread(_run_commit_first, body, state)
        except (ValueError, RuntimeError) as exc:
            return _error(502, {"type": "commit_first_failed", "message": str(exc)})
    request = JudgeRequest(**body.model_dump())
    judge = _judge_factory(state)
    try:
        verdict = await asyncio.to_thread(judge.judge, request)
    except JudgeRefused as exc:
        return _error(exc.status_code, exc.to_dict(), exc.retry_after_s)
    except JudgeFailed as exc:
        return _error(502, exc.to_dict())
    return verdict.to_dict()
