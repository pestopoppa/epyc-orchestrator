"""System One-compatible HTTP adapter for the JSON typed-decision arm."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.api.dependencies import dep_app_state
from src.api.state import AppState
from src.typed_decisions.runner import run_typed_decisions
from src.typed_decisions.types import Question

logger = logging.getLogger(__name__)
router = APIRouter()


class SystemOneQuestion(BaseModel):
    type: Literal["choice", "score", "noul"]
    instructions: Any = None
    criteria: Any = None

    @model_validator(mode="after")
    def validate_criteria(self):
        c = self.criteria
        if self.type == "choice" and (
            not isinstance(c, dict) or not 1 <= len(c) <= 255 or any(not k for k in c)
        ):
            raise ValueError("choice criteria must be a nonempty object of at most 255 options")
        if self.type == "score" and (not isinstance(c, list) or not 1 <= len(c) <= 255):
            raise ValueError("score criteria must be a nonempty list of at most 255 levels")
        if self.type == "noul" and c is not None and not isinstance(c, dict):
            raise ValueError("noul criteria must be an object or null")
        return self


class SystemOneRequest(BaseModel):
    state: Any
    model: str = "kev-latest"
    questions: Annotated[dict[str, SystemOneQuestion], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_ids(self):
        if any(not key for key in self.questions):
            raise ValueError("question IDs must not be empty")
        return self


def _render(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _questions(body: SystemOneRequest) -> list[Question]:
    questions = []
    for qid, q in body.questions.items():
        text = _render(q.instructions) if q.instructions is not None else qid
        if q.type == "choice" and len(q.criteria) > 1:
            criteria = tuple(f"{key}: {_render(value)}" for key, value in q.criteria.items())
            questions.append(
                Question(qid, "choice", text, options=tuple(q.criteria), criteria=criteria)
            )
        elif q.type in {"choice", "score"}:
            values = list(q.criteria.values()) if q.type == "choice" else q.criteria
            criteria = tuple(f"{i}: {_render(value)}" for i, value in enumerate(values))
            questions.append(
                Question(qid, "score", text, levels=tuple(range(len(values))), criteria=criteria)
            )
        else:
            criteria = tuple(
                f"{key}: {_render(value)}" for key, value in (q.criteria or {}).items()
            )
            questions.append(Question(qid, "noul", text, criteria=criteria))
    return questions


@router.post("/systemone")
async def systemone(body: SystemOneRequest, state: AppState = Depends(dep_app_state)):
    try:
        questions = _questions(body)
        rendered_state = _render(body.state)
    except (TypeError, ValueError, RecursionError) as exc:
        raise HTTPException(status_code=422, detail="Invalid decision request") from exc
    primitives = getattr(state, "llm_primitives", None)
    if primitives is None:
        raise HTTPException(status_code=503, detail="LLM primitives not initialized")
    try:
        result = await asyncio.to_thread(
            run_typed_decisions, primitives, state=rendered_state, questions=questions, mode="json"
        )
        decisions = {d.question_id: d for d in result.decisions}
        if len(decisions) != len(result.decisions) or set(decisions) != set(body.questions):
            raise ValueError("incomplete decision result")
        answers = {}
        for qid, q in body.questions.items():
            d = decisions[qid]
            keys = (
                list(q.criteria)
                if q.type == "choice"
                else (
                    [str(i) for i in range(len(q.criteria))]
                    if q.type == "score"
                    else ["false", "true"]
                )
            )
            raw = {str(k): v for k, v in d.probabilities.items()}
            if q.type == "choice" and len(keys) == 1:
                raw = {keys[0]: raw.get("0")}
            if (
                set(raw) != set(keys)
                or any(
                    not isinstance(v, (int, float))
                    or isinstance(v, bool)
                    or not math.isfinite(v)
                    or not 0 <= v <= 1
                    for v in raw.values()
                )
                or not math.isclose(sum(raw.values()), 1.0, abs_tol=1e-6)
            ):
                raise ValueError("invalid decision probabilities")
            probabilities = {key: raw[key] for key in keys}
            if q.type == "noul":
                answers[qid] = {"type": "noul", "noul": probabilities["true"]}
            elif q.type == "choice":
                answers[qid] = {
                    "type": "choice",
                    "choice": max(keys, key=probabilities.get),
                    "probabilities": probabilities,
                    "confidence": d.confidence,
                }
            else:
                answers[qid] = {
                    "type": "score",
                    "score": sum(int(k) * v for k, v in probabilities.items()),
                    "legend": {str(i): _render(v) for i, v in enumerate(q.criteria)},
                    "probabilities": probabilities,
                    "confidence": d.confidence,
                }
        return {"model": "orchestrator-typed-decisions-json", "answers": answers}
    except Exception as exc:
        logger.exception("System One decision failed")
        raise HTTPException(status_code=502, detail="Typed decision failed") from exc
