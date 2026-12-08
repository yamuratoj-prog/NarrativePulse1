"""Решения автора (accept/reject/edit), история обучения, откат модели."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_registry, get_session
from app.api.schemas import FeedbackIn, RollbackIn, WarmupIn
from app.services.feedback_service import (
    FeedbackService,
    InvalidFeedback,
    IssueNotFound,
    LearnerRegistry,
    SnapshotNotFound,
)

router = APIRouter(prefix="/api/feedback", tags=["feedback"])


@router.post("")
async def submit_feedback(body: FeedbackIn, session: AsyncSession = Depends(get_session),
                          registry: LearnerRegistry = Depends(get_registry)) -> dict[str, Any]:
    try:
        return await FeedbackService(session, registry).submit(body.issue_id, body.action, body.edited_text, body.comment)
    except IssueNotFound:
        raise HTTPException(404, "Замечание не найдено") from None
    except InvalidFeedback as e:
        raise HTTPException(422, str(e)) from None


@router.get("/history/{author_id}")
async def feedback_history(author_id: str, limit: int = 100, session: AsyncSession = Depends(get_session),
                           registry: LearnerRegistry = Depends(get_registry)) -> dict[str, Any]:
    return await FeedbackService(session, registry).history(author_id, min(max(limit, 1), 500))


@router.post("/rollback")
async def rollback_model(body: RollbackIn, session: AsyncSession = Depends(get_session),
                         registry: LearnerRegistry = Depends(get_registry)) -> dict[str, Any]:
    try:
        return await FeedbackService(session, registry).rollback(body.author_id, body.version)
    except SnapshotNotFound as e:
        raise HTTPException(404, str(e)) from None


@router.post("/warmup")
async def warmup_model(body: WarmupIn, session: AsyncSession = Depends(get_session),
                       registry: LearnerRegistry = Depends(get_registry)) -> dict[str, Any]:
    return await FeedbackService(session, registry).warmup(body.author_id, body.n_docs, body.seed)
