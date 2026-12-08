"""Экспорт отчётов и диагностика ML-модели."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_registry, get_session
from app.services.feedback_service import LearnerRegistry, experiment
from app.services.report_service import ReportService
from app.storage.repositories import DocumentRepository

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.get("/diagnostics/{author_id}")
async def model_diagnostics(author_id: str, registry: LearnerRegistry = Depends(get_registry)) -> dict[str, Any]:
    return registry.get(author_id).diagnostics()


@router.get("/experiment")
async def baseline_vs_learned(train_docs: int = 20, eval_docs: int = 10) -> dict[str, Any]:
    """Офлайн-эксперимент: базовые правила vs модель, обученная на симулированном авторе."""
    res = await experiment(min(max(train_docs, 2), 60), min(max(eval_docs, 2), 30))
    return {"trained_on": res["trained_on"], "before": res["before"], "after": res["after"]}


@router.get("/document/{doc_id}/{fmt}")
async def export_document(doc_id: int, fmt: Literal["html", "md", "json"],
                          session: AsyncSession = Depends(get_session)) -> Response:
    doc = await DocumentRepository(session).get(doc_id)
    if doc is None or not doc.analysis:
        raise HTTPException(404, "Документ или анализ не найден")
    svc = ReportService()
    if fmt == "html":
        return HTMLResponse(svc.to_html(doc))
    if fmt == "md":
        return PlainTextResponse(svc.to_markdown(doc), media_type="text/markdown; charset=utf-8")
    return Response(svc.to_json(doc), media_type="application/json")
