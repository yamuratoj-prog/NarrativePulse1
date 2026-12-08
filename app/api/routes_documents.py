"""CRUD документов, запуск анализа, кривая драматургии."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_registry, get_session
from app.api.schemas import DemoRequest, DocumentCreate
from app.config import Settings
from app.ml.seed_data import generate_document
from app.services.analyzer_service import AnalyzerService, DocumentNotFound, serialize_document
from app.services.feedback_service import LearnerRegistry
from app.storage.repositories import DocumentRepository

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _svc(session: AsyncSession, registry: LearnerRegistry, settings: Settings) -> AnalyzerService:
    return AnalyzerService(session, registry, settings.min_segment_words)


@router.post("", status_code=201)
async def create_document(body: DocumentCreate, session: AsyncSession = Depends(get_session),
                          registry: LearnerRegistry = Depends(get_registry),
                          settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    doc = await _svc(session, registry, settings).create_and_analyze(body.title, body.text, body.author_id)
    return serialize_document(doc)


@router.post("/demo", status_code=201)
async def create_demo(body: DemoRequest, session: AsyncSession = Depends(get_session),
                      registry: LearnerRegistry = Depends(get_registry),
                      settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    text = generate_document(body.seed, body.n_scenes)
    doc = await _svc(session, registry, settings).create_and_analyze(f"Демо-сценарий #{body.seed}", text, body.author_id)
    return serialize_document(doc)


@router.get("")
async def list_documents(author_id: str | None = None, session: AsyncSession = Depends(get_session)) -> list[dict[str, Any]]:
    docs = await DocumentRepository(session).list(author_id)
    return [{"id": d.id, "title": d.title, "author_id": d.author_id, "created_at": d.created_at.isoformat(),
             "issues": len(d.issues), "segments": len(d.segments)} for d in docs]


@router.get("/{doc_id}")
async def get_document(doc_id: int, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    doc = await DocumentRepository(session).get(doc_id)
    if doc is None:
        raise HTTPException(404, "Документ не найден")
    return serialize_document(doc)


@router.delete("/{doc_id}", status_code=204)
async def delete_document(doc_id: int, session: AsyncSession = Depends(get_session)) -> Response:
    if not await DocumentRepository(session).delete(doc_id):
        raise HTTPException(404, "Документ не найден")
    return Response(status_code=204)


@router.post("/{doc_id}/analyze")
async def reanalyze(doc_id: int, session: AsyncSession = Depends(get_session),
                    registry: LearnerRegistry = Depends(get_registry),
                    settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    try:
        doc = await _svc(session, registry, settings).analyze_by_id(doc_id)
    except DocumentNotFound:
        raise HTTPException(404, "Документ не найден") from None
    return serialize_document(doc)


@router.get("/{doc_id}/curve")
async def get_curve(doc_id: int, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    doc = await DocumentRepository(session).get(doc_id)
    if doc is None or not doc.analysis:
        raise HTTPException(404, "Документ или анализ не найден")
    a = doc.analysis
    return {"document_id": doc_id, "titles": [s.title for s in doc.segments], "tension": a["tension"],
            "rhythm": a["rhythm"], "cohesion": a["cohesion"], "motifs": a["motifs"], "stats": a["stats"]}
