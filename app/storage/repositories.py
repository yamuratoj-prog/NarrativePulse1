"""Репозитории: изолируют SQLAlchemy от сервисов."""
from __future__ import annotations

from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.entities import DiagnosticIssue, Segment
from app.storage.models import DocumentORM, FeedbackORM, IssueORM, SegmentORM, SnapshotORM


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def create(self, title: str, text: str, author_id: str) -> DocumentORM:
        doc = DocumentORM(title=title, text=text, author_id=author_id)
        self.s.add(doc)
        await self.s.flush()
        return doc

    async def get(self, doc_id: int) -> DocumentORM | None:
        return await self.s.get(DocumentORM, doc_id)

    async def list(self, author_id: str | None = None) -> list[DocumentORM]:
        q = select(DocumentORM).order_by(DocumentORM.id.desc())
        if author_id:
            q = q.where(DocumentORM.author_id == author_id)
        return list((await self.s.execute(q)).scalars().all())

    async def delete(self, doc_id: int) -> bool:
        doc = await self.get(doc_id)
        if not doc:
            return False
        await self.s.delete(doc)
        await self.s.commit()
        return True

    async def replace_analysis(self, doc: DocumentORM, segments: list[Segment], seg_metrics: list[dict[str, float]],
                               issues: list[DiagnosticIssue], analysis: dict[str, Any]) -> None:
        await self.s.execute(delete(SegmentORM).where(SegmentORM.document_id == doc.id))
        await self.s.execute(delete(IssueORM).where(IssueORM.document_id == doc.id))
        await self.s.flush()
        self.s.expire(doc, ["segments", "issues"])
        for seg, m in zip(segments, seg_metrics):
            self.s.add(SegmentORM(document_id=doc.id, index=seg.index, title=seg.title, text=seg.text, metrics=m))
        for it in issues:
            self.s.add(IssueORM(
                document_id=doc.id, segment_index=it.segment_index, type=it.type, trigger=it.trigger,
                p_accept=it.p_accept, priority=it.priority, message=it.message, suggestion=it.suggestion,
                evidence=it.evidence, features=it.features))
        doc.analysis = analysis
        await self.s.commit()
        await self.s.refresh(doc, ["segments", "issues"])


class IssueRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def get(self, issue_id: int) -> IssueORM | None:
        return await self.s.get(IssueORM, issue_id)


class FeedbackRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def add(self, fb: FeedbackORM) -> FeedbackORM:
        self.s.add(fb)
        await self.s.flush()
        return fb

    async def history(self, author_id: str, limit: int = 100) -> list[FeedbackORM]:
        q = (select(FeedbackORM).where(FeedbackORM.author_id == author_id)
             .order_by(FeedbackORM.id.desc()).limit(limit))
        return list((await self.s.execute(q)).scalars().all())


class SnapshotRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def add(self, snap: SnapshotORM) -> SnapshotORM:
        self.s.add(snap)
        await self.s.flush()
        return snap

    async def list(self, author_id: str, limit: int = 50) -> list[SnapshotORM]:
        q = (select(SnapshotORM).where(SnapshotORM.author_id == author_id)
             .order_by(SnapshotORM.id.desc()).limit(limit))
        return list((await self.s.execute(q)).scalars().all())

    async def get_by_version(self, author_id: str, version: int) -> SnapshotORM | None:
        q = (select(SnapshotORM).where(SnapshotORM.author_id == author_id, SnapshotORM.version == version,
                                       SnapshotORM.accepted.is_(True)).order_by(SnapshotORM.id.desc()).limit(1))
        return (await self.s.execute(q)).scalars().first()
