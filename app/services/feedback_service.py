"""Обработка действий автора, дообучение и журнал эволюции стиля."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.domain.entities import FeedbackAction
from app.ml.baseline import run_experiment, simulate_training
from app.ml.learner import AuthorStyleLearner, FeedbackSample, UpdateReport
from app.storage.models import DocumentORM, FeedbackORM, SnapshotORM
from app.storage.repositories import FeedbackRepository, IssueRepository, SnapshotRepository


class IssueNotFound(Exception):
    pass


class InvalidFeedback(Exception):
    pass


class SnapshotNotFound(Exception):
    pass


class LearnerRegistry:
    """Кеш обученных моделей по авторам + блокировки для безопасных обновлений."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._learners: dict[str, AuthorStyleLearner] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def get(self, author_id: str) -> AuthorStyleLearner:
        if author_id not in self._learners:
            learner = AuthorStyleLearner(author_id, self.settings.learner_config())
            learner.load(self.settings.models_dir)
            self._learners[author_id] = learner
        return self._learners[author_id]

    def lock(self, author_id: str) -> asyncio.Lock:
        return self._locks.setdefault(author_id, asyncio.Lock())


def _report_dict(r: UpdateReport) -> dict[str, Any]:
    return {"version": r.version, "applied": r.applied, "reason": r.reason, "target": r.target,
            "n_train": r.n_train, "n_holdout": r.n_holdout, "loss_before": r.loss_before,
            "loss_after": r.loss_after, "acc_after": r.acc_after}


class FeedbackService:
    def __init__(self, session: AsyncSession, registry: LearnerRegistry) -> None:
        self.session, self.registry = session, registry
        self.issues, self.feedback = IssueRepository(session), FeedbackRepository(session)
        self.snapshots = SnapshotRepository(session)

    async def submit(self, issue_id: int, action: str, edited_text: str | None = None,
                     comment: str | None = None) -> dict[str, Any]:
        if action not in {a.value for a in FeedbackAction}:
            raise InvalidFeedback(f"Неизвестное действие: {action}")
        if action == FeedbackAction.EDITED.value and not (edited_text and edited_text.strip()):
            raise InvalidFeedback("Для действия 'edited' нужен непустой edited_text")
        issue = await self.issues.get(issue_id)
        if issue is None:
            raise IssueNotFound(issue_id)
        doc = await self.session.get(DocumentORM, issue.document_id)
        if doc is None:
            raise IssueNotFound(issue_id)
        author = doc.author_id
        seg_text = next((s.text for s in doc.segments if s.index == issue.segment_index), "")
        learner = self.registry.get(author)
        sample = FeedbackSample(x=list(issue.features), action=action, issue_type=issue.type, trigger=issue.trigger,
                                original_text=seg_text, edited_text=edited_text)
        async with self.registry.lock(author):
            before = learner.diagnostics()["thresholds"]
            report = await asyncio.to_thread(learner.update, sample)
            if report.applied and report.target == "train":
                path = await asyncio.to_thread(learner.save, self.registry.settings.models_dir)
                await self.snapshots.add(SnapshotORM(
                    author_id=author, version=learner.version, n_samples=learner.n_seen,
                    metrics=_report_dict(report), path=str(path), accepted=True))
            elif not report.applied:
                await self.snapshots.add(SnapshotORM(
                    author_id=author, version=learner.version, n_samples=learner.n_seen, metrics=_report_dict(report),
                    path="", accepted=False, note=report.reason))
                await asyncio.to_thread(learner.save, self.registry.settings.models_dir)
            else:
                await asyncio.to_thread(learner.save, self.registry.settings.models_dir)
        issue.status = action
        await self.feedback.add(FeedbackORM(issue_id=issue_id, author_id=author, action=action, edited_text=edited_text,
                                            comment=comment, update_report=_report_dict(report)))
        rescored = 0
        for other in doc.issues:  # пересчёт ранжирования открытых замечаний новой моделью
            if other.status == "open" and other.features:
                p = float(learner.predict_proba([other.features])[0])
                other.p_accept, other.priority = round(p, 4), round(learner.priority(other.trigger, p), 4)
                rescored += 1
        await self.session.commit()
        return {"issue_id": issue_id, "status": action, "report": _report_dict(report), "rescored_open_issues": rescored,
                "thresholds_before": before, "model": learner.diagnostics()}

    async def history(self, author_id: str, limit: int = 100) -> dict[str, Any]:
        rows = await self.feedback.history(author_id, limit)
        snaps = await self.snapshots.list(author_id, limit)
        return {
            "author_id": author_id,
            "feedback": [{"id": r.id, "issue_id": r.issue_id, "action": r.action, "edited_text": r.edited_text,
                          "comment": r.comment, "report": r.update_report, "created_at": r.created_at.isoformat()}
                         for r in rows],
            "snapshots": [{"version": s.version, "n_samples": s.n_samples, "accepted": s.accepted, "note": s.note,
                           "path": s.path, "created_at": s.created_at.isoformat()} for s in snaps],
        }

    async def rollback(self, author_id: str, version: int) -> dict[str, Any]:
        snap = await self.snapshots.get_by_version(author_id, version)
        if snap is None or not snap.path or not Path(snap.path).exists():
            raise SnapshotNotFound(f"Снапшот v{version} не найден")
        learner = self.registry.get(author_id)
        async with self.registry.lock(author_id):
            await asyncio.to_thread(learner.rollback_to, snap.path)
            await asyncio.to_thread(learner.save, self.registry.settings.models_dir)
        await self.snapshots.add(SnapshotORM(author_id=author_id, version=learner.version, n_samples=learner.n_seen,
                                             metrics={}, path=snap.path, accepted=True, note=f"rollback -> v{version}"))
        await self.session.commit()
        return learner.diagnostics()

    async def warmup(self, author_id: str, n_docs: int, seed: int) -> dict[str, Any]:
        learner = self.registry.get(author_id)
        async with self.registry.lock(author_id):
            n = await asyncio.to_thread(simulate_training, learner, n_docs, seed)
            path = await asyncio.to_thread(learner.save, self.registry.settings.models_dir)
        await self.snapshots.add(SnapshotORM(author_id=author_id, version=learner.version, n_samples=learner.n_seen,
                                             metrics={"warmup_samples": n}, path=str(path), accepted=True,
                                             note="warmup на симулированном авторе"))
        await self.session.commit()
        return {"samples": n, "model": learner.diagnostics()}


async def experiment(train_docs: int, eval_docs: int) -> dict[str, Any]:
    return await asyncio.to_thread(run_experiment, train_docs, eval_docs)
