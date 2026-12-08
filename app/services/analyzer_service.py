"""Оркестрация анализа: сегментация -> метрики -> ML-скоринг -> объяснения."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain import metrics as M
from app.domain.entities import DiagnosticIssue, Segment
from app.domain.rules import (
    DocProfile,
    SuggestionGenerator,
    TemplateSuggestionGenerator,
    detect_candidates,
    segment_text,
)
from app.ml.features import build_profile, issue_vector
from app.ml.learner import AuthorStyleLearner
from app.storage.models import DocumentORM
from app.storage.repositories import DocumentRepository


class DocumentNotFound(Exception):
    pass


@dataclass
class AnalysisResult:
    segments: list[Segment]
    profile: DocProfile
    issues: list[DiagnosticIssue]
    analysis: dict[str, Any]


def score_issues(profile: DocProfile, learner: AuthorStyleLearner) -> list[DiagnosticIssue]:
    """Кандидаты с адаптивными порогами автора, ранжированные по персонализированному приоритету."""
    cands = detect_candidates(profile, learner.thresholds)
    if not cands:
        return []
    for c in cands:
        c.features = issue_vector(profile, c.segment_index, c.type, c.trigger)
    probs = learner.predict_proba([c.features for c in cands])
    for c, p in zip(cands, probs):
        c.p_accept = round(float(p), 4)
        c.priority = round(learner.priority(c.trigger, float(p)), 4)
    cands.sort(key=lambda c: c.priority, reverse=True)
    return cands


def analyze_text(text: str, learner: AuthorStyleLearner, min_words: int = 70,
                 generator: SuggestionGenerator | None = None) -> AnalysisResult:
    generator = generator or TemplateSuggestionGenerator()
    segments = segment_text(text, min_words)
    profile = build_profile(segments)
    issues = score_issues(profile, learner)
    for it in issues:
        it.message, it.suggestion = generator.generate(it, segments[it.segment_index])
    toks = M.tokenize(text)
    sm = profile.seg_metrics
    analysis: dict[str, Any] = {
        "tension": [round(float(x), 4) for x in profile.tension],
        "cohesion": [round(float(x), 4) for x in profile.cohesion],
        "rhythm": [round(m["mean_sent"], 2) for m in sm],
        "rhythm_cv": [round(m["cv"], 3) for m in sm],
        "words": [int(m["words"]) for m in sm],
        "motifs": [{"term": m.term, "segments": m.segments, "strength": round(m.strength, 2)} for m in profile.motifs[:8]],
        "stats": {
            "segments": len(segments), "words": len(toks),
            "mean_tension": round(float(profile.tension.mean()), 3) if len(sm) else 0.0,
            "tension_range": round(float(np.ptp(profile.tension)), 3) if len(sm) else 0.0,
            "rhythm_entropy": round(M.style_entropy(np.array([m["mean_sent"] for m in sm])), 3),
            "tension_entropy": round(M.style_entropy(profile.tension), 3),
            "mean_cohesion": round(float(profile.cohesion[1:].mean()), 3) if len(sm) > 1 else 1.0,
            "mattr": round(M.mattr(toks), 3), "word_entropy_bits": round(M.shannon_entropy(toks), 3),
        },
    }
    return AnalysisResult(segments, profile, issues, analysis)


def serialize_document(doc: DocumentORM, with_text: bool = True) -> dict[str, Any]:
    issues = sorted(doc.issues, key=lambda i: i.priority, reverse=True)
    out: dict[str, Any] = {
        "id": doc.id, "title": doc.title, "author_id": doc.author_id, "created_at": doc.created_at.isoformat(),
        "analysis": doc.analysis,
        "segments": [{"index": s.index, "title": s.title, "text": s.text if with_text else "", "metrics": s.metrics}
                     for s in doc.segments],
        "issues": [{"id": i.id, "segment_index": i.segment_index, "type": i.type, "trigger": i.trigger,
                    "p_accept": i.p_accept, "priority": i.priority, "message": i.message,
                    "suggestion": i.suggestion, "evidence": i.evidence, "status": i.status} for i in issues],
    }
    return out


class AnalyzerService:
    def __init__(self, session: AsyncSession, registry: Any, min_words: int = 70,
                 generator: SuggestionGenerator | None = None) -> None:
        self.session, self.registry, self.min_words, self.generator = session, registry, min_words, generator
        self.docs = DocumentRepository(session)

    async def create_and_analyze(self, title: str, text: str, author_id: str) -> DocumentORM:
        doc = await self.docs.create(title, text, author_id)
        await self.analyze(doc)
        return doc

    async def analyze_by_id(self, doc_id: int) -> DocumentORM:
        doc = await self.docs.get(doc_id)
        if doc is None:
            raise DocumentNotFound(doc_id)
        await self.analyze(doc)
        return doc

    async def analyze(self, doc: DocumentORM) -> None:
        learner = self.registry.get(doc.author_id)
        res = await asyncio.to_thread(analyze_text, doc.text, learner, self.min_words, self.generator)
        await self.docs.replace_analysis(doc, res.segments, res.profile.seg_metrics, res.issues, res.analysis)
