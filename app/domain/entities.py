"""Доменные сущности NarrativePulse (без зависимостей от фреймворков)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class IssueType(str, Enum):
    PACING_DROP = "pacing_drop"
    LONG_EXPOSITION = "long_exposition"
    BROKEN_ARC = "broken_arc"
    LEXICAL_STAGNATION = "lexical_stagnation"
    ABRUPT_CUT = "abrupt_cut"
    MONOTONE_RHYTHM = "monotone_rhythm"


ISSUE_TYPES: list[str] = [t.value for t in IssueType]

ISSUE_TITLES: dict[str, str] = {
    "pacing_drop": "Провал темпа",
    "long_exposition": "Затянутая экспозиция",
    "broken_arc": "Оборванная смысловая арка",
    "lexical_stagnation": "Лексический застой",
    "abrupt_cut": "Резкий обрыв напряжения",
    "monotone_rhythm": "Монотонный ритм",
}


class FeedbackAction(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EDITED = "edited"


@dataclass
class Segment:
    index: int
    title: str
    text: str
    paragraphs: list[str] = field(default_factory=list)


@dataclass
class DiagnosticIssue:
    segment_index: int
    type: str
    trigger: float  # сила срабатывания эвристики, 0..1
    message: str = ""
    suggestion: str = ""
    evidence: dict[str, float] = field(default_factory=dict)
    features: list[float] = field(default_factory=list)
    p_accept: float | None = None  # персонализированная вероятность принятия
    priority: float = 0.0
    id: int | None = None
    document_id: int | None = None

    @property
    def title(self) -> str:
        return ISSUE_TITLES.get(self.type, self.type)


@dataclass
class Document:
    title: str
    text: str
    author_id: str = "default"
    id: int | None = None
    created_at: datetime = field(default_factory=utcnow)
    segments: list[Segment] = field(default_factory=list)


@dataclass
class AuthorFeedback:
    issue_id: int
    author_id: str
    action: str
    edited_text: str | None = None
    comment: str | None = None
    id: int | None = None
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class ModelSnapshot:
    author_id: str
    version: int
    n_samples: int
    metrics: dict[str, Any]
    path: str
    accepted: bool = True
    note: str = ""
    id: int | None = None
    created_at: datetime = field(default_factory=utcnow)
