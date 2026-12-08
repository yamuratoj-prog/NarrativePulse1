"""Pydantic v2 схемы запросов."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    title: str = Field(default="Без названия", max_length=300)
    text: str = Field(min_length=20, max_length=500_000)
    author_id: str = Field(default="default", min_length=1, max_length=100, pattern=r"^[\w.\-]+$")


class DemoRequest(BaseModel):
    seed: int = 1
    n_scenes: int = Field(default=8, ge=3, le=30)
    author_id: str = Field(default="default", pattern=r"^[\w.\-]+$")


class FeedbackIn(BaseModel):
    issue_id: int
    action: Literal["accepted", "rejected", "edited"]
    edited_text: str | None = Field(default=None, max_length=50_000)
    comment: str | None = Field(default=None, max_length=2000)


class RollbackIn(BaseModel):
    author_id: str = Field(default="default", pattern=r"^[\w.\-]+$")
    version: int = Field(ge=0)


class WarmupIn(BaseModel):
    author_id: str = Field(default="default", pattern=r"^[\w.\-]+$")
    n_docs: int = Field(default=10, ge=1, le=60)
    seed: int = 100
